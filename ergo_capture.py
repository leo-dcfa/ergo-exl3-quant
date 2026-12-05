#!/usr/bin/env python3
"""Layer-major calibration + reference capture for Amazon Ergo, straight from the MXFP8 shards, on CPU.

All sequences go through layer 0, then layer 1, ... so only ONE layer's shard is needed at a time (the script waits
for a shard that is still downloading). Per layer it records, from the calibration sequences only:

  counts[e]            routes that picked routed expert e
  wsum[e]              sum of routing weights given to expert e
  up_sum2[e, 8192]     sum of squared inputs to expert e's up projection        (diagonal Hessian / "imatrix")
  down_sum2[e, 4096]   sum of squared inputs to expert e's down projection
  qkv_sum2, wo_sum2, ffn_in_sum2, shared_down_sum2 (and dense_down_sum2 for layer 0): same idea, non-expert matrices

and, for the held-out eval sequences: the MoE input, the routed-expert output and the routes (float16), so a quantised
layer can later be scored on real activations without re-running the model. At the end it scores the eval sequences
(perplexity, top-1) with the original head and saves the final hidden states: the reference for a KL comparison.

  ergo_capture.py MODEL_DIR --meta META --caldata DIR --out OUT [--threads 8] [--seqlen 1024]
  ergo_capture.py MODEL_DIR --meta META --text "The capital of France is" --upto 4 --out OUT     (self-check)

Resumable: a checkpoint of the residual stream is written after every layer.
"""
import argparse, glob, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ergo_stream import Model

# file, calibration sequences (from the start), eval sequences (from the end)
PLAN = [("c4.utf8", 4, 2), ("code.utf8", 4, 2), ("wiki.utf8", 3, 2), ("technical.utf8", 2, 1),
        ("multilingual.utf8", 2, 1), ("tiny.utf8", 1, 0)]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def build_sequences(tok, caldir, seqlen, bos):
    seqs, meta = [], []
    for fn, ncal, nev in PLAN:
        ids = tok.encode(open(os.path.join(caldir, fn), encoding="utf-8").read(), add_special_tokens=False).ids
        body = seqlen - 1
        assert len(ids) >= (ncal + nev) * body, (fn, len(ids))
        for i in range(ncal):
            seqs.append([bos] + ids[i * body:(i + 1) * body]); meta.append({"file": fn, "split": "cal", "i": i})
        for i in range(nev):
            a = len(ids) - (i + 1) * body
            seqs.append([bos] + ids[a:a + body]); meta.append({"file": fn, "split": "eval", "i": i})
    return seqs, meta


def wait_for(m, name):
    path = os.path.join(m.root, m.where[name])
    told = False
    while not os.path.exists(path):
        if not told:
            log("waiting for", os.path.basename(path)); told = True
        time.sleep(30)
    return path


def sum2(x):
    return x.pow(2).sum(0, dtype=torch.float64)


@torch.no_grad()
def gate_parts(w):
    """The residual gate's two factors: (on the branch, on the residual stream)."""
    g = torch.sigmoid(w)
    return g, torch.sqrt(1.0 + g) * torch.exp(-0.5 * F.softplus(w))


def msq(x):
    return np.float64(float(x.pow(2).mean(dtype=torch.float64)))


@torch.no_grad()
def run_layer(m, li, X, bounds, calmask, evalmask, out, threads, pool, record=True, perturb=None):
    """One layer for all sequences. record: write the eval arrays. perturb: f(routed_output) -> routed_output."""
    p = f"layers.{li}."
    wait_for(m, p + "attention.wo.weight")
    T = m.t
    st = {}
    if record and evalmask.any():
        ev = os.path.join(out, "eval"); os.makedirs(ev, exist_ok=True)
        np.save(os.path.join(ev, f"L{li:02d}_x.npy"), X[evalmask].numpy())
    torch.set_num_threads(threads)
    is_global = (li + 1) % m.every == 0
    wqkv, wo = T(p + "attention.wqkv.weight"), T(p + "attention.wo.weight")
    an, qn, kn = T(p + "attention_norm.weight"), T(p + "attention.q_norm.weight"), T(p + "attention.k_norm.weight")
    A = torch.empty_like(X)
    s_qkv = torch.zeros(m.H, dtype=torch.float64); s_wo = torch.zeros(m.nh * m.hd, dtype=torch.float64)
    rep = m.nh // m.nkv
    for a, b in bounds:
        h = m.rms(X[a:b], an)
        cal = bool(calmask[a])
        if cal:
            s_qkv += sum2(h)
        t = b - a
        q, k, v = (h @ wqkv.T).view(t, m.nh + 2 * m.nkv, m.hd).split((m.nh, m.nkv, m.nkv), dim=1)
        q, k, v = m.rms(q, qn).transpose(0, 1), m.rms(k, kn).transpose(0, 1), v.transpose(0, 1)
        pos = torch.arange(t)
        if not is_global:
            q, k = m.rope(q, pos), m.rope(k, pos)
        elif m.gscale is not None:
            q, k = q * m.gscale ** 0.5, k * m.gscale ** 0.5
        allowed = pos[None, :] <= pos[:, None]
        if not is_global:
            allowed &= pos[None, :] > pos[:, None] - m.window
        kk, vv = k.repeat_interleave(rep, 0)[None], v.repeat_interleave(rep, 0)[None]
        o = torch.cat([F.scaled_dot_product_attention(q[None, :, a0:a0 + 1024], kk, vv, attn_mask=allowed[a0:a0 + 1024])[0]
                       for a0 in range(0, t, 1024)], 1)       # query chunks keep long sequences inside the memory cap
        o = o.transpose(0, 1).reshape(t, m.nh * m.hd)
        if cal:
            s_wo += sum2(o)
        A[a:b] = o @ wo.T
    del wqkv, wo
    g, rg = gate_parts(T(p + "post_attention_residual.scale"))
    br = g * m.rms(A, T(p + "post_attention_norm.weight"))
    st["attn_branch_msq"], st["attn_resid_msq"] = msq(br), msq(rg * X)
    X = br + rg * X
    del A, br
    h = m.rms(X, T(p + "ffn_norm.weight"))
    st["qkv_sum2"], st["wo_sum2"] = s_qkv.float().numpy(), s_wo.float().numpy()
    st["ffn_in_sum2"] = sum2(h[calmask]).float().numpy()
    st["n_cal_tokens"] = np.int64(int(calmask.sum()))
    N = X.shape[0]
    Fout = torch.zeros_like(X)
    if li < m.dense:
        up, down = T(p + "feed_forward.up.weight"), T(p + "feed_forward.down.weight")
        s_dd = torch.zeros(up.shape[0], dtype=torch.float64)
        for a in range(0, N, 1024):
            act = torch.relu(h[a:a + 1024] @ up.T).pow_(2)
            s_dd += sum2(act[calmask[a:a + 1024]])
            Fout[a:a + 1024] = act @ down.T
        st["dense_down_sum2"] = s_dd.float().numpy()
        del up, down
    else:
        f = p + "feed_forward."
        logits = h @ T(f + "gate_kernel")
        scores = torch.sigmoid(logits)
        idx = (scores + T(f + "router_bias")).topk(m.topk, dim=-1).indices
        w = scores.gather(1, idx)
        w = w / (w.sum(-1, keepdim=True) + 1e-20) * m.rscale
        del logits, scores
        escale = T(f + "expert_output_norm.scale")
        for nm in ("up_proj", "down_proj"):
            m.shard(f + nm)                                   # open the shard before the worker threads use it
        counts = np.zeros(m.E, np.int64); wsum = np.zeros(m.E, np.float64)
        up_s = np.zeros((m.E, m.H), np.float32); dn_s = np.zeros((m.E, m.cfg["moe_intermediate_size"]), np.float32)
        lock = threading.Lock()
        torch.set_num_threads(1)

        def job(e):
            rc = (idx == e).nonzero()
            r, c = rc[:, 0], rc[:, 1]
            if r.numel() == 0:
                return
            up, down = m.expert(li, "up_proj", e), m.expert(li, "down_proj", e)
            su, sd = torch.zeros(m.H, dtype=torch.float64), torch.zeros(down.shape[1], dtype=torch.float64)
            for a0 in range(0, r.numel(), 2048):          # a busy expert can have >10k rows: bound the memory
                rr, cc = r[a0:a0 + 2048], c[a0:a0 + 2048]
                x = h[rr]
                act = torch.relu(x @ up.T).pow_(2)
                y = m.rms(act @ down.T) * escale[e]
                y *= w[rr, cc][:, None]
                cm = calmask[rr]
                counts[e] += int(cm.sum()); wsum[e] += float(w[rr, cc][cm].sum())
                su += sum2(x[cm]); sd += sum2(act[cm])
                with lock:
                    Fout.index_add_(0, rr, y)
            up_s[e] = su.float().numpy(); dn_s[e] = sd.float().numpy()

        list(pool.map(job, range(m.E)))
        torch.set_num_threads(threads)
        st.update(counts=counts, wsum=wsum, up_sum2=up_s, down_sum2=dn_s)
        st["routed_msq"] = msq(Fout)
        if perturb is not None:
            Fout = perturb(Fout)
        if record and evalmask.any():
            np.save(os.path.join(ev, f"L{li:02d}_h.npy"), h[evalmask].numpy().astype(np.float16))
            np.save(os.path.join(ev, f"L{li:02d}_routed.npy"), Fout[evalmask].numpy().astype(np.float16))
            np.save(os.path.join(ev, f"L{li:02d}_idx.npy"), idx[evalmask].numpy().astype(np.uint8))
            np.save(os.path.join(ev, f"L{li:02d}_w.npy"), w[evalmask].numpy().astype(np.float32))
        su, sd = T(f + "shared_up_proj"), T(f + "shared_down_proj")
        sn = T(f + "shared_expert_output_norm.scale")
        s_sd = torch.zeros(su.shape[1], dtype=torch.float64)
        sh_sq = 0.0
        for a in range(0, N, 2048):
            act = torch.relu(h[a:a + 2048] @ su).pow_(2)
            s_sd += sum2(act[calmask[a:a + 2048]])
            so = m.rms(act @ sd, sn)
            sh_sq += float(so.pow(2).sum(dtype=torch.float64))
            Fout[a:a + 2048] += so
        st["shared_down_sum2"] = s_sd.float().numpy()
        st["shared_msq"] = np.float64(sh_sq / Fout.numel())      # the shared expert's part of the feed-forward output
        del su, sd
    st["ffn_msq"] = msq(Fout)
    g, rg = gate_parts(T(p + "post_ffn_residual.scale"))
    br = g * m.rms(Fout, T(p + "post_ffn_norm.weight"))
    st["ffn_branch_msq"], st["ffn_resid_msq"] = msq(br), msq(rg * X)
    X = br + rg * X
    del br
    st["rms"] = np.float64(float(X.pow(2).mean().sqrt()))
    st["finite"] = np.bool_(bool(torch.isfinite(X).all()))
    m.shards.clear()
    return X, st


@torch.no_grad()
def score(m, Hf, targets, chunk=16384):
    """Streaming log-softmax over the 262k vocabulary: returns per-token NLL of the target and the top-1 id."""
    W = m.shard("output.weight").raw("output.weight")
    n = Hf.shape[0]
    lse = torch.full((n,), float("-inf")); tgt = torch.zeros(n); best = torch.full((n,), float("-inf"))
    arg = torch.zeros(n, dtype=torch.long)
    for a in range(0, W.shape[0], chunk):
        blk = torch.from_numpy(np.ascontiguousarray(W[a:a + chunk])).view(torch.bfloat16).float()
        L = Hf @ blk.T
        lse = torch.logaddexp(lse, torch.logsumexp(L, 1))
        mx, am = L.max(1)
        upd = mx > best
        best[upd], arg[upd] = mx[upd], am[upd] + a
        inb = (targets >= a) & (targets < a + chunk)
        tgt[inb] = L[inb, targets[inb] - a]
    return lse - tgt, arg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("--meta", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--caldata", default=None); ap.add_argument("--text", default=None)
    ap.add_argument("--seqlen", type=int, default=1024); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--upto", type=int, default=None)
    ap.add_argument("--light", action="store_true", help="do not write the per-layer eval arrays")
    ap.add_argument("--keep-layers", default=None, help="comma list: write the per-layer eval arrays for these layers only")
    ap.add_argument("--seqfile", default=None, help="JSON {seqs: [[ids]], meta: [{file, split}]} instead of --caldata")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)
    from tokenizers import Tokenizer
    m = Model(a.root, a.threads, a.meta)
    tok = Tokenizer.from_file(m.mpath("tokenizer.json"))
    bos = m.cfg["bos_token_id"]
    if a.text is not None:
        seqs, meta = [[bos] + tok.encode(a.text, add_special_tokens=False).ids], [{"file": "-", "split": "eval", "i": 0}]
    elif a.seqfile:
        d = json.load(open(a.seqfile)); seqs, meta = d["seqs"], d["meta"]
    else:
        seqs, meta = build_sequences(tok, a.caldata, a.seqlen, bos)
    json.dump({"seqs": seqs, "meta": meta, "seqlen": a.seqlen, "plan": PLAN}, open(os.path.join(a.out, "sequences.json"), "w"))
    bounds, n = [], 0
    for s in seqs:
        bounds.append((n, n + len(s))); n += len(s)
    calmask = torch.zeros(n, dtype=torch.bool); evalmask = torch.zeros(n, dtype=torch.bool)
    for (x, y), mt in zip(bounds, meta):
        (calmask if mt["split"] == "cal" else evalmask)[x:y] = True
    log(f"{len(seqs)} sequences, {n} tokens: cal {int(calmask.sum())}, eval {int(evalmask.sum())}")
    L = m.L if a.upto is None else a.upto
    start = 0
    ck = sorted(glob.glob(os.path.join(a.out, "x_after_L[0-9][0-9].npy")))
    if ck:
        start = int(os.path.basename(ck[-1])[9:11]) + 1
        X = torch.from_numpy(np.load(ck[-1]))
        assert X.shape[0] == n
        log("resuming after layer", start - 1)
    else:
        wait_for(m, "tok_embeddings.weight")
        emb = m.shard("tok_embeddings.weight").raw("tok_embeddings.weight")
        flat = np.concatenate([np.asarray(s, np.int64) for s in seqs])
        order = np.argsort(flat)
        X = torch.empty(n, m.H)
        for j in order:
            X[j] = torch.from_numpy(np.asarray(emb[flat[j]]))
        m.shards.clear()
    keep = None if a.keep_layers is None else {int(v) for v in a.keep_layers.split(",")}
    pool = ThreadPoolExecutor(a.threads)
    for li in range(start, L):
        t0 = time.time()
        X, st = run_layer(m, li, X, bounds, calmask, evalmask, a.out, a.threads, pool, record=(not a.light) and (keep is None or li in keep))
        np.savez(os.path.join(a.out, f"stats_L{li:02d}.npz"), **st)
        np.save(os.path.join(a.out, f"x_after_L{li:02d}.npy.tmp.npy"), X.numpy())
        os.replace(os.path.join(a.out, f"x_after_L{li:02d}.npy.tmp.npy"), os.path.join(a.out, f"x_after_L{li:02d}.npy"))
        old = os.path.join(a.out, f"x_after_L{li - 1:02d}.npy")
        if os.path.exists(old):
            os.remove(old)
        extra = ""
        if "counts" in st:
            c = st["counts"]
            extra = f" experts used {int((c > 0).sum())}/256, min {int(c.min())}, median {int(np.median(c))}, max {int(c.max())}"
        log(f"layer {li:2d} rms {float(st['rms']):.4f} finite {bool(st['finite'])} {time.time() - t0:.0f}s{extra}")
    if L < m.L:
        return
    Hf = m.rms(X, m.t("norm.weight"))
    ev_rows, ev_tgt, tags = [], [], []
    flat = torch.cat([torch.tensor(s) for s in seqs])
    for (x, y), mt in zip(bounds, meta):
        if mt["split"] == "eval":
            ev_rows.append(torch.arange(x, y - 1)); ev_tgt.append(flat[x + 1:y]); tags += [mt["file"]] * (y - 1 - x)
    if not ev_rows:
        return
    rows, tgt = torch.cat(ev_rows), torch.cat(ev_tgt)
    np.save(os.path.join(a.out, "eval_final_hidden.npy"), Hf[rows].numpy())
    np.save(os.path.join(a.out, "eval_targets.npy"), tgt.numpy())
    nll, top1 = score(m, Hf[rows], tgt)
    np.save(os.path.join(a.out, "eval_nll.npy"), nll.numpy())
    res = {"tokens": int(len(tgt)), "ppl": float(nll.mean().exp()), "top1": float((top1 == tgt).float().mean()), "by_file": {}}
    tags = np.array(tags)
    for fn in sorted(set(tags)):
        sel = torch.from_numpy(tags == fn)
        res["by_file"][fn] = {"tokens": int(sel.sum()), "ppl": float(nll[sel].mean().exp()),
                              "top1": float((top1[sel] == tgt[sel]).float().mean())}
    if a.text is not None:
        last = Hf[-1:]
        _, nxt = score(m, last, torch.zeros(1, dtype=torch.long))
        res["next_token"] = [int(nxt[0]), tok.decode([int(nxt[0])])]
    json.dump(res, open(os.path.join(a.out, "eval_reference.json"), "w"), indent=1)
    log("reference score:", json.dumps(res))


if __name__ == "__main__":
    main()
