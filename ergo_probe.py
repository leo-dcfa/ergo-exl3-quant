#!/usr/bin/env python3
"""End-to-end sensitivity probes for Ergo's routed experts.

For one layer at a time: add noise of a fixed relative size to that layer's routed-expert output (a stand-in for
quantisation error), run the rest of the model on held-out sequences, and measure the KL divergence of the next-token
distribution against the unperturbed reference from ergo_capture.py. The result says how much a given error in layer L
costs at the output, which is what a per-layer bit plan needs.

  ergo_probe.py MODEL_DIR --cap CAPDIR --layers 57:0,33,1,57 --eps 0.2 --out probes.jsonl

A layer written as L:E uses relative noise E (57:0 is the control: no noise, must give KL ~ 0).
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ergo_stream import Model
from ergo_capture import run_layer, log


@torch.no_grad()
def ref_lse(m, Hr, chunk=16384):
    W = m.shard("output.weight").raw("output.weight")
    lr = torch.full((Hr.shape[0],), float("-inf"))
    for a in range(0, W.shape[0], chunk):
        blk = torch.from_numpy(np.ascontiguousarray(W[a:a + chunk])).view(torch.bfloat16).float()
        lr = torch.logaddexp(lr, torch.logsumexp(Hr @ blk.T, 1))
    return lr


@torch.no_grad()
def kl_stream(m, Hr, lr, Hq, chunk=16384):
    """KL(ref || probe) per position, streaming over the vocabulary. Also top-1 agreement."""
    W = m.shard("output.weight").raw("output.weight")
    n = Hr.shape[0]
    lq = torch.full((n,), float("-inf")); S = torch.zeros(n, dtype=torch.float64)
    br = torch.full((n,), float("-inf")); bq = torch.full((n,), float("-inf"))
    ar = torch.zeros(n, dtype=torch.long); aq = torch.zeros(n, dtype=torch.long)
    for a in range(0, W.shape[0], chunk):
        blk = torch.from_numpy(np.ascontiguousarray(W[a:a + chunk])).view(torch.bfloat16).float()
        Lr, Lq = Hr @ blk.T, Hq @ blk.T
        lq = torch.logaddexp(lq, torch.logsumexp(Lq, 1))
        S += (torch.exp(Lr - lr[:, None]).double() * (Lr - Lq).double()).sum(1)
        for L, b, g in ((Lr, br, ar), (Lq, bq, aq)):
            mx, am = L.max(1); u = mx > b
            b[u], g[u] = mx[u], am[u] + a
    kl = S - lr.double() + lq.double()
    return kl, (ar == aq).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("--meta", default=None); ap.add_argument("--cap", required=True)
    ap.add_argument("--layers", required=True); ap.add_argument("--eps", type=float, default=0.2)
    ap.add_argument("--evalseqs", default="0,2"); ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--threads", type=int, default=8); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    m = Model(a.root, a.threads, a.meta)
    sq = json.load(open(os.path.join(a.cap, "sequences.json")))
    ev_len = [len(s) for s, mt in zip(sq["seqs"], sq["meta"]) if mt["split"] == "eval"]
    ev_file = [mt["file"] for mt in sq["meta"] if mt["split"] == "eval"]
    xoff = np.concatenate([[0], np.cumsum(ev_len)]); hoff = np.concatenate([[0], np.cumsum([n - 1 for n in ev_len])])
    ks = [int(k) for k in a.evalseqs.split(",")]
    log("probe sequences:", [(k, ev_file[k], ev_len[k]) for k in ks])
    xrows = np.concatenate([np.arange(xoff[k], xoff[k + 1]) for k in ks])
    bounds, n = [], 0
    for k in ks:
        bounds.append((n, n + ev_len[k])); n += ev_len[k]
    # positions scored: every stride-th one, never a sequence's last token (it has no reference row)
    pos_local = np.concatenate([np.arange(b0, b1 - 1)[::a.stride] for b0, b1 in bounds])
    href_rows = np.concatenate([np.arange(hoff[k], hoff[k + 1])[::a.stride] for k in ks])
    Hr = torch.from_numpy(np.load(os.path.join(a.cap, "eval_final_hidden.npy"), mmap_mode="r")[href_rows].copy())
    lr = ref_lse(m, Hr)
    off = torch.zeros(n, dtype=torch.bool)
    pool = ThreadPoolExecutor(a.threads)
    done = set()
    if os.path.exists(a.out):
        done = {(r["layer"], r["eps"]) for r in map(json.loads, open(a.out))}
    for item in a.layers.split(","):
        L, eps = (int(item.split(":")[0]), float(item.split(":")[1])) if ":" in item else (int(item), a.eps)
        if (L, eps) in done:
            continue
        t0 = time.time()
        X = torch.from_numpy(np.load(os.path.join(a.cap, "eval", f"L{L:02d}_x.npy"), mmap_mode="r")[xrows].copy())
        gen = torch.Generator().manual_seed(a.seed * 1000 + L)

        def noise(Fr):
            z = torch.randn(Fr.shape, generator=gen)
            z *= eps * Fr.norm(dim=1, keepdim=True) / z.norm(dim=1, keepdim=True)
            return Fr + z

        for li in range(L, m.L):
            X, _ = run_layer(m, li, X, bounds, off, off, None, a.threads, pool, record=False,
                             perturb=noise if (li == L and eps > 0) else None)
        Hq = m.rms(X, m.t("norm.weight"))[torch.from_numpy(pos_local)]
        kl, agree = kl_stream(m, Hr, lr, Hq)
        rec = {"layer": L, "eps": eps, "kl_mean": float(kl.mean()), "kl_median": float(kl.median()),
               "kl_p90": float(kl.quantile(0.9)), "top1_agree": agree, "positions": int(len(kl)),
               "hidden_rel_err": float((Hq - Hr).norm() / Hr.norm()), "seconds": round(time.time() - t0)}
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log("probe", json.dumps(rec))


if __name__ == "__main__":
    main()
