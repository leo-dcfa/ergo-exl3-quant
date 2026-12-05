#!/usr/bin/env python3
"""Ergo (MXFP8 release) -> EXL3, one layer at a time on one GPU.

Every layer is calibrated on the REFERENCE model's activations (the unquantised stream is carried forward), so layers are
independent of each other and ranges of layers can be converted on different machines. Each routed expert gets its own
Hessians from the tokens routed to it, blended with the layer's all-token Hessian when it has few rows. The quantiser is
exllamav3's (quantize_exl3, mul1 codebook), so the output is stock EXL3 tensors.

  forward only (reference states for other ranges, pilot inputs):
    ergo_convert.py MODEL --meta META --seqs S.json [...] --out OUT --layers 0:64 --save-x 16,32,48 [--dump 33,41,57]
  convert a range:
    ergo_convert.py MODEL --meta META --seqs S.json [...] --out OUT --layers 16:32 --x-in OUT/x_before_L16.npy --plan PLAN.json

PLAN.json: {"up_bits": {"1": 2, ...}, "down_bits": {...}, "dense_bits": 6, "blend_below": 1000, "blend_n0": 250}
(an expert with fewer than blend_below routed rows n gets n/(n+blend_n0) of its own statistics, the rest from all tokens)
Output per layer: OUT/layer_NN.safetensors (EXL3 tensors + the layer's small unquantised tensors) and OUT/layer_NN.json.
"""
import argparse, glob, json, os, sys, time
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ergo_stream import Model, E4M3, E8M0

DEV = "cuda:0"
TEST_EXPERTS = int(os.environ.get("ERGO_TEST_EXPERTS", "100000"))   # testing only: quantise just the first N experts of a layer
SMALL = ("attention.q_norm.weight", "attention.k_norm.weight", "attention_norm.weight", "post_attention_norm.weight",
         "ffn_norm.weight", "post_ffn_norm.weight", "post_attention_residual.scale", "post_ffn_residual.scale",
         "feed_forward.gate_kernel", "feed_forward.router_bias", "feed_forward.expert_output_norm.scale",
         "feed_forward.shared_expert_output_norm.scale")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class G:
    """The reference forward on the GPU, straight from the MXFP8 shards."""

    def __init__(self, root, meta):
        self.m = Model(root, threads=2, meta=meta)
        m = self.m
        self.e4 = torch.tensor(np.asarray(E4M3, dtype=np.float32), device=DEV)
        self.e8 = torch.tensor(np.asarray(E8M0, dtype=np.float64), device=DEV).float()
        self.inv_freq = m.inv_freq.to(DEV)
        self.eps = m.eps

    def t(self, name):
        return self.m.t(name).to(DEV)

    def rms(self, x, w=None):
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return y if w is None else y * w

    def rope(self, x, t):
        fr = torch.arange(t, device=DEV, dtype=torch.float64)[:, None] * self.inv_freq[None, :]
        emb = torch.repeat_interleave(fr, 2, dim=-1)
        cos, sin = emb.cos().float()[None], emb.sin().float()[None]
        rot = torch.stack([-x[..., 1::2], x[..., ::2]], dim=-1).flatten(-2)
        return x * cos + rot * sin

    def expert(self, li, name, e):
        """One routed expert matrix decoded on the GPU, float32 [out, in]."""
        p = f"layers.{li}.feed_forward.{name}"
        sh = self.m.shard(p)
        c = torch.from_numpy(np.ascontiguousarray(sh.raw(p)[e])).to(DEV)
        s = torch.from_numpy(np.ascontiguousarray(sh.raw(p + "_scale")[e])).to(DEV)
        v = self.e4[c.int()]
        v.view(v.shape[0], s.shape[1], -1).mul_(self.e8[s.int()][:, :, None])
        return v

    def attention(self, li, X, bounds, want_h):
        m = self.m; p = f"layers.{li}."
        is_global = (li + 1) % m.every == 0
        wqkv, wo = self.t(p + "attention.wqkv.weight"), self.t(p + "attention.wo.weight")
        an, qn, kn = self.t(p + "attention_norm.weight"), self.t(p + "attention.q_norm.weight"), self.t(p + "attention.k_norm.weight")
        pan, prs = self.t(p + "post_attention_norm.weight"), self.t(p + "post_attention_residual.scale")
        Hq = torch.zeros(m.H, m.H, device=DEV) if want_h else None
        Ho = torch.zeros(m.nh * m.hd, m.nh * m.hd, device=DEV) if want_h else None
        rep = m.nh // m.nkv
        for a, b in bounds:
            x = X[a:b]; t = b - a
            h = self.rms(x, an)
            qkv = (h @ wqkv.T).view(t, m.nh + 2 * m.nkv, m.hd)
            q, k, v = qkv.split((m.nh, m.nkv, m.nkv), dim=1)
            q = self.rms(q, qn).transpose(0, 1); k = self.rms(k, kn).transpose(0, 1); v = v.transpose(0, 1)
            if not is_global:
                q, k = self.rope(q, t), self.rope(k, t)
            elif m.gscale is not None:
                q, k = q * m.gscale ** 0.5, k * m.gscale ** 0.5
            i = torch.arange(t, device=DEV)
            allowed = i[None, :] <= i[:, None]
            if not is_global:
                allowed &= i[None, :] > i[:, None] - m.window
            kk, vv = k.repeat_interleave(rep, 0)[None], v.repeat_interleave(rep, 0)[None]
            o = torch.cat([F.scaled_dot_product_attention(q[None, :, a0:a0 + 1024], kk, vv, attn_mask=allowed[a0:a0 + 1024])[0]
                           for a0 in range(0, t, 1024)], 1)
            o = o.transpose(0, 1).reshape(t, m.nh * m.hd)
            if want_h:
                Hq.addmm_(h.T, h); Ho.addmm_(o.T, o)
            X[a:b] = Model.gate(self.rms(o @ wo.T, pan), x, prs)
        return X, wqkv, wo, Hq, Ho


class Quant:
    def __init__(self, debug_dir):
        from exllamav3.modules.quant.exl3_lib import quantize as q
        q.NO_SWAP = True
        self.q = q; self.debug = debug_dir

    def one(self, W_io, H, count, K, key, seed):
        """Quantise one matrix. If the quantiser cannot factor the Hessian even after its own damping, fall back in
        steps: without the scaled metric, with heavier damping, and last with no statistics at all (plain rounding
        in the rotated basis). Returns the tensors, the proxy error and the fallback level used (0 = normal)."""
        if not bool(torch.isfinite(H).all()):
            log(f"  !! {key}: non-finite Hessian entries, replaced by zeros")
            H = torch.nan_to_num(H, nan=0.0, posinf=0.0, neginf=0.0)
        sg = getattr(self, "sigma", 0.025)       # plan["sigma_reg"]: damping as a share of the mean diagonal
        steps = [(True, sg, False), (False, sg, False), (False, max(0.25, 4 * sg), False), (False, 0.025, True)]
        for fb, (scaled, sigma, eye) in enumerate(steps):
            Hc = torch.eye(H.shape[0], device=DEV) if eye else H.clone()
            hd = {"H": Hc, "count": 1 if eye else count, "finalized": False, "num_total": 0, "first_key": key,
                  "inf_nan": torch.zeros(2, dtype=torch.long, device=DEV), "device": DEV}
            qa = {"seed": seed, "K": K, "devices": [DEV], "device_ratios": None, "apply_out_scales": None, "debug_dir": None,
                  "key": key, "mul1": True, "scaled_hessian": scaled, "sigma_reg": sigma}
            try:
                _, perr, ot = self.q.quantize_exl3(W_io.clone(), hd, qa, False)
                return {k: v.detach().cpu().contiguous() for k, v in ot.items()}, float(perr), fb
            except Exception as ex:
                if fb == len(steps) - 1:
                    raise
                log(f"  !! {key}: quantiser failed ({type(ex).__name__}: {str(ex)[:90]}), trying fallback {fb + 1}")
            finally:
                del Hc, hd


def run_layer(g, li, X, bounds, plan, Q, out_dir, dump):
    """Reference forward of layer li over every token in X. With a plan, also quantise the layer. Returns the new X."""
    m = g.m; p = f"layers.{li}."; pre = p + "feed_forward."
    pack, rep = {}, {"layer": li, "tokens": int(X.shape[0]), "experts": []}
    t0 = time.time()

    if Q is not None:
        Q.sigma = float(plan.get("sigma_reg", 0.025))

    def put(name, W_io, H, count, K):
        ot, perr, fb = Q.one(W_io, H, count, K, name, 1000 + li)
        for k, v in ot.items():
            pack[f"{name}.{k}"] = v
        if fb:
            rep.setdefault("fallbacks", []).append([name, fb])
        return perr

    X, wqkv, wo, Hq, Ho = g.attention(li, X, bounds, plan is not None)
    N = X.shape[0]
    if plan is not None:
        Kd = plan["dense_bits"]
        rep["wqkv"] = put(p + "attention.wqkv", wqkv.T.contiguous(), Hq, N, Kd)
        rep["wo"] = put(p + "attention.wo", wo.T.contiguous(), Ho, N, Kd)
    del wqkv, wo, Hq, Ho
    fw = g.t(p + "ffn_norm.weight")
    h = torch.empty_like(X)
    for i in range(0, N, 32768):
        h[i:i + 32768] = g.rms(X[i:i + 32768], fw)
    Fout = torch.zeros_like(X)
    if li < m.dense:
        up, down = g.t(pre + "up.weight"), g.t(pre + "down.weight")           # [32768, 8192], [8192, 32768]
        Hu = torch.zeros(m.H, m.H, device=DEV) if plan is not None else None
        Hd = torch.zeros(up.shape[0], up.shape[0], device=DEV) if plan is not None else None
        for i in range(0, N, 8192):
            hc = h[i:i + 8192]; ac = torch.relu(hc @ up.T).pow_(2)
            Fout[i:i + 8192] = ac @ down.T
            if plan is not None:
                Hu.addmm_(hc.T, hc); Hd.addmm_(ac.T, ac)
        if plan is not None:
            rep["dense_up"] = put(pre + "up", up.T.contiguous(), Hu, N, plan["dense_bits"])
            rep["dense_down"] = put(pre + "down", down.T.contiguous(), Hd, N, plan["dense_bits"])
        del up, down, Hu, Hd
    else:
        scores = torch.sigmoid(h @ g.t(pre + "gate_kernel"))
        idx = (scores + g.t(pre + "router_bias")).topk(m.topk, dim=-1).indices
        w = scores.gather(1, idx); del scores
        w = w / (w.sum(-1, keepdim=True) + 1e-20) * m.rscale
        if li in dump:
            ev = os.path.join(out_dir, "eval"); os.makedirs(ev, exist_ok=True)
            np.save(os.path.join(ev, f"L{li:02d}_h.npy"), h.half().cpu().numpy())
            np.save(os.path.join(ev, f"L{li:02d}_idx.npy"), idx.cpu().numpy().astype(np.uint8))
        flat = idx.flatten(); order = torch.argsort(flat, stable=True)
        cnt = torch.bincount(flat, minlength=m.E).cpu().numpy(); off = np.concatenate([[0], np.cumsum(cnt)])
        tok, slot = order // m.topk, order % m.topk
        esc = g.t(pre + "expert_output_norm.scale")
        # shared expert (stored [in, out]) and the layer's all-token Hessian
        su, sd = g.t(pre + "shared_up_proj"), g.t(pre + "shared_down_proj")
        Hs = torch.zeros(m.H, m.H, device=DEV) if plan is not None else None
        Hsd = torch.zeros(su.shape[1], su.shape[1], device=DEV) if plan is not None else None
        sn = g.t(pre + "shared_expert_output_norm.scale")
        for i in range(0, N, 16384):
            hc = h[i:i + 16384]; ac = torch.relu(hc @ su).pow_(2)
            Fout[i:i + 16384] = g.rms(ac @ sd, sn)
            if plan is not None:
                Hs.addmm_(hc.T, hc); Hsd.addmm_(ac.T, ac)
        if plan is not None:
            rep["shared_up"] = put(pre + "shared_up_proj", su, Hs.clone(), N, plan["dense_bits"])
            rep["shared_down"] = put(pre + "shared_down_proj", sd, Hsd, N, plan["dense_bits"])
            Hs /= N
            Ku, Kdn = int(plan["up_bits"][str(li)]), int(plan["down_bits"][str(li)])
            n0, below, ns = plan.get("blend_n0", 250), plan.get("blend_below", 1000), plan.get("shared_sample", 32768)
            samp = torch.randperm(N, device=DEV, generator=torch.Generator(device=DEV).manual_seed(li))[:ns]
            rep["bits"] = {"up": Ku, "down": Kdn}
        del su, sd, Hsd
        for e in range(m.E):
            te = time.time()
            rows, sl = tok[off[e]:off[e + 1]], slot[off[e]:off[e + 1]]
            n = int(rows.numel())
            up, down = g.expert(li, "up_proj", e), g.expert(li, "down_proj", e)       # [4096, 8192], [8192, 4096]
            upT = up.T.contiguous(); downT = down.T.contiguous(); del up, down
            if plan is not None:
                Hu = torch.zeros(m.H, m.H, device=DEV); Hd = torch.zeros(upT.shape[1], upT.shape[1], device=DEV)
            for i in range(0, n, 16384):
                rc = rows[i:i + 16384]; xc = h[rc]
                ac = torch.relu(xc @ upT).pow_(2)
                y = g.rms(ac @ downT, None) * esc[e]
                Fout.index_add_(0, rc, y * w[rc, sl[i:i + 16384]][:, None])
                if plan is not None:
                    Hu.addmm_(xc.T, xc); Hd.addmm_(ac.T, ac)
            if plan is not None and e < TEST_EXPERTS:
                lam = n / (n + n0)
                if n < below:                                     # few rows: lean on the layer's all-token statistics
                    Hsd_e = torch.zeros_like(Hd)
                    for i in range(0, samp.numel(), 16384):
                        ac = torch.relu(h[samp[i:i + 16384]] @ upT).pow_(2); Hsd_e.addmm_(ac.T, ac)
                    Hu = Hs * (1 - lam) + Hu * (lam / max(n, 1)); Hd = Hsd_e * ((1 - lam) / samp.numel()) + Hd * (lam / max(n, 1))
                    cu = cd = 1
                    del Hsd_e
                else:
                    lam = 1.0; cu = cd = n
                pu = put(f"{pre}up_proj.{e}", upT, Hu, cu, Ku)
                pd = put(f"{pre}down_proj.{e}", downT, Hd, cd, Kdn)
                rep["experts"].append({"e": e, "rows": n, "lam": round(lam, 3), "up": pu, "down": pd, "s": round(time.time() - te, 1)})
                del Hu, Hd
                if e % 32 == 31:
                    log(f"  layer {li} expert {e + 1}/256, {(time.time() - t0) / 60:.1f} min")
            del upT, downT
        rep["routes"] = {"min": int(cnt.min()), "median": int(np.median(cnt)), "max": int(cnt.max())}
    pw, ps = g.t(p + "post_ffn_norm.weight"), g.t(p + "post_ffn_residual.scale")
    sq, fin = 0.0, True
    for i in range(0, N, 32768):
        xc = Model.gate(g.rms(Fout[i:i + 32768], pw), X[i:i + 32768], ps)
        X[i:i + 32768] = xc; sq += float(xc.double().pow(2).sum()); fin &= bool(torch.isfinite(xc).all())
    del Fout, h, xc
    rep["rms"] = (sq / X.numel()) ** 0.5; rep["finite"] = fin; rep["seconds"] = round(time.time() - t0, 1)
    if plan is not None:
        from safetensors.torch import save_file
        for s in SMALL:
            if m.has(p + s) and (p + s) in m.where:
                pack[p + s] = m.t(p + s).contiguous()
        tmp = os.path.join(out_dir, f"layer_{li:02d}.safetensors.tmp")
        save_file(pack, tmp, metadata={"format": "pt", "layer": str(li), "layout": "ergoq-1", "bits": json.dumps(rep.get("bits", {}))})
        os.replace(tmp, tmp[:-4])
        json.dump(rep, open(os.path.join(out_dir, f"layer_{li:02d}.json"), "w"))
    m.shards.clear()
    return X, rep


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("--meta", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--seqs", nargs="+", required=True); ap.add_argument("--layers", default="0:64")
    ap.add_argument("--x-in", default=None); ap.add_argument("--plan", default=None)
    ap.add_argument("--save-x", default=""); ap.add_argument("--dump", default="")
    ap.add_argument("--check", default=None, help="a CPU capture folder of the same sequences: compare its eval/L01 arrays")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    g = G(a.root, a.meta); m = g.m
    seqs = [s for f in a.seqs for s in json.load(open(f))["seqs"]]
    bounds, n = [], 0
    for s in seqs:
        bounds.append((n, n + len(s))); n += len(s)
    A, B = (int(v) for v in a.layers.split(":"))
    save_x = {int(v) for v in a.save_x.split(",") if v}; dump = {int(v) for v in a.dump.split(",") if v}
    plan = json.load(open(a.plan)) if a.plan else None
    Q = Quant(os.path.join(a.out, "debug")) if plan else None
    done = [li for li in range(A, B) if os.path.exists(os.path.join(a.out, f"layer_{li:02d}.json"))] if plan else []
    ck = sorted(glob.glob(os.path.join(a.out, "x_ck_L[0-9][0-9].npy")))
    start = A
    if ck and plan:
        start = int(os.path.basename(ck[-1])[6:8]) + 1
        X = torch.from_numpy(np.load(ck[-1])).to(DEV); log("resuming after layer", start - 1)
    elif a.x_in:
        X = torch.from_numpy(np.load(a.x_in)).to(DEV).float()
    else:
        assert A == 0, "a range that does not start at layer 0 needs --x-in"
        emb = m.shard("tok_embeddings.weight").raw("tok_embeddings.weight")
        flat = np.concatenate([np.asarray(s, np.int64) for s in seqs])
        uniq, inv = np.unique(flat, return_inverse=True)
        X = torch.from_numpy(np.stack([np.asarray(emb[i]) for i in uniq])).float().to(DEV)[torch.from_numpy(inv).to(DEV)]
        m.shards.clear()
    assert X.shape[0] == n, (X.shape, n)
    log(f"{len(seqs)} sequences, {n} tokens, layers {start}..{B - 1}, plan {'yes' if plan else 'no'}")
    for li in range(start, B):
        if li in save_x:
            np.save(os.path.join(a.out, f"x_before_L{li:02d}.npy"), X.cpu().numpy())
        if plan:
            plan = json.load(open(a.plan))          # re-read: later layers' bits may be changed while this runs
        X, rep = run_layer(g, li, X, bounds, plan, Q, a.out, dump)
        log(f"layer {li:2d} rms {rep['rms']:.4f} finite {rep['finite']} {rep['seconds']:.0f}s routes {rep.get('routes', '-')}")
        if a.check and li == 1:
            hc = np.load(os.path.join(a.check, "eval", "L01_h.npy")); ic = np.load(os.path.join(a.check, "eval", "L01_idx.npy"))
            hg = np.load(os.path.join(a.out, "eval", "L01_h.npy")); ig = np.load(os.path.join(a.out, "eval", "L01_idx.npy"))
            d = np.linalg.norm(hg.astype(np.float32) - hc.astype(np.float32)) / np.linalg.norm(hc.astype(np.float32))
            same = float((np.sort(ig, 1) == np.sort(ic, 1)).all(1).mean())
            log(f"check vs CPU capture at layer 1: MoE input rel diff {d:.2e}, tokens with identical expert sets {same:.4f}")
        if plan:
            np.save(os.path.join(a.out, f"x_ck_L{li:02d}.tmp.npy"), X.cpu().numpy())
            os.replace(os.path.join(a.out, f"x_ck_L{li:02d}.tmp.npy"), os.path.join(a.out, f"x_ck_L{li:02d}.npy"))
            old = os.path.join(a.out, f"x_ck_L{li - 1:02d}.npy")
            if os.path.exists(old):
                os.remove(old)
    if B in save_x or B == m.L:
        np.save(os.path.join(a.out, f"x_before_L{B:02d}.npy"), X.cpu().numpy())
    log("done")


if __name__ == "__main__":
    main()
