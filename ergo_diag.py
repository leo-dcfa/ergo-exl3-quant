#!/usr/bin/env python3
"""Where does one quantised layer's error come from?  ergo_diag.py MODEL --seqs S.json [...] --x-in X_L.npy --quant DIR --layer L
Runs layer L on held-out tokens with the reference weights and with parts of it quantised, and reports the error of
the hidden state after the layer, per token, and which experts the worst tokens were routed to."""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ergo_convert import G, DEV, log, run_layer
from ergo_score import QG, load_seqs


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("--meta", default=None); ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--x-in", required=True); ap.add_argument("--quant", required=True); ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--save", default=None)
    a = ap.parse_args()
    seqs, bounds, n = load_seqs(a.seqs); li = a.layer
    X0 = torch.from_numpy(np.ascontiguousarray(np.load(a.x_in, mmap_mode="r")[:n])).to(DEV).float(); assert X0.shape[0] == n
    log(f"{n} tokens from {a.x_in}")
    ref = G(a.root, a.meta); q = QG(a.root, a.meta, a.quant, [li]); m = ref.m
    Xr, _ = run_layer(ref, li, X0.clone(), bounds, None, None, None, set())
    Xr2, _ = run_layer(ref, li, X0.clone(), bounds, None, None, None, set())
    nr = Xr.norm(dim=-1)

    def stats(Xq, tag):
        e = (Xq - Xr).norm(dim=-1) / nr; s = e.sort().values; N = e.numel()
        log(f"{tag:18s} hidden error after the layer: pooled {float((Xq - Xr).norm() / Xr.norm()):.4f} | per token mean {float(e.mean()):.4f} "
            f"median {float(s[N // 2]):.4f} p90 {float(s[int(.9 * N)]):.4f} p99 {float(s[int(.99 * N)]):.4f} max {float(s[-1]):.4f}")
        return e
    stats(Xr2, "reference again")
    del Xr2
    errs = {}
    for only in ("attn", "shared", "up", "down", "experts", None):
        q.only = only
        Xq, _ = run_layer(q, li, X0.clone(), bounds, None, None, None, set())
        errs[only] = stats(Xq, f"quantised: {only or 'everything'}")
        if only is None and a.save:
            np.save(a.save, Xq.cpu().numpy())
        del Xq
    # routing of the reference, to blame experts
    Xa, *_ = ref.attention(li, X0.clone(), bounds, False)
    p = f"layers.{li}."; pre = p + "feed_forward."
    h = ref.rms(Xa, ref.t(p + "ffn_norm.weight"))
    scores = torch.sigmoid(h @ ref.t(pre + "gate_kernel"))
    idx = (scores + ref.t(pre + "router_bias")).topk(m.topk, dim=-1).indices
    e = errs["experts"]
    tot = torch.zeros(m.E, device=DEV).index_add_(0, idx.flatten(), e[:, None].expand(-1, m.topk).flatten())
    cnt = torch.bincount(idx.flatten(), minlength=m.E).float()
    mean = (tot / cnt.clamp(min=1)).cpu().numpy()
    rep = json.load(open(os.path.join(a.quant, f"layer_{li:02d}.json")))
    ex = {r["e"]: r for r in rep["experts"]}; fb = {int(nm.rsplit(".", 1)[1]) for nm, _ in rep.get("fallbacks", []) if "_proj." in nm}
    log(f"experts-only error by expert (mean error of the held-out tokens routed to it); layer mean {float(e.mean()):.4f}")
    order = np.argsort(-mean)
    for k in list(order[:14]) + list(order[-3:]):
        r = ex[int(k)]
        log(f"  expert {int(k):3d}: token err {mean[k]:.4f}  held-out tokens {int(cnt[k]):6d}  cal rows {r['rows']:6d}  own-stats share {r['lam']}"
            f"  proxy up {r['up']:.2e} down {r['down']:.2e}{'  FALLBACK' if int(k) in fb else ''}")
    worst = e.topk(2000).indices
    wc = torch.bincount(idx[worst].flatten(), minlength=m.E).cpu().numpy()
    log("experts most often seen by the 2,000 worst tokens: " + ", ".join(f"{int(k)} ({int(wc[k])})" for k in np.argsort(-wc)[:12]))
    log(f"fallback experts: {sorted(fb)}; blended experts: {sorted(k for k, r in ex.items() if r['lam'] < 1)}")


if __name__ == "__main__":
    main()
