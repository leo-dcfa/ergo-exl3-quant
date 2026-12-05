#!/usr/bin/env python3
"""One-layer EXL3 pilot for Ergo: quantise a sample of one layer's routed experts with exllamav3's quantiser
(called as a library, mul1 codebook, stock EXL3 tensors) and measure what each bit width costs.

For each sampled expert: the Hessians come from the calibration rows routed to it (reference activations), the
error is measured on held-out rows as the relative error of the expert's normalised output, and the time per
matrix gives the estimate for the whole model.

  ergo_quant_pilot.py MODEL_DIR --meta META --cal DIR [DIR ...] --held DIR [DIR ...] --layer 1 --experts 12 \
      --bits 2,3,4 --out OUT.jsonl
DIRs are ergo_capture.py output folders whose eval/ holds LNN_h.npy, LNN_idx.npy (all tokens marked eval).
"""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ergo_stream import Model

DEV = "cuda:0"


def load(dirs, li):
    h = np.concatenate([np.load(os.path.join(d, "eval", f"L{li:02d}_h.npy")) for d in dirs])
    idx = np.concatenate([np.load(os.path.join(d, "eval", f"L{li:02d}_idx.npy")) for d in dirs])
    return h, idx


def rows_of(h, idx, e, cap=None, seed=0):
    r = np.nonzero((idx == e).any(1))[0]
    if cap and len(r) > cap:
        r = np.sort(np.random.default_rng(seed).choice(r, cap, replace=False))
    return torch.from_numpy(h[r]).to(DEV).float()


def rms(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def sync():
    torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("--meta", required=True)
    ap.add_argument("--cal", nargs="+", required=True); ap.add_argument("--held", nargs="+", required=True)
    ap.add_argument("--layer", type=int, default=1); ap.add_argument("--experts", type=int, default=12)
    ap.add_argument("--bits", default="2,3,4"); ap.add_argument("--out", required=True)
    ap.add_argument("--sigma-reg", type=float, default=0.025)
    ap.add_argument("--bare", default=None, help="root of another exllamav3 tree: import just its quantiser module")
    ap.add_argument("--pick", default="spread", help="spread = experts at even usage quantiles, rare = the least used")
    ap.add_argument("--tag", default="stock", help="label for the quantiser build in use")
    ap.add_argument("--hess", default="routed", help="comma list of Hessian sources tried at --hess-k: routed (the expert's "
                    "own tokens), shared (every token of the layer), blendX (X = weight of routed)")
    ap.add_argument("--hess-k", type=int, default=3)
    a = ap.parse_args()
    if a.bare:                                       # load only the quantiser module of that tree, not the whole package
        import types
        for name in ("exllamav3", "exllamav3.modules", "exllamav3.modules.quant"):
            mod = types.ModuleType(name); mod.__path__ = [os.path.join(a.bare, *name.split("."))]; sys.modules[name] = mod
        from exllamav3.modules.quant.exl3_lib import quantize as q
        LinearEXL3 = None
        print("quantiser module:", q.__file__, "| extension:", sys.modules["exllamav3_ext"].__file__, flush=True)
    else:
        from exllamav3.modules.quant.exl3_lib import quantize as q
        from exllamav3.modules.quant.exl3 import LinearEXL3
    q.NO_SWAP = True
    bits = [int(b) for b in a.bits.split(",")]
    li = a.layer
    m = Model(a.root, threads=4, meta=a.meta)
    pre = f"layers.{li}.feed_forward."
    h, idx = load(a.cal, li); hh, hidx = load(a.held, li)
    counts = np.bincount(idx.reshape(-1), minlength=256); hcounts = np.bincount(hidx.reshape(-1), minlength=256)
    order = np.argsort(counts)
    pick = [int(e) for e in order[:a.experts]] if a.pick == "rare" else sorted({int(order[int(round(p * 255))]) for p in np.linspace(0, 1, a.experts)}, key=lambda e: counts[e])
    print(f"layer {li}: {len(h)} calibration tokens, {len(hh)} held-out tokens; routes per expert min {counts.min()} "
          f"median {int(np.median(counts))} max {counts.max()}; sampled experts {[(e, int(counts[e])) for e in pick]}", flush=True)
    hvars = a.hess.split(",")
    need_shared = any(v != "routed" for v in hvars)
    Hs_up = None
    if need_shared:                                                       # every token's input, on the GPU once
        hall = torch.from_numpy(h).to(DEV)
        Hs_up = torch.zeros(h.shape[1], h.shape[1], device=DEV)
        for i in range(0, hall.shape[0], 16384):
            xc = hall[i:i + 16384].float(); Hs_up.addmm_(xc.T, xc)
        Hs_up /= hall.shape[0]
    escale = m.shard(pre + "expert_output_norm.scale").raw(pre + "expert_output_norm.scale")
    out = open(a.out, "a")

    def emit(d):
        d = {"tag": a.tag, **d}
        out.write(json.dumps(d) + "\n"); out.flush(); print(json.dumps(d), flush=True)

    def quant(W_io, H, count, K, key):
        sync(); t0 = time.time()
        for scaled, sigma in ((True, a.sigma_reg), (False, a.sigma_reg), (False, 0.25)):   # same fallbacks as ergo_convert.py
            hd = {"H": H.clone(), "count": count, "finalized": False, "num_total": 0, "first_key": key,
                  "inf_nan": torch.zeros(2, dtype=torch.long, device=DEV), "device": DEV}
            qa = {"seed": 0, "K": K, "devices": [DEV], "device_ratios": None, "apply_out_scales": None,
                  "debug_dir": None, "key": key, "mul1": True, "scaled_hessian": scaled, "sigma_reg": sigma}
            try:
                wq, perr, ot = q.quantize_exl3(W_io.clone(), hd, qa, True)
                break
            except Exception as ex:
                print(f" !! {key} K={K}: quantiser failed ({type(ex).__name__}), falling back", flush=True)
                if sigma == 0.25:
                    raise
        sync(); dt = time.time() - t0
        packed_bits = sum(v.numel() * v.element_size() * 8 for v in ot.values())
        return wq.float(), float(perr), ot, dt, packed_bits / W_io.numel()

    first = True
    for e in pick:
        up_io = m.expert(li, "up_proj", e).T.contiguous().to(DEV)        # [in 8192, out 4096]
        down_io = m.expert(li, "down_proj", e).T.contiguous().to(DEV)    # [in 4096, out 8192]
        esc = torch.from_numpy(np.ascontiguousarray(escale[e])).float().to(DEV)
        x = rows_of(h, idx, e)
        n = x.shape[0]
        Hu = torch.zeros(up_io.shape[0], up_io.shape[0], device=DEV); Hd = torch.zeros(down_io.shape[0], down_io.shape[0], device=DEV)
        for i in range(0, n, 8192):
            xc = x[i:i + 8192]; Hu.addmm_(xc.T, xc)
            ac = torch.relu(xc @ up_io).pow_(2); Hd.addmm_(ac.T, ac)
        del x
        Hsd = None
        if need_shared:
            Hsd = torch.zeros_like(Hd)
            for i in range(0, hall.shape[0], 16384):
                ac = torch.relu(hall[i:i + 16384].float() @ up_io).pow_(2); Hsd.addmm_(ac.T, ac)
            Hsd /= hall.shape[0]

        def hess(which, v):
            Hr, Hsh = (Hu, Hs_up) if which == "up" else (Hd, Hsd)
            if v == "routed":
                return Hr, n
            if v == "shared":
                return Hsh, 1
            lam = float(v[5:])
            return Hsh * (1 - lam) + Hr * (lam / n), 1
        xh = rows_of(hh, hidx, e, cap=4096)
        nh = xh.shape[0]
        if nh == 0:
            emit({"expert": e, "cal_rows": int(n), "held_rows": 0, "skipped": "no held-out rows"}); continue
        act = torch.relu(xh @ up_io).pow_(2)
        y = rms(act @ down_io, m.eps) * esc
        ups, downs = {}, {}
        for K, hv in [(K, v) for K in bits for v in (hvars if K == a.hess_k else hvars[:1])]:
            label = f"{K}" if hv == hvars[0] else f"{K}{hv}"
            for name, W, store in (("up", up_io, ups), ("down", down_io, downs)):
                H, cnt = hess(name, hv)
                wq, perr, ot, dt, bpw = quant(W, H, cnt, K, f"L{li}.e{e}.{name}")
                store[label] = wq
                rec = {"expert": e, "cal_rows": int(n), "held_rows": int(nh), "matrix": name, "K": K, "hess": hv, "seconds": round(dt, 2),
                       "proxy_err": perr, "bpw": round(bpw, 4), "weight_rel_err": float((wq - W).norm() / W.norm())}
                if first and LinearEXL3 is not None:                      # once: the pack decodes to the weight the quantiser returned
                  try:
                    lin = LinearEXL3(None, W.shape[0], W.shape[1], suh=ot["suh"], svh=ot["svh"], trellis=ot["trellis"],
                                     mul1=ot.get("mul1"), mcg=ot.get("mcg"), out_dtype=torch.half)
                    sync(); t0 = time.time(); wr = lin.get_weight_tensor().float(); sync()
                    rec["unpack_seconds"] = round(time.time() - t0, 4)
                    rec["pack_roundtrip_rel_diff"] = float((wr - wq).norm() / wq.norm())
                    rec["pack_tensors"] = {k: [list(v.shape), str(v.dtype)] for k, v in ot.items()}
                    try:
                        for nrow in (1, 16):
                            xi = xh[:nrow].half().contiguous()
                            lin.forward(xi, {}); sync(); t0 = time.time()
                            for _ in range(20):
                                lin.forward(xi, {})
                            sync(); rec[f"exl3_forward_ms_{nrow}row"] = round((time.time() - t0) / 20 * 1000, 3)
                            wh = wq.half(); xi @ wh; sync(); t0 = time.time()
                            for _ in range(20):
                                xi @ wh
                            sync(); rec[f"fp16_matmul_ms_{nrow}row"] = round((time.time() - t0) / 20 * 1000, 3)
                    except Exception as ex:
                        rec["forward_timing_error"] = repr(ex)[:300]
                    del lin, wr
                  except Exception as ex:
                    rec["extras_error"] = repr(ex)[:300]
                first = False
                emit(rec)
                del ot
        ups["ref"], downs["ref"] = up_io, down_io
        combos = {}
        for ku, wu in ups.items():
            aq = torch.relu(xh @ wu).pow_(2)
            for kd, wd in downs.items():
                if (ku == "ref" and kd == "ref") or not (ku == kd or "ref" in (ku, kd) or (ku.isdigit() and kd.isdigit())):
                    continue
                yq = rms(aq @ wd, m.eps) * esc
                combos[f"u{ku}d{kd}"] = float((yq - y).norm() / y.norm())
        emit({"expert": e, "cal_rows": int(n), "held_rows": int(nh), "output_rel_err": combos})
        del Hu, Hd, Hsd, ups, downs, up_io, down_io, xh, act, y
        torch.cuda.empty_cache()
    out.close()


if __name__ == "__main__":
    main()
