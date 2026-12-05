#!/usr/bin/env python3
"""Time one quantised Ergo expert on the GPU: exllamav3's EXL3 layer applied to 1 / 8 / 64 rows, checked against the
dense product, next to a dense fp16 product of the same matrix.   ergo_decode_bench.py MODEL --meta META --cal DIR"""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ergo_stream import Model
DEV = "cuda:0"
ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--meta"); ap.add_argument("--cal"); ap.add_argument("--layer", type=int, default=1)
a = ap.parse_args()
from exllamav3.modules.quant.exl3_lib import quantize as q
from exllamav3.modules.quant.exl3 import LinearEXL3
q.NO_SWAP = True
li = a.layer; m = Model(a.root, threads=4, meta=a.meta)
h = np.load(os.path.join(a.cal, "eval", f"L{li:02d}_h.npy")); idx = np.load(os.path.join(a.cal, "eval", f"L{li:02d}_idx.npy"))
e = int(np.bincount(idx.reshape(-1), minlength=256).argmax())
x = torch.from_numpy(h[(idx == e).any(1)]).to(DEV).float()
mats = {"up": m.expert(li, "up_proj", e).T.contiguous().to(DEV)}
mats["down"] = m.expert(li, "down_proj", e).T.contiguous().to(DEV)
act = torch.relu(x @ mats["up"]).pow_(2)
ins = {"up": x, "down": act}


def bench(fn, n=200):
    fn(); torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n):
        y = fn()
    torch.cuda.synchronize(); float(y.float().sum())           # force the result to exist
    return (time.perf_counter() - t0) / n * 1e3

N = 96                                                    # distinct copies, so nothing is served from the GPU's cache
for name, W in mats.items():
    X = ins[name]; H = X.T @ X
    for K in (2, 3, 4):
        hd = {"H": H.clone(), "count": X.shape[0], "finalized": False, "num_total": 0, "first_key": name,
              "inf_nan": torch.zeros(2, dtype=torch.long, device=DEV), "device": DEV}
        qa = {"seed": 0, "K": K, "devices": [DEV], "device_ratios": None, "apply_out_scales": None, "debug_dir": "/tmp", "key": name,
              "mul1": True, "scaled_hessian": True}
        wq, perr, ot = q.quantize_exl3(W.clone(), hd, qa, True)
        lins = [LinearEXL3(None, W.shape[0], W.shape[1], suh=ot["suh"].clone(), svh=ot["svh"].clone(), trellis=ot["trellis"].clone(),
                           mul1=ot.get("mul1"), out_dtype=torch.half) for _ in range(N)]
        dense = [wq.half().clone() for _ in range(24)]
        rec = {"matrix": name, "K": K, "packed_MB": round(ot["trellis"].numel() * 2 / 1e6, 1), "copies": N}
        for rows in (1, 8):
            xi = X[:rows].half().contiguous()
            ref = xi.float() @ wq.float()
            rec[f"rel_diff_{rows}"] = round(float((lins[-1].forward(xi, {}).float() - ref).norm() / ref.norm()), 5)
            for rep in range(3):
                torch.cuda.synchronize(); t0 = time.perf_counter(); acc = 0
                for l in lins:
                    y = l.forward(xi, {})
                torch.cuda.synchronize(); float(y.float().sum())
                t = (time.perf_counter() - t0) / N * 1e3
            rec[f"exl3_ms_{rows}"] = round(t, 4)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for wh in dense:
                y = xi @ wh
            torch.cuda.synchronize(); float(y.float().sum())
            rec[f"fp16_ms_{rows}"] = round((time.perf_counter() - t0) / len(dense) * 1e3, 4)
        print(json.dumps(rec), flush=True)
        del lins, dense
        torch.cuda.empty_cache()
