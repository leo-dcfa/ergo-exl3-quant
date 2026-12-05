#!/usr/bin/env python3
"""Summarise ergo_quant_pilot.py output: pilot_summary.py PILOT.jsonl [PROBES.jsonl]"""
import json, sys
import numpy as np
rows = [json.loads(l) for l in open(sys.argv[1])]
tag = sys.argv[3] if len(sys.argv) > 3 else rows[0].get("tag", "stock")
rows = [r for r in rows if r.get("tag", "stock") == tag]
print("== quantiser:", tag)
mats = [r for r in rows if "matrix" in r and r.get("hess", "routed") == "routed"]; outs = [r for r in rows if "output_rel_err" in r]
for r in rows:
    if "matrix" in r and r.get("hess", "routed") != "routed":
        pass
print("experts measured:", len(outs), " calibration rows per expert:", sorted(r["cal_rows"] for r in outs))
for name in ("up", "down"):
    for K in sorted({r["K"] for r in mats}):
        s = [r for r in mats if r["matrix"] == name and r["K"] == K]
        print(f"{name:5s} K={K}: bpw {np.mean([r['bpw'] for r in s]):.3f}  proxy_err {np.mean([r['proxy_err'] for r in s]):.5f}  "
              f"weight rel err {np.mean([r['weight_rel_err'] for r in s]):.4f}  seconds {np.mean([r['seconds'] for r in s]):.1f}")
if not outs:
    sys.exit("no results for this quantiser")
keys = sorted(set.intersection(*[set(r["output_rel_err"]) for r in outs]))
tot = None
if len(sys.argv) > 2:
    pr = [json.loads(l) for l in open(sys.argv[2])]
    tot = sum(r["kl_mean"] for r in pr if r["eps"] == 0.2 and r["layer"] >= 1)
print("output relative error on held-out rows (mean over experts | rare half | busy half)" + (" | extrapolated total KL if every layer had this error" if tot else ""))
half = len(outs) // 2
for k in keys:
    v = [r["output_rel_err"][k] for r in outs]
    line = f"  {k:8s} {np.mean(v):.4f} | {np.mean(v[:half]):.4f} | {np.mean(v[half:]):.4f}"
    if tot:
        line += f" | {tot * (np.sqrt(np.mean(np.square(v))) / 0.2) ** 2:.4f}"
    print(line)
sec = {(r["matrix"], r["K"]): [] for r in mats}
for r in mats:
    sec[(r["matrix"], r["K"])].append(r["seconds"])
per = np.mean([np.mean(sec[("up", K)]) + np.mean(sec[("down", K)]) for K in sorted({r["K"] for r in mats})])
print(f"quantising time: {per:.1f} s per expert (up + down) -> {per * 16128 / 3600:.1f} GPU-hours for all 16,128 experts, {per * 16128 / 3600 / 4:.1f} h on four nodes")
x = [r for r in mats if "unpack_seconds" in r]
if x:
    print("first matrix extras:", {k: v for k, v in x[0].items() if k not in ("expert", "cal_rows", "held_rows")})
