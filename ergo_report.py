#!/usr/bin/env python3
"""Summarise ergo_capture.py statistics (and probe results, if present) into one JSON + a text table.

  ergo_report.py CAPDIR [--other CAPDIR2] [--probes probes.jsonl] [--out report.json]
"""
import argparse, glob, json, os
import numpy as np


def layer_rows(cap):
    rows = {}
    for f in sorted(glob.glob(os.path.join(cap, "stats_L[0-9][0-9].npz"))):
        li = int(os.path.basename(f)[7:9]); d = np.load(f)
        r = {"layer": li, "rms": float(d["rms"])}
        ab, ar = float(d["attn_branch_msq"]), float(d["attn_resid_msq"])
        fb, fr = float(d["ffn_branch_msq"]), float(d["ffn_resid_msq"])
        r["attn_branch_share"] = ab / (ab + ar); r["ffn_branch_share"] = fb / (fb + fr)
        if "counts" in d.files:
            c = d["counts"].astype(np.float64); p = c / c.sum()
            nz = p[p > 0]
            r.update(routes=int(c.sum()), used=int((c > 0).sum()), min=int(c.min()), median=float(np.median(c)), max=int(c.max()),
                     eff_experts=float(np.exp(-(nz * np.log(nz)).sum())), top10pct_share=float(np.sort(p)[-26:].sum()),
                     bottom50pct_share=float(np.sort(p)[:128].sum()))
            rm, sm = float(d["routed_msq"]), float(d["shared_msq"])
            r["routed_share_of_ffn"] = rm / (rm + sm)
            r["proxy"] = r["routed_share_of_ffn"] * r["ffn_branch_share"]
            u = d["up_sum2"]; ok = d["counts"] > 0
            col = u[ok] / np.maximum(d["counts"][ok, None], 1)
            r["up_in_peak"] = float(np.median(col.max(1) / np.median(col, 1)))
            r["_counts"] = c
        rows[li] = r
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cap"); ap.add_argument("--other", default=None); ap.add_argument("--probes", default=None)
    ap.add_argument("--out", default=None); ap.add_argument("--avg-bits", type=float, default=3.0)
    a = ap.parse_args()
    rows = layer_rows(a.cap)
    other = layer_rows(a.other) if a.other else {}
    probes = {}
    if a.probes and os.path.exists(a.probes):
        for r in map(json.loads, open(a.probes)):
            probes.setdefault(r["layer"], {})[r["eps"]] = r
    print(f"{'L':>2} {'rms':>7} {'attn%':>6} {'ffn%':>6} {'routed%':>8} {'proxy':>6} {'effexp':>6} {'top10%':>6} {'min':>5} {'max':>6} {'corr2':>6} {'KL@.2':>8} {'agree':>6}")
    for li, r in sorted(rows.items()):
        if "routes" not in r:
            print(f"{li:2d} {r['rms']:7.3f} {100 * r['attn_branch_share']:6.1f} {100 * r['ffn_branch_share']:6.1f}   (dense)"); continue
        if li in other and "_counts" in other[li]:
            c2 = other[li]["_counts"]
            r["usage_corr_other"] = float(np.corrcoef(np.log1p(r["_counts"] / r["_counts"].sum() * 1e4), np.log1p(c2 / c2.sum() * 1e4))[0, 1])
            t1, t2 = set(np.argsort(r["_counts"])[-32:]), set(np.argsort(c2)[-32:])
            r["top32_overlap_other"] = len(t1 & t2)
        pr = probes.get(li, {}).get(0.2)
        if pr:
            r["kl_eps0.2"], r["top1_agree_eps0.2"] = pr["kl_mean"], pr["top1_agree"]
        print(f"{li:2d} {r['rms']:7.3f} {100 * r['attn_branch_share']:6.1f} {100 * r['ffn_branch_share']:6.1f} {100 * r['routed_share_of_ffn']:8.1f} "
              f"{r['proxy']:6.3f} {r['eff_experts']:6.1f} {100 * r['top10pct_share']:6.1f} {r['min']:5d} {r['max']:6d} "
              f"{r.get('usage_corr_other', float('nan')):6.2f} {r.get('kl_eps0.2', float('nan')):8.5f} {r.get('top1_agree_eps0.2', float('nan')):6.3f}")
    out = {"layers": [{k: v for k, v in r.items() if not k.startswith("_")} for _, r in sorted(rows.items())],
           "probes": [p for d in probes.values() for p in d.values()]}
    # bit plan from measured sensitivities: minimise sum_L s_L * 4^-b_L at a fixed average -> b_L = avg + 0.5*log2(s_L / geomean)
    have = {li: r["kl_eps0.2"] for li, r in rows.items() if "kl_eps0.2" in r}
    if len(have) >= 4:
        ls = np.array(sorted(have)); s = np.array([have[l] for l in ls])
        moe = np.array([li for li, r in sorted(rows.items()) if "routes" in r])
        s_all = np.exp(np.interp(moe, ls, np.log(s)))
        bits = a.avg_bits + 0.5 * np.log2(s_all / np.exp(np.log(s_all).mean()))
        out["plan"] = {"avg_bits": a.avg_bits, "layers": moe.tolist(), "sensitivity": s_all.tolist(), "ideal_bits": bits.tolist()}
        print("ideal bits per layer at avg", a.avg_bits, ":", " ".join(f"{l}:{b:.2f}" for l, b in zip(moe, bits)))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
