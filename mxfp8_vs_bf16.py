#!/usr/bin/env python3
"""How faithful is the MXFP8 release to the BF16 one? Compare sampled routed experts of one layer.

The MXFP8 shard is read from local disk; the matching BF16 expert matrices are fetched from Hugging Face with HTTP
range requests (64 MiB per matrix), so the 35 GB BF16 shard is never downloaded.

  mxfp8_vs_bf16.py MXFP8_DIR --layer 1 --experts 0,37,101,180,255 --out result.json
"""
import argparse, hashlib, json, os, struct, sys, urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ergo_stream import E4M3, E8M0, Shard

BF16_REPO, BF16_REV = "Amazon-FMR/Ergo-bf16", "173c7520f36aca27fd694aeb5835c42b1a182827"


def http_range(url, a, b):
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}", "User-Agent": "range-reader"})
    with urllib.request.urlopen(req, timeout=300) as r:
        data = r.read()
    assert len(data) == b - a, (len(data), b - a)
    return data


def bf16_to_f32(buf, shape):
    u = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
    return u.view(np.float32).reshape(shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--experts", default="0,37,101,180,255")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ip = os.path.join(a.root, "model.safetensors.index.json")
    fname = (json.load(open(ip))["weight_map"][f"layers.{a.layer}.feed_forward.up_proj"] if os.path.exists(ip)
             else f"model-{a.layer + 2:05d}-of-00065.safetensors")
    sh = Shard(os.path.join(a.root, fname))
    url = f"https://huggingface.co/{BF16_REPO}/resolve/{BF16_REV}/{fname}"
    n = struct.unpack("<Q", http_range(url, 0, 8))[0]
    hdr = json.loads(http_range(url, 8, 8 + n)); base = 8 + n
    res = {"layer": a.layer, "file": fname, "bf16_rev": BF16_REV, "matrices": [], "identical_tensors": {}}
    # non-expert tensors: byte-identical between the two releases?
    for name, m in hdr.items():
        if name == "__metadata__" or name.endswith(("up_proj", "down_proj")) and "shared" not in name:
            continue
        if name not in sh.meta:
            res["identical_tensors"][name] = "missing in mxfp8"; continue
        remote = hashlib.sha256(http_range(url, base + m["data_offsets"][0], base + m["data_offsets"][1])).hexdigest()
        local = hashlib.sha256(np.ascontiguousarray(sh.raw(name)).tobytes()).hexdigest()
        res["identical_tensors"][name] = remote == local
        print(f"{name:55s} identical={remote == local}", flush=True)
    for proj in ("up_proj", "down_proj"):
        p = f"layers.{a.layer}.feed_forward.{proj}"
        E, d_in, d_out = hdr[p]["shape"]                     # BF16 layout [E, in, out]
        per = d_in * d_out * 2
        for e in [int(x) for x in a.experts.split(",")]:
            off = base + hdr[p]["data_offsets"][0] + e * per
            ref = bf16_to_f32(http_range(url, off, off + per), (d_in, d_out)).T      # -> [out, in]
            codes = np.asarray(sh.raw(p)[e]); sc = np.asarray(sh.raw(p + "_scale")[e])
            q = E4M3[codes] * np.repeat(E8M0[sc], 32, axis=1)
            d = q.astype(np.float64) - ref
            rel = float(np.sqrt((d ** 2).sum() / (ref.astype(np.float64) ** 2).sum()))
            cos = float((q.astype(np.float64) * ref).sum() / np.sqrt((q.astype(np.float64) ** 2).sum() * (ref.astype(np.float64) ** 2).sum()))
            # is the release plain round-to-nearest of BF16 under the stored block scales?
            scale = np.repeat(E8M0[sc], 32, axis=1)
            x = np.abs(ref / scale)
            grid = np.unique(np.abs(E4M3[~np.isnan(E4M3)]))
            j = np.clip(np.searchsorted(grid, x), 1, len(grid) - 1)
            near = np.where(x - grid[j - 1] <= grid[j] - x, grid[j - 1], grid[j])
            rtn = float((np.abs(np.abs(q / scale) - near) < 1e-12).mean())
            # is the block scale the smallest power of two that keeps the block's max inside E4M3's range (448)?
            bmax = np.abs(ref).reshape(ref.shape[0], -1, 32).max(-1)
            row = {"proj": proj, "expert": e, "rel_err": rel, "cos": cos, "max_abs_err": float(np.abs(d).max()),
                   "ref_rms": float(np.sqrt((ref.astype(np.float64) ** 2).mean())), "rtn_match": rtn,
                   "scale_exp_min": int(sc.min()) - 127, "scale_exp_max": int(sc.max()) - 127,
                   "blockmax_over_scale_median": float(np.median(bmax / E8M0[sc])),
                   "blockmax_over_scale_max": float((bmax / E8M0[sc]).max()),
                   "codes_nan": int(np.isnan(E4M3[codes]).sum())}
            res["matrices"].append(row)
            print(json.dumps(row), flush=True)
    rels = [r["rel_err"] for r in res["matrices"]]
    res["rel_err_mean"] = float(np.mean(rels)); res["rel_err_max"] = float(np.max(rels))
    print("mean rel err", res["rel_err_mean"], "max", res["rel_err_max"])
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
