#!/usr/bin/env python3
"""kl_where.py PER_TOKEN.npy X_REF.npy X_TEST.npy SEQS.json [...] : where the KL of a test run sits (which conversations, which
positions) and how it relates to the error of the final hidden state."""
import json, sys
import numpy as np
pt = np.load(sys.argv[1]); pos = pt[0].astype(np.int64); kl = pt[1]
xr = np.load(sys.argv[2], mmap_mode="r"); xt = np.load(sys.argv[3], mmap_mode="r")
seqs, src = [], []
for f in sys.argv[4:]:
    d = json.load(open(f)); seqs += d["seqs"]; src += [f.split("/")[-1]] * len(d["seqs"])
bounds, n = [], 0
for s in seqs:
    bounds.append((n, n + len(s))); n += len(s)
print(f"tokens {kl.size}  mean {kl.mean():.4f}  median {np.median(kl):.5f}")
for thr in (0.01, 0.1, 0.5, 1.0, 3.0):
    m = kl > thr; print(f"  KL > {thr:<4}: {m.mean() * 100:5.2f}% of tokens carry {kl[m].sum() / kl.sum() * 100:5.1f}% of the total")
print("per conversation (sorted by share of the total):")
rows = []
for i, (a, b) in enumerate(bounds):
    m = (pos >= a) & (pos < b); k = kl[m]
    if k.size == 0: continue
    p = pos[m] - a; bad = p[k > 0.5]
    rows.append((k.sum() / kl.sum(), i, src[i], b - a, k.mean(), np.median(k), int((k > 0.5).sum()), int(bad.min()) if bad.size else -1))
for r in sorted(rows, reverse=True)[:12]:
    print(f"  {r[0] * 100:5.1f}% of total | conv {r[1]:2d} {r[2]:14s} len {r[3]:5d} | mean {r[4]:.4f} median {r[5]:.5f} | tokens with KL>0.5: {r[6]:4d}, first at position {r[7]}")
print("  conversations with mean KL < 0.005:", sum(1 for r in rows if r[4] < 0.005), "of", len(rows))
# position inside the conversation
rel = np.concatenate([(pos[(pos >= a) & (pos < b)] - a) for a, b in bounds]); order = np.concatenate([np.where((pos >= a) & (pos < b))[0] for a, b in bounds])
k2 = kl[order]
for lo, hi in ((0, 256), (256, 1024), (1024, 2048), (2048, 4096)):
    m = (rel >= lo) & (rel < hi)
    if m.any(): print(f"  positions {lo:4d}-{hi:4d}: {m.sum():6d} tokens, mean KL {k2[m].mean():.4f}, share >0.5: {(k2[m] > 0.5).mean() * 100:.2f}%")
# hidden error at the end vs KL (sample)
rng = np.random.default_rng(0); samp = np.sort(rng.choice(kl.size, 6000, replace=False)); ps = pos[samp]
a_, b_ = np.asarray(xr[ps], np.float32), np.asarray(xt[ps], np.float32)
he = np.linalg.norm(b_ - a_, axis=1) / np.linalg.norm(a_, axis=1); nr = np.linalg.norm(a_, axis=1)
print(f"final hidden-state error (sample of 6000): mean {he.mean():.4f} median {np.median(he):.4f} p99 {np.quantile(he, .99):.4f}; corr(log error, log KL) {np.corrcoef(np.log(he + 1e-9), np.log(kl[samp] + 1e-12))[0, 1]:.2f}")
print(f"reference final-state norm: median {np.median(nr):.1f} p99 {np.quantile(nr, .99):.1f} max {nr.max():.1f}")
top = np.argsort(-kl)[:12]
print("worst tokens (conversation, position, KL):", [(int(np.searchsorted([b for _, b in bounds], pos[t], side='right')), int(pos[t] - bounds[int(np.searchsorted([b for _, b in bounds], pos[t], side='right'))][0]), round(float(kl[t]), 2)) for t in top])
