#!/usr/bin/env python3
"""Score quantised Ergo layers against the reference model on held-out tokens (one GPU).

  check   one layer file: decode a few matrices and compare them with the reference weights
    ergo_score.py check MODEL --quant DIR --layer 2
  fwd     forward layers A..B-1 with the reference weights, except the layers in --quant-layers, which are decoded
          from DIR/layer_NN.safetensors (the files ergo_convert.py writes)
    ergo_score.py fwd MODEL --seqs S.json [...] --layers A:B --x-in X_A.npy --out-x X_B.npy --quant DIR --quant-layers 32[,33] | 16:32
  kl      push two final states (before the final norm) through the output head and compare the predictions
    ergo_score.py kl MODEL --seqs S.json [...] --ref X64_ref.npy --test X64_test.npy [--json OUT.json]
"""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ergo_convert import G, DEV, log, run_layer


class QG(G):
    """The reference forward, with the chosen layers' matrices replaced by what their EXL3 tensors decode to."""

    def __init__(self, root, meta, qdir, qlayers):
        super().__init__(root, meta)
        from exllamav3.modules.quant.exl3 import LinearEXL3
        self.Lin, self.qdir, self.ql, self.cur, self.pack, self.keys = LinearEXL3, qdir, set(qlayers), None, None, set()
        self.only = None            # diagnostics: "attn", "shared", "experts" or a set of expert numbers; None = everything

    def _open(self, li):
        if self.cur != li:
            from safetensors import safe_open
            self.pack = safe_open(os.path.join(self.qdir, f"layer_{li:02d}.safetensors"), framework="pt", device=DEV)
            self.keys, self.cur = set(self.pack.keys()), li

    def recon(self, li, name):
        """Decoded matrix, float32 [in, out]."""
        self._open(li)
        suh, svh, tr = (self.pack.get_tensor(f"{name}.{s}") for s in ("suh", "svh", "trellis"))
        mul1 = self.pack.get_tensor(f"{name}.mul1") if f"{name}.mul1" in self.keys else None
        lin = self.Lin(None, suh.numel(), svh.numel(), suh=suh, svh=svh, trellis=tr, mul1=mul1, out_dtype=torch.half)
        return lin.get_weight_tensor().float()

    def t(self, name):
        if name.startswith("layers."):
            li = int(name.split(".")[1])
            if li in self.ql:
                self._open(li)
                base = name[:-7] if name.endswith(".weight") else name
                kind = "shared" if "shared_" in base else "attn"
                if base + ".trellis" in self.keys and self.only in (None, kind):
                    W = self.recon(li, base)
                    return W.T.contiguous() if name.endswith(".weight") else W
        return super().t(name)

    def expert(self, li, name, e):
        if li in self.ql and (self.only in (None, "experts", "up", "down") or (isinstance(self.only, set) and e in self.only)):
            if self.only in ("up", "down") and not name.startswith(self.only):
                return super().expert(li, name, e)
            return self.recon(li, f"layers.{li}.feed_forward.{name}.{e}").T.contiguous()
        return super().expert(li, name, e)


def load_seqs(files):
    seqs = [s for f in files for s in json.load(open(f))["seqs"]]
    bounds, n = [], 0
    for s in seqs:
        bounds.append((n, n + len(s))); n += len(s)
    return seqs, bounds, n


def layer_list(spec):
    if ":" in spec:
        a, b = (int(v) for v in spec.split(":")); return list(range(a, b))
    return [int(v) for v in spec.split(",") if v != ""]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "fwd", "kl"]); ap.add_argument("root"); ap.add_argument("--meta", default=None)
    ap.add_argument("--seqs", nargs="+"); ap.add_argument("--layers"); ap.add_argument("--x-in"); ap.add_argument("--out-x")
    ap.add_argument("--quant"); ap.add_argument("--quant-layers", default=""); ap.add_argument("--layer", type=int)
    ap.add_argument("--ref"); ap.add_argument("--test"); ap.add_argument("--json", default=None)
    a = ap.parse_args()

    if a.cmd == "check":
        g = QG(a.root, a.meta, a.quant, [a.layer]); li = a.layer; pre = f"layers.{li}.feed_forward."
        ref = G(a.root, a.meta)
        def rel(q, r): return float((q - r).norm() / r.norm())
        for name in ("attention.wqkv.weight", "attention.wo.weight"):
            log(name, "rel diff", round(rel(g.t(f"layers.{li}.{name}"), ref.t(f"layers.{li}.{name}")), 4))
        if li >= g.m.dense:
            log("shared_up_proj rel diff", round(rel(g.t(pre + "shared_up_proj"), ref.t(pre + "shared_up_proj")), 4))
            for e in (0, 100, 255):
                log(f"expert {e}: up rel diff {rel(g.expert(li, 'up_proj', e), ref.expert(li, 'up_proj', e)):.4f}, "
                    f"down rel diff {rel(g.expert(li, 'down_proj', e), ref.expert(li, 'down_proj', e)):.4f}")
        return

    seqs, bounds, n = load_seqs(a.seqs)
    if a.cmd == "fwd":
        A, B = (int(v) for v in a.layers.split(":"))
        ql = layer_list(a.quant_layers)
        g = QG(a.root, a.meta, a.quant, ql) if ql else G(a.root, a.meta)
        if a.x_in:
            X = torch.from_numpy(np.load(a.x_in)).to(DEV).float()
        else:
            assert A == 0, "a range that does not start at layer 0 needs --x-in"
            emb = g.m.shard("tok_embeddings.weight").raw("tok_embeddings.weight")
            flat = np.concatenate([np.asarray(q, np.int64) for q in seqs])
            uniq, inv = np.unique(flat, return_inverse=True)
            X = torch.from_numpy(np.stack([np.asarray(emb[i]) for i in uniq])).float().to(DEV)[torch.from_numpy(inv).to(DEV)]
            g.m.shards.clear()
        assert X.shape[0] == n, (X.shape, n)
        log(f"{n} tokens, layers {A}..{B - 1}, quantised: {sorted(l for l in ql if A <= l < B)}")
        for li in range(A, B):
            X, rep = run_layer(g, li, X, bounds, None, None, None, set())
            log(f"layer {li:2d}{' Q' if li in ql else '  '} rms {rep['rms']:.4f} finite {rep['finite']} {rep['seconds']:.0f}s")
        np.save(a.out_x + ".tmp.npy", X.cpu().numpy()); os.replace(a.out_x + ".tmp.npy", a.out_x)
        log("done")
        return

    # kl
    g = G(a.root, a.meta); m = g.m
    nw = g.t("norm.weight")
    W = m.shard("output.weight").raw("output.weight")
    Wg = torch.empty(W.shape, dtype=torch.float32, device=DEV)
    for i in range(0, W.shape[0], 32768):
        Wg[i:i + 32768] = torch.from_numpy(np.ascontiguousarray(W[i:i + 32768])).to(DEV).view(torch.bfloat16).float()
    xr, xt = np.load(a.ref, mmap_mode="r"), np.load(a.test, mmap_mode="r")
    assert xr.shape[0] == n and xt.shape[0] == n, (xr.shape, xt.shape, n)
    flat = torch.from_numpy(np.concatenate([np.asarray(s, np.int64) for s in seqs])).to(DEV)
    pos = torch.cat([torch.arange(x, y - 1) for x, y in bounds]).to(DEV)          # every position that has a next token
    kls, agree, nr, nt, cr, ct = [], 0, 0.0, 0.0, 0, 0
    t0 = time.time()
    for i in range(0, pos.numel(), 256):
        p = pos[i:i + 256]; pc = p.cpu().numpy()
        lr = torch.log_softmax(g.rms(torch.from_numpy(xr[pc]).to(DEV).float(), nw) @ Wg.T, -1)
        lt = torch.log_softmax(g.rms(torch.from_numpy(xt[pc]).to(DEV).float(), nw) @ Wg.T, -1)
        kls.append((lr.exp() * (lr - lt)).sum(-1).double())
        tgt = flat[p + 1][:, None]
        ar, at = lr.argmax(-1), lt.argmax(-1)
        agree += int((ar == at).sum()); cr += int((ar == tgt[:, 0]).sum()); ct += int((at == tgt[:, 0]).sum())
        nr -= float(lr.gather(1, tgt).double().sum()); nt -= float(lt.gather(1, tgt).double().sum())
    kl = torch.cat(kls); N = kl.numel(); srt = kl.sort().values
    if a.json:
        np.save(a.json[:-5] + "_per_token.npy", np.stack([pos.cpu().numpy().astype(np.float64), kl.cpu().numpy()]))
    out = {"tokens": N, "kl_mean": float(kl.mean()), "kl_median": float(srt[N // 2]), "kl_p99": float(srt[int(0.99 * (N - 1))]),
           "top1_agreement": agree / N, "ref_ppl": float(np.exp(nr / N)), "test_ppl": float(np.exp(nt / N)),
           "ref_top1": cr / N, "test_top1": ct / N, "seconds": round(time.time() - t0, 1), "ref": a.ref, "test": a.test}
    log(json.dumps(out))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
