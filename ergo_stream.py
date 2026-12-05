#!/usr/bin/env python3
"""Streamed CPU reference forward pass for Amazon Ergo, straight from the MXFP8 safetensors shards.

Nothing is loaded whole: each layer's tensors are memory-mapped from its own shard, and only the routed experts a
token actually uses are decoded (FP8 E4M3 values times one E8M0 power-of-two scale per 32 inputs). The maths follows
transformers' modeling_ergo.py (commit 9814312) with the checkpoint's own tensor names and layouts. Float32 throughout.

  ergo_stream.py MODEL_DIR --prompt "The capital of France is" [--chat] [--new 8] [--dump out.json]

Use: a correctness reference for a quantiser or runtime (next-token logits, routing, hidden-state norms per layer).
It is slow by design (a few experts per token per layer are decoded on the fly).
"""
import argparse, json, os, struct, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

NP = {"F32": np.float32, "BF16": np.uint16, "F8_E4M3": np.uint8, "U8": np.uint8, "F16": np.float16}


def e4m3_table():
    t = np.zeros(256, np.float32)
    for b in range(256):
        s, e, m = b >> 7, (b >> 3) & 15, b & 7
        v = (m / 8.0) * 2.0 ** -6 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7)
        if e == 15 and m == 7:
            v = float("nan")
        t[b] = -v if s else v
    return t


E4M3 = e4m3_table()
E8M0 = np.ldexp(np.float64(1.0), np.arange(256) - 127).astype(np.float32)  # 2^(b-127); 255 is NaN in the spec
E8M0[255] = np.nan


class Shard:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.meta = json.loads(f.read(n))
        self.base = 8 + n
        self.meta.pop("__metadata__", None)

    def raw(self, name):
        m = self.meta[name]
        return np.memmap(self.path, dtype=NP[m["dtype"]], mode="r", offset=self.base + m["data_offsets"][0],
                         shape=tuple(m["shape"]))

    def f32(self, name):
        m = self.meta[name]
        a = self.raw(name)
        if m["dtype"] == "BF16":
            return torch.from_numpy(np.ascontiguousarray(a)).view(torch.bfloat16).float()
        return torch.from_numpy(np.ascontiguousarray(a)).float()


class Model:
    def __init__(self, root, threads=8, meta=None):
        self.root = root
        self.meta = meta
        self.cfg = json.load(open(self.mpath("config.json")))
        idx = json.load(open(self.mpath("model.safetensors.index.json")))["weight_map"]
        self.where = idx
        self.shards = {}
        self.pool = ThreadPoolExecutor(threads)
        c = self.cfg
        self.L, self.H = c["num_hidden_layers"], c["hidden_size"]
        self.nh, self.nkv = c["num_attention_heads"], c["num_key_value_heads"]
        self.hd = c.get("head_dim") or self.H // self.nh
        self.topk, self.E = c["num_experts_per_tok"], c["num_experts"]
        self.rscale = c.get("moe_routed_scaling_factor", 8 ** 0.5)
        self.eps = c.get("rms_norm_eps", 1e-12)
        self.window = c.get("local_attention_window", c.get("sliding_window", 512))
        self.every = c.get("global_attention_every_n_layers", 4)
        self.dense = c.get("num_dense_blocks", 1)
        self.defaults_used = [k for k in ("head_dim", "moe_routed_scaling_factor", "rms_norm_eps", "local_attention_window",
                                          "global_attention_every_n_layers", "num_dense_blocks") if k not in c]
        self.gscale = c.get("global_attention_scale")
        self.inv_freq = 1.0 / (c["rope_theta"] ** (torch.arange(0, self.hd, 2, dtype=torch.float64) / self.hd))
        self.kv = [None] * self.L          # per layer: (K [nkv, t, hd], V [nkv, t, hd])
        self.npos = 0
        self.stats = []

    def mpath(self, f):
        """Small metadata files: the model folder, else the --meta folder (used while the download is running)."""
        p = os.path.join(self.root, f)
        return p if os.path.exists(p) or not self.meta else os.path.join(self.meta, f)

    def shard(self, name):
        f = self.where[name]
        if f not in self.shards:
            self.shards[f] = Shard(os.path.join(self.root, f))
        return self.shards[f]

    def t(self, name):
        return self.shard(name).f32(name)

    def has(self, name):
        return name in self.where and os.path.exists(os.path.join(self.root, self.where[name]))

    # ---- pieces -------------------------------------------------------------------------------------------
    def rms(self, x, w=None):
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return y if w is None else y * w

    @staticmethod
    def gate(branch, residual, w):
        g = torch.sigmoid(w)
        return g * branch + torch.sqrt(1.0 + g) * torch.exp(-0.5 * torch.nn.functional.softplus(w)) * residual

    def rope(self, x, pos):  # x [heads, T, hd]
        fr = pos.double()[:, None] * self.inv_freq[None, :]
        emb = torch.repeat_interleave(fr, 2, dim=-1)
        cos, sin = emb.cos().float()[None], emb.sin().float()[None]
        x1, x2 = x[..., ::2], x[..., 1::2]
        rot = torch.stack([-x2, x1], dim=-1).flatten(-2)
        return x * cos + rot * sin

    def expert(self, li, name, e):
        """Decode one routed expert matrix of layer li to float32 [out, in]."""
        p = f"layers.{li}.feed_forward.{name}"
        sh = self.shard(p)
        m = sh.meta[p]
        if m["dtype"] == "F8_E4M3":
            v = E4M3[np.asarray(sh.raw(p)[e])]
            s = E8M0[np.asarray(sh.raw(p + "_scale")[e])]
            v.reshape(v.shape[0], s.shape[1], -1)[...] *= s[:, :, None]      # one scale per 32 inputs
            return torch.from_numpy(v)
        # BF16 release: stored transposed, [E, in, out]
        a = torch.from_numpy(np.ascontiguousarray(sh.raw(p)[e]))
        a = a.view(torch.bfloat16).float() if m["dtype"] == "BF16" else a.float()
        return a.T.contiguous()

    def moe(self, li, h):
        pre = f"layers.{li}.feed_forward."
        logits = h @ self.t(pre + "gate_kernel")                       # [T, E]
        scores = torch.sigmoid(logits)
        idx = (scores + self.t(pre + "router_bias")).topk(self.topk, dim=-1).indices
        w = scores.gather(1, idx)
        w = w / (w.sum(-1, keepdim=True) + 1e-20) * self.rscale
        enorm = self.shard(pre + "expert_output_norm.scale")
        out = torch.zeros_like(h)
        uniq = idx.unique().tolist()

        def run(e):
            up, down = self.expert(li, "up_proj", e), self.expert(li, "down_proj", e)
            rows = (idx == e).nonzero()
            x = h[rows[:, 0]]
            y = torch.relu(x @ up.T).pow(2) @ down.T
            sc = torch.from_numpy(np.ascontiguousarray(enorm.raw(pre + "expert_output_norm.scale")[e])).float()
            return rows, self.rms(y) * sc

        for rows, y in self.pool.map(run, uniq):
            out.index_add_(0, rows[:, 0], y * w[rows[:, 0], rows[:, 1]][:, None])
        sh = torch.relu(h @ self.t(pre + "shared_up_proj")).pow(2) @ self.t(pre + "shared_down_proj")
        out = out + self.rms(sh, self.t(pre + "shared_expert_output_norm.scale"))
        return out, idx, w

    def layer(self, li, x, pos):
        p = f"layers.{li}."
        T = x.shape[0]
        is_global = (li + 1) % self.every == 0
        h = self.rms(x, self.t(p + "attention_norm.weight"))
        qkv = (h @ self.t(p + "attention.wqkv.weight").T).view(T, self.nh + 2 * self.nkv, self.hd)
        q, k, v = qkv.split((self.nh, self.nkv, self.nkv), dim=1)
        q = self.rms(q, self.t(p + "attention.q_norm.weight")).transpose(0, 1)   # [nh, T, hd]
        k = self.rms(k, self.t(p + "attention.k_norm.weight")).transpose(0, 1)   # [nkv, T, hd]
        v = v.transpose(0, 1)
        if not is_global:
            q, k = self.rope(q, pos), self.rope(k, pos)
        elif self.gscale is not None:
            q, k = q * self.gscale ** 0.5, k * self.gscale ** 0.5
        if self.kv[li] is not None:
            k, v = torch.cat([self.kv[li][0], k], 1), torch.cat([self.kv[li][1], v], 1)
        self.kv[li] = (k, v)
        S = k.shape[1]
        allpos = torch.arange(S)
        mask = allpos[None, :] > pos[:, None]                          # causal
        if not is_global:
            mask |= allpos[None, :] <= pos[:, None] - self.window       # sliding window of `window` tokens
        rep = self.nh // self.nkv
        kk, vv = k.repeat_interleave(rep, 0), v.repeat_interleave(rep, 0)
        att = (q @ kk.transpose(1, 2)) * self.hd ** -0.5
        att = att.masked_fill(mask[None], float("-inf")).softmax(-1)
        a = (att @ vv).transpose(0, 1).reshape(T, self.nh * self.hd) @ self.t(p + "attention.wo.weight").T
        x = self.gate(self.rms(a, self.t(p + "post_attention_norm.weight")), x, self.t(p + "post_attention_residual.scale"))
        h = self.rms(x, self.t(p + "ffn_norm.weight"))
        route = None
        if li < self.dense:
            f = torch.relu(h @ self.t(p + "feed_forward.up.weight").T).pow(2) @ self.t(p + "feed_forward.down.weight").T
        else:
            f, idx, w = self.moe(li, h)
            route = (idx, w)
        x = self.gate(self.rms(f, self.t(p + "post_ffn_norm.weight")), x, self.t(p + "post_ffn_residual.scale"))
        return x, route

    @torch.no_grad()
    def step(self, ids, upto=None, log=True):
        """Feed token ids (appended to the cached context); returns final-normed hidden states [T, H]."""
        ids = torch.as_tensor(ids, dtype=torch.long)
        emb = self.shard("tok_embeddings.weight").raw("tok_embeddings.weight")
        x = torch.from_numpy(np.stack([np.asarray(emb[i]) for i in ids.tolist()])).float()
        pos = torch.arange(self.npos, self.npos + len(ids))
        st = {"pos": [int(pos[0]), int(pos[-1])], "layers": []}
        for li in range(self.L if upto is None else upto):
            if not self.has(f"layers.{li}.attention.wo.weight"):
                print(f"layer {li}: shard not on disk yet, stopping here", flush=True)
                self.stats.append(st)
                return None
            t0 = time.time()
            x, route = self.layer(li, x, pos)
            rec = {"layer": li, "rms": float(x.pow(2).mean().sqrt()), "finite": bool(torch.isfinite(x).all())}
            if route is not None:
                rec["experts_last_tok"] = sorted(route[0][-1].tolist())
                rec["weights_last_tok"] = [round(float(v), 4) for v in route[1][-1].tolist()]
                rec["unique_experts"] = int(route[0].unique().numel())
            st["layers"].append(rec)
            if log:
                print(f"  layer {li:2d} rms {rec['rms']:.4f} finite {rec['finite']} "
                      f"uniq {rec.get('unique_experts', '-')} {time.time() - t0:.1f}s", flush=True)
            for s in list(self.shards.values()):   # drop mmaps so the page cache can be reclaimed
                del s
            self.shards.clear()
        self.npos += len(ids)
        self.stats.append(st)
        return self.rms(x, self.t("norm.weight"))

    @torch.no_grad()
    def logits(self, h_last):
        W = self.shard("output.weight").raw("output.weight")
        out = torch.empty(W.shape[0])
        for a in range(0, W.shape[0], 16384):
            blk = torch.from_numpy(np.ascontiguousarray(W[a:a + 16384])).view(torch.bfloat16).float()
            out[a:a + 16384] = blk @ h_last
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--chat", action="store_true", help="wrap the prompt as a user turn with the model's chat template")
    ap.add_argument("--new", type=int, default=1)
    ap.add_argument("--upto", type=int, default=None, help="only run the first N layers (smoke test)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--dump", default=None)
    ap.add_argument("--meta", default=None, help="folder with config/index/tokenizer files if not yet in the model folder")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from tokenizers import Tokenizer
    m = Model(a.root, a.threads, a.meta)
    tok = Tokenizer.from_file(m.mpath("tokenizer.json"))
    print("config keys defaulted:", m.defaults_used, flush=True)
    if a.chat:
        import jinja2
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        def _raise(msg): raise ValueError(msg)
        env.globals["raise_exception"] = _raise
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **{k: v for k, v in kw.items() if k in ("indent", "separators", "sort_keys")})
        tpl = env.from_string(open(m.mpath("chat_template.jinja")).read())
        text = tpl.render(messages=[{"role": "user", "content": a.prompt}], add_generation_prompt=True,
                          bos_token="<bos>", eos_token="<ctrl100>")
        ids = tok.encode(text, add_special_tokens=False).ids
    else:
        text = a.prompt
        ids = [m.cfg["bos_token_id"]] + tok.encode(text, add_special_tokens=False).ids
    print("prompt text:", repr(text)); print("ids:", ids, flush=True)
    out_ids, tops = [], []
    feed = ids
    for n in range(a.new):
        t0 = time.time()
        h = m.step(feed, upto=a.upto, log=(n == 0))
        if h is None or a.upto is not None:
            break
        lg = m.logits(h[-1])
        pr = torch.log_softmax(lg, -1)
        top = pr.topk(8)
        row = [(int(i), tok.decode([int(i)]), round(float(p), 3)) for p, i in zip(top.values, top.indices)]
        tops.append(row)
        nxt = int(top.indices[0])
        out_ids.append(nxt)
        print(f"token {n}: {time.time() - t0:.0f}s top: {row}", flush=True)
        feed = [nxt]
    print("generated ids:", out_ids)
    print("generated text:", repr(tok.decode(out_ids)))
    if a.dump:
        json.dump({"prompt": text, "ids": ids, "generated": out_ids, "tops": tops, "stats": m.stats}, open(a.dump, "w"))


if __name__ == "__main__":
    main()
