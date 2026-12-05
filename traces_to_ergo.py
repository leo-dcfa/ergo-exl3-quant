#!/usr/bin/env python3
"""Re-render existing reasoning traces (written by another model, stored as its token ids) in Ergo's chat format.

Ergo cannot be served here yet, so it cannot write its own calibration traces. Each conversation keeps its prompts,
reasoning, answers, tool definitions, tool calls and tool results; only the chat markup changes. The text is rendered
with Ergo's own chat_template.jinja, then tokenised with Ergo's tokenizer.

  traces_to_ergo.py SRC_TOKENIZER.json ERGO_META_DIR OUT_PREFIX --split cal|eval --max-len 4096 --pass-tokens 24576 FILE.json [FILE.json ...]

Writes OUT_PREFIX-pNN.json ({seqs, meta}: one pass per file, sized for ergo_capture.py) and OUT_PREFIX.jsonl
(one conversation per line: id, source file, messages, tools, rendered text, token count) for publishing.
"""
import argparse, json, os, re
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

ROLE = re.compile(r"<\|(system|user|assistant|observation)\|>")
CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
ARG = re.compile(r"<arg_key>(.*?)</arg_key><arg_value>(.*?)</arg_value>", re.S)
RESP = re.compile(r"<tool_response>(.*?)</tool_response>", re.S)


def parse_tools(block):
    tools = []
    inner = max(re.findall(r"<tools>(.*?)</tools>", block, re.S), key=len)     # the prose also mentions an empty <tools></tools>
    for line in inner.strip().splitlines():
        line = line.strip()
        if line:
            f = json.loads(line)
            tools.append(f if "function" in f else {"type": "function", "function": f})
    return tools


def parse(text):
    """Source markup -> (messages, tools, finished). finished=False: the last assistant turn was cut off."""
    text = text.replace("[gMASK]", "").replace("<sop>", "")
    parts = ROLE.split(text)[1:]
    msgs, tools, finished, n_call = [], None, True, 0
    for role, body in zip(parts[0::2], parts[1::2]):
        if role == "system":
            if body.strip().startswith("Reasoning Effort"):
                continue
            if "<tools>" in body and body.lstrip().startswith("# Tools"):
                tools = parse_tools(body); continue
            msgs.append({"role": "system", "content": body.strip()})
        elif role == "user":
            msgs.append({"role": "user", "content": body.strip()})
        elif role == "observation":
            outs = RESP.findall(body) or [body]
            last = next((m for m in msgs[::-1] if m["role"] == "assistant"), None)
            ids = [c["id"] for c in (last or {}).get("tool_calls", [])]
            used = sum(1 for m in msgs[msgs.index(last) + 1:] if m["role"] == "tool") if last else 0
            for j, o in enumerate(outs):
                msg = {"role": "tool", "content": o.strip()}
                if used + j < len(ids):
                    msg["tool_call_id"] = ids[used + j]
                msgs.append(msg)
        else:
            m = {"role": "assistant", "reasoning_content": "", "content": ""}
            rest = body
            if "<think>" in body:
                r = body.split("<think>", 1)[1]
                if "</think>" not in r:
                    m["reasoning_content"] = r.strip(); msgs.append(m); finished = False
                    continue
                m["reasoning_content"], rest = (x for x in r.split("</think>", 1))
                m["reasoning_content"] = m["reasoning_content"].strip()
            elif "</think>" in body:                      # the prompt ended with <think>, the reply starts inside it
                m["reasoning_content"], rest = (x.strip() for x in body.split("</think>", 1))
            calls = CALL.findall(rest)
            m["content"] = CALL.sub("", rest).strip() if calls else rest.strip()
            if rest.count("<tool_call>") > len(calls):
                finished = False                           # cut off inside a tool call: drop the partial call
                m["content"] = rest.split("<tool_call>", 1)[0].strip()
            if "</think>" in body and not m["content"] and not calls and finished:
                finished = False                           # the reasoning ran into the token limit: nothing follows it
                msgs.append(m); continue
            if calls:
                m["tool_calls"] = []
                for c in calls:
                    name = c.split("<arg_key>", 1)[0].strip()
                    schema = next((t["function"].get("parameters", {}).get("properties", {}) for t in tools or []
                                   if t["function"]["name"] == name), {})
                    args = {}
                    for k, v in ARG.findall(c):
                        if schema.get(k, {}).get("type") == "string":
                            args[k] = v
                        else:
                            try:
                                args[k] = json.loads(v)
                            except Exception:
                                args[k] = v
                    m["tool_calls"].append({"id": f"call_{n_call}", "type": "function", "function": {"name": name, "arguments": args}})
                    n_call += 1
            msgs.append(m)
    return msgs, tools, finished


def make_env(path):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    def _raise(msg): raise ValueError(msg)
    env.globals["raise_exception"] = _raise
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=kw.get("ensure_ascii", False),
                                                       **{k: v for k, v in kw.items() if k in ("indent", "separators", "sort_keys")})
    return env.from_string(open(path).read())


def render(tpl, msgs, tools, finished):
    if finished or msgs[-1]["role"] != "assistant":
        return tpl.render(messages=msgs, tools=tools, add_generation_prompt=False)
    last = msgs[-1]
    head = tpl.render(messages=msgs[:-1], tools=tools, add_generation_prompt=True)        # ends with Assistant<ctrl0><ctrl1>
    if last["content"]:
        return head + last["reasoning_content"] + "<ctrl2>" + last["content"]              # cut off after the reasoning
    return head + last["reasoning_content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src_tok"); ap.add_argument("ergo_meta"); ap.add_argument("out_prefix"); ap.add_argument("files", nargs="+")
    ap.add_argument("--split", default="cal"); ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--pass-tokens", type=int, default=24576); ap.add_argument("--generator", default="")
    a = ap.parse_args()
    src = Tokenizer.from_file(a.src_tok)
    ergo = Tokenizer.from_file(os.path.join(a.ergo_meta, "tokenizer.json"))
    tpl = make_env(os.path.join(a.ergo_meta, "chat_template.jinja"))
    items, skipped = [], 0
    for path in a.files:
        d = json.load(open(path)); best = {}
        for r in d["rows"]:                                # a later turn's row already contains the earlier turns
            key = (r["conversation"], r.get("epoch", 0))
            if key not in best or r["turn"] > best[key]["turn"]:
                best[key] = r
        for key in sorted(best):
            r = best[key]
            text = src.decode(r["input_ids"], skip_special_tokens=False) + src.decode(r["response_ids"], skip_special_tokens=False)
            msgs, tools, fin = parse(text)
            if not msgs or msgs[-1]["role"] != "assistant":
                skipped += 1; continue
            out = render(tpl, msgs, tools, fin)
            ids = ergo.encode(out, add_special_tokens=False).ids
            items.append({"id": f"{os.path.basename(path)}:{key[0]}:{key[1]}", "source": os.path.basename(path), "split": a.split,
                          "generator": a.generator or d.get("api_model", ""), "finished": fin, "tools": tools, "messages": msgs,
                          "text": out, "tokens": len(ids), "tokens_used": min(len(ids), a.max_len), "_ids": ids[:a.max_len]})
    with open(a.out_prefix + ".jsonl", "w") as f:
        for it in items:
            f.write(json.dumps({k: v for k, v in it.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")
    passes, cur, n = [], [], 0
    for it in items:
        if cur and n + len(it["_ids"]) > a.pass_tokens:
            passes.append(cur); cur, n = [], 0
        cur.append(it); n += len(it["_ids"])
    if cur:
        passes.append(cur)
    for i, p in enumerate(passes):
        json.dump({"seqs": [it["_ids"] for it in p], "meta": [{"file": it["source"], "split": a.split, "i": it["id"]} for it in p]},
                  open(f"{a.out_prefix}-p{i:02d}.json", "w"))
    tot = sum(it["tokens"] for it in items); used = sum(it["tokens_used"] for it in items)
    print(f"{a.split}: {len(items)} conversations ({skipped} skipped), {tot} tokens, {used} used (max {a.max_len} each), "
          f"{sum(1 for it in items if it['tools'])} with tools, {sum(1 for it in items if not it['finished'])} cut off, {len(passes)} passes "
          f"{[sum(len(it['_ids']) for it in p) for p in passes]}")
    ex = next((it for it in items if it["tools"]), items[0])
    print("example head:", repr(ex["text"][:300])); print("example tail:", repr(ex["text"][-500:]))


if __name__ == "__main__":
    main()
