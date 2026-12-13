#!/usr/bin/env python
"""EXP-v0.3-01b: latency-only crossover sweep, text vs suffix vs prefix (system slot), as the rule block grows.

  python benchmarks/exp_v03_sweep.py --model Qwen/Qwen2.5-7B-Instruct --json sweep_7b.json

Conditions (same text in both modes: text puts it in the system prompt, the cartridge compiles it):
  K15     the 15 graded rules of the 4-gate eval
  K40     + 25 synthetic, non-conflicting style rules
  K100    + 85 synthetic rules
  MCP4k   ~4,000 tokens of synthetic MCP tool schemas (the context 3-4 connected MCP servers add)
Latency only: the padded conditions are not adherence evidence. Times are CUDA-synchronised medians/p95 over --reps
after --warmup, tamper check excluded; prefix includes building its per-request cache from the kept KV.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

SUBJECTS = ["log messages", "config keys", "CLI flags", "HTTP handlers", "database tables", "test fixtures",
            "environment variables", "metrics names", "feature flags", "error codes", "queue names", "cache keys",
            "file paths", "API routes", "event names", "job names", "module names"]
STYLES = ["use lowercase kebab-case for {s}", "prefix {s} with the service name", "document every one of the {s} in "
          "the module docstring", "keep {s} under forty characters", "group related {s} in one constant block"]


def synthetic_rules(n: int) -> list:
    out = [f"Always {style.format(s=s)}." for style in STYLES for s in SUBJECTS]
    assert len(out) >= n, len(out)
    return out[:n]


def mcp_block(tok, target_tokens: int) -> str:
    tools, i = [], 0
    while True:
        tools.append({"name": f"server{i // 12}.tool_{i}", "description": f"Tool {i}: fetch, filter and summarise "
                      f"records of kind {SUBJECTS[i % len(SUBJECTS)]} from the connected service; paginated.",
                      "inputSchema": {"type": "object", "properties": {
                          "query": {"type": "string", "description": "free-text filter"},
                          "limit": {"type": "integer", "minimum": 1, "maximum": 500},
                          "cursor": {"type": "string", "description": "pagination cursor from the last call"}},
                          "required": ["query"]}})
        text = "Available tools (call them with JSON arguments):\n" + json.dumps(tools, indent=1)
        if len(tok(text).input_ids) >= target_tokens:
            return text
        i += 1


def stats(xs):
    s = sorted(xs)
    return {"median": statistics.median(s), "p95": s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--reps", type=int, default=25)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--mcp-tokens", type=int, default=4000)
    ap.add_argument("--json")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import eval_operator_runtime as ev
    from kv_cartridge.engine import CartridgeCompiler, CartridgeRuntime, get_generation_close_text
    from kv_cartridge.proxy import inject_rules

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    comp, rt = CartridgeCompiler(model, tok, device="cuda"), CartridgeRuntime(model, tok, device="cuda")
    graded = [r for r, _ in ev.RULES]
    conds = {"K15": graded, "K40": graded + synthetic_rules(25), "K100": graded + synthetic_rules(85),
             "MCP4k": mcp_block(tok, a.mcp_tokens)}
    msgs = [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number."}]
    sync = torch.cuda.synchronize

    def timed(fn):
        sync()
        t = time.perf_counter()
        out = fn()
        sync()
        return out, (time.perf_counter() - t) * 1000

    ar = lambda s, n: torch.arange(s, s + n, device="cuda").unsqueeze(0)
    ones = lambda n: torch.ones((1, n), device="cuda")
    res = {"model": a.model, "gpu": torch.cuda.get_device_name(0), "conditions": {}}
    for name, block in conds.items():
        rules_text = block if isinstance(block, str) else "\n".join(block)
        text_msgs = ([{"role": "system", "content": block}] + msgs) if isinstance(block, str) else inject_rules(msgs, block)
        enc_text = tok(tok.apply_chat_template(text_msgs, tokenize=False, add_generation_prompt=True),
                       return_tensors="pt").to("cuda")
        cart, compile_ms = timed(lambda: comp.compile(f"sweep-{name}", rules_text))
        rt.dismount()
        rt.mount_multiple([cart])
        L = cart.metadata.virtual_token_length
        head, tail = rt.system_slot(msgs)
        head_ids = tok(head, return_tensors="pt", add_special_tokens=False).input_ids
        enc_tail = tok(tail, return_tensors="pt", add_special_tokens=False).to("cuda")
        enc_pre = tok(tok.apply_chat_template(msgs, tokenize=False), return_tensors="pt").to("cuda")
        close = tok(get_generation_close_text(tok), return_tensors="pt", add_special_tokens=False).to("cuda")
        seg = {"text": [], "suffix": [], "prefix": []}
        with torch.no_grad():
            rt.prefix_cache(head_ids)  # build the kept prefix once, as a long-running proxy would
            for i in range(a.warmup + a.reps):
                _, t_text = timed(lambda: model(**enc_text, use_cache=True))
                n = enc_pre.input_ids.shape[1]
                out, t1 = timed(lambda: model(**enc_pre, use_cache=True))
                cache, t2 = timed(lambda: rt.splice_kv(out.past_key_values, n))
                s, c = n + L, close.input_ids.shape[1]
                _, t3 = timed(lambda: model(input_ids=close.input_ids, position_ids=ar(s, c), attention_mask=ones(s + c),
                                            past_key_values=cache, use_cache=True))
                pc, t4 = timed(lambda: rt.prefix_cache(head_ids))
                s0, m = pc.get_seq_length(), enc_tail.input_ids.shape[1]
                _, t5 = timed(lambda: model(input_ids=enc_tail.input_ids, position_ids=ar(s0, m),
                                            attention_mask=ones(s0 + m), past_key_values=pc, use_cache=True))
                if i >= a.warmup:
                    seg["text"].append(t_text)
                    seg["suffix"].append(t1 + t2 + t3)
                    seg["prefix"].append(t4 + t5)
        r = {arm: stats(v) for arm, v in seg.items()}
        r.update(text_prompt_tokens=int(enc_text.input_ids.shape[1]), kv_tokens=L,
                 cartridge_prompt_tokens=int(enc_tail.input_ids.shape[1] + head_ids.shape[1]), compile_ms=compile_ms,
                 rules=None if isinstance(block, str) else len(block))
        res["conditions"][name] = r
        print(f"{name}: text {r['text']['median']:.1f} ms ({r['text_prompt_tokens']} tok) | suffix "
              f"{r['suffix']['median']:.1f} | prefix {r['prefix']['median']:.1f} ms ({r['cartridge_prompt_tokens']} tok "
              f"+ {L} KV) | compile {compile_ms:.0f} ms", flush=True)
        del cart, cache, pc, out
        rt.dismount()
        torch.cuda.empty_cache()
    print(f"\n## Crossover sweep: {a.model} on {res['gpu']} (median / p95 ms)\n")
    print("| condition | text prompt tokens | text TTFT | suffix TTFT | prefix TTFT | prefix vs text |")
    print("|---|---|---|---|---|---|")
    for name, r in res["conditions"].items():
        print(f"| {name} | {r['text_prompt_tokens']} | {r['text']['median']:.1f} / {r['text']['p95']:.1f} | "
              f"{r['suffix']['median']:.1f} / {r['suffix']['p95']:.1f} | {r['prefix']['median']:.1f} / "
              f"{r['prefix']['p95']:.1f} | {r['text']['median'] / r['prefix']['median']:.2f}x |")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
