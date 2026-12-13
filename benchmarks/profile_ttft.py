#!/usr/bin/env python
"""Time-to-first-token segments per layout, offline (no proxy; stop the proxy first so the GPU is free).

  python benchmarks/profile_ttft.py --data-dir ./kvop_eval3 --scope domain:eval-k15 [--json out.json]

Arms, all on the same prompt and the scope's ACTIVE cartridges (CUDA-synchronised, median + p95 over --reps after
--warmup runs; the tamper check / file hash is excluded and measured in EXP-v0.3-02):
  text    rules as a system message: pass_1_ms = one forward over the whole prompt
  suffix  v0.2: pass_1_ms (prompt) + rope_splice_ms (deferred RoPE + concat) + pass_2_ms (closing tokens)
  prefix0 cartridge at position 0: cache_ms (clone pre-rotated cartridge) + pass_1_ms (whole chat)
  prefix  v0.3 system slot: cache_ms (clone cached head KV + rotated cartridge) + pass_1_ms (rest of the chat)
total_ttft_ms is the sum of an arm's segments. Also reports the one-off costs: verify (hash+signature) and load_h2d.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def stats(xs: list) -> dict:
    s = sorted(xs)
    return {"median": statistics.median(s), "p95": s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))], "n": len(s)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--scope", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--reps", type=int, default=25)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--json", help="write per-arm segment stats here")
    ap.add_argument("--disable-mmap", action="store_true", help="read shards into RAM instead of mmap")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from kv_cartridge.curation.store import CurationStore, file_sha256, verify_signature
    from kv_cartridge.engine import CartridgeRuntime, KVCartridge, get_generation_close_text
    from kv_cartridge.proxy import inject_rules, load_or_create_signing_key

    data = Path(a.data_dir).resolve()
    store = CurationStore(data / "curation.db")
    pub = load_or_create_signing_key(data / "operator_ed25519.key").public_key()
    recs = store.mount_manifest(a.scope)
    if not recs:
        sys.exit(f"no ACTIVE cartridges for {a.scope} (global included) in {data}")
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda",
                                                 disable_mmap=a.disable_mmap).eval()  # as the proxy
    rt = CartridgeRuntime(model, tok, device="cuda")
    sync = torch.cuda.synchronize

    def timed(fn):
        sync()
        t = time.perf_counter()
        out = fn()
        sync()
        return out, (time.perf_counter() - t) * 1000

    msgs = [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number."}]
    rules = [line for r in recs for line in r.source_text.splitlines()]
    carts = [KVCartridge.load_safetensors(r.artifact_path, device="cuda") for r in recs]
    rt.mount_multiple(carts)
    n_virtual = sum(c.metadata.virtual_token_length for c in carts)
    enc_text = tok(tok.apply_chat_template(inject_rules(msgs, rules), tokenize=False, add_generation_prompt=True),
                   return_tensors="pt").to("cuda")
    enc_prefix_part = tok(tok.apply_chat_template(msgs, tokenize=False), return_tensors="pt").to("cuda")
    close = tok(get_generation_close_text(tok), return_tensors="pt", add_special_tokens=False).to("cuda")
    enc_full = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt",
                   add_special_tokens=False).to("cuda")
    head, tail = rt.system_slot(msgs)
    head_ids = tok(head, return_tensors="pt", add_special_tokens=False).input_ids
    enc_tail = tok(tail, return_tensors="pt", add_special_tokens=False).to("cuda")
    ar = lambda s, n: torch.arange(s, s + n, device="cuda").unsqueeze(0)
    ones = lambda n: torch.ones((1, n), device="cuda")

    seg = {arm: {} for arm in ("text", "suffix", "prefix0", "prefix", "one_off")}
    add = lambda arm, k, v, keep: keep and seg[arm].setdefault(k, []).append(v)
    with torch.no_grad():
        for i in range(a.warmup + a.reps):
            keep = i >= a.warmup
            _, ms = timed(lambda: model(**enc_text, use_cache=True)); add("text", "pass_1_ms", ms, keep)
            n = enc_prefix_part.input_ids.shape[1]
            out, ms = timed(lambda: model(**enc_prefix_part, use_cache=True)); add("suffix", "pass_1_ms", ms, keep)
            cache, ms = timed(lambda: rt.splice_kv(out.past_key_values, n)); add("suffix", "rope_splice_ms", ms, keep)
            s = n + n_virtual
            _, ms = timed(lambda: model(input_ids=close.input_ids, position_ids=ar(s, close.input_ids.shape[1]),
                                        attention_mask=ones(s + close.input_ids.shape[1]), past_key_values=cache,
                                        use_cache=True)); add("suffix", "pass_2_ms", ms, keep)
            pc, ms = timed(rt.prefix_cache); add("prefix0", "cache_ms", ms, keep)
            m = enc_full.input_ids.shape[1]
            _, ms = timed(lambda: model(input_ids=enc_full.input_ids, position_ids=ar(n_virtual, m),
                                        attention_mask=ones(n_virtual + m), past_key_values=pc, use_cache=True))
            add("prefix0", "pass_1_ms", ms, keep)
            pc, ms = timed(lambda: rt.prefix_cache(head_ids)); add("prefix", "cache_ms", ms, keep)
            s0, t = pc.get_seq_length(), enc_tail.input_ids.shape[1]
            _, ms = timed(lambda: model(input_ids=enc_tail.input_ids, position_ids=ar(s0, t),
                                        attention_mask=ones(s0 + t), past_key_values=pc, use_cache=True))
            add("prefix", "pass_1_ms", ms, keep)
            _, ms = timed(lambda: [file_sha256(r.artifact_path) for r in recs]); add("one_off", "hash_ms", ms, keep)
            _, ms = timed(lambda: [verify_signature(r.payload_sha256, r.ed25519_sig, pub) for r in recs])
            add("one_off", "sig_ms", ms, keep)
            _, ms = timed(lambda: [KVCartridge.load_safetensors(r.artifact_path, device="cuda") for r in recs])
            add("one_off", "load_h2d_ms", ms, keep)
    res = {}
    for arm, d in seg.items():
        res[arm] = {k: stats(v) for k, v in d.items()}
        if arm != "one_off":
            tot = [sum(xs) for xs in zip(*d.values())]
            res[arm]["total_ttft_ms"] = stats(tot)
    res["meta"] = {"scope": a.scope, "cartridges": len(recs), "kv_tokens": n_virtual, "rules": len(rules),
                   "text_prompt_tokens": int(enc_text.input_ids.shape[1]),
                   "cartridge_prompt_tokens": int(enc_full.input_ids.shape[1]), "reps": a.reps, "warmup": a.warmup,
                   "gpu": torch.cuda.get_device_name(0), "model": a.model}
    m = res["meta"]
    print(f"{a.scope}: {m['cartridges']} cartridge(s), {m['kv_tokens']} KV tokens, {m['rules']} rules; prompt tokens "
          f"text {m['text_prompt_tokens']} vs cartridge {m['cartridge_prompt_tokens']}; {m['gpu']}")
    print("| arm | segment | median ms | p95 ms |\n|---|---|---|---|")
    for arm in ("text", "suffix", "prefix0", "prefix", "one_off"):
        for k, v in res[arm].items():
            print(f"| {arm} | {k} | {v['median']:.2f} | {v['p95']:.2f} |")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
