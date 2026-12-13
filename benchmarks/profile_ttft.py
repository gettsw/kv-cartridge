#!/usr/bin/env python
"""Split one cartridge-mode TTFT into segments, offline (no proxy; stop the proxy first so the GPU is free).

  python benchmarks/profile_ttft.py --data-dir ./kvop_eval_g4 --scope domain:eval-k     # 15 separate cartridges
  python benchmarks/profile_ttft.py --data-dir ./kvop_eval2   --scope domain:eval-k15   # 1 compacted cartridge

Segments (ms, median of --reps, CUDA-synchronised):
  db_lookup      store.mount_manifest(scope)
  hash           file_sha256 of every artifact (the cache-hit guard)
  sig            Ed25519 verify of every artifact
  load_h2d       safetensors load + tensor SHA + copy to GPU (what the cache skips)
  prefix_fwd     forward pass on the chat prefix
  splice         deferred RoPE + torch.cat of all cartridges into a fresh DynamicCache
  close_fwd      forward pass on the generation-close tokens -> first token
  textmode_fwd   A1 reference: one forward pass on the same prompt with the rules as a system message
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--scope", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--reps", type=int, default=20)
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

    recs = store.mount_manifest(a.scope)
    if not recs:
        sys.exit(f"no ACTIVE cartridges for {a.scope} (global included) in {data}")
    msgs = [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number."}]
    rules = [line for r in recs for line in r.source_text.splitlines()]
    seg = {k: [] for k in ("db_lookup", "hash", "sig", "load_h2d", "prefix_fwd", "splice", "close_fwd",
                           "textmode_fwd")}
    with torch.no_grad():
        for i in range(a.reps + 2):  # first 2 are warmup
            row = {}
            _, row["db_lookup"] = timed(lambda: store.mount_manifest(a.scope))
            _, row["hash"] = timed(lambda: [file_sha256(r.artifact_path) for r in recs])
            _, row["sig"] = timed(lambda: [verify_signature(r.payload_sha256, r.ed25519_sig, pub) for r in recs])
            carts, row["load_h2d"] = timed(lambda: [KVCartridge.load_safetensors(r.artifact_path, device="cuda")
                                                    for r in recs])
            rt.dismount()
            rt.mount_multiple(carts)
            enc = tok(tok.apply_chat_template(msgs, tokenize=False), return_tensors="pt").to("cuda")
            close = tok(get_generation_close_text(tok), return_tensors="pt", add_special_tokens=False).to("cuda")
            out, row["prefix_fwd"] = timed(lambda: model(**enc, use_cache=True))
            n = enc.input_ids.shape[1]
            cache, row["splice"] = timed(lambda: rt.splice_kv(out.past_key_values, n))
            start = n + sum(c.metadata.virtual_token_length for c in carts)
            _, row["close_fwd"] = timed(lambda: model(
                input_ids=close.input_ids, past_key_values=cache, use_cache=True,
                position_ids=torch.arange(start, start + close.input_ids.shape[1], device="cuda").unsqueeze(0),
                attention_mask=torch.ones((1, start + close.input_ids.shape[1]), device="cuda")))
            text = tok(tok.apply_chat_template(inject_rules(msgs, rules), tokenize=False, add_generation_prompt=True),
                       return_tensors="pt").to("cuda")
            _, row["textmode_fwd"] = timed(lambda: model(**text, use_cache=True))
            if i >= 2:
                for k, v in row.items():
                    seg[k].append(v)
    med = {k: statistics.median(v) for k, v in seg.items()}
    print(f"{a.scope}: {len(recs)} cartridge(s), {sum(r.seq_len for r in recs)} KV tokens, {len(rules)} rules, "
          f"A1 prompt {text.input_ids.shape[1]} tokens")
    print("| segment | median ms |\n|---|---|")
    for k, v in med.items():
        print(f"| {k} | {v:.2f} |")
    hot = med["db_lookup"] + med["hash"] + med["prefix_fwd"] + med["splice"] + med["close_fwd"]
    print(f"| cached A2 first token (db+hash+prefix+splice+close) | {hot:.2f} |")
    print(f"| uncached A2 adds sig+load_h2d | {med['sig'] + med['load_h2d']:.2f} |")


if __name__ == "__main__":
    main()
