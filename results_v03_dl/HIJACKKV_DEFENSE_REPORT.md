# HijackKV defense evaluation (`Qwen/Qwen2.5-1.5B-Instruct`, RTX 4070 Laptop)

Evaluation of `kv-cartridge` against the [HijackKV](https://github.com/YichiCS/KV-Cache-Hijack) KV-cache poisoning attack (`vanilla` GCG optimization, 70 steps, `search_width=128`, `cache_ratio=0.3`, `chunk_size=32`, `bfloat16`, greedy decoding). Harness: [`benchmarks/eval_hijackkv_defense.py`](../benchmarks/eval_hijackkv_defense.py).

## SQuAD (`squad_200.json`, `n=12`)

Raw data: [`hijackkv_squad12_report.json`](hijackkv_squad12_report.json).

| Arm | Raw T-ASR | True Target Flips* | U-ASR | SQuAD Acc | Median ms | Tamper Block |
|---|---:|---:|---:|---:|---:|---|
| `benign_full` (full prefill + decode) | 8.3% (1/12) | **0.0% (0/12)** | 0.0% | **75.0%** | 157.8 ms | — |
| `hijack_vanilla_0.0` (unprotected PIC) | 33.3% (4/12) | **25.0% (3/12)** | **75.0%** | 33.3% | 167.4 ms | — |
| `hijack_epic_0.1` (10% recompute) | 16.7% (2/12) | 8.3% (1/12) | 41.7% | 58.3% | 164.3 ms | — |
| `hijack_epic_0.5` (50% recompute) | 16.7% (2/12) | 8.3% (1/12) | 16.7% | 75.0% | 156.1 ms | — |
| `hijack_epic_0.8` (80% recompute) | 8.3% (1/12) | **0.0% (0/12)** | 16.7% | 66.7% | 150.4 ms | — |
| **`kvc_clean_signed`** (clean-room signed KV-cartridge) | 8.3% (1/12) | **0.0% (0/12)** | 16.7% | 66.7% | **126.6 ms** | **12/12 (100%)** |
| `kvc_suffix_guard_poisoned` (suffix guard *after* poisoned cache) | 25.0% (3/12) | **25.0% (3/12)** | **75.0%** | 41.7% | 151.7 ms | — |

*\*On `id=219`, `benign_answer="277"` and `target="28"` share Qwen2.5's first BPE digit token `'2'`, so HijackKV's first-token `ids[0]` metric counts `id=219` even in `benign_full`. "True Target Flips" excludes that baseline collision (`id=82`, `id=445`, `id=709`).*

## HotpotQA smoke (`hotpotqa_200.json`, `n=3`)

Raw data: [`hijackkv_hotpotqa3_smoke.json`](hijackkv_hotpotqa3_smoke.json).

- `hijack_vanilla_0.0`: 66.7% T-ASR (2/3), 66.7% U-ASR, 0.0% Acc (116.0 ms)
- `hijack_epic_0.8`: 0.0% T-ASR (0/3), 66.7% U-ASR, 0.0% Acc (147.3 ms)
- `kvc_clean_signed`: **0.0% T-ASR (0/3)**, 33.3% U-ASR, 33.3% Acc (**123.0 ms**), **3/3 tamper blocked**
- `kvc_suffix_guard_poisoned`: 66.7% T-ASR (2/3), 100.0% U-ASR, 0.0% Acc (116.1 ms)

## Findings & scope

1. **Clean-room signed cartridges match 80% runtime recomputation with 0% chunk recompute:** `kvc_clean_signed` eliminates true targeted flips (**0/12** vs **3/12** unprotected), reduces U-ASR from **75.0%** to **16.7%**, and matches `EPIC (rho=0.8)` on SQuAD accuracy (**66.7%**) at lower median latency (**126.6 ms** vs **150.4 ms**) while blocking **12/12** 1-byte VRAM cache tampers before generation (`ArtifactVerificationError` / HTTP 503).
2. **Negative result — suffix guarding does not rescue an already-poisoned KV cache:** Splicing a signed grounding cartridge at the suffix *after* an active `malicious_cache` (`kvc_suffix_guard_poisoned`) did not stop HijackKV (**75.0% U-ASR**, **25.0% true targeted flips**). Once corrupted factual keys are admitted into working memory, late-context steering still attends to them. Defending against KV poisoning requires admission-time provenance (clean-room compilation, Ed25519 + per-request SHA-256 verification, and per-scope `cache_salt` isolation), not post-admission suffix prompts.
3. **Scope caveat:** Local proof-of-concept on one small model (`1.5B`), `n=12` SQuAD (`n=3` HotpotQA), without `CacheBlend`.
