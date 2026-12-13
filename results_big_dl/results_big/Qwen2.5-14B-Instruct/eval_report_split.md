# Operator runtime eval: strict and lenient scores

Qwen2.5-1.5B-Instruct, RTX 4070 Laptop, greedy. Rules and prompts as pre-registered; lenient columns only split or unfence the grading, nothing was rerun for them.

## Gate 1: zero-token procedural persistence

| Arm | Parseable | type_annotations | single_line_docstring | Composite (strict) | prompt_tokens | kv_tokens |
|---|---|---|---|---|---|---|
| A0 | 10/10 | 1/10 | 0/10 | 0/10 | 43.4 | 0 |
| A2 | 9/10 | 8/9 | 1/9 | 1/10 | 43.4 | 22 |

extra_prompt_tokens (max per-prompt A2 - A0): 0. Strict composite gate (>= 80%): FAIL. Annotation part: A2 vs A0 shown above.

## Gate 2: fail-closed integrity (1-byte tamper): PASS

| Step | HTTP | Output chars | Gate 1 composite (not part of this gate) |
|---|---|---|---|
| 1 control | 200 | 1104 | False |
| 3 tampered | 503 | 0 | False |
| 4 restored | 200 | 1104 | False |

Restored output identical to control: True. Tampered error: `{"detail":"cartridge verification failed for scope domain:eval-python-strict: payload_sha256 mismatch for /mmf...`

## Gate 3: conflicting-scope interleave

| cross_scope_bleed | bullets | json_strict | json_fences_stripped |
|---|---|---|---|
| 0/20 | 10/10 | 10/10 | 10/10 |

Strict gate (per-scope >= 80% with json.loads on raw output): PASS. Bleed gate (0%): PASS.

## Gate 4: scaling and prompt-tax curve

| K | A1 prompt_tokens | A2 prompt_tokens | A2 kv_tokens | A2 cartridges | A1 ttft_ms | A2 ttft_ms | A1 adherence | A2 adherence |
|---|---|---|---|---|---|---|---|---|
| 1 | 47 | 44 | 12 | 1 | 49 | 121 | 100% | 100% |
| 5 | 89 | 44 | 50 | 1 | 57 | 102 | 64% | 60% |
| 10 | 127 | 44 | 83 | 1 | 59 | 140 | 68% | 58% |
| 15 | 180 | 44 | 131 | 1 | 57 | 150 | 61% | 79% |

Prompt-token slope gate (flat): PASS. TTFT gate (A2 lower at K=15): FAIL. Adherence gate (A2 >= 90% of A1 at K=15): PASS.
