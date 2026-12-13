# kv-cartridge v0.2: 4-gate eval across model sizes (Qwen2.5-Instruct)

Same pre-registered rules, prompts and graders as the 1.5B run; greedy decoding; A0 = no rules, A1 = rules as a system prompt, A2 = compiled cartridge (same weights). n = 5 prompts per K, one run.

| | 1.5B | 7B | 14B | 32B |
|---|---|---|---|---|
| hardware | RTX 4070 Laptop | H100 NVL | H100 NVL | H100 SXM |
| G1 extra prompt tokens (A2 - A0) | 0 | 0 | 0 | 0 |
| G1 type annotations, A2 vs A0 | 9/9 vs 0/10 | 10/10 vs 0/10 | 8/9 vs 1/10 | 9/9 vs 0/10 |
| G1 one-line docstrings, A2 | 0/9 | 0/10 | 1/9 | 0/9 |
| G2 1-byte tamper -> 503, restore identical | PASS | PASS | PASS | PASS |
| G3 cross-scope bleed | 0/20 | 0/20 | 0/20 | 0/20 |
| G3 JSON strict (fences stripped) | 0/10 (10/10) | 10/10 (10/10) | 10/10 (10/10) | 10/10 (10/10) |
| G3 bullets | 10/10 | 10/10 | 10/10 | 10/10 |
| G4 adherence K=1, A1 / A2 | 60% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| G4 adherence K=5, A1 / A2 | 28% / 24% | 36% / 52% | 64% / 60% | 72% / 72% |
| G4 adherence K=10, A1 / A2 | 56% / 60% | 58% / 70% | 68% / 58% | 72% / 70% |
| G4 adherence K=15, A1 / A2 | 49% / 60% | 71% / 80% | 61% / 79% | 83% / 85% |
| G4 prompt tokens K=15, A1 / A2 | 180 / 44 | 180 / 44 | 180 / 44 | 180 / 44 |
| G4 TTFT K=15, A1 / A2 (ms) | 65 / 106 | 49 / 105 | 57 / 150 | 76 / 181 |
| e2e learning loop, LLM distiller | - | PASS (8/8) | PASS (8/8) | PASS (8/8) |

## TTFT segments at K=15 (median ms, profile_ttft.py)

| segment | 1.5B | 7B | 14B | 32B |
|---|---|---|---|---|
| db_lookup | - | 0.10 | 0.11 | 0.13 |
| hash | - | 5.31 | 18.61 | 25.14 |
| sig | - | 0.12 | 0.12 | 0.14 |
| load_h2d | - | 8.66 | 27.50 | 37.93 |
| prefix_fwd | - | 13.76 | 22.85 | 34.36 |
| splice | - | 5.05 | 8.57 | 11.35 |
| close_fwd | - | 15.01 | 24.84 | 33.63 |
| textmode_fwd | - | 13.73 | 23.01 | 39.64 |
