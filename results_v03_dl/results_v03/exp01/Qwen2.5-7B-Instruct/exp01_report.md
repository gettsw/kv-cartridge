# EXP-v0.3-01 prefix vs suffix layout (63c0a722)

K=15 rules, N=25 prompts per arm, greedy. Adherence = fraction of the 15 rules satisfied per response (AST graders from eval_operator_runtime.py).

| Arm | Adherence (mean) | Strict JSON | JSON fences stripped | Bullets | Cross-scope bleed | HTTP |
|---|---|---|---|---|---|---|
| text | 66.1% | 10/10 | 10/10 | 10/10 | 0/20 | [200] |
| suffix | 73.6% | 10/10 | 10/10 | 10/10 | 0/20 | [200] |
| prefix | 70.9% | 10/10 | 10/10 | 10/10 | 0/20 | [200] |
| prefix0 | 70.9% | 0/10 | 2/10 | 10/10 | 0/20 | [200] |

- prefix - suffix:  -2.7 pp (95% CI -10.7 to +5.1)
- prefix - text:    +4.8 pp (95% CI -3.5 to +12.8)
- suffix - text:    +7.5 pp (95% CI +0.5 to +14.7)
- prefix0 - suffix: -2.7 pp (95% CI -13.9 to +7.7)

## Latency at K=15 (profile_ttft.py, ms, tamper check excluded)

| Arm | pass_1 | rope_splice | pass_2 | total_ttft (median) | total_ttft (p95) |
|---|---|---|---|---|---|
| text | 13.65 | 0 | 0 | 13.65 | 13.70 |
| suffix | 13.58 | 5.06 | 15.01 | 33.62 | 43.85 |
| prefix | 14.73 | 0 | 0 | 15.69 | 15.93 |
| prefix0 | 14.85 | 0 | 0 | 15.81 | 16.18 |

## Decision gate (this model)

- prefix within 3 pp of suffix: True (-2.7 pp)
- prefix beats text mode on adherence: True (+4.8 pp)
- prefix TTFT <= text TTFT: False
- prefix more than 5 pp below suffix: False
- **INCONCLUSIVE for this model (between the two gates, or latency not measured)** (the ship decision needs this on both 7B and 14B)
