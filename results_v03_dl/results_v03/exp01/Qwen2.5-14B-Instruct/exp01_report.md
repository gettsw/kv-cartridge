# EXP-v0.3-01 prefix vs suffix layout (64c5e937)

K=15 rules, N=25 prompts per arm, greedy. Adherence = fraction of the 15 rules satisfied per response (AST graders from eval_operator_runtime.py).

| Arm | Adherence (mean) | Strict JSON | JSON fences stripped | Bullets | Cross-scope bleed | HTTP |
|---|---|---|---|---|---|---|
| text | 66.4% | 10/10 | 10/10 | 10/10 | 0/20 | [200] |
| suffix | 74.1% | 10/10 | 10/10 | 10/10 | 0/20 | [200] |
| prefix | 73.6% | 10/10 | 10/10 | 10/10 | 0/20 | [200] |
| prefix0 | 0.0% | 0/10 | 0/10 | 2/10 | 0/20 | [200] |

- prefix - suffix:  -0.5 pp (95% CI -2.7 to +1.6)
- prefix - text:    +7.2 pp (95% CI -2.9 to +18.4)
- suffix - text:    +7.7 pp (95% CI -2.7 to +19.5)
- prefix0 - suffix: -74.1 pp (95% CI -78.7 to -66.9)

## Latency at K=15 (profile_ttft.py, ms, tamper check excluded)

| Arm | pass_1 | rope_splice | pass_2 | total_ttft (median) | total_ttft (p95) |
|---|---|---|---|---|---|
| text | 23.44 | 0 | 0 | 23.44 | 24.18 |
| suffix | 23.07 | 8.62 | 24.94 | 56.66 | 57.79 |
| prefix | 24.76 | 0 | 0 | 26.40 | 26.53 |
| prefix0 | 24.90 | 0 | 0 | 26.53 | 26.66 |

## Decision gate (this model)

- prefix within 3 pp of suffix: True (-0.5 pp)
- prefix beats text mode on adherence: True (+7.2 pp)
- prefix TTFT <= text TTFT: False
- prefix more than 5 pp below suffix: False
- **INCONCLUSIVE for this model (between the two gates, or latency not measured)** (the ship decision needs this on both 7B and 14B)
