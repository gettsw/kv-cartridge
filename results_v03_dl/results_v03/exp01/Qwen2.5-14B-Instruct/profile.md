domain:x01-k15: 1 cartridge(s), 131 KV tokens, 15 rules; prompt tokens text 177 vs cartridge 41; NVIDIA H100 80GB HBM3
| arm | segment | median ms | p95 ms |
|---|---|---|---|
| text | pass_1_ms | 23.44 | 24.18 |
| text | total_ttft_ms | 23.44 | 24.18 |
| suffix | pass_1_ms | 23.07 | 23.20 |
| suffix | rope_splice_ms | 8.62 | 8.95 |
| suffix | pass_2_ms | 24.94 | 25.96 |
| suffix | total_ttft_ms | 56.66 | 57.79 |
| prefix0 | cache_ms | 1.63 | 1.65 |
| prefix0 | pass_1_ms | 24.90 | 25.03 |
| prefix0 | total_ttft_ms | 26.53 | 26.66 |
| prefix | cache_ms | 1.64 | 1.65 |
| prefix | pass_1_ms | 24.76 | 24.88 |
| prefix | total_ttft_ms | 26.40 | 26.53 |
| one_off | hash_ms | 19.28 | 20.30 |
| one_off | sig_ms | 0.14 | 0.15 |
| one_off | load_h2d_ms | 28.20 | 33.84 |
