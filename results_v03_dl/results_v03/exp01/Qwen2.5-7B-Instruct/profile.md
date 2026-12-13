domain:x01-k15: 1 cartridge(s), 131 KV tokens, 15 rules; prompt tokens text 177 vs cartridge 41; NVIDIA H100 80GB HBM3
| arm | segment | median ms | p95 ms |
|---|---|---|---|
| text | pass_1_ms | 13.65 | 13.70 |
| text | total_ttft_ms | 13.65 | 13.70 |
| suffix | pass_1_ms | 13.58 | 13.70 |
| suffix | rope_splice_ms | 5.06 | 5.46 |
| suffix | pass_2_ms | 15.01 | 20.68 |
| suffix | total_ttft_ms | 33.62 | 43.85 |
| prefix0 | cache_ms | 0.96 | 1.00 |
| prefix0 | pass_1_ms | 14.85 | 15.09 |
| prefix0 | total_ttft_ms | 15.81 | 16.18 |
| prefix | cache_ms | 0.97 | 0.98 |
| prefix | pass_1_ms | 14.73 | 14.97 |
| prefix | total_ttft_ms | 15.69 | 15.93 |
| one_off | hash_ms | 5.46 | 5.51 |
| one_off | sig_ms | 0.13 | 0.13 |
| one_off | load_h2d_ms | 8.74 | 8.80 |
