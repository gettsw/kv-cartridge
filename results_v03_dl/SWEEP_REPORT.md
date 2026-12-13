# EXP-v0.3-01b crossover sweep: text vs suffix vs prefix (system slot), H100 SXM, median ms

Latency only (K40/K100/MCP4k are padded with synthetic rules / tool schemas). Tamper check excluded.

| model | condition | text prompt tokens | text | suffix (v0.2) | prefix (v0.3) | prefix speed-up vs text |
|---|---|---|---|---|---|---|
| 7B | K15 | 179 | 13.5 | 33.6 | 15.4 | 0.87x |
| 7B | K40 | 446 | 16.4 | 33.7 | 15.6 | 1.05x |
| 7B | K100 | 1131 | 32.1 | 33.7 | 15.7 | 2.04x |
| 7B | MCP4k | 4046 | 112.8 | 34.6 | 16.9 | 6.67x |
| 14B | K15 | 179 | 22.2 | 56.1 | 26.0 | 0.86x |
| 14B | K40 | 446 | 32.5 | 56.6 | 26.3 | 1.24x |
| 14B | K100 | 1131 | 67.7 | 56.4 | 26.1 | 2.59x |
| 14B | MCP4k | 4046 | 229.0 | 66.9 | 33.3 | 6.88x |
| 32B | K15 | 179 | 39.7 | 78.8 | 36.7 | 1.08x |
| 32B | K40 | 446 | 61.6 | 80.2 | 37.6 | 1.64x |
| 32B | K100 | 1131 | 137.5 | 84.4 | 41.2 | 3.33x |
| 32B | MCP4k | 4046 | 466.4 | 101.2 | 52.7 | 8.85x |
