domain:eval-k15: 1 cartridge(s), 131 KV tokens, 15 rules, A1 prompt 177 tokens
| segment | median ms |
|---|---|
| db_lookup | 0.11 |
| hash | 18.61 |
| sig | 0.12 |
| load_h2d | 27.50 |
| prefix_fwd | 22.85 |
| splice | 8.57 |
| close_fwd | 24.84 |
| textmode_fwd | 23.01 |
| cached A2 first token (db+hash+prefix+splice+close) | 74.98 |
| uncached A2 adds sig+load_h2d | 27.62 |
