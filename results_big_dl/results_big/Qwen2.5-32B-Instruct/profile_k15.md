domain:eval-k15: 1 cartridge(s), 131 KV tokens, 15 rules, A1 prompt 177 tokens
| segment | median ms |
|---|---|
| db_lookup | 0.13 |
| hash | 25.14 |
| sig | 0.14 |
| load_h2d | 37.93 |
| prefix_fwd | 34.36 |
| splice | 11.35 |
| close_fwd | 33.63 |
| textmode_fwd | 39.64 |
| cached A2 first token (db+hash+prefix+splice+close) | 104.60 |
| uncached A2 adds sig+load_h2d | 38.07 |
