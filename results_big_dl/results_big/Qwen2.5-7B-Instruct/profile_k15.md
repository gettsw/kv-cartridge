domain:eval-k15: 1 cartridge(s), 131 KV tokens, 15 rules, A1 prompt 177 tokens
| segment | median ms |
|---|---|
| db_lookup | 0.10 |
| hash | 5.31 |
| sig | 0.12 |
| load_h2d | 8.66 |
| prefix_fwd | 13.76 |
| splice | 5.05 |
| close_fwd | 15.01 |
| textmode_fwd | 13.73 |
| cached A2 first token (db+hash+prefix+splice+close) | 39.23 |
| uncached A2 adds sig+load_h2d | 8.78 |
