[transformers] `past_key_values`/`cache_params` are deprecated. Use `cache` instead.
/home/wgetts/exp7-env/lib/python3.11/site-packages/torch/nn/modules/module.py:1790: FutureWarning: `past_key_values` is deprecated and will be removed in version 5.40.0 for `Qwen2ForCausalLM.forward`. Use `cache` instead.
  return forward_call(*args, **kwargs)
K15: text 22.2 ms (179 tok) | suffix 56.1 | prefix 26.0 ms (25 tok + 133 KV) | compile 232 ms
K40: text 32.5 ms (446 tok) | suffix 56.6 | prefix 26.3 ms (25 tok + 375 KV) | compile 72 ms
K100: text 67.7 ms (1131 tok) | suffix 56.4 | prefix 26.1 ms (25 tok + 1000 KV) | compile 115 ms
MCP4k: text 229.0 ms (4046 tok) | suffix 66.9 | prefix 33.3 ms (25 tok + 4021 KV) | compile 273 ms

## Crossover sweep: Qwen/Qwen2.5-14B-Instruct on NVIDIA H100 80GB HBM3 (median / p95 ms)

| condition | text prompt tokens | text TTFT | suffix TTFT | prefix TTFT | prefix vs text |
|---|---|---|---|---|---|
| K15 | 179 | 22.2 / 22.4 | 56.1 / 56.4 | 26.0 / 26.2 | 0.86x |
| K40 | 446 | 32.5 / 32.6 | 56.6 / 57.9 | 26.3 / 33.2 | 1.24x |
| K100 | 1131 | 67.7 / 68.1 | 56.4 / 57.0 | 26.1 / 26.4 | 2.59x |
| MCP4k | 4046 | 229.0 / 230.0 | 66.9 / 69.6 | 33.3 / 33.7 | 6.88x |
