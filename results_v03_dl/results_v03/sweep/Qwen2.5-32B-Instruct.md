[transformers] `past_key_values`/`cache_params` are deprecated. Use `cache` instead.
/home/wgetts/exp7-env/lib/python3.11/site-packages/torch/nn/modules/module.py:1790: FutureWarning: `past_key_values` is deprecated and will be removed in version 5.40.0 for `Qwen2ForCausalLM.forward`. Use `cache` instead.
  return forward_call(*args, **kwargs)
K15: text 39.7 ms (179 tok) | suffix 78.8 | prefix 36.7 ms (25 tok + 133 KV) | compile 2351 ms
K40: text 61.6 ms (446 tok) | suffix 80.2 | prefix 37.6 ms (25 tok + 375 KV) | compile 111 ms
K100: text 137.5 ms (1131 tok) | suffix 84.4 | prefix 41.2 ms (25 tok + 1000 KV) | compile 173 ms
MCP4k: text 466.4 ms (4046 tok) | suffix 101.2 | prefix 52.7 ms (25 tok + 4021 KV) | compile 511 ms

## Crossover sweep: Qwen/Qwen2.5-32B-Instruct on NVIDIA H100 80GB HBM3 (median / p95 ms)

| condition | text prompt tokens | text TTFT | suffix TTFT | prefix TTFT | prefix vs text |
|---|---|---|---|---|---|
| K15 | 179 | 39.7 / 39.7 | 78.8 / 87.6 | 36.7 / 36.9 | 1.08x |
| K40 | 446 | 61.6 / 61.9 | 80.2 / 84.5 | 37.6 / 37.7 | 1.64x |
| K100 | 1131 | 137.5 / 138.9 | 84.4 / 85.5 | 41.2 / 41.4 | 3.33x |
| MCP4k | 4046 | 466.4 / 469.7 | 101.2 / 102.8 | 52.7 / 52.9 | 8.85x |
