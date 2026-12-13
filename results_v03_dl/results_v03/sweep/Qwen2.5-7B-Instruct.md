[transformers] `past_key_values`/`cache_params` are deprecated. Use `cache` instead.
/home/wgetts/exp7-env/lib/python3.11/site-packages/torch/nn/modules/module.py:1790: FutureWarning: `past_key_values` is deprecated and will be removed in version 5.40.0 for `Qwen2ForCausalLM.forward`. Use `cache` instead.
  return forward_call(*args, **kwargs)
K15: text 13.5 ms (179 tok) | suffix 33.6 | prefix 15.4 ms (25 tok + 133 KV) | compile 228 ms
K40: text 16.4 ms (446 tok) | suffix 33.7 | prefix 15.6 ms (25 tok + 375 KV) | compile 57 ms
K100: text 32.1 ms (1131 tok) | suffix 33.7 | prefix 15.7 ms (25 tok + 1000 KV) | compile 72 ms
MCP4k: text 112.8 ms (4046 tok) | suffix 34.6 | prefix 16.9 ms (25 tok + 4021 KV) | compile 161 ms

## Crossover sweep: Qwen/Qwen2.5-7B-Instruct on NVIDIA H100 80GB HBM3 (median / p95 ms)

| condition | text prompt tokens | text TTFT | suffix TTFT | prefix TTFT | prefix vs text |
|---|---|---|---|---|---|
| K15 | 179 | 13.5 / 13.6 | 33.6 / 34.0 | 15.4 / 15.6 | 0.87x |
| K40 | 446 | 16.4 / 19.0 | 33.7 / 34.3 | 15.6 / 15.7 | 1.05x |
| K100 | 1131 | 32.1 / 32.2 | 33.7 / 34.8 | 15.7 / 16.1 | 2.04x |
| MCP4k | 4046 | 112.8 / 113.3 | 34.6 / 41.5 | 16.9 / 18.0 | 6.67x |
