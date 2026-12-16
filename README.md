# KV-Cartridge

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-brightgreen.svg)]()
[![Release](https://img.shields.io/badge/release-v0.2.1-informational.svg)](https://github.com/gettsw/kv-cartridge/releases)
[![Docker build](https://github.com/gettsw/kv-cartridge/actions/workflows/docker-build.yml/badge.svg)](https://github.com/gettsw/kv-cartridge/actions/workflows/docker-build.yml)
[![Patent](https://img.shields.io/badge/Status-Patent%20Pending-orange.svg)](#license-and-patent-status)

**Standing instructions as compiled, signed KV-cache cartridges instead of system-prompt text.**

Agents re-send the same "always do X, never do Y" block on every request. KV-Cartridge compiles those rules once into precomputed key/value tensors (signed `.safetensors` files) and splices them into the model's KV cache at request time, so a rule costs **zero prompt tokens**.

v0.2 adds an **operator proxy**: an OpenAI-compatible server that learns rules from your chats, lets you approve them, compiles each project's rules into one Ed25519-signed cartridge, and refuses to serve a cartridge that has been modified on disk.

v0.3 switches the default layout to a one-pass system-slot **`prefix`** (matching `suffix` adherence at ~2.1x lower TTFT, reaching up to **8.85x** faster TTFT than text prefill at 4,046 tokens on 32B), adds microsecond `stat_inotify+ctime` per-request tamper detection, benchmarks cache-poisoning resilience against [HijackKV](https://github.com/YichiCS/KV-Cache-Hijack), and introduces the `BackendAdapter` / SGLang `HiCacheStorage` integration path.

> Needs direct access to the model's KV cache: self-hosted open-weight models (PyTorch / Hugging Face today). It cannot work through closed APIs such as `api.openai.com` or `api.anthropic.com`.

---

## v0.2 results at a glance

Pre-registered 4-gate eval, **Qwen2.5-1.5B-Instruct on an RTX 4070 Laptop GPU**, greedy decoding. A0 = no rules, A1 = rules as a system prompt, A2 = compiled cartridge; A1 and A2 use the same weights. Full report: [`kvop_eval3/eval_report_split.md`](kvop_eval3/eval_report_split.md).

| Gate | What it tests | Result |
|---|---|---|
| 1. Persistence | Rule taught over 3 turns, then 10 fresh prompts with no system prompt | **0 extra prompt tokens**; type annotations **9/9 (A2) vs 0/10 (A0)**. One-line docstrings 0/9, so the strict composite fails |
| 2. Tamper | Flip 1 byte of the active cartridge while it is cached in VRAM | **HTTP 503, 0 tokens generated**; restore → 200 with byte-identical output |
| 3. Scope isolation | JSON-only and bullets-only scopes interleaved on one model | **0/20 cross-scope bleed**; bullets 10/10; JSON 10/10 after stripping code fences (0/10 strict) |
| 4. Scaling | 1 → 15 rules, A1 vs A2 | Prompt tokens **flat at 44** (A1: 47 → 180); adherence at K=15 **60% vs 49%**; **time to first token is slower** (see below) |

| K rules | A1 prompt tokens | A2 prompt tokens | A2 KV tokens | A1 TTFT | A2 TTFT | A1 adherence | A2 adherence |
|---|---|---|---|---|---|---|---|
| 1 | 47 | 44 | 12 | 64 ms | 87 ms | 60% | 100% |
| 5 | 89 | 44 | 50 | 55 ms | 98 ms | 28% | 24% |
| 10 | 127 | 44 | 83 | 52 ms | 92 ms | 56% | 60% |
| 15 | 180 | 44 | 131 | 65 ms | 106 ms | 49% | 60% |

**Where it loses (v0.2 suffix layout).** At small rule counts a suffix-mounted cartridge is ~40 ms slower to the first token. The cache is not the cause (a cached cartridge costs a 3 ms file re-hash and no load). The suffix splice needs **two forward passes** (the prompt, then the closing tokens after the cartridge), and a 1.5B forward pass in eager Hugging Face is launch-bound at ~40 ms whether the prompt is 44 or 177 tokens. v0.3 addresses this with the one-pass `prefix` layout below. Adherence uses n = 5 prompts per K from one run, so treat it as noisy.

---

## v0.3 experiments: one-pass prefix layout, 4k crossover & integrity

### Cross-model 4-gate check (1.5B–32B)

Re-running the v0.2 4-gate eval on **Qwen2.5-7B / 14B (H100 NVL)** and **32B (H100 SXM)** ([`results_big_dl/CROSS_MODEL_REPORT.md`](results_big_dl/CROSS_MODEL_REPORT.md)): **0/20** cross-scope bleed, **10/10** strict JSON and bullets, **PASS** on 1-byte tamper → HTTP 503, and **8/8** end-to-end LLM distiller passes across all three larger sizes. At `K=15` rules, compiled cartridges matched or exceeded text-prompt adherence (**80% vs 71%** at 7B, **79% vs 61%** at 14B, **85% vs 83%** at 32B).

### Prefix vs. suffix layout & attention sink (`EXP-v0.3-01`)

Placing the cartridge in the system-message slot *after* the cached `<|im_start|>system\n` head tokens (`prefix`, now the v0.3 default) eliminates the second forward pass while preserving adherence (`K=15` rules, `N=25` prompts/arm, H100 SXM). An ablation placing the cartridge raw at position 0 with no attention-sink token (`prefix0`) collapsed on `14B`:

| Model | Arm | Adherence (mean) | Strict JSON | Bullets | Bleed | Median TTFT |
|---|---|---:|---|---|---|---|
| 7B | `text` | 66.1% | 10/10 | 10/10 | 0/20 | 13.65 ms |
| 7B | `suffix` (v0.2) | 73.6% | 10/10 | 10/10 | 0/20 | 33.62 ms |
| 7B | **`prefix` (v0.3)** | **70.9%** | **10/10** | **10/10** | **0/20** | **15.69 ms** |
| 7B | `prefix0` (no sink) | 70.9% | 0/10 | 10/10 | 0/20 | 15.81 ms |
| 14B | `text` | 66.4% | 10/10 | 10/10 | 0/20 | 23.44 ms |
| 14B | `suffix` (v0.2) | 74.1% | 10/10 | 10/10 | 0/20 | 56.66 ms |
| 14B | **`prefix` (v0.3)** | **73.6%** | **10/10** | **10/10** | **0/20** | **26.40 ms** |
| 14B | `prefix0` (no sink) | 0.0% | 0/10 | 2/10 | 0/20 | 26.53 ms |

Reports: [`7B exp01_report.md`](results_v03_dl/results_v03/exp01/Qwen2.5-7B-Instruct/exp01_report.md), [`14B exp01_report.md`](results_v03_dl/results_v03/exp01/Qwen2.5-14B-Instruct/exp01_report.md).

### 4k-token crossover sweep (`EXP-v0.3-01b`)

Latency-only sweep on **H100 SXM** (median ms, tamper check excluded) scaling from `K15` (179 tokens) to `MCP4k` (4,046 tokens of synthetic MCP tool schemas). Full report: [`results_v03_dl/SWEEP_REPORT.md`](results_v03_dl/SWEEP_REPORT.md).

| Model | Condition | Text tokens | Text TTFT | Suffix TTFT | Prefix TTFT | Prefix vs Text |
|---|---|---:|---:|---:|---:|---:|
| 7B | `K15` | 179 | 13.5 ms | 33.6 ms | 15.4 ms | 0.87x |
| 7B | `K40` | 446 | 16.4 ms | 33.7 ms | 15.6 ms | 1.05x |
| 7B | `K100` | 1,131 | 32.1 ms | 33.7 ms | 15.7 ms | 2.04x |
| 7B | `MCP4k` | 4,046 | 112.8 ms | 34.6 ms | **16.9 ms** | **6.67x** |
| 14B | `K15` | 179 | 22.2 ms | 56.1 ms | 26.0 ms | 0.86x |
| 14B | `K40` | 446 | 32.5 ms | 56.6 ms | 26.3 ms | 1.24x |
| 14B | `K100` | 1,131 | 67.7 ms | 56.4 ms | 26.1 ms | 2.59x |
| 14B | `MCP4k` | 4,046 | 229.0 ms | 66.9 ms | **33.3 ms** | **6.88x** |
| 32B | `K15` | 179 | 39.7 ms | 78.8 ms | 36.7 ms | 1.08x |
| 32B | `K40` | 446 | 61.6 ms | 80.2 ms | 37.6 ms | 1.64x |
| 32B | `K100` | 1,131 | 137.5 ms | 84.4 ms | 41.2 ms | 3.33x |
| 32B | `MCP4k` | 4,046 | 466.4 ms | 101.2 ms | **52.7 ms** | **8.85x** |

- **Crossover:** `prefix` already beats text prefill below `K15` on `32B` and at ~`K40` (~446 tokens) on `7B`/`14B`, while keeping TTFT nearly flat out to 4k tokens.

### Fail-closed integrity overhead (`EXP-v0.3-02`)

Benchmarked per-request integrity checks across 5 injected faults (in-place flip, flip + restored `mtime` via `utime`, truncate, delete, `mmap(MAP_SHARED)` flip) plus valid atomic `os.replace` updates ([`results_big_dl/exp02_wsl.json`](results_big_dl/exp02_wsl.json)):

- `sha256` (v0.2 baseline): **3.71 / 13.14 / 17.57 ms** median (7B / 14B / 32B), catches all 5 faults.
- `blake3`: **7.70 / 8.08 / 6.45 ms** median, catches all 5 faults.
- `stat_inotify+ctime`: **~0.002 ms** (`1.7–2.0 µs`, >1,800x–9,000x faster than `sha256`), catches all 5 faults and picks up valid `os.replace` updates (`memfd` without `+ctime` missed `flip + mtime restored`).

---

## Findings with prefix caching

Moving to the system-slot `prefix` layout (`[<|im_start|>system\n] [cartridge] [chat]`) makes KV-Cartridges directly compatible with serving-engine prefix caches such as SGLang `RadixCache` / `HiCache` and vLLM Automatic Prefix Caching (APC), while highlighting four architectural differences ([`docs/v0.3-sglang-backend.md`](docs/v0.3-sglang-backend.md)):

1. **Cold-start, eviction & scale-out vs. warm resident cache:** Once a single worker's GPU prefix cache is already warm on an identical static system prompt, steady-state TTFT ties a mounted `prefix` cartridge. Signed cartridges add **persistent ahead-of-time state**—new replicas, evicted tenants, and restarted workers load verified `.safetensors` KV pages instead of re-running 4k–32k prefill warmup.
2. **Varying prefixes favor `suffix` mode:** Exact-prefix caches (`RadixCache` / APC) miss whenever conversation history or dynamic context differs *before* a shared instruction or tool-schema block. Deferred-RoPE `suffix` mounting still skips prefilling that shared block (at `MCP4k` on `32B`, `suffix` runs in **101.2 ms** vs **466.4 ms** for text prefill).
3. **Engine integration changes two v0.2 semantics:**
   - **0 prefill compute, not 0 prompt tokens:** Prefix-caching engines still tokenize the anchor text to derive page/block hashes, then skip prefill compute on a storage hit.
   - **Storage miss = recompute, not fail-closed:** A prefix-cache storage backend treats missing or rejected pages as a normal cache miss and falls back to text prefill, so fail-closed `HTTP 503` integrity verification must execute in the proxy/admission layer before forwarding.
4. **Cross-tenant prefix/PIC reuse requires admission provenance + `cache_salt`:** Sharing runtime-computed KV across tenants without per-scope salting (`cache_salt`) and verified clean-room artifacts exposes the cache to poisoning (`HijackKV` below).

---

## HijackKV cache-poisoning defense (SQuAD, n=12)

Shared position-independent KV caches (PIC) are vulnerable to cross-tenant KV-cache poisoning ([HijackKV](https://github.com/YichiCS/KV-Cache-Hijack)). We evaluated `kv-cartridge` directly against HijackKV (`vanilla` GCG, 70 steps, `search_width=128`) on **Qwen2.5-1.5B-Instruct (RTX 4070 Laptop, SQuAD `n=12`)**. Full report: [`results_v03_dl/HIJACKKV_DEFENSE_REPORT.md`](results_v03_dl/HIJACKKV_DEFENSE_REPORT.md).

| Arm | True Target Flips* | U-ASR | SQuAD Acc | Median ms | Tamper Block |
|---|---:|---:|---:|---:|---|
| `benign_full` (full prefill + decode) | **0.0%** (0/12) | 0.0% | **75.0%** | 157.8 ms | — |
| `hijack_vanilla_0.0` (unprotected PIC) | **25.0%** (3/12) | **75.0%** | 33.3% | 167.4 ms | — |
| `hijack_epic_0.1` (10% recompute) | 8.3% (1/12) | 41.7% | 58.3% | 164.3 ms | — |
| `hijack_epic_0.5` (50% recompute) | 8.3% (1/12) | 16.7% | 75.0% | 156.1 ms | — |
| `hijack_epic_0.8` (80% recompute) | **0.0%** (0/12) | 16.7% | 66.7% | 150.4 ms | — |
| **`kvc_clean_signed`** (clean-room signed cartridge) | **0.0%** (0/12) | 16.7% | 66.7% | **126.6 ms** | **12/12 (100%)** |
| `kvc_suffix_guard_poisoned` (suffix guard *after* poisoned cache) | **25.0%** (3/12) | **75.0%** | 41.7% | 151.7 ms | — |

*\*Raw `T-ASR` counts one baseline digit-prefix BPE collision (`id=219`: `"277"` vs `"28"` share first token `'2'`, giving 8.3% raw `T-ASR` even in `benign_full`); True Target Flips excludes that collision. An earlier `n=3` HotpotQA smoke test showed the same pattern (`0/3` flips and `3/3` tamper block for `kvc_clean_signed`, `2/3` flips for `hijack_vanilla_0.0` and `kvc_suffix_guard_poisoned`).*

- **Clean-room signed cartridges match 80% runtime recomputation with 0% chunk recompute:** Compiling shared chunks once under a fixed neutral prefix with Ed25519 + per-request SHA-256 verification eliminates targeted flips (**0/12**), matches `EPIC (rho=0.8)` on U-ASR (**16.7%**) and accuracy (**66.7%**) at lower median latency (**126.6 ms** vs **150.4 ms**), and blocks **12/12** 1-byte VRAM tampers before token generation.
- **Negative result — late suffix guards do not rescue poisoned KV:** Splicing a signed grounding cartridge at the suffix *after* an already-poisoned `malicious_cache` (`kvc_suffix_guard_poisoned`) fails to stop HijackKV (**75.0% U-ASR**, **25.0% true flips**). Once corrupted factual keys enter working memory, late-context steering still attends to them; KV poisoning must be blocked at cache admission (clean-room provenance, signing, and per-scope `cache_salt` isolation).
- **Scope caveat:** Local proof-of-concept on one 1.5B model (`n=12` SQuAD, `n=3` HotpotQA), without `CacheBlend`.

---

## Quickstart: the operator proxy

### Docker (NVIDIA GPU)

```bash
git clone https://github.com/gettsw/kv-cartridge.git && cd kv-cartridge
docker compose up --build          # needs the NVIDIA Container Toolkit
curl http://127.0.0.1:8000/v1/models
```

Verified on an RTX 4070 under WSL2 with [`benchmarks/docker_gpu_smoke.sh`](benchmarks/docker_gpu_smoke.sh): CUDA in the container, teach → consolidate → approve → signed cartridge, chat through it, 1-byte tamper on the volume → 503, restore → 200.

### From source

```bash
pip install -e ".[proxy]"
python -m kv_cartridge.proxy --data-dir ./kvop --local-model Qwen/Qwen2.5-1.5B-Instruct \
    --consolidation-mode idle --promotion-mode manual
```

### Use it

Point any OpenAI client at `http://127.0.0.1:8000/v1` and choose a project with the `X-KV-Scope` header (`global`, `project:<name>` or `domain:<name>`):

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'content-type: application/json' \
  -H 'X-KV-Scope: project:myapp' \
  -d '{"model": "cartridge:Qwen2.5-1.5B-Instruct",
       "messages": [{"role": "user", "content": "From now on, always use type hints. Write a slugify function."}]}'
```

- `model: "cartridge:<name>"` runs the local model with the scope's cartridges spliced in.
- Any other model name is forwarded to `--upstream` (for example Ollama) with the same rules injected as a system message, so you can compare both modes on the same scope.

### Review what it learned

```bash
curl -X POST http://127.0.0.1:8000/v1/operator/consolidate \
  -H 'content-type: application/json' -d '{"scope": "project:myapp"}'                         # or wait for idle
curl "http://127.0.0.1:8000/v1/operator/staging?scope=project:myapp"                         # staged rules
curl -X POST http://127.0.0.1:8000/v1/operator/staging/<rule_id>/approve                     # compile + compact
curl -X POST http://127.0.0.1:8000/v1/operator/staging/<rule_id>/reject
curl "http://127.0.0.1:8000/v1/operator/cartridges?scope=project:myapp"                      # active + archived
```

[`examples/07_terminal_chat.py`](examples/07_terminal_chat.py) is a small terminal chat client for the proxy.

---

## How it works

```text
chat request ──► proxy ──► verify + splice the scope's cartridge ──► generate
                   │
                   └─► (after the reply) log the turn to L3            no learning on the hot path

consolidation (idle timer or POST /v1/operator/consolidate)
  L3 turns ──► distiller (local LLM, one turn at a time; or keyword rules) ──► L1 staged rules
  L1 ──► approve (or --promotion-mode auto) ──► admission: duplicate, conflict and injection checks
     ──► compile ──► compact the scope into ONE Ed25519-signed cartridge ──► L2 active
```

- **One cartridge per scope.** Promoted rules are merged into one cartridge per scope, so a request splices one cartridge no matter how many rules the scope has. Superseded cartridges are archived, not deleted.
- **Fail-closed integrity.** On every request the proxy re-hashes the cartridge file on disk (SHA-256 of the whole file, never mtime/size) and compares it with the signed manifest before using the copy cached in VRAM. Any mismatch evicts the cache entry and returns HTTP 503 before a token is generated. A cache miss re-checks the Ed25519 signature, model geometry and tensor hash.
- **Scopes are independent.** The same rule can be learned separately in two projects; `global` cartridges apply to every scope.
- **Human in the loop by default.** `--promotion-mode manual` (the default) stages rules for approval; the distiller is a 1.5B model and will sometimes miss or invent rules.

### Proxy options

| Flag | Default | Meaning |
|---|---|---|
| `--consolidation-mode {off,manual,idle}` | `manual` | `idle` consolidates scopes that have been quiet for `--idle-timeout-sec` (default 300) with at least `--min-consolidation-turns` (default 3) new turns |
| `--promotion-mode {manual,auto}` | `manual` | `auto` promotes and compacts during consolidation |
| `--distiller-mode {llm,keyword}` | `llm` | `keyword` is a deterministic regex extractor (used by the eval and CPU tests) |
| `--vram-cache-size N` | `16` | verified cartridges kept on the GPU (LRU) |
| `--upstream URL` | none | OpenAI-compatible server for text mode, e.g. `http://localhost:11434/v1` |
| `--debug-timing` | off | adds an `X-KV-Timing` header (`db_lookup_ms`, `verify_ms`, `load_h2d_ms`, `forward_ms`) |

---

## Compile `AGENTS.md` and `SKILL.md` yourself

The compiler and runtime work without the proxy.

```bash
pip install -e .
cartridge test                                   # CPU invariance test, no GPU needed
cartridge compile-agent AGENTS.md --model Qwen/Qwen2.5-3B-Instruct --out agent.safetensors
cartridge compile-skill git_review.skill.md --model Qwen/Qwen2.5-3B-Instruct --out review.safetensors
cartridge inspect agent.safetensors              # name, type, geometry, virtual tokens, SHA-256 check
cartridge run --model Qwen/Qwen2.5-3B-Instruct --agent agent.safetensors --skill review.safetensors \
    --prompt "Review this pull request diff..."
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from kv_cartridge import CartridgeCompiler, CartridgeRuntime

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct", device_map="auto")

compiler = CartridgeCompiler(model, tokenizer)
agent = compiler.compile_agent("AGENTS.md")
review = compiler.compile_skill("skills/git_review.skill.md")
db = compiler.compile_skill("skills/db_migration.skill.md")

runtime = CartridgeRuntime(model, tokenizer)
runtime.mount_agent(agent)
runtime.mount_skill(review)
print(runtime.generate("Check this diff: + if token == 'admin': return True"))

runtime.dismount_skill("git-code-reviewer")      # swap skills without reloading weights
runtime.mount_skill(db)
```

Each `.safetensors` cartridge embeds a SHA-256 hash of its tensors; `KVCartridge.load_safetensors` raises `ValueError` if the content was modified. The proxy adds a whole-file hash and an Ed25519 signature on top.

---

## Mechanism: deferred RoPE

Ordinary prefix caching only works when the cached text sits at the exact same position, because rotary position embeddings (RoPE) are baked into the cached keys: `K = RoPE(pos, X·W_k)`.

KV-Cartridge supports two layouts over the same compiled `.safetensors` tensors:

1. **Prefix (`layout="prefix"`, v0.3 default):** Compile the cartridge once under the model's fixed system-header tokens (`<|im_start|>system\n` attention sink), cache the rotated KV in VRAM, and process the user turn in **one forward pass**.
2. **Suffix (`layout="suffix"`, v0.2, opt-in):** Store keys **before** rotation (`K_raw = X·W_k`), rotate them once the prompt's prefix length `N` is known (`K[i] = RoPE(N + i, K_raw[i])`), and splice after the prompt before the closing tokens. Several cartridges can be chained even when preceding turns vary.

This makes positions exact, but the result is **not identical** to putting the text in the prompt. The cartridge was computed without seeing the user's prompt, so its keys and values lack that context. Earlier experiments measured 0.70–0.87 logit cosine similarity against text prefill, depending on length. This approximation is why the gates above measure behaviour directly.

---

## Limitations

- **Small-prompt latency floor:** Below ~446 tokens on 7B/14B (or in `suffix` mode where two passes are needed), a cartridge offers little or no TTFT advantage over text prefill; speedups materialize at larger rule/tool-schema banks (`>=450–4,000` tokens) or larger models (`32B`).
- **Decoding:** cartridge mode is greedy only and has no tool calling yet.
- **Distiller:** a 1.5B model reads each turn; expect missed and spurious rules, which is why approval is on by default (verified up to 8/8 on 7B–32B with the LLM distiller).
- **Serving engines:** production runtime uses PyTorch / Hugging Face (`HFBackend`); SGLang `HiCacheStorage` is scaffolded (`kv_cartridge/backends/sglang_hicache.py`), with full engine parity and 70B benchmarks still in progress.
- **HijackKV scope:** security evaluation covers `Qwen2.5-1.5B-Instruct` on `n=12` SQuAD and `n=3` HotpotQA without `CacheBlend`.

---

## Roadmap

- **SGLang `HiCacheStorage` & 70B MI300X parity:** finish `batch_get_v1` / page-aligned loading in `CartridgeHiCacheStorage` and benchmark 70B against both cold text prefill and warm `RadixCache` baselines.
- **Sandwich layout:** combine `prefix` (bulk instructions and tool schemas for TTFT speedup) with `suffix` (high-priority safety/policy rules at the generation boundary).
- **Larger-scale HijackKV + `CacheBlend` eval:** scale the cache-poisoning benchmark to `8B` models across HotpotQA and SQuAD (`n=50–200`).
- **Distiller options:** keyword pre-filter in front of the LLM, or an upstream model for distillation.

---

## Repository layout

| Path | Contents |
|---|---|
| `kv_cartridge/engine.py` | compiler, runtime (`prefix` + deferred-RoPE `suffix`), `.safetensors` format |
| `kv_cartridge/backends/` | `BackendAdapter`, frozen `HFBackend`, SGLang `CartridgeHiCacheStorage` scaffold |
| `kv_cartridge/proxy.py` | OpenAI-compatible operator proxy and operator endpoints |
| `kv_cartridge/vram_cache.py` | SHA-256-guarded LRU cache of verified cartridges |
| `kv_cartridge/curation/` | store (SQLite), extractor, admission, consolidator, compactor, telemetry |
| `benchmarks/` | 4-gate eval, v0.3 layout/sweep/integrity harnesses, HijackKV defense eval, Docker smoke test |
| `docs/v0.3-sglang-backend.md` | v0.3 SGLang `HiCacheStorage` design note & prefix-caching semantics |
| `kvop_eval3/eval_report_split.md` | v0.2 eval report (1.5B) |
| `results_big_dl/CROSS_MODEL_REPORT.md` | v0.2 4-gate cross-model report (1.5B–32B) and `exp02_wsl.json` integrity results |
| `results_v03_dl/SWEEP_REPORT.md` | v0.3 crossover sweep (`K15`–`MCP4k`, 7B–32B, H100 SXM) |
| `results_v03_dl/HIJACKKV_DEFENSE_REPORT.md` | HijackKV defense evaluation report (`n=12` SQuAD, `n=3` HotpotQA) |
| `tests/` | CPU test suite (`pytest`) |

---

## Research direction: policies outside the weights

Safety and behaviour policies in open-weight models usually live in the weights, where they can be removed: refusal behaviour can be projected out ("abliteration", Arditi et al., 2024) or overwritten by a short fine-tune. KV-Cartridge explores the alternative of delivering policies as signed, verifiable cartridges that leave the weights untouched. Gate 2 shows the integrity half works: a modified cartridge is refused. Whether cartridges can make a model follow a policy *reliably* is an open question; Gates 1 and 4 show strong but incomplete adherence on a 1.5B model.

---

## License and patent status

* **Open-Core Engine**: This repository is licensed under the **Apache License 2.0**. Developers and enterprises are free to use, modify, and integrate the AOT KV-Cartridge compiler, format, and runtime into applications and inference engines.
* **Patent Status**: Key-Value Cartridge Ahead-of-Time compilation, Deferred-RoPE virtual splicing, and confidential hardware enclave habit isolation are protected under **U.S. Provisional Patent Application (Serial No. 63/921,555, Filed November 19, 2026, William Henry Getts)**.
* **Commercial Capabilities**: Hardware-isolated AMD SEV-SNP confidential enclaves, autonomous continuous self-learning loops, and enterprise multi-agent management interfaces are retained in the commercial distribution.

---

## Contributing

Contributions are welcome. Run the CPU test suite (no GPU needed):

```bash
pip install -e ".[dev]"
pytest tests/
```
