#!/usr/bin/env python
"""EXP-v0.3-01: prefix vs suffix cartridge layout, K=15, N=25 prompts, against a running proxy.

Arms (same weights, greedy):
  text    rules as a system message, no cartridge                         (1 pass, ~180 prompt tokens)
  suffix  v0.2: [prompt] -> pass 1 -> RoPE-shifted cartridge -> [close] -> pass 2   (X-KV-Layout: suffix)
  prefix  v0.3: cartridge in the system-message slot, after cached "<|im_start|>system\\n" head KV -> rest of the
          chat in one pass                                                       (X-KV-Layout: prefix)
  prefix0 ablation: cartridge at positions [0, L) before the whole chat, one pass (X-KV-Layout: prefix0)
          (1.5B dry run: echoes the question, 0% adherence; position 0 has no attention-sink token)

  python benchmarks/exp_v03_layout.py run --base-url ... --data-dir <proxy data dir> --tokenizer <model> --out DIR
  python benchmarks/exp_v03_layout.py report --out DIR [--profile DIR/profile.json]
The proxy must run with --consolidation-mode manual --promotion-mode auto --distiller-mode keyword (fresh data dir).
Latency comes from profile_ttft.py (median/p95, warmed up, tamper check excluded); `report` applies the gate.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_operator_runtime as ev  # noqa: E402

K = 15
SCOPE_K, SCOPE_TEXT = "domain:x01-k15", "domain:x01-text"
SCOPE_JSON, SCOPE_BULLETS = "domain:x01-json", "domain:x01-bullets"
ARMS = ("text", "suffix", "prefix", "prefix0")
PROMPTS = [f"Write a Python function that {t}." for t in (
    "parses a comma-separated string of integers and returns their sum",
    "reads a text file and returns the number of non-empty lines",
    "merges two sorted lists into one sorted list",
    "converts a temperature in Celsius to Fahrenheit",
    "returns the n-th Fibonacci number",
    "checks whether a string is a valid IPv4 address",
    "counts the vowels in a string",
    "returns the median of a list of numbers",
    "removes all whitespace from a string",
    "converts a Roman numeral to an integer",
    "returns the k most common words in a text",
    "checks whether two strings are anagrams",
    "computes the dot product of two equal-length lists",
    "flattens a dictionary of nested dictionaries into dotted keys",
    "returns the longest common prefix of a list of strings",
    "converts a snake_case string to camelCase",
    "validates that a list of brackets is balanced",
    "computes the factorial of a non-negative integer",
    "groups a list of words by their first letter",
    "returns the second largest number in a list",
    "parses a query string like 'a=1&b=2' into a dictionary",
    "rotates a list to the right by k positions",
    "computes the Levenshtein distance between two strings",
    "returns all prime numbers below n",
    "converts a number of seconds into an 'HH:MM:SS' string")]
assert len(PROMPTS) == len(set(PROMPTS)) == 25


def arm_kwargs(arm: str, rules: list) -> dict:
    if arm == "text":
        return dict(scope=SCOPE_TEXT, system=rules)
    return dict(scope=SCOPE_K, headers={"X-KV-Layout": arm})


def run(a) -> None:
    e = ev.Eval(a)
    e.check_clean = lambda: None  # x01 scopes are new; the proxy dir must still be fresh (asserted below)
    if e.sql("SELECT count(*) FROM cartridge_manifest")[0][0]:
        sys.exit("proxy data dir is not fresh")
    rules = [r for r, _ in ev.RULES[:K]]
    for i in range(3):  # warmup, untimed
        e.chat("warmup", "warmup", SCOPE_TEXT, "Say hello.", max_tokens=16, turn=i)
    e.teach(SCOPE_K, rules)
    for scope, rule in ((SCOPE_JSON, ev.G3_RULES[ev.SCOPE_JSON]), (SCOPE_BULLETS, ev.G3_RULES[ev.SCOPE_BULLETS])):
        e.teach(scope, [rule])
    order = random.Random(0).sample(range(len(PROMPTS)), len(PROMPTS))
    for i in order:  # interleave arms per prompt so drift hits all three equally
        for arm in ARMS:
            e.chat("x01", arm, user=PROMPTS[i], prompt_idx=i, **arm_kwargs(arm, rules))
    for q in ev.G3_QUESTIONS:  # 10 questions x 2 scopes x 3 arms, scopes alternate on every request
        for arm in ARMS:
            for scope in (SCOPE_JSON, SCOPE_BULLETS):
                kw = (dict(scope=SCOPE_TEXT, system=[ev.G3_RULES[ev.SCOPE_JSON if scope == SCOPE_JSON
                                                                 else ev.SCOPE_BULLETS]])
                      if arm == "text" else dict(scope=scope, headers={"X-KV-Layout": arm}))
                e.chat("x01-g3", arm, user=q, max_tokens=128, target=scope, **kw)
    print(f"done: {e.log.name}")


def paired_ci(a: list, b: list, reps: int = 10000, seed: int = 0):
    """Mean of a-b and its 95% bootstrap CI, resampling prompts (pairs)."""
    d = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    boots = sorted(mean(rng.choices(d, k=len(d))) for _ in range(reps))
    return mean(d), boots[int(0.025 * reps)], boots[int(0.975 * reps)]


def report(a) -> None:
    from report_operator_runtime import unfence

    out = Path(a.out)
    rs = [json.loads(line) for line in open(out / "results.jsonl", encoding="utf-8")]
    adh = {arm: {} for arm in ARMS}
    for r in rs:
        if r["gate"] == "x01":
            adh[r["arm"]][r["prompt_idx"]] = ev.adherence(r["output"], K)
    idx = sorted(set.intersection(*(set(v) for v in adh.values())))
    vec = {arm: [adh[arm][i] for i in idx] for arm in ARMS}
    g3 = {arm: {s: [r["output"] for r in rs if r["gate"] == "x01-g3" and r["arm"] == arm and r["target"] == s]
                for s in (SCOPE_JSON, SCOPE_BULLETS)} for arm in ARMS}
    pct = lambda x: f"{100 * x:.1f}%"
    lines = [f"# EXP-v0.3-01 prefix vs suffix layout ({rs[0].get('run_id', '')})", "",
             f"K={K} rules, N={len(idx)} prompts per arm, greedy. Adherence = fraction of the {K} rules satisfied "
             "per response (AST graders from eval_operator_runtime.py).", "",
             "| Arm | Adherence (mean) | Strict JSON | JSON fences stripped | Bullets | Cross-scope bleed | HTTP |",
             "|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        js, bl = g3[arm][SCOPE_JSON], g3[arm][SCOPE_BULLETS]
        bleed = sum(map(ev.has_bullet_line, js)) + sum(("{" in o or ev.is_json_answer(o)) for o in bl)
        codes = sorted({r["http_status"] for r in rs if r["arm"] == arm and r["gate"].startswith("x01")})
        lines.append(f"| {arm} | {pct(mean(vec[arm]))} | {sum(map(ev.is_json_answer, js))}/{len(js)} | "
                     f"{sum(ev.is_json_answer(unfence(o)) for o in js)}/{len(js)} | "
                     f"{sum(map(ev.is_bullets, bl))}/{len(bl)} | {bleed}/{len(js) + len(bl)} | {codes} |")
    d_ps = paired_ci(vec["prefix"], vec["suffix"])
    d_pt = paired_ci(vec["prefix"], vec["text"])
    d_st = paired_ci(vec["suffix"], vec["text"])
    d_0s = paired_ci(vec["prefix0"], vec["suffix"])
    fmt = lambda d: f"{100 * d[0]:+.1f} pp (95% CI {100 * d[1]:+.1f} to {100 * d[2]:+.1f})"
    lines += ["", f"- prefix - suffix:  {fmt(d_ps)}", f"- prefix - text:    {fmt(d_pt)}",
              f"- suffix - text:    {fmt(d_st)}", f"- prefix0 - suffix: {fmt(d_0s)}"]
    prof = json.loads(Path(a.profile).read_text()) if a.profile and Path(a.profile).exists() else None
    if prof:
        lines += ["", "## Latency at K=15 (profile_ttft.py, ms, tamper check excluded)", "",
                  "| Arm | pass_1 | rope_splice | pass_2 | total_ttft (median) | total_ttft (p95) |", "|---|---|---|---|---|---|"]
        for arm in ARMS:
            p = prof[arm]
            g = lambda k: f"{p[k]['median']:.2f}" if k in p else "0"
            lines.append(f"| {arm} | {g('pass_1_ms')} | {g('rope_splice_ms')} | {g('pass_2_ms')} | "
                         f"{p['total_ttft_ms']['median']:.2f} | {p['total_ttft_ms']['p95']:.2f} |")
    # Decision gate (EXP-v0.3-01 section 4)
    within3 = d_ps[0] >= -0.03
    beats_text = d_pt[0] > 0
    fast = prof is not None and prof["prefix"]["total_ttft_ms"]["median"] <= prof["text"]["total_ttft_ms"]["median"]
    drop5 = d_ps[0] < -0.05
    verdict = ("SHIP prefix as default" if within3 and beats_text and fast else
               "KEEP suffix default; prefix opt-in (recency is doing the work)" if drop5 else
               "INCONCLUSIVE for this model (between the two gates, or latency not measured)")
    lines += ["", "## Decision gate (this model)", "",
              f"- prefix within 3 pp of suffix: {within3} ({100 * d_ps[0]:+.1f} pp)",
              f"- prefix beats text mode on adherence: {beats_text} ({100 * d_pt[0]:+.1f} pp)",
              f"- prefix TTFT <= text TTFT: {fast if prof else 'not measured'}",
              f"- prefix more than 5 pp below suffix: {drop5}",
              f"- **{verdict}** (the ship decision needs this on both 7B and 14B)", ""]
    (out / "exp01_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "report"))
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--data-dir", default="./kvop_x01")
    ap.add_argument("--out", required=True, help="results.jsonl and exp01_report.md go here")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--promote-timeout", type=float, default=900)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--profile", help="profile.json from profile_ttft.py --json")
    a = ap.parse_args()
    a.out_dir = a.out
    (run if a.cmd == "run" else report)(a)


if __name__ == "__main__":
    main()
