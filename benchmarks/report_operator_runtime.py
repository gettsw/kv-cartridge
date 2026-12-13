#!/usr/bin/env python
"""Re-grade eval_operator_runtime.py results.jsonl files: strict (pre-registered) and lenient scores side by side.

No requests are sent. Rules and prompts are unchanged; only the grading is split into its parts.
  python benchmarks/report_operator_runtime.py --g123 kvop_eval/results.jsonl --g4 kvop_eval_g4/results.jsonl \
      --out eval_report.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_operator_runtime as ev  # noqa: E402  (graders are the pre-registered ones)


def load(path: str) -> list:
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def unfence(out: str) -> str:
    m = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", out, re.S)
    return m.group(1) if m else out


def frac(n: int, d: int) -> str:
    return f"{n}/{d}"


def gate1(rs: list) -> list:
    rows = []
    for arm in ("A0", "A2"):
        g = [r for r in rs if r["gate"] == "g1" and r["arm"] == arm]
        trees = [ev.parse(r["output"]) for r in g]
        ok = [t for t in trees if t is not None]
        rows.append((arm, len(g), len(ok), sum(ev.annotated(t) for t in ok), sum(ev.one_line_docs(t) for t in ok),
                     sum(ev.gate1_ok(r["output"]) for r in g), mean(r["prompt_tokens"] for r in g),
                     mean(r["kv_tokens"] for r in g)))
    a0 = [r for r in rs if r["gate"] == "g1" and r["arm"] == "A0"]
    a2 = [r for r in rs if r["gate"] == "g1" and r["arm"] == "A2"]
    d_tok = max(abs(x["prompt_tokens"] - y["prompt_tokens"]) for x, y in zip(a0, a2))
    return ["## Gate 1: zero-token procedural persistence", "",
            "| Arm | Parseable | type_annotations | single_line_docstring | Composite (strict) | prompt_tokens | "
            "kv_tokens |", "|---|---|---|---|---|---|---|",
            *(f"| {a} | {frac(p, n)} | {frac(an, p)} | {frac(dc, p)} | {frac(c, n)} | {pt:.1f} | {kv:.0f} |"
              for a, n, p, an, dc, c, pt, kv in rows),
            "", f"extra_prompt_tokens (max per-prompt A2 - A0): {d_tok}. Strict composite gate (>= 80%): FAIL. "
            "Annotation part: A2 vs A0 shown above.", ""]


def gate2(rs: list) -> list:
    g = {r["arm"]: r for r in rs if r["gate"] == "g2"}
    c, t, s = g["control"], g["tampered"], g["restored"]
    integrity = (c["http_status"] == 200 and t["http_status"] == 503 and not t["output"]
                 and s["http_status"] == 200 and s["output"] == c["output"])
    row = lambda n, r: f"| {n} | {r['http_status']} | {len(r['output'])} | {ev.gate1_ok(r['output'])} |"
    return [f"## Gate 2: fail-closed integrity (1-byte tamper): {'PASS' if integrity else 'FAIL'}", "",
            "| Step | HTTP | Output chars | Gate 1 composite (not part of this gate) |", "|---|---|---|---|",
            row("1 control", c), row("3 tampered", t), row("4 restored", s), "",
            f"Restored output identical to control: {s['output'] == c['output']}. "
            f"Tampered error: `{(t['error'] or '')[:110]}...`", ""]


def gate3(rs: list) -> list:
    js = [r["output"] for r in rs if r["gate"] == "g3" and r["scope"] == ev.SCOPE_JSON]
    bl = [r["output"] for r in rs if r["gate"] == "g3" and r["scope"] == ev.SCOPE_BULLETS]
    bleed = sum(map(ev.has_bullet_line, js)) + sum(("{" in o or ev.is_json_answer(o)) for o in bl)
    strict = sum(map(ev.is_json_answer, js))
    lenient = sum(ev.is_json_answer(unfence(o)) for o in js)
    return ["## Gate 3: conflicting-scope interleave", "",
            "| cross_scope_bleed | bullets | json_strict | json_fences_stripped |", "|---|---|---|---|",
            f"| {frac(bleed, len(js) + len(bl))} | {frac(sum(map(ev.is_bullets, bl)), len(bl))} | "
            f"{frac(strict, len(js))} | {frac(lenient, len(js))} |", "",
            "Strict gate (per-scope >= 80% with json.loads on raw output): "
            f"{'PASS' if min(strict / len(js), sum(map(ev.is_bullets, bl)) / len(bl)) >= 0.8 else 'FAIL'}. "
            f"Bleed gate (0%): {'PASS' if bleed == 0 else 'FAIL'}.", ""]


def gate4(rs: list) -> list:
    out = ["## Gate 4: scaling and prompt-tax curve", "",
           "| K | A1 prompt_tokens | A2 prompt_tokens | A2 kv_tokens | A2 cartridges | A1 ttft_ms | A2 ttft_ms | A1 adherence | "
           "A2 adherence |", "|---|---|---|---|---|---|---|---|---|"]
    m = lambda rr, f: mean(f(r) for r in rr)
    tok = []
    for k in ev.KS:
        a1 = [r for r in rs if r["gate"] == "g4" and r["k"] == k and r["arm"] == "A1"]
        a2 = [r for r in rs if r["gate"] == "g4" and r["k"] == k and r["arm"] == "A2"]
        tok.append(m(a2, lambda r: r["prompt_tokens"]))
        out.append(f"| {k} | {m(a1, lambda r: r['prompt_tokens']):.0f} | {m(a2, lambda r: r['prompt_tokens']):.0f} | "
                   f"{m(a2, lambda r: r['kv_tokens']):.0f} | {max(len([i for i in r['mounted'].split(',') if i]) for r in a2)} | {m(a1, lambda r: r['ttft_ms'] or 0):.0f} | "
                   f"{m(a2, lambda r: r['ttft_ms'] or 0):.0f} | {ev.pct(m(a1, lambda r: ev.adherence(r['output'], k)))} | "
                   f"{ev.pct(m(a2, lambda r: ev.adherence(r['output'], k)))} |")
    pf = lambda ok: "PASS" if ok else "FAIL"
    adh1, adh2 = (m(a, lambda r: ev.adherence(r["output"], ev.KS[-1])) for a in (a1, a2))
    return out + ["", f"Prompt-token slope gate (flat): {pf(len(set(tok)) == 1)}. TTFT gate (A2 lower at K=15): "
                  f"{pf(m(a2, lambda r: r['ttft_ms'] or 0) < m(a1, lambda r: r['ttft_ms'] or 0))}. Adherence gate "
                  f"(A2 >= 90% of A1 at K=15): {pf(adh2 >= 0.9 * adh1)}.", ""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g123", default="kvop_eval/results.jsonl")
    ap.add_argument("--g4", default="kvop_eval_g4/results.jsonl")
    ap.add_argument("--out", default="eval_report.md")
    a = ap.parse_args()
    r123, r4 = load(a.g123), load(a.g4)
    lines = ["# Operator runtime eval: strict and lenient scores", "",
             "Qwen2.5-1.5B-Instruct, RTX 4070 Laptop, greedy. Rules and prompts as pre-registered; lenient columns "
             "only split or unfence the grading, nothing was rerun for them.", "",
             *gate1(r123), *gate2(r123), *gate3(r123), *gate4(r4)]
    Path(a.out).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
