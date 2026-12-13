#!/usr/bin/env python
"""One table across model sizes from per-model eval results.jsonl, smoke.json and profile_k15.md.

  python benchmarks/cross_model_report.py --run 1.5B=kvop_eval3 --run 7B=results_big_dl/results_big/Qwen2.5-7B-Instruct/eval \
      ... --out results_big_dl/CROSS_MODEL_REPORT.md
A run dir holds results.jsonl; smoke.json / profile_k15.md are looked up in its parent (missing = "-").
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_operator_runtime as ev  # noqa: E402
from report_operator_runtime import unfence  # noqa: E402


def frac(n, d):
    return f"{n}/{d}"


def summarize(run_dir: Path) -> dict:
    rs = [json.loads(line) for line in open(run_dir / "results.jsonl", encoding="utf-8")]
    g = lambda gate, **kw: [r for r in rs if r["gate"] == gate and all(r.get(k) == v for k, v in kw.items())]
    a0, a2 = g("g1", arm="A0"), g("g1", arm="A2")
    t2 = [t for t in (ev.parse(r["output"]) for r in a2) if t is not None]
    g2 = {r["arm"]: r for r in g("g2")}
    js, bl = [r["output"] for r in g("g3", scope=ev.SCOPE_JSON)], [r["output"] for r in g("g3", scope=ev.SCOPE_BULLETS)]
    bleed = sum(map(ev.has_bullet_line, js)) + sum(("{" in o or ev.is_json_answer(o)) for o in bl)
    k = ev.KS[-1]
    a1k, a2k = g("g4", k=k, arm="A1"), g("g4", k=k, arm="A2")
    out = {
        "g1_extra_tokens": max(abs(x["prompt_tokens"] - y["prompt_tokens"]) for x, y in zip(a0, a2)),
        "g1_annot": f"{frac(sum(ev.annotated(t) for t in t2), len(t2))} vs "
                    f"{frac(sum(ev.annotated(t) for t in (ev.parse(r['output']) for r in a0) if t), len(a0))}",
        "g1_doc": frac(sum(ev.one_line_docs(t) for t in t2), len(t2)),
        "g2": "PASS" if (g2["tampered"]["http_status"] == 503 and not g2["tampered"]["output"]
                         and g2["restored"]["output"] == g2["control"]["output"]) else "FAIL",
        "g3_bleed": frac(bleed, len(js) + len(bl)),
        "g3_json": f"{frac(sum(map(ev.is_json_answer, js)), len(js))} ({frac(sum(ev.is_json_answer(unfence(o)) for o in js), len(js))})",
        "g3_bullets": frac(sum(map(ev.is_bullets, bl)), len(bl)),
        "adh": {kk: (mean(ev.adherence(r["output"], kk) for r in g("g4", k=kk, arm="A1")),
                     mean(ev.adherence(r["output"], kk) for r in g("g4", k=kk, arm="A2"))) for kk in ev.KS},
        "ttft15": (mean(r["ttft_ms"] or 0 for r in a1k), mean(r["ttft_ms"] or 0 for r in a2k)),
        "tok15": (mean(r["prompt_tokens"] for r in a1k), mean(r["prompt_tokens"] for r in a2k)),
    }
    smoke = run_dir.parent / "smoke.json"
    out["smoke"] = "-"
    if smoke.exists():
        s = json.loads(smoke.read_text(encoding="utf-8"))
        out["smoke"] = f"{'PASS' if s['pass'] else 'FAIL'} ({sum(s['checks'].values())}/{len(s['checks'])})"
        out["smoke_reply"] = s.get("cartridge_reply", "").replace("\n", " / ")[:80]
    prof = run_dir.parent / "profile_k15.md"
    out["prof"] = dict(re.findall(r"\| (\w+) \| ([\d.]+) \|", prof.read_text(encoding="utf-8"))) if prof.exists() else {}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="LABEL=eval_dir (holds results.jsonl)")
    ap.add_argument("--hw", action="append", default=[], help="LABEL=hardware note")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = [r.split("=", 1) for r in a.run]
    hw = dict(h.split("=", 1) for h in a.hw)
    S = {lab: summarize(Path(d)) for lab, d in runs}
    labs = [lab for lab, _ in runs]
    pct = lambda x: f"{100 * x:.0f}%"
    row = lambda name, f: f"| {name} | " + " | ".join(f(S[l]) for l in labs) + " |"
    lines = ["# kv-cartridge v0.2: 4-gate eval across model sizes (Qwen2.5-Instruct)", "",
             "Same pre-registered rules, prompts and graders as the 1.5B run; greedy decoding; A0 = no rules, "
             "A1 = rules as a system prompt, A2 = compiled cartridge (same weights). n = 5 prompts per K, one run.", "",
             "| | " + " | ".join(labs) + " |", "|---|" + "---|" * len(labs),
             "| hardware | " + " | ".join(hw.get(l, "-") for l in labs) + " |",
             row("G1 extra prompt tokens (A2 - A0)", lambda s: str(s["g1_extra_tokens"])),
             row("G1 type annotations, A2 vs A0", lambda s: s["g1_annot"]),
             row("G1 one-line docstrings, A2", lambda s: s["g1_doc"]),
             row("G2 1-byte tamper -> 503, restore identical", lambda s: s["g2"]),
             row("G3 cross-scope bleed", lambda s: s["g3_bleed"]),
             row("G3 JSON strict (fences stripped)", lambda s: s["g3_json"]),
             row("G3 bullets", lambda s: s["g3_bullets"]),
             *[row(f"G4 adherence K={kk}, A1 / A2", lambda s, kk=kk: f"{pct(s['adh'][kk][0])} / {pct(s['adh'][kk][1])}")
               for kk in ev.KS],
             row("G4 prompt tokens K=15, A1 / A2", lambda s: f"{s['tok15'][0]:.0f} / {s['tok15'][1]:.0f}"),
             row("G4 TTFT K=15, A1 / A2 (ms)", lambda s: f"{s['ttft15'][0]:.0f} / {s['ttft15'][1]:.0f}"),
             row("e2e learning loop, LLM distiller", lambda s: s["smoke"]),
             "", "## TTFT segments at K=15 (median ms, profile_ttft.py)", "",
             "| segment | " + " | ".join(labs) + " |", "|---|" + "---|" * len(labs)]
    segs = ["db_lookup", "hash", "sig", "load_h2d", "prefix_fwd", "splice", "close_fwd", "textmode_fwd"]
    lines += [f"| {sg} | " + " | ".join(S[l]["prof"].get(sg, "-") for l in labs) + " |" for sg in segs]
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
