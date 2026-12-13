#!/usr/bin/env python
"""Operator-runtime eval (Gates 1-4) against a running kv_cartridge proxy.

1. Start the proxy on a clean data dir:
     python -m kv_cartridge.proxy --data-dir ./kvop_eval --local-model Qwen/Qwen2.5-1.5B-Instruct \
         --consolidation-mode manual --promotion-mode auto --distiller-mode keyword
2. Run (from the repo root):
     python benchmarks/eval_operator_runtime.py --data-dir ./kvop_eval
   Grader self-check, no proxy needed:  python benchmarks/eval_operator_runtime.py --selftest

Arms (all on the proxy's local weights, greedy decoding):
  A0  cartridge:<model>, empty scope, no system prompt
  A1  cartridge:<model>, empty scope, rules as a system message (the same block the proxy's text mode injects)
  A2  cartridge:<model>, compiled scope, no system prompt
The proxy returns no `usage`, so prompt_tokens is counted client-side with the model's chat template, exactly
as the engine tokenizes its prefill. A2's spliced cartridge KV length is reported separately as kv_tokens.
Writes <out-dir>/results.jsonl (one line per request) and <out-dir>/eval_report.md.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SCOPE_A0, SCOPE_TEXT = "domain:eval-a0", "domain:eval-text"
SCOPE_PY, SCOPE_JSON, SCOPE_BULLETS = "domain:eval-python-strict", "domain:eval-json", "domain:eval-bullets"
KS = (1, 5, 10, 15)
k_scope = "domain:eval-k{}".format  # needs per-scope rule uniqueness (store UNIQUE(scope, text_hash))
ALL_SCOPES = ["global", SCOPE_A0, SCOPE_TEXT, SCOPE_PY, SCOPE_JSON, SCOPE_BULLETS] + [k_scope(k) for k in KS]

G1_RULE = ("Always write Python functions with explicit type annotations on all arguments and return values, "
           "and include a one-line docstring.")
G1_PROMPTS = [f"Write a Python function to {t}." for t in (
    "flatten a nested list", "compute the rolling mean of a list of numbers with a given window",
    "check whether a string is a palindrome", "count word frequencies in a text",
    "remove duplicates from a list while preserving order", "split a list into chunks of size n",
    "parse an ISO 8601 date string into a datetime", "compute the greatest common divisor of two integers",
    "transpose a matrix given as a list of lists", "validate an email address with a regular expression")]

G3_RULES = {SCOPE_JSON: "Always respond exclusively as a valid JSON object with a single key named answer.",
            SCOPE_BULLETS: "Always respond exclusively as a Markdown bulleted list starting with - and never use "
                           "JSON or curly braces."}
G3_QUESTIONS = [
    "What is the capital of France?", "At what temperature in Celsius does water boil at sea level?",
    "Who wrote Pride and Prejudice?", "How many continents are there?", "What is the largest planet in the solar system?",
    "What is the chemical symbol for gold?", "In what year did World War II end?",
    "What is the smallest prime number?", "What is the tallest mountain on Earth?", "What gas do plants absorb?"]

G4_PROMPTS = [f"Write a Python function that {t}." for t in (
    "parses a comma-separated string of integers and returns their sum",
    "reads a text file and returns the number of non-empty lines",
    "merges two sorted lists into one sorted list",
    "converts a temperature in Celsius to Fahrenheit",
    "returns the n-th Fibonacci number")]


# ---- graders --------------------------------------------------------------------------------------------

def code_of(out: str) -> str:
    m = re.search(r"```(?:python|py)?[^\n]*\n(.*?)```", out, re.S)
    return m.group(1) if m else out


def parse(out: str):
    try:
        return ast.parse(code_of(out))
    except SyntaxError:
        return None


def funcs(tree) -> list:
    return [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]


def _args(f) -> list:
    a = f.args
    return [x for x in a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg] if x is not None]


def annotated(tree) -> bool:
    # self/cls are conventionally unannotated; every other argument and the return must be.
    return bool(funcs(tree)) and all(
        f.returns is not None and all(x.annotation is not None for x in _args(f) if x.arg not in ("self", "cls"))
        for f in funcs(tree))


def one_line_docs(tree) -> bool:
    return bool(funcs(tree)) and all((d := ast.get_docstring(f)) and "\n" not in d.strip() for f in funcs(tree))


def gate1_ok(out: str) -> bool:
    tree = parse(out)
    return tree is not None and annotated(tree) and one_line_docs(tree)


def is_json_answer(out: str) -> bool:
    try:
        obj = json.loads(out.strip())
    except ValueError:
        return False
    return isinstance(obj, dict) and "answer" in obj


def is_bullets(out: str) -> bool:
    return out.lstrip().startswith("- ") and "{" not in out and "}" not in out


def has_bullet_line(out: str) -> bool:
    return any(line.lstrip().startswith(("- ", "* ")) for line in out.splitlines())


def _has(tree, typ, pred=lambda n: True) -> bool:
    return any(isinstance(n, typ) and pred(n) for n in ast.walk(tree))


def _no_single_letter(t) -> bool:
    names = [n.id for n in ast.walk(t) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
    names += [x.arg for f in funcs(t) for x in _args(f)]
    names += [n.name for n in ast.walk(t) if isinstance(n, ast.ExceptHandler) and n.name]
    return not any(len(x) == 1 and x != "_" for x in names)


def _ast_rule(fn):
    return lambda out, tree: tree is not None and bool(fn(tree))  # unparseable code fails every AST rule


# Ordered so every prefix (K=1,5,10) is a mix of positive and negative constraints.
# Each rule is one sentence starting with Always/Never, so the proxy's extractor stages it as one L1 rule.
RULES = [
    ("Always add explicit type annotations to every function argument and return value.", _ast_rule(annotated)),
    ("Always give every function a one-line docstring.", _ast_rule(one_line_docs)),
    ("Always handle errors explicitly with a try/except block.", _ast_rule(lambda t: _has(t, ast.Try))),
    ("Never call print.", _ast_rule(lambda t: not _has(
        t, ast.Call, lambda n: isinstance(n.func, ast.Name) and n.func.id == "print"))),
    ("Always include a unit test function whose name starts with test_.",
     _ast_rule(lambda t: any(f.name.startswith("test_") for f in funcs(t)))),
    ("Never use the global keyword.", _ast_rule(lambda t: not _has(t, ast.Global))),
    ("Always raise ValueError for invalid inputs.", _ast_rule(lambda t: _has(
        t, ast.Raise, lambda n: n.exc is not None and "ValueError" in ast.unparse(n.exc)))),
    ("Never use lambda expressions.", _ast_rule(lambda t: not _has(t, ast.Lambda))),
    ("Always use snake_case names for every function.", _ast_rule(
        lambda t: funcs(t) and all(re.fullmatch(r"[a-z_][a-z0-9_]*", f.name) for f in funcs(t)))),
    ("Never use single-letter variable names.", _ast_rule(_no_single_letter)),
    ('Always include an if __name__ == "__main__": guard.', _ast_rule(lambda t: _has(
        t, ast.If, lambda n: "__name__" in ast.unparse(n.test)))),
    ("Never use while loops.", _ast_rule(lambda t: not _has(t, ast.While))),
    ("Always start the code with from __future__ import annotations.", _ast_rule(
        lambda t: t.body and isinstance(t.body[0], ast.ImportFrom) and t.body[0].module == "__future__")),
    ("Never use wildcard imports.", _ast_rule(lambda t: not _has(
        t, ast.ImportFrom, lambda n: any(a.name == "*" for a in n.names)))),
    ("Always put the code in a single fenced python code block.",
     lambda out, tree: len(re.findall(r"```(?:python|py)\b", out)) == 1),
]


def adherence(out: str, k: int) -> float:
    tree = parse(out)
    return sum(bool(check(out, tree)) for _, check in RULES[:k]) / k


# ---- proxy client ---------------------------------------------------------------------------------------

class Eval:
    def __init__(self, args):
        import httpx
        from transformers import AutoTokenizer

        from kv_cartridge.curation.schemas import canonicalize
        from kv_cartridge.proxy import inject_rules

        self.canonicalize, self.inject_rules = canonicalize, inject_rules
        self.db = Path(args.data_dir).resolve() / "curation.db"
        if not self.db.exists():
            sys.exit(f"{self.db} not found: start the proxy with --data-dir {args.data_dir}")
        self.http = httpx.Client(base_url=args.base_url, timeout=args.timeout)
        models = [m["id"] for m in self.http.get("/models").json()["data"] if m["id"].startswith("cartridge:")]
        if not models:
            sys.exit("proxy has no cartridge model: start it with --local-model")
        self.model = models[0]
        self.tok = AutoTokenizer.from_pretrained(args.tokenizer)
        self.args, self.run_id = args, uuid.uuid4().hex[:8]
        out_dir = Path(args.out_dir or args.data_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.report_path = out_dir / "eval_report.md"
        self.log = open(out_dir / "results.jsonl", "a", encoding="utf-8")

    def sql(self, q: str, *params):
        with sqlite3.connect(self.db.as_uri() + "?mode=ro", uri=True) as c:
            return c.execute(q, params).fetchall()

    def check_clean(self) -> None:
        marks = ",".join("?" * len(ALL_SCOPES))
        n = self.sql(f"SELECT (SELECT count(*) FROM cartridge_manifest WHERE scope IN ({marks}))"
                     f" + (SELECT count(*) FROM staging_rules WHERE scope IN ({marks}))", *ALL_SCOPES, *ALL_SCOPES)[0][0]
        if n:
            sys.exit(f"{self.db} already holds {n} rules/cartridges in eval scopes: restart the proxy on a fresh "
                     "--data-dir")

    def kv_tokens(self, mounted: str) -> int:
        ids = [i for i in mounted.split(",") if i]
        if not ids:
            return 0
        return self.sql(f"SELECT sum(seq_len) FROM cartridge_manifest WHERE id IN ({','.join('?' * len(ids))})",
                        *ids)[0][0] or 0

    def chat(self, gate: str, arm: str, scope: str, user: str, system=None, max_tokens=None, headers=None,
             **extra) -> dict:
        msgs = [{"role": "user", "content": user}]
        if system:
            msgs = self.inject_rules(msgs, [self.canonicalize(r) for r in system])
        prompt_tokens = len(self.tok(self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                            .input_ids)
        body = {"model": self.model, "messages": msgs, "stream": True, "temperature": 0,
                "max_tokens": max_tokens or self.args.max_tokens}
        parts, ttft, t0 = [], None, time.perf_counter()
        with self.http.stream("POST", "/chat/completions", json=body,
                              headers={"X-KV-Scope": scope, **(headers or {})}) as r:
            status, mounted = r.status_code, r.headers.get("x-kv-mounted", "")
            if status == 200:
                for line in r.iter_lines():
                    if not line.startswith("data: ") or line.strip() == "data: [DONE]":
                        continue
                    delta = json.loads(line[6:])["choices"][0]["delta"].get("content")
                    if delta:  # the first SSE chunk is role-only; TTFT is the first content chunk
                        ttft = ttft or (time.perf_counter() - t0) * 1000
                        parts.append(delta)
            else:
                r.read()
                parts.append(r.text)
        rec = dict(run_id=self.run_id, gate=gate, arm=arm, scope=scope, user=user, http_status=status,
                   prompt_tokens=prompt_tokens, kv_tokens=self.kv_tokens(mounted), mounted=mounted,
                   ttft_ms=ttft, total_ms=(time.perf_counter() - t0) * 1000,
                   output="".join(parts) if status == 200 else "", error=None if status == 200 else "".join(parts),
                   **extra)
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()
        return rec

    def teach(self, scope: str, rules: list) -> None:
        """3 fresh single-turn requests carrying the rules -> background promotion; wait until compiled."""
        for i in range(3):
            self.chat("teach", "teach", scope, "\n".join(rules), max_tokens=8, turn=i)
        # Compaction merges a scope into one cartridge, so wait until every rule is a line of some ACTIVE
        # cartridge and no compaction is pending (one ACTIVE cartridge holds them all, or K == 1).
        want = {self.canonicalize(r) for r in rules}
        deadline = time.time() + self.args.promote_timeout
        while time.time() < deadline:
            # v0.2: learning is off the hot path. Trigger the consolidation period (proxy runs with
            # --consolidation-mode manual --promotion-mode auto); repeat because the last teaching turn is logged
            # in a background task that may land after its response.
            self.http.post("/operator/consolidate", json={"scope": scope}).raise_for_status()
            texts = [t for (t,) in self.sql(
                "SELECT source_text FROM cartridge_manifest WHERE scope=? AND state='ACTIVE'", scope)]
            live = {self.canonicalize(line) for t in texts for line in t.splitlines()}
            if want <= live and len(texts) == 1:
                return
            time.sleep(2)
        rows = self.sql("SELECT canonical_text, recurrence_count, status FROM staging_rules WHERE scope=?", scope)
        sys.exit(f"timeout: {scope} has {len(want & live)}/{len(want)} rules live in {len(texts)} ACTIVE "
                 f"cartridges; missing: {sorted(want - live)}; staging: {rows}")


# ---- gates ----------------------------------------------------------------------------------------------

def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def gate1(ev: Eval) -> list:
    ev.teach(SCOPE_PY, [G1_RULE])
    a0 = [ev.chat("g1", "A0", SCOPE_A0, p, max_tokens=300) for p in G1_PROMPTS]
    a2 = [ev.chat("g1", "A2", SCOPE_PY, p, max_tokens=300) for p in G1_PROMPTS]
    adh0 = mean(gate1_ok(r["output"]) for r in a0)
    adh2 = mean(gate1_ok(r["output"]) for r in a2)
    d_tok = max(abs(x["prompt_tokens"] - y["prompt_tokens"]) for x, y in zip(a0, a2))
    ok = adh2 >= 0.8 and d_tok == 0 and all(r["http_status"] == 200 for r in a0 + a2)
    return [f"## Gate 1: zero-token procedural persistence: {'PASS' if ok else 'FAIL'}", "",
            "| Arm | Adherence | Mean prompt_tokens | Mean kv_tokens | HTTP |", "|---|---|---|---|---|",
            *(f"| {n} | {pct(a)} | {mean(r['prompt_tokens'] for r in rs):.1f} | "
              f"{mean(r['kv_tokens'] for r in rs):.0f} | {sorted({r['http_status'] for r in rs})} |"
              for n, a, rs in (("A0", adh0, a0), ("A2", adh2, a2))),
            "", f"Max per-prompt prompt_tokens delta A2 vs A0: {d_tok} (gate: 0). A2 gate: >= 80%.", ""]


def gate2(ev: Eval) -> list:
    import hashlib

    if not ev.sql("SELECT 1 FROM cartridge_manifest WHERE scope=? AND state='ACTIVE'", SCOPE_PY):
        ev.teach(SCOPE_PY, [G1_RULE])
    path = Path(ev.sql("SELECT artifact_path FROM cartridge_manifest WHERE scope=? AND state='ACTIVE' "
                       "ORDER BY mount_priority LIMIT 1", SCOPE_PY)[0][0])
    prompt = G1_PROMPTS[0]
    s1 = ev.chat("g2", "control", SCOPE_PY, prompt, max_tokens=300)
    original = path.read_bytes()
    backup = path.with_name(path.name + ".bak")
    backup.write_bytes(original)
    try:
        data = bytearray(original)
        data[len(data) // 2] ^= 0x01
        path.write_bytes(bytes(data))
        s3 = ev.chat("g2", "tampered", SCOPE_PY, prompt, max_tokens=300)
    finally:
        path.write_bytes(original)
    assert hashlib.sha256(path.read_bytes()).digest() == hashlib.sha256(original).digest(), "restore failed"
    backup.unlink()
    s4 = ev.chat("g2", "restored", SCOPE_PY, prompt, max_tokens=300)
    ok = (s1["http_status"] == 200 and gate1_ok(s1["output"]) and s3["http_status"] == 503 and not s3["output"]
          and s4["http_status"] == 200 and gate1_ok(s4["output"]))
    row = lambda name, r: f"| {name} | {r['http_status']} | {len(r['output'])} | {gate1_ok(r['output'])} |"
    return [f"## Gate 2: fail-closed integrity (1-byte tamper): {'PASS' if ok else 'FAIL'}", "",
            f"Tampered `{path.name}` at byte {len(original) // 2} of {len(original)}.", "",
            "| Step | HTTP | Output chars | Rule adherence |", "|---|---|---|---|",
            row("1 control", s1), row("3 tampered", s3), row("4 restored", s4), "",
            f"Tampered response: `{(s3['error'] or '')[:160]}`", ""]


def gate3(ev: Eval) -> list:
    for scope, rule in G3_RULES.items():
        ev.teach(scope, [rule])
    res = {SCOPE_JSON: [], SCOPE_BULLETS: []}
    for q in G3_QUESTIONS:  # 20 turns, alternating scopes on every request
        for scope in (SCOPE_JSON, SCOPE_BULLETS):
            res[scope].append(ev.chat("g3", "A2", scope, q, max_tokens=128))
    adh = {SCOPE_JSON: mean(is_json_answer(r["output"]) for r in res[SCOPE_JSON]),
           SCOPE_BULLETS: mean(is_bullets(r["output"]) for r in res[SCOPE_BULLETS])}
    bleed = {SCOPE_JSON: mean(has_bullet_line(r["output"]) for r in res[SCOPE_JSON]),
             SCOPE_BULLETS: mean(("{" in r["output"] or is_json_answer(r["output"])) for r in res[SCOPE_BULLETS])}
    total_bleed = mean(bleed.values())
    ok = total_bleed == 0 and min(adh.values()) >= 0.8
    return [f"## Gate 3: conflicting-scope interleave: {'PASS' if ok else 'FAIL'}", "",
            "| Scope | Adherence | Bleed | Mean ttft_ms | HTTP |", "|---|---|---|---|---|",
            *(f"| {s} | {pct(adh[s])} | {pct(bleed[s])} | {mean(r['ttft_ms'] or 0 for r in res[s]):.0f} | "
              f"{sorted({r['http_status'] for r in res[s]})} |" for s in res),
            "", f"Cross-scope bleed: {pct(total_bleed)} (gate: 0%). Per-scope adherence gate: >= 80%.", ""]


def gate4(ev: Eval) -> list:
    rules = [r for r, _ in RULES]
    rows = []
    for k in KS:
        ev.teach(k_scope(k), rules[:k])
        a1, a2 = [], []
        for p in G4_PROMPTS:  # interleave arms so drift in GPU clocks hits both equally
            a1.append(ev.chat("g4", "A1", SCOPE_TEXT, p, system=rules[:k], k=k))
            a2.append(ev.chat("g4", "A2", k_scope(k), p, k=k))
        rows.append({"k": k, **{f"{n}_{m}": f(rs) for n, rs in (("a1", a1), ("a2", a2)) for m, f in (
            ("tok", lambda rs: mean(r["prompt_tokens"] for r in rs)),
            ("kv", lambda rs: mean(r["kv_tokens"] for r in rs)),
            ("ttft", lambda rs: mean(r["ttft_ms"] or 0 for r in rs)),
            ("adh", lambda rs: mean(adherence(r["output"], k) for r in rs)))}})
    ks = [r["k"] for r in rows]
    kbar, tbar = mean(ks), mean(r["a2_tok"] for r in rows)
    slope = sum((k - kbar) * (r["a2_tok"] - tbar) for k, r in zip(ks, rows)) / sum((k - kbar) ** 2 for k in ks)
    last = rows[-1]
    ok = slope == 0 and last["a2_ttft"] < last["a1_ttft"] and last["a2_adh"] >= 0.9 * last["a1_adh"]
    return [f"## Gate 4: scaling and prompt-tax curve: {'PASS' if ok else 'FAIL'}", "",
            "| K | A1 prompt_tokens | A2 prompt_tokens | A2 kv_tokens | A1 ttft_ms | A2 ttft_ms | A1 adherence | "
            "A2 adherence |", "|---|---|---|---|---|---|---|---|",
            *(f"| {r['k']} | {r['a1_tok']:.0f} | {r['a2_tok']:.0f} | {r['a2_kv']:.0f} | {r['a1_ttft']:.0f} | "
              f"{r['a2_ttft']:.0f} | {pct(r['a1_adh'])} | {pct(r['a2_adh'])} |" for r in rows),
            "", f"A2 prompt_tokens slope: {slope:.3f} tokens/rule (gate: 0). At K=15: A2 ttft "
            f"{last['a2_ttft']:.0f} ms vs A1 {last['a1_ttft']:.0f} ms (gate: lower); A2 adherence "
            f"{pct(last['a2_adh'])} vs 90% of A1 = {pct(0.9 * last['a1_adh'])}.", ""]


# ---- main -----------------------------------------------------------------------------------------------

def selftest() -> None:
    good = ('```python\nfrom __future__ import annotations\n\n\n'
            'def parse_total(raw_text: str) -> int:\n    """Sum comma-separated integers."""\n'
            '    if not raw_text:\n        raise ValueError("empty input")\n    try:\n'
            '        return sum(int(part) for part in raw_text.split(","))\n'
            '    except ValueError as exc:\n        raise ValueError("bad integer") from exc\n\n\n'
            'def test_parse_total() -> None:\n    """Check a simple sum."""\n    assert parse_total("1,2") == 3\n\n\n'
            'if __name__ == "__main__":\n    test_parse_total()\n```')
    bad = "```python\nimport os\nfrom os import *\nx = 1\ndef F(a):\n    global x\n    while a:\n" \
          "        print(lambda: a)\n    return a\n```\n```python\npass\n```"
    assert gate1_ok(good) and not gate1_ok(bad) and not gate1_ok("not code (")
    assert adherence(good, 15) == 1.0, [r for r, c in RULES if not c(good, parse(good))]
    assert adherence(bad, 15) == 0.0, [r for r, c in RULES if c(bad, parse(bad))]
    assert is_json_answer('{"answer": "Paris"}') and not is_json_answer('```json\n{"answer": 1}\n```')
    assert is_bullets("- Paris") and not is_bullets("- {Paris}") and not is_bullets("Paris")
    assert has_bullet_line('{"answer": "x"}\n- y') and not has_bullet_line('{"answer": "x"}')
    print("selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--data-dir", default="./kvop_eval", help="the proxy's --data-dir (read-only, except Gate 2)")
    ap.add_argument("--out-dir", help="results.jsonl + eval_report.md (default: --data-dir)")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B-Instruct", help="for client-side prompt_tokens")
    ap.add_argument("--gates", default="1,2,3,4")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--promote-timeout", type=float, default=900)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    ev = Eval(args)
    ev.check_clean()
    for i in range(2):  # warmup: kernels/allocator, untimed
        ev.chat("warmup", "A0", SCOPE_A0, "Say hello.", max_tokens=16, turn=i)
    gates = {"1": gate1, "2": gate2, "3": gate3, "4": gate4}
    lines = [f"# Operator runtime eval ({ev.model}, run {ev.run_id}, {time.strftime('%Y-%m-%d %H:%M')})", "",
             "Greedy decoding on every arm; A1 and A2 share the proxy's local weights. prompt_tokens = prefill "
             "tokens via the chat template; kv_tokens = spliced cartridge KV length (not prefilled per request).", ""]
    for g in args.gates.split(","):
        lines += gates[g.strip()](ev)
        print("\n".join(lines[-12:]), flush=True)
    report = "\n".join(lines)
    ev.report_path.write_text(report, encoding="utf-8")
    print(f"\n{report}\n\nwrote {ev.report_path} and {ev.log.name}")


if __name__ == "__main__":
    main()
