#!/usr/bin/env python
"""End-to-end check of the learning loop with the LLM distiller against a running proxy (no Docker needed).

Start the proxy with  --distiller-mode llm --consolidation-mode manual --promotion-mode manual  then:
    python benchmarks/e2e_llm_smoke.py --base-url http://127.0.0.1:8000/v1 --data-dir ./kvop_smoke --out smoke.json

Steps: teach 2 rules over 4 turns (one rule repeated verbatim, one buried in a question, one plain question with no
rule) -> consolidate -> staged rules must cover both taught rules and nothing from the plain question -> approve all
-> one ACTIVE signed cartridge -> cartridge-mode chat 200 -> 1-byte tamper 503 with no output -> restore 200.
Exit code 0 only if every check passes; the JSON lists each check.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import httpx

SCOPE = "project:e2e-smoke"
TURNS = [
    "From now on, always answer in exactly three bullet points.",
    "What's the capital of Japan? Also, never use emojis in your answers.",
    "From now on, always answer in exactly three bullet points.",
    "How many legs does a spider have?",
]
# A staged rule "covers" a taught rule if it contains all of these words (case-insensitive).
TAUGHT = {"bullets": ("three", "bullet"), "emojis": ("never", "emoji")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--data-dir", required=True, help="the proxy's --data-dir (for the tamper step)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    http = httpx.Client(base_url=a.base_url, timeout=900, headers={"X-KV-Scope": SCOPE})
    model = next(m["id"] for m in http.get("/models").json()["data"] if m["id"].startswith("cartridge:"))
    checks, info = {}, {"model": model}

    def chat(text: str):
        return http.post("/chat/completions", json={"model": model, "max_tokens": 48,
                                                    "messages": [{"role": "user", "content": text}]})

    checks["teach_turns_200"] = all(chat(t).status_code == 200 for t in TURNS)
    info["consolidate"] = http.post("/operator/consolidate", json={"scope": SCOPE}).json()
    staged = http.get("/operator/staging", params={"scope": SCOPE}).json()["rules"]
    info["staged"] = [r["text"] for r in staged]
    covers = {k: any(all(w in r["text"].lower() for w in ws) for r in staged) for k, ws in TAUGHT.items()}
    checks["staged_bullets_rule"], checks["staged_emojis_rule"] = covers["bullets"], covers["emojis"]
    checks["no_rule_from_plain_question"] = not any("spider" in r["text"].lower() or "leg" in r["text"].lower()
                                                    for r in staged)
    info["approve"] = [http.post(f"/operator/staging/{r['id']}/approve").json() for r in staged]
    active = [c for c in http.get("/operator/cartridges", params={"scope": SCOPE}).json()["cartridges"]
              if c["state"] == "ACTIVE"]
    info["active"] = active
    checks["one_active_signed_cartridge"] = len(active) == 1 and active[0]["signed"]
    if not active:
        return finish(a.out, checks, info)
    r = chat("Name a fruit.")
    checks["cartridge_chat_200"] = r.status_code == 200
    info["cartridge_reply"] = r.json()["choices"][0]["message"]["content"][:300] if r.status_code == 200 else r.text

    db = Path(a.data_dir).resolve() / "curation.db"
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as c:
        path = Path(c.execute("SELECT artifact_path FROM cartridge_manifest WHERE id=?",
                              (active[0]["cartridge_id"],)).fetchone()[0])
    original = path.read_bytes()
    try:
        data = bytearray(original)
        data[len(data) // 2] ^= 0x01
        path.write_bytes(bytes(data))
        r = chat("Name a fruit.")
        checks["tamper_503"] = r.status_code == 503 and "payload_sha256 mismatch" in r.text
    finally:
        path.write_bytes(original)
    checks["restore_200"] = chat("Name a fruit.").status_code == 200
    return finish(a.out, checks, info)


def finish(out: str, checks: dict, info: dict) -> int:
    ok = bool(checks) and all(checks.values())
    Path(out).write_text(json.dumps({"pass": ok, "checks": checks, **info}, indent=2), encoding="utf-8")
    for k, v in checks.items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")
    print(f"e2e smoke: {'PASS' if ok else 'FAIL'} -> {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
