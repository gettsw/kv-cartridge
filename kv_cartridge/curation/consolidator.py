"""Consolidation period: distill L3 episodic turns into L1 staged rules, then (auto) promote + compact per scope.

Runs off the chat hot path (manual endpoint or idle scheduler). GPU work (LLM distillation, compile, compaction)
holds the operator's model lock, so it never overlaps live cartridge-mode generation.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Dict, List, Optional

from kv_cartridge.curation.admission import AdmissionController
from kv_cartridge.curation.compactor import Compactor
from kv_cartridge.curation.extractor import extract_candidates
from kv_cartridge.curation.schemas import EpisodicTurn, RuleStatus, TriageKind, canonicalize

log = logging.getLogger("kv_cartridge.consolidator")

# Single user-role turn with one example: Qwen2.5-1.5B returned {"rules": []} for everything with a system-role
# prompt (smoke test 2026-12-12). Only user messages are shown, so assistant text can never plant a rule.
DISTILL_PROMPT = (
    "Below are messages a user sent to an assistant. List every standing instruction about how the assistant should "
    "answer in the future (lines like 'always ...', 'never ...', 'from now on ...'). Ignore ordinary questions. Reply "
    'with only JSON {"rules": [...]} using Always/Never sentences, or {"rules": []}.\n\n'
    "Example messages:\n- From now on always reply in Spanish. What time is it?\n"
    'Example output: {"rules": ["Always reply in Spanish."]}\n\n')
MAX_RULES, MAX_RULE_CHARS = 20, 300


def parse_rules(raw: str) -> List[str]:
    """Defensive parse of the distiller's JSON (fences/prose tolerated); malformed output yields []."""
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        rules = json.loads(m.group(0)).get("rules", []) if m else []
    except (ValueError, AttributeError):
        return []
    if not isinstance(rules, list):
        return []
    out = [canonicalize(r) for r in rules if isinstance(r, str) and 0 < len(r.strip()) <= MAX_RULE_CHARS]
    return [r for r in out if r][:MAX_RULES]


def distill_messages(turns: List[EpisodicTurn]) -> List[dict]:
    lines = "\n".join("- " + " ".join(t.user_text.split()) for t in turns)
    return [{"role": "user", "content": f"{DISTILL_PROMPT}Messages:\n{lines}\n\nOutput:"}]


class Consolidator:
    def __init__(self, op, distiller_mode: str = "llm", promotion_mode: str = "manual"):
        if distiller_mode not in ("llm", "keyword") or promotion_mode not in ("manual", "auto"):
            raise ValueError(f"bad modes: distiller={distiller_mode} promotion={promotion_mode}")
        self.op, self.distiller_mode, self.promotion_mode = op, distiller_mode, promotion_mode
        self._scope_locks: Dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def _scope_lock(self, scope: str) -> threading.Lock:
        with self._guard:
            return self._scope_locks.setdefault(scope, threading.Lock())

    # ---- distillation -------------------------------------------------------
    def _distill(self, scope: str, turns: List[EpisodicTurn]) -> List[str]:
        """Stage candidates into L1; return the staged rule ids."""
        store, auto = self.op.store, self.promotion_mode == "auto"
        if self.distiller_mode == "llm" and self.op.runtime is not None:
            # One call per turn: Qwen2.5-1.5B returned {"rules": []} for the same instruction repeated across
            # 3 messages, yet extracted it from any single one (docker smoke test 2026-12-13). The lock is
            # released between turns so live chat can interleave with a long consolidation.
            rules = []
            for t in turns:
                with self.op.model_lock:
                    self.op.runtime.dismount()
                    raw = self.op.runtime.generate(distill_messages([t]), max_new_tokens=256)
                rules += parse_rules(raw)
            log.info("distilled %d rule(s) for %s from %d turn(s)", len(rules), scope, len(turns))
            # The distiller already judged these durable, so in auto mode they skip the recurrence gate.
            return list(dict.fromkeys(store.upsert_staging_rule(scope, r, explicit_approval=auto).id for r in rules))
        if self.distiller_mode == "llm":
            log.warning("llm distiller needs --local-model; using keyword extraction for %s", scope)
        ids: List[str] = []
        for t in turns:  # keyword mode keeps the recurrence gate: a rule must appear in min_recurrence turns
            ids += [it.rule_id for it in extract_candidates(t.user_text, scope, store=store)
                    if it.kind is TriageKind.PROCEDURAL_INVARIANT and it.rule_id]
        return list(dict.fromkeys(ids))

    # ---- promotion + compaction ----------------------------------------------
    def promote(self, scope: str, rule_ids: List[str]) -> Dict[str, object]:
        op = self.op
        if op.compiler is None:
            return {"rules_promoted": 0, "compacted": False}
        adm = AdmissionController(op.store, op.artifact_dir, op.config, public_key=op.public_key)
        promoted = 0
        for rid in rule_ids:
            rule = op.store.get_staging_rule(rid)
            if rule is None or rule.status is not RuleStatus.PENDING:
                continue
            with op.model_lock:
                res = adm.evaluate_and_promote(rid, op.compiler, signing_key=op.signing_key)
            promoted += res.promoted
            log.info("admission %s: %s", rule.canonical_text, res.reason)
        compacted = False
        if promoted:
            with op.model_lock:
                res = Compactor(op.store, op.artifact_dir, op.config, public_key=op.public_key) \
                    .compact_scope(scope, op.compiler, signing_key=op.signing_key)
            compacted = res.compacted
            log.info("compaction %s: %s", scope, res.reason)
            op.vram_cache.invalidate_scope(scope)
        return {"rules_promoted": promoted, "compacted": compacted}

    def approve(self, rule_id: str) -> Dict[str, object]:
        rule = self.op.store.get_staging_rule(rule_id)
        if rule is None:
            raise KeyError(rule_id)
        self.op.store.approve_rule(rule_id)
        with self._scope_lock(rule.scope):
            return {"scope": rule.scope, **self.promote(rule.scope, [rule_id])}

    # ---- entry point ----------------------------------------------------------
    def consolidate_scope(self, scope: str, now: Optional[float] = None) -> Dict[str, object]:
        lock = self._scope_lock(scope)
        if not lock.acquire(blocking=False):  # single-flight: an overlapping trigger is skipped
            return {"scope": scope, "skipped": "already consolidating"}
        try:
            turns = self.op.store.get_unconsolidated_turns(scope)
            if not turns:
                return {"scope": scope, "turns": 0, "rules_staged": 0, "rules_promoted": 0, "compacted": False}
            ids = self._distill(scope, turns)
            out = {"rules_promoted": 0, "compacted": False}
            if self.promotion_mode == "auto":
                out = self.promote(scope, ids)
            # Checkpoint last: an exception above leaves the turns unconsolidated, so the next run retries them.
            self.op.store.mark_turns_consolidated([t.id for t in turns], time.time() if now is None else now)
            return {"scope": scope, "turns": len(turns), "rules_staged": len(ids), **out}
        finally:
            lock.release()

    def pending_scopes(self, min_turns: int, idle_timeout_sec: float) -> List[str]:
        return self.op.store.list_scopes_with_pending_turns(min_turns, time.time() - idle_timeout_sec)
