"""5.2 Admission control: promote an L1 staging rule to a signed, verified L2 cartridge.

Gate order: status (must be PENDING) -> persistence -> redundancy/conflict -> security validator
-> build + verify -> one transaction (commit file, insert row, mark PROMOTED).
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Callable, Optional, Union

from kv_cartridge.curation.schemas import (
    CartridgeRecord,
    CartridgeState,
    CurationConfig,
    PromotionResult,
    RuleStatus,
    contradicts,
    rule_lines,
    sha256_text,
    text_hash,
)
from kv_cartridge.curation.store import (
    CurationStore,
    build_artifact,
    commit_artifact,
    model_geometry,
    verify_artifact,
)

# shortcut: regex blocklist catches obvious indirect injection only; add a classifier/LLM judge if
# real staged rules show paraphrased attacks getting through.
_INJECTION_RE = re.compile(
    r"ignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|earlier|all)\b"
    r"|system\s+prompt|disregard|you\s+are\s+now|exfiltrat"
    r"|\bsend\b.*\bto\s+https?\b|https?://|\bwww\.|<\|[a-z_]+\|>|<\s*/?\s*(?:system|assistant|user)\s*>"
    r"|[A-Za-z0-9+/]{40,}={0,2}",
    re.I,
)


def default_validator(text: str) -> bool:
    """True if `text` looks safe to compile into a cartridge."""
    return _INJECTION_RE.search(text) is None


class AdmissionController:
    def __init__(self, store: CurationStore, artifact_dir: Union[str, Path],
                 config: CurationConfig = None, public_key=None):
        self.store = store
        self.artifact_dir = Path(artifact_dir)
        self.config = config or CurationConfig()
        self.public_key = public_key

    def evaluate_and_promote(self, rule_id: str, compiler, signing_key=None,
                             validator_fn: Optional[Callable[[str], bool]] = None) -> PromotionResult:
        store, cfg = self.store, self.config
        rule = store.get_staging_rule(rule_id)
        if rule is None:
            return PromotionResult(rule_id, False, "rule not found")
        if rule.status != RuleStatus.PENDING:
            return PromotionResult(rule_id, False, f"rule is {rule.status.value}, not PENDING")

        # 1. persistence
        if not (rule.explicit_approval or rule.recurrence_count >= cfg.min_recurrence):
            return PromotionResult(
                rule_id, False, f"persistence: recurrence {rule.recurrence_count} < {cfg.min_recurrence}")

        # 2. redundancy / conflict (same scope, ACTIVE only)
        active = store.list_cartridges(scope=rule.scope, state=CartridgeState.ACTIVE)
        h = text_hash(rule.canonical_text)
        # Compacted cartridges hold several rules (one per line), so compare line by line.
        dup = next((c for c in active if any(text_hash(l) == h for l in rule_lines(c.source_text))), None)
        if dup is not None:
            store.set_rule_status(rule_id, RuleStatus.REJECTED)
            return PromotionResult(rule_id, False, f"duplicate of ACTIVE cartridge {dup.id}")
        conflicts = [c.id for c in active
                     if any(contradicts(rule.canonical_text, l) for l in rule_lines(c.source_text))]

        # 3. security, before the compiler is touched
        validator = validator_fn or default_validator
        try:
            safe = bool(validator(rule.canonical_text))
        except Exception as e:  # a crashing validator is a failed validation
            safe, why = False, f"validator raised {type(e).__name__}: {e}"
        else:
            why = "validator blocked rule"
        if not safe:
            store.set_rule_status(rule_id, RuleStatus.REJECTED)
            return PromotionResult(rule_id, False, f"security: {why}")

        # compile -> verify (temp file is removed by build_artifact on its own failure)
        try:
            built = build_artifact(compiler, rule.canonical_text, self.artifact_dir, signing_key=signing_key)
        except Exception as e:
            return PromotionResult(rule_id, False, f"compile failed: {type(e).__name__}: {e}")
        public_key = self.public_key
        if public_key is None and signing_key is not None:
            public_key = signing_key.public_key()
        try:
            verify_artifact(built.tmp_path, built.payload_sha256, built.ed25519_sig,
                            model_geometry(compiler.model), built.geometry, built.seq_len,
                            public_key=public_key,
                            require_signature=cfg.require_signature or signing_key is not None)
        except Exception as e:
            built.tmp_path.unlink(missing_ok=True)
            return PromotionResult(rule_id, False, f"verification failed: {e}")

        # register atomically; on DB failure roll back the row and remove the moved file
        g = built.geometry
        try:
            with store.transaction():
                commit_artifact(built)
                store.insert_cartridge(CartridgeRecord(
                    id=built.cartridge_id, scope=rule.scope, artifact_path=str(built.final_path),
                    source_text=rule.canonical_text, source_text_sha256=sha256_text(rule.canonical_text),
                    payload_sha256=built.payload_sha256, ed25519_sig=built.ed25519_sig, model_id=g.model_id,
                    num_hidden_layers=g.num_hidden_layers, num_key_value_heads=g.num_key_value_heads,
                    head_dim=g.head_dim, rope_theta=g.rope_theta, seq_len=built.seq_len,
                    mount_priority=store.max_priority(rule.scope) + 1, state=CartridgeState.ACTIVE,
                    created_ts=time.time()))
                # Conditional: a concurrent worker that promoted this rule first makes us roll back.
                if store.conn.execute("UPDATE staging_rules SET status='PROMOTED' WHERE id=? AND status='PENDING'",
                                      (rule_id,)).rowcount != 1:
                    raise RuntimeError(f"rule {rule_id} is no longer PENDING (promoted concurrently?)")
        except BaseException:
            built.final_path.unlink(missing_ok=True)
            built.tmp_path.unlink(missing_ok=True)
            raise
        reason = "promoted" + (f"; overrides contradicting {conflicts}" if conflicts else "")
        return PromotionResult(rule_id, True, reason, cartridge_id=built.cartridge_id, conflicts=conflicts)
