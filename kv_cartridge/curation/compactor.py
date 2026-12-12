"""Offline compaction ("sleep" cycle): merge a scope's ACTIVE cartridges into one verified artifact."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, List, Optional, Union

from kv_cartridge.curation.schemas import (
    CartridgeRecord,
    CartridgeState,
    CompactionResult,
    CurationConfig,
    canonicalize,
    contradicts,
    sha256_text,
    text_hash,
)
from kv_cartridge.curation.admission import default_validator
from kv_cartridge.curation.store import (
    CurationStore,
    build_artifact,
    commit_artifact,
    model_geometry,
    verify_artifact,
)


def default_merge_fn(texts: List[str]) -> str:
    """Deterministic merge of source texts ordered by ascending mount_priority.

    Each line is one rule. A later rule removes every earlier rule it duplicates (same text_hash) or
    contradicts, so the higher-priority/newer entry always wins and keeps its later position.
    """
    kept: List[str] = []
    for text in texts:
        for line in text.splitlines():
            rule = canonicalize(line)
            if not rule:
                continue
            h = text_hash(rule)
            kept = [k for k in kept if text_hash(k) != h and not contradicts(k, rule)]
            kept.append(rule)
    return "\n".join(kept)


class Compactor:
    def __init__(self, store: CurationStore, artifact_dir: Union[str, Path],
                 config: CurationConfig = CurationConfig(), public_key=None):
        self.store = store
        self.artifact_dir = Path(artifact_dir)
        self.config = config
        self.public_key = public_key

    def _active(self, scope: str) -> List[CartridgeRecord]:
        return self.store.list_cartridges(scope=scope, state=CartridgeState.ACTIVE)

    def needs_compaction(self, scope: str) -> bool:
        active = self._active(scope)
        return (len(active) > self.config.max_active_per_scope
                or sum(r.seq_len for r in active) > self.config.max_scope_tokens)

    def compact_scope(self, scope: str, compiler, merge_fn: Optional[Callable[[List[str]], str]] = None,
                      signing_key=None, validator_fn: Optional[Callable[[str], bool]] = None) -> CompactionResult:
        """Never raises on pipeline failure: returns compacted=False with the reason, manifest untouched."""
        active = self._active(scope)
        before = sum(r.seq_len for r in active)
        if len(active) < 2:
            return CompactionResult(scope, False, f"nothing to compact ({len(active)} ACTIVE)",
                                    seq_len_before=before)
        built = None
        try:
            tampered = [r.id for r in active if sha256_text(r.source_text) != r.source_text_sha256]
            if tampered:  # never re-sign text that no longer matches what admission approved
                raise ValueError(f"source_text_sha256 mismatch for {tampered}")
            merged = (merge_fn or default_merge_fn)([r.source_text for r in active])
            if not merged.strip():
                raise ValueError("merge_fn returned empty text")
            if not (validator_fn or default_validator)(merged):  # an LLM merge_fn is untrusted output
                raise ValueError("validator blocked merged text")
            built = build_artifact(compiler, merged, self.artifact_dir, signing_key=signing_key)
            public_key = self.public_key
            if public_key is None and signing_key is not None:
                public_key = signing_key.public_key()
            verify_artifact(built.tmp_path, built.payload_sha256, built.ed25519_sig,
                            expected=model_geometry(compiler.model), recorded=built.geometry,
                            seq_len=built.seq_len, public_key=public_key,
                            require_signature=self.config.require_signature or signing_key is not None)
            g = built.geometry
            with self.store.transaction():
                # The manifest may have changed while we compiled; never archive what we did not merge.
                if [r.id for r in self._active(scope)] != [r.id for r in active]:
                    raise RuntimeError("ACTIVE set changed during compaction")
                commit_artifact(built)
                self.store.insert_cartridge(CartridgeRecord(
                    id=built.cartridge_id, scope=scope, artifact_path=str(built.final_path),
                    source_text=merged, source_text_sha256=sha256_text(merged),
                    payload_sha256=built.payload_sha256, ed25519_sig=built.ed25519_sig,
                    model_id=g.model_id, num_hidden_layers=g.num_hidden_layers,
                    num_key_value_heads=g.num_key_value_heads, head_dim=g.head_dim, rope_theta=g.rope_theta,
                    seq_len=built.seq_len, mount_priority=self.store.max_priority(scope) + 1,
                    state=CartridgeState.ACTIVE, utility_score=1.0, created_ts=time.time()))
                for r in active:  # old files are kept on disk for rollback
                    self.store.update_cartridge(r.id, state=CartridgeState.ARCHIVED)
        except Exception as e:
            if built is not None:  # both paths are unique to this run, so removing them is safe
                built.tmp_path.unlink(missing_ok=True)
                built.final_path.unlink(missing_ok=True)
            return CompactionResult(scope, False, f"compaction failed: {type(e).__name__}: {e}",
                                    seq_len_before=before)
        return CompactionResult(scope, True, f"merged {len(active)} cartridges",
                                new_cartridge_id=built.cartridge_id, archived_ids=[r.id for r in active],
                                seq_len_before=before, seq_len_after=built.seq_len)
