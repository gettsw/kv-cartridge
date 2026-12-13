"""Foundation checks: staging upsert, scope isolation, artifact build/verify/commit, rollback."""

import pytest

from kv_cartridge.curation.schemas import CartridgeRecord, CartridgeState, sha256_text, text_hash
from kv_cartridge.curation.store import (
    ArtifactVerificationError, build_artifact, commit_artifact, verify_record,
)


def _register(store, built, scope, text, prio):
    store.insert_cartridge(CartridgeRecord(
        id=built.cartridge_id, scope=scope, artifact_path=str(built.final_path), source_text=text,
        source_text_sha256=sha256_text(text), payload_sha256=built.payload_sha256,
        ed25519_sig=built.ed25519_sig, model_id=built.geometry.model_id,
        num_hidden_layers=built.geometry.num_hidden_layers,
        num_key_value_heads=built.geometry.num_key_value_heads, head_dim=built.geometry.head_dim,
        rope_theta=built.geometry.rope_theta, seq_len=built.seq_len, mount_priority=prio, created_ts=1.0))


def test_upsert_dedups_case_insensitively(store):
    a = store.upsert_staging_rule("global", "Always use tabs.", now=1.0)
    b = store.upsert_staging_rule("global", "always   use TABS", now=2.0)
    assert a.id == b.id and b.recurrence_count == 2 and b.last_seen_ts == 2.0


def test_invalid_scope_rejected(store):
    with pytest.raises(ValueError):
        store.upsert_staging_rule("project:", "x")


def test_build_verify_commit_and_scope_isolation(store, compiler, geometry, artifact_dir, signing_key, public_key):
    for scope, text in [("global", "g rule"), ("project:a", "a rule"), ("project:b", "b rule")]:
        built = build_artifact(compiler, text, artifact_dir, signing_key=signing_key)
        assert built.tmp_path.exists() and not built.final_path.exists()
        commit_artifact(built)
        _register(store, built, scope, text, 1)
    mounted = store.mount_manifest("project:a")
    assert [r.scope for r in mounted] == ["global", "project:a"]
    cart = verify_record(mounted[1], geometry, public_key=public_key, require_signature=True)
    assert cart.metadata.virtual_token_length == 2


def test_tamper_and_geometry_mismatch_fail(store, compiler, geometry, artifact_dir, signing_key, public_key):
    built = build_artifact(compiler, "never push to main", artifact_dir, signing_key=signing_key)
    commit_artifact(built)
    _register(store, built, "global", "never push to main", 1)
    rec = store.mount_manifest()[0]
    data = bytearray(built.final_path.read_bytes())
    data[-1] ^= 0xFF
    built.final_path.write_bytes(bytes(data))
    with pytest.raises(ArtifactVerificationError, match="payload_sha256"):
        verify_record(rec, geometry, public_key=public_key)
    other = geometry.__class__(**{**geometry.__dict__, "head_dim": 32})
    data[-1] ^= 0xFF
    built.final_path.write_bytes(bytes(data))
    verify_record(rec, geometry, public_key=public_key)  # restored file verifies again
    with pytest.raises(ArtifactVerificationError, match="Geometry"):
        verify_record(rec, other, public_key=public_key)


def test_failed_compile_leaves_no_temp(compiler, artifact_dir):
    compiler.fail_on = "*"
    with pytest.raises(RuntimeError):
        build_artifact(compiler, "x", artifact_dir)
    assert list(artifact_dir.iterdir()) == []


def test_transaction_rolls_back(store):
    with pytest.raises(RuntimeError):
        with store.transaction():
            store.upsert_staging_rule("global", "rule one")
            raise RuntimeError
    assert store.list_staging_rules() == []
    assert CartridgeState("ACTIVE") is CartridgeState.ACTIVE


def test_same_rule_learned_independently_per_scope(store):
    a = store.upsert_staging_rule("project:a", "Always use strict type hints.", now=1.0)
    b = store.upsert_staging_rule("project:b", "Always use strict type hints.", now=2.0)
    assert a.id != b.id and (a.scope, b.scope) == ("project:a", "project:b") and b.recurrence_count == 1


def test_migrates_old_global_unique_schema(tmp_path):
    import sqlite3

    from kv_cartridge.curation.store import CurationStore

    db = tmp_path / "old.db"
    with sqlite3.connect(db) as c:  # pre-0.2 layout: UNIQUE(text_hash)
        c.execute("CREATE TABLE staging_rules (id TEXT PRIMARY KEY, scope TEXT NOT NULL, canonical_text TEXT NOT NULL,"
                  " text_hash TEXT NOT NULL UNIQUE, recurrence_count INTEGER NOT NULL DEFAULT 1, explicit_approval"
                  " BOOLEAN NOT NULL DEFAULT 0, first_seen_ts REAL NOT NULL, last_seen_ts REAL NOT NULL, status TEXT"
                  " NOT NULL DEFAULT 'PENDING')")
        c.execute("INSERT INTO staging_rules VALUES ('r1','project:a','Always use tabs',?,3,0,1,1,'PROMOTED')",
                  (text_hash("Always use tabs"),))
    store = CurationStore(db)
    assert store.get_staging_rule("r1").recurrence_count == 3
    store.upsert_staging_rule("project:b", "Always use tabs", now=2.0)  # would violate the old constraint
    assert CurationStore(db).get_staging_rule("r1").status.value == "PROMOTED"  # re-open is a no-op
