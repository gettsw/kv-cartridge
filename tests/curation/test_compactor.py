"""Offline compaction: merge, verify, atomic swap, and rollback on compile/DB failure."""

import pytest

from kv_cartridge.curation.compactor import Compactor, default_merge_fn
from kv_cartridge.curation.schemas import CartridgeRecord, CartridgeState, CurationConfig, sha256_text
from kv_cartridge.curation.store import build_artifact, commit_artifact, verify_record

SCOPE = "project:test"
P1 = "always use tabs for indentation"
P2 = "run the linter before committing\nAlways use tabs for indentation."  # duplicates P1
P3 = "never use tabs for indentation"


def _seed(store, compiler, artifact_dir, scope, text, prio, signing_key=None):
    built = build_artifact(compiler, text, artifact_dir, signing_key=signing_key)
    commit_artifact(built)
    g = built.geometry
    store.insert_cartridge(CartridgeRecord(
        id=built.cartridge_id, scope=scope, artifact_path=str(built.final_path), source_text=text,
        source_text_sha256=sha256_text(text), payload_sha256=built.payload_sha256,
        ed25519_sig=built.ed25519_sig, model_id=g.model_id, num_hidden_layers=g.num_hidden_layers,
        num_key_value_heads=g.num_key_value_heads, head_dim=g.head_dim, rope_theta=g.rope_theta,
        seq_len=built.seq_len, mount_priority=prio, created_ts=float(prio)))
    return built.cartridge_id


@pytest.fixture
def seeded(store, compiler, artifact_dir, signing_key):
    ids = [_seed(store, compiler, artifact_dir, SCOPE, t, p, signing_key) for p, t in enumerate([P1, P2, P3], 1)]
    other = _seed(store, compiler, artifact_dir, "project:other", P1, 1, signing_key)
    return ids, other


def _snapshot(store):
    return [(r.id, r.scope, r.state, r.mount_priority) for r in store.list_cartridges()]


def test_compacts_overlapping_scope(store, compiler, artifact_dir, signing_key, public_key, geometry, seeded):
    ids, other = seeded
    res = Compactor(store, artifact_dir).compact_scope(SCOPE, compiler, signing_key=signing_key)
    assert res.compacted, res.reason
    assert res.archived_ids == ids and res.seq_len_after < res.seq_len_before == 20
    new = store.get_cartridge(res.new_cartridge_id)
    assert new.source_text == "run the linter before committing\nnever use tabs for indentation"
    assert new.mount_priority == 4 and new.state is CartridgeState.ACTIVE and new.artifact_path.endswith(".safetensors")
    verify_record(new, geometry, public_key=public_key, require_signature=True)
    for i in ids:
        old = store.get_cartridge(i)
        assert old.state is CartridgeState.ARCHIVED and (artifact_dir / f"{i}.safetensors").exists()
    assert [r.id for r in store.mount_manifest(SCOPE)] == [new.id]
    assert store.get_cartridge(other).state is CartridgeState.ACTIVE
    assert not list(artifact_dir.glob(".*.tmp.safetensors"))


def test_compile_failure_leaves_manifest_intact(store, compiler, artifact_dir, seeded):
    before, files = _snapshot(store), sorted(artifact_dir.iterdir())
    compiler.fail_on = "*"
    res = Compactor(store, artifact_dir).compact_scope(SCOPE, compiler)
    assert not res.compacted and "simulated compiler failure" in res.reason
    assert _snapshot(store) == before and sorted(artifact_dir.iterdir()) == files


def test_db_failure_after_commit_rolls_back_and_removes_file(store, compiler, artifact_dir, signing_key,
                                                             seeded, monkeypatch):
    before, files = _snapshot(store), sorted(artifact_dir.iterdir())

    def boom(rec):
        assert (artifact_dir / f"{rec.id}.safetensors").exists()  # failure really is after os.replace
        raise RuntimeError("db down")

    monkeypatch.setattr(store, "insert_cartridge", boom)
    res = Compactor(store, artifact_dir).compact_scope(SCOPE, compiler, signing_key=signing_key)
    assert not res.compacted and "db down" in res.reason
    assert _snapshot(store) == before and sorted(artifact_dir.iterdir()) == files


def test_needs_compaction_thresholds_and_noop(store, compiler, artifact_dir):
    c = Compactor(store, artifact_dir, CurationConfig(max_active_per_scope=2, max_scope_tokens=10))
    assert not c.needs_compaction(SCOPE)
    _seed(store, compiler, artifact_dir, SCOPE, "one two three", 1)
    res = c.compact_scope(SCOPE, compiler)
    assert not res.compacted and res.new_cartridge_id is None and len(store.list_cartridges(SCOPE)) == 1
    _seed(store, compiler, artifact_dir, SCOPE, "four five", 2)
    assert not c.needs_compaction(SCOPE)  # 2 cartridges, 5 tokens
    _seed(store, compiler, artifact_dir, SCOPE, "six", 3)
    assert c.needs_compaction(SCOPE)  # count 3 > 2
    tokens = Compactor(store, artifact_dir, CurationConfig(max_active_per_scope=9, max_scope_tokens=5))
    assert tokens.needs_compaction(SCOPE)  # 6 tokens > 5


def test_default_merge_fn_dedup_and_conflicts():
    assert default_merge_fn(["a rule", "b rule\nA RULE.", "c rule"]) == "b rule\nA RULE\nc rule"
    assert default_merge_fn([P1, "keep me", P3]) == f"keep me\n{P3}"
    assert default_merge_fn([P3, P1]) == P1  # the later (higher-priority) entry always wins
    assert default_merge_fn(["", "  \n"]) == ""
