"""Attention telemetry (exact synthetic metrics + real eager hook path) and the eviction policy."""

import pytest
import torch

from kv_cartridge.curation.schemas import CartridgeRecord, CartridgeState, CurationConfig, TelemetryRollup
from kv_cartridge.curation.telemetry import AttentionTelemetryTracker, apply_eviction_policy, cartridge_slices


def test_cartridge_slices_follow_splice_order():
    class C:  # duck-typed KVCartridge
        metadata = type("M", (), {"virtual_token_length": 10})()

    assert cartridge_slices([("a", 10), ("b", C())], n_prefix=10) == {"a": (10, 20), "b": (20, 30)}


def test_synthetic_weights_give_exact_rollup():
    t = AttentionTelemetryTracker(layer_indices=[2, 3])
    t.register_slices(cartridge_slices([("a", 10), ("b", 10)], n_prefix=10))
    # per (layer, head): per-step mass on cartridge a (token 10) and b (token 20)
    a = {(2, 0): [0.1, 0.2, 0.3], (2, 1): [0, 0, 0], (3, 0): [0, 0, 0], (3, 1): [0.4, 0.6, 0.5]}
    b = {(2, 0): [0.01] * 3, (2, 1): [0.03] * 3, (3, 0): [0.01] * 3, (3, 1): [0.01] * 3}
    for step in range(3):
        for layer in (2, 3):
            w = torch.zeros(1, 2, 2, 32)
            w[0, :, 0, 10:30] = 0.9  # earlier query row must be ignored
            for h in range(2):
                w[0, h, -1, 10] = a[(layer, h)][step]
                w[0, h, -1, 20] = b[(layer, h)][step]
                w[0, h, -1, 5] = 0.5  # prefix mass is not counted
            t.record(layer, w)
    ra, rb = t.rollups("s1", now=1.0)
    assert (ra.cartridge_id, ra.decoding_steps) == ("a", 3)
    assert ra.mean_layer_weight == pytest.approx((0.2 + 0 + 0 + 0.5) / 4)
    assert (ra.peak_head_weight, ra.peak_layer_idx, ra.peak_head_idx) == (pytest.approx(0.5), 3, 1)
    assert rb.mean_layer_weight == pytest.approx(0.015)
    assert (rb.peak_head_weight, rb.peak_layer_idx, rb.peak_head_idx) == (pytest.approx(0.03), 2, 1)
    with pytest.raises(ValueError, match="kv_len"):
        t.record(2, torch.zeros(1, 2, 1, 25))
    t.reset()
    assert t.rollups("s2") == []


def _add(store, cid, state=CartridgeState.ACTIVE):
    store.insert_cartridge(CartridgeRecord(
        id=cid, scope="global", artifact_path=f"/nowhere/{cid}.safetensors", source_text=cid,
        source_text_sha256="x", payload_sha256="x", ed25519_sig=None, model_id="m", num_hidden_layers=4,
        num_key_value_heads=2, head_dim=16, rope_theta=1e4, seq_len=3, mount_priority=1, state=state,
        created_ts=1.0))


def _roll(cid, peak, session):
    return TelemetryRollup(session, cid, float(session), peak / 2, peak, 3, 1, 5)


def test_eviction_policy(store):
    cfg = CurationConfig(evict_after_sessions=3)
    for cid in ("quiet", "busy"):
        _add(store, cid)
    _add(store, "cold", CartridgeState.COLD)
    for s in range(1, 3):
        out = apply_eviction_policy(store, [_roll("quiet", 0.01, s), _roll("busy", 0.2, s),
                                            _roll("cold", 0.01, s), _roll("ghost", 0.01, s)], cfg, now=float(s))
        assert out == {"fired": ["busy"], "dormant": ["quiet"], "evicted": []}
    q = store.get_cartridge("quiet")
    assert q.state == CartridgeState.ACTIVE and q.dormant_sessions == 2
    assert q.utility_score == pytest.approx(0.95 ** 2)
    assert store.get_cartridge("cold").dormant_sessions == 0  # non-ACTIVE untouched

    # quiet fires once: dormancy resets, EMA updates
    apply_eviction_policy(store, [_roll("quiet", 0.1, 3)], cfg, now=3.0)
    q = store.get_cartridge("quiet")
    assert q.dormant_sessions == 0 and q.last_fired_ts == 3.0
    assert q.utility_score == pytest.approx(0.3 * 0.1 + 0.7 * 0.95 ** 2)

    for s in range(4, 6):  # N-1 = 2 quiet sessions: still ACTIVE
        apply_eviction_policy(store, [_roll("quiet", 0.0, s)], cfg, now=float(s))
    assert store.get_cartridge("quiet").state == CartridgeState.ACTIVE
    out = apply_eviction_policy(store, [_roll("quiet", 0.0, 6)], cfg, now=6.0)
    assert out["evicted"] == ["quiet"] and store.get_cartridge("quiet").state == CartridgeState.COLD
    assert [r.id for r in store.mount_manifest()] == ["busy"]
    b = store.get_cartridge("busy")
    assert b.utility_score == pytest.approx(0.3 * 0.2 + 0.7 * (0.3 * 0.2 + 0.7 * 1.0))
    assert len(store.list_telemetry("quiet")) == 6 and len(store.list_telemetry()) == 12


def _tiny(impl):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                      num_key_value_heads=2, vocab_size=100, attn_implementation=impl)
    return LlamaForCausalLM(cfg).eval()


def test_hooks_on_real_eager_model():
    model = _tiny("eager")
    attns = [layer.self_attn for layer in model.model.layers]
    t = AttentionTelemetryTracker(model)
    t.register_slices(cartridge_slices([("a", 4), ("b", 4)], n_prefix=2))
    with t, torch.no_grad():
        assert [bool(a._forward_hooks) for a in attns] == [False, False, False, True]
        model(torch.randint(0, 100, (1, 12)))
        model(torch.randint(0, 100, (1, 12)))
    assert all(not a._forward_hooks for a in attns)
    ra, rb = t.rollups("s")
    for r in (ra, rb):
        assert r.decoding_steps == 2 and r.peak_layer_idx == 3 and 0 <= r.peak_head_idx < 4
        assert 0.0 < r.mean_layer_weight <= r.peak_head_weight <= 1.0
    assert ra.mean_layer_weight + rb.mean_layer_weight <= 1.0 + 1e-6


def test_disabled_tracker_attaches_nothing_and_sdpa_raises():
    model = _tiny("sdpa")
    t = AttentionTelemetryTracker(model, telemetry_enabled=False)
    t.register_slices({"a": (0, 2)})
    with t, torch.no_grad():
        model(torch.randint(0, 100, (1, 5)))
        assert all(not layer.self_attn._forward_hooks for layer in model.model.layers)
    t.record(3, None)
    assert t.rollups("s") == []

    t = AttentionTelemetryTracker(model)
    t.register_slices({"a": (0, 2)})
    with t, torch.no_grad(), pytest.raises(RuntimeError, match="attn_implementation='eager'"):
        model(torch.randint(0, 100, (1, 5)))


def test_pre_splice_pass_is_skipped_but_straddle_raises():
    import pytest
    import torch
    from kv_cartridge.curation.telemetry import AttentionTelemetryTracker

    t = AttentionTelemetryTracker(telemetry_enabled=True)
    t.register_slices({"a": (10, 20)})
    t.record(0, torch.full((1, 2, 3, 10), 0.1))  # prefix-only prefill: kv_len == slice start
    assert t.rollups("s") == []
    with pytest.raises(ValueError):
        t.record(0, torch.full((1, 2, 1, 15), 0.1))  # kv_len inside the slice: misregistered offsets
