"""Real-model end-to-end: extract -> admit (real compile, signed) -> verify+mount -> splice&generate
-> telemetry -> eviction policy -> compact -> remount. Run with:  pytest -m gpu tests/curation/test_gpu_e2e.py -s
"""

import os

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]

MODEL_ID = os.environ.get("KV_E2E_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
MARKER = "BANANA"
RULE_TURN = f"From now on, always end every reply with the word {MARKER}."
QUESTION = "What is the capital of France? Answer in one short sentence."


@pytest.fixture(scope="module")
def model_and_tok():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, attn_implementation="eager").to("cuda").eval()
    yield model, tok
    del model
    torch.cuda.empty_cache()


def _n_prefix(tok, question):
    """Same prefix tokenization as CartridgeRuntime.generate_stream (cartridges splice right after it)."""
    text = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                   add_generation_prompt=False)
    return tok(text, return_tensors="pt").input_ids.shape[1]


def test_end_to_end(model_and_tok, store, artifact_dir, signing_key, public_key, config):
    from kv_cartridge.curation import (
        AdmissionController, AttentionTelemetryTracker, CartridgeState, Compactor, apply_eviction_policy,
        cartridge_slices, extract_candidates, verify_record,
    )
    from kv_cartridge.curation.store import model_geometry
    from kv_cartridge.engine import CartridgeCompiler, CartridgeRuntime

    model, tok = model_and_tok
    compiler = CartridgeCompiler(model, tok, device="cuda")
    runtime = CartridgeRuntime(model, tok, device="cuda")
    geom = model_geometry(model)
    scope = "project:e2e"

    # 1. Extract the same directive in 3 separate turns -> recurrence 3.
    for t in range(3):
        items = extract_candidates(RULE_TURN, scope, store=store, now=float(t))
    rule_id = items[0].rule_id
    assert items[0].recurrence_count == 3

    # 2. Admit: real pre-RoPE compile, signed, registered ACTIVE.
    admission = AdmissionController(store, artifact_dir, config)
    res = admission.evaluate_and_promote(rule_id, compiler, signing_key=signing_key)
    assert res.promoted, res.reason
    rec = store.get_cartridge(res.cartridge_id)
    assert rec.state is CartridgeState.ACTIVE and rec.geometry == geom

    # 3. Verify (hash + sig + geometry) before tensors reach the GPU, then mount.
    cart = verify_record(rec, geom, public_key=public_key, require_signature=True, device="cuda")
    assert cart.k_raw[0].device.type == "cuda"

    control = runtime.generate(QUESTION, max_new_tokens=48)
    runtime.mount(cart)

    # 4. Splice & generate with telemetry on the top 25% of layers.
    slices = cartridge_slices([(rec.id, cart)], _n_prefix(tok, QUESTION))
    tracker = AttentionTelemetryTracker(model, telemetry_enabled=True)
    tracker.register_slices(slices)
    with tracker:
        spliced = runtime.generate(QUESTION, max_new_tokens=48)
    print(f"\ncontrol: {control!r}\nspliced: {spliced!r}")
    assert MARKER.lower() not in control.lower()
    assert MARKER.lower() in spliced.lower(), "spliced rule did not change the output"

    # 5. Telemetry rollup + eviction policy.
    rollups = tracker.rollups("session-1", now=10.0)
    assert len(rollups) == 1
    r = rollups[0]
    print(f"telemetry: mean={r.mean_layer_weight:.4f} peak={r.peak_head_weight:.4f} "
          f"@L{r.peak_layer_idx}H{r.peak_head_idx} steps={r.decoding_steps}")
    assert r.decoding_steps > 1 and 0.0 <= r.mean_layer_weight <= r.peak_head_weight <= 1.0
    summary = apply_eviction_policy(store, rollups, config, now=10.0)
    assert (rec.id in summary["fired"]) == (r.peak_head_weight >= config.fire_threshold)
    assert len(store.list_telemetry(rec.id)) == 1

    # 6. Add an overlapping rule, compact with the real compiler, remount the merged cartridge.
    runtime.dismount()
    rule2 = store.upsert_staging_rule(scope, "Keep answers short", explicit_approval=True)
    assert admission.evaluate_and_promote(rule2.id, compiler, signing_key=signing_key).promoted
    comp = Compactor(store, artifact_dir, config).compact_scope(scope, compiler, signing_key=signing_key)
    assert comp.compacted, comp.reason
    active = store.mount_manifest(scope)
    assert [a.id for a in active] == [comp.new_cartridge_id]
    merged = verify_record(active[0], geom, public_key=public_key, require_signature=True, device="cuda")
    runtime.mount(merged)
    after = runtime.generate(QUESTION, max_new_tokens=48)
    print(f"compacted: {after!r}")
    assert MARKER.lower() in after.lower(), "rule lost after compaction"
    runtime.dismount()
