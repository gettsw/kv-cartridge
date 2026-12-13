"""L3 turn buffer queries and the cached-tensor mutation guard on a real (tiny, CPU) Qwen2 splice."""

import torch

from kv_cartridge.engine import CartridgeMetadata, CartridgeRuntime, KVCartridge


def test_pending_scopes_respect_min_turns_and_idle(store):
    for i in range(3):
        store.log_turn("project:a", f"turn {i}", "ok", now=100.0 + i)
    store.log_turn("project:b", "one", "ok", now=100.0)
    store.log_turn("project:c", "late", "ok", now=500.0)
    store.log_turn("project:c", "late", "ok", now=500.0)
    store.log_turn("project:c", "late", "ok", now=500.0)
    assert store.list_scopes_with_pending_turns(3, idle_before_ts=200.0) == ["project:a"]  # c not idle, b too few
    ids = [t.id for t in store.get_unconsolidated_turns("project:a")]
    store.mark_turns_consolidated(ids, 300.0)
    assert store.get_unconsolidated_turns("project:a") == []
    assert store.list_scopes_with_pending_turns(1, idle_before_ts=1000.0) == ["project:b", "project:c"]


def test_splice_and_decode_never_mutate_cached_cartridge():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    model = Qwen2ForCausalLM(cfg).eval()
    rt = CartridgeRuntime(model, tokenizer=None, device="cpu")
    shape = (1, 2, 5, 16)
    cart = KVCartridge(CartridgeMetadata(name="c", description="", instruction_text="x", model_id="tiny",
                                         num_layers=2, num_kv_heads=2, head_dim=16, virtual_token_length=5),
                       [torch.randn(shape) for _ in range(2)], [torch.randn(shape) for _ in range(2)])
    before = [t.clone() for t in cart.k_raw + cart.v_slice]
    rt.mount_multiple([cart])
    with torch.no_grad():
        ids = torch.tensor([[1, 2, 3]])
        prefix = model(input_ids=ids, use_cache=True).past_key_values
        cache = rt.splice_kv(prefix, 3)
        for step in range(3):  # decode steps append to the spliced DynamicCache
            pos = 3 + 5 + step
            cache = model(input_ids=torch.tensor([[4]]), position_ids=torch.tensor([[pos]]),
                          attention_mask=torch.ones((1, pos + 1)), past_key_values=cache,
                          use_cache=True).past_key_values
    assert all(torch.equal(a, b) for a, b in zip(before, cart.k_raw + cart.v_slice))
