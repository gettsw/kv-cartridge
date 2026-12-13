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


def _tiny_qwen():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    return Qwen2ForCausalLM(cfg).eval()


def test_prefix_layout_is_exact_when_cartridge_is_compiled_at_position_zero():
    """Cartridge captured from T alone, spliced at [0, L): one pass over the prompt must match the plain text run of
    T + prompt. (Real cartridges are compiled inside a carrier turn, so in production prefix is an approximation.)"""
    from kv_cartridge.engine import CartridgeCompiler

    model = _tiny_qwen()
    t_ids, p_ids = torch.tensor([[5, 9, 11, 3, 7]]), torch.tensor([[12, 4, 30]])
    k, v = CartridgeCompiler(model, tokenizer=None, device="cpu").capture_pre_rope_kv(t_ids, 0, 5)
    cart = KVCartridge(CartridgeMetadata(name="t", description="", instruction_text="t", model_id="tiny", num_layers=2,
                                         num_kv_heads=2, head_dim=16, virtual_token_length=5), k, v)
    rt = CartridgeRuntime(model, tokenizer=None, device="cpu")
    rt.mount_multiple([cart])
    with torch.no_grad():
        want = model(input_ids=torch.cat([t_ids, p_ids], dim=1)).logits[:, -3:]
        got = model(input_ids=p_ids, position_ids=torch.arange(5, 8).unsqueeze(0), attention_mask=torch.ones((1, 8)),
                    past_key_values=rt.prefix_cache(), use_cache=True).logits
    assert torch.allclose(want, got, atol=1e-5), (want - got).abs().max()


def test_system_slot_prefix_is_exact_with_cached_head():
    """head (live, KV cached once) + cartridge captured right after head + tail in one pass == plain text run."""
    from kv_cartridge.engine import CartridgeCompiler

    model = _tiny_qwen()
    head, t_ids, tail = torch.tensor([[1, 2]]), torch.tensor([[5, 9, 11]]), torch.tensor([[12, 4, 30, 8]])
    k, v = CartridgeCompiler(model, tokenizer=None, device="cpu").capture_pre_rope_kv(
        torch.cat([head, t_ids], dim=1), 2, 5)
    cart = KVCartridge(CartridgeMetadata(name="t", description="", instruction_text="t", model_id="tiny", num_layers=2,
                                         num_kv_heads=2, head_dim=16, virtual_token_length=3), k, v)
    rt = CartridgeRuntime(model, tokenizer=None, device="cpu")
    rt.mount_multiple([cart])
    with torch.no_grad():
        want = model(input_ids=torch.cat([head, t_ids, tail], dim=1)).logits[:, -4:]
        cache = rt.prefix_cache(head)
        assert cache.get_seq_length() == 5
        got = model(input_ids=tail, position_ids=torch.arange(5, 9).unsqueeze(0), attention_mask=torch.ones((1, 9)),
                    past_key_values=cache, use_cache=True).logits
    assert torch.allclose(want, got, atol=1e-5), (want - got).abs().max()


def test_system_slot_split_puts_cartridge_where_system_text_goes():
    from types import SimpleNamespace

    tmpl = lambda msgs, **kw: "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in msgs) + "<assistant>"
    rt = CartridgeRuntime(model=None, tokenizer=SimpleNamespace(apply_chat_template=tmpl), device="cpu")
    assert rt.system_slot([{"role": "user", "content": "hi"}]) == ("<system>", "</system><user>hi</user><assistant>")
    assert rt.system_slot([{"role": "system", "content": "be terse"}, {"role": "user", "content": "hi"}]) == \
        ("<system>", "be terse</system><user>hi</user><assistant>")


def test_prefix_cache_kept_tensors_survive_decoding():
    model = _tiny_qwen()
    shape = (1, 2, 4, 16)
    cart = KVCartridge(CartridgeMetadata(name="c", description="", instruction_text="x", model_id="tiny", num_layers=2,
                                         num_kv_heads=2, head_dim=16, virtual_token_length=4),
                       [torch.randn(shape) for _ in range(2)], [torch.randn(shape) for _ in range(2)])
    rt = CartridgeRuntime(model, tokenizer=None, device="cpu")
    rt.mount_multiple([cart])
    first = rt.prefix_cache()
    kept = [(k.clone(), v.clone()) for k, v in rt._prefix_kv]
    with torch.no_grad():
        cache = first
        for step in range(3):
            pos = 4 + step
            cache = model(input_ids=torch.tensor([[7]]), position_ids=torch.tensor([[pos]]),
                          attention_mask=torch.ones((1, pos + 1)), past_key_values=cache,
                          use_cache=True).past_key_values
    assert all(torch.equal(a, b) and torch.equal(c, d) for (a, c), (b, d) in zip(kept, rt._prefix_kv))
    ptr = rt._prefix_kv[0][0].data_ptr()
    again = rt.prefix_cache()  # same mounted set: rotated tensors reused (not recomputed), handed out as clones
    assert again is not first and rt._prefix_kv[0][0].data_ptr() == ptr
    assert again.layers[0].keys.data_ptr() != ptr and again.layers[0].keys.shape[2] == 4
    rt.prefix_cache(torch.tensor([[1, 2]]))  # another head (prefix vs prefix0) must not evict the first one
    rt.prefix_cache()
    assert rt._prefix_kv[0][0].data_ptr() == ptr  # alternating layouts reuse, as in the A/B profiler
