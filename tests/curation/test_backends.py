"""Backend scaffold: HF adapter routing, SGLang storage key chain and prefix-hit index (no sglang install needed)."""

import hashlib

import pytest

from kv_cartridge.backends import BackendAdapter, HFBackend
from kv_cartridge.backends.sglang_hicache import CartridgeHiCacheStorage, CartridgeIndex, page_keys


def fake_hash(tokens, prior):  # same chaining shape as sglang get_hash_str: digest(prior || tokens)
    return hashlib.sha256(((prior or "") + ",".join(map(str, tokens))).encode()).hexdigest()


def test_page_keys_chain_full_pages_only():
    keys = page_keys(list(range(10)), page_size=4, namespace="scope-ns", hash_fn=fake_hash)
    assert len(keys) == 2  # 10 tokens -> 2 full pages; the partial page is prefilled normally
    assert keys[0] == fake_hash([0, 1, 2, 3], "scope-ns") and keys[1] == fake_hash([4, 5, 6, 7], keys[0])
    assert page_keys(list(range(10)), 4, "other-scope", fake_hash)[0] != keys[0]  # scopes never share pages


def test_index_prefix_hits_and_drop():
    idx = CartridgeIndex()
    idx.add("c1", ["k1", "k2", "k3"])
    assert idx.prefix_hits(["k1", "k2", "x", "k3"]) == 2 and idx.lookup("k3") == ("c1", 2)
    idx.drop("c1")
    assert idx.prefix_hits(["k1"]) == 0


def test_storage_is_read_only():
    st = CartridgeHiCacheStorage(None)
    assert st.set("k") is False and st.batch_set(["k"]) is False and st.batch_set_v1(["a", "b"], None) == [False] * 2
    st.index.add("c1", ["k1"])
    assert st.exists("k1") and st.batch_exists(["k1", "k2"]) == 1
    with pytest.raises(NotImplementedError):
        st.batch_get_v1(["k1"], None)


def test_hf_backend_mounts_only_for_the_request():
    class RT:
        def __init__(self):
            self.mounted, self.calls = [], []

        def dismount(self):
            self.mounted = []

        def mount_multiple(self, carts):
            self.mounted = list(carts)

        def generate_stream(self, messages, max_new_tokens, layout):
            self.calls.append((list(self.mounted), layout))
            yield "ok"

    rt = RT()
    be = HFBackend(rt)
    assert isinstance(be, BackendAdapter)
    assert "".join(be.generate_stream([{"role": "user", "content": "hi"}], ["c1"], 8, "prefix")) == "ok"
    assert rt.calls == [(["c1"], "prefix")] and rt.mounted == []
    with pytest.raises(ValueError):
        list(be.generate_stream([], [], 8, "middle"))
