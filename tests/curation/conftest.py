"""Shared CPU-only fixtures for curation tests: a fake compiler with real KVCartridge output."""

import hashlib
from types import SimpleNamespace

import pytest
import torch

from kv_cartridge.curation.schemas import CurationConfig
from kv_cartridge.curation.store import CurationStore, model_geometry
from kv_cartridge.engine import CartridgeMetadata, KVCartridge

TINY_CONFIG = dict(
    _name_or_path="test/tiny", num_hidden_layers=4, num_key_value_heads=2, head_dim=16,
    hidden_size=64, num_attention_heads=4, rope_theta=10000.0,
)


class FakeCompiler:
    """Stands in for CartridgeCompiler: deterministic tensors, seq_len = word count of the text.

    Set `fail_on` to a substring (or "*") to make compile() raise RuntimeError, simulating a crash.
    """

    def __init__(self, **overrides):
        self.model = SimpleNamespace(config=SimpleNamespace(**{**TINY_CONFIG, **overrides}))
        self.calls = []
        self.fail_on = None

    def compile(self, name, instruction_text, description="", carrier_context=None, cartridge_type="generic"):
        self.calls.append(instruction_text)
        if self.fail_on is not None and (self.fail_on == "*" or self.fail_on in instruction_text):
            raise RuntimeError("simulated compiler failure")
        cfg = self.model.config
        vtl = max(1, len(instruction_text.split()))
        g = torch.Generator().manual_seed(int(hashlib.sha256(instruction_text.encode()).hexdigest()[:8], 16))
        shape = (1, cfg.num_key_value_heads, vtl, cfg.head_dim)
        k = [torch.randn(shape, generator=g).to(torch.bfloat16) for _ in range(cfg.num_hidden_layers)]
        v = [torch.randn(shape, generator=g).to(torch.bfloat16) for _ in range(cfg.num_hidden_layers)]
        meta = CartridgeMetadata(
            name=name, description=description, instruction_text=instruction_text, model_id=cfg._name_or_path,
            num_layers=cfg.num_hidden_layers, num_kv_heads=cfg.num_key_value_heads, head_dim=cfg.head_dim,
            virtual_token_length=vtl, cartridge_type=cartridge_type,
        )
        return KVCartridge(meta, k, v)


@pytest.fixture
def store(tmp_path):
    s = CurationStore(tmp_path / "curation.db")
    yield s
    s.close()


@pytest.fixture
def artifact_dir(tmp_path):
    d = tmp_path / "artifacts"
    d.mkdir()
    return d


@pytest.fixture
def compiler():
    return FakeCompiler()


@pytest.fixture
def geometry(compiler):
    return model_geometry(compiler.model)


@pytest.fixture
def config():
    return CurationConfig()


@pytest.fixture
def signing_key():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    return Ed25519PrivateKey.generate()


@pytest.fixture
def public_key(signing_key):
    return signing_key.public_key()
