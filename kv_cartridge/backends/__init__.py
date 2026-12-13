"""Inference backends behind one interface: the frozen Hugging Face path and (scaffold) SGLang HiCache storage."""

from kv_cartridge.backends.base import BackendAdapter, HFBackend

__all__ = ["BackendAdapter", "HFBackend"]
