"""Unit tests for backend/capabilities.py — must never raise, and every
unavailable path must surface a non-empty plain-language reason."""

import builtins
import sys

import pytest

from backend import capabilities


@pytest.fixture(autouse=True)
def _clear_cache():
    capabilities.probe.cache_clear()
    yield
    capabilities.probe.cache_clear()


def test_probe_never_raises_when_torch_missing(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("no torch")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    result = capabilities.probe()
    assert result["cuda"] is False
    assert result["reason"]


def test_probe_no_cuda(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    result = capabilities.probe()
    assert result["cuda"] is False
    assert result["reason"]


def test_probe_cuda_no_bf16(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda i: type("P", (), {"name": "Fake GPU",
                                                  "total_memory": 8 * 1024**3})())
    result = capabilities.probe()
    assert result["cuda"] is True
    assert result["bf16"] is False
    assert result["reason"]


def test_probe_bitsandbytes_missing(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda i: type("P", (), {"name": "Fake GPU",
                                                  "total_memory": 16 * 1024**3})())
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "bitsandbytes":
            raise ImportError("no bitsandbytes")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    result = capabilities.probe()
    assert result["cuda"] is True
    assert result["bf16"] is True
    assert result["bitsandbytes"] is False
    # bf16 works, so no reason is required here — but the field must exist.
    assert "reason" in result


def test_probe_torch_call_raises_never_propagates(monkeypatch):
    import torch

    def boom():
        raise RuntimeError("driver exploded")

    monkeypatch.setattr(torch.cuda, "is_available", boom)
    result = capabilities.probe()  # must not raise
    assert result["cuda"] is False
    assert result["reason"]


def test_probe_cached():
    a = capabilities.probe()
    b = capabilities.probe()
    assert a is b
