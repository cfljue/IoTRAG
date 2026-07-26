import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import embedding_runtime


def test_embedding_cuda_device_and_fp16_are_resolved(monkeypatch):
    import torch

    monkeypatch.setattr(embedding_runtime, "EMBED_DEVICE", "cuda")
    monkeypatch.setattr(embedding_runtime, "EMBED_ALLOW_CPU_FALLBACK", False)
    monkeypatch.setattr(embedding_runtime, "EMBED_PRECISION", "float16")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    device = embedding_runtime._resolve_device()
    assert device == "cuda:0"
    assert embedding_runtime._resolve_precision(device) == "float16"


def test_embedding_cuda_unavailable_fails_without_fallback(monkeypatch):
    import torch

    monkeypatch.setattr(embedding_runtime, "EMBED_DEVICE", "cuda")
    monkeypatch.setattr(embedding_runtime, "EMBED_ALLOW_CPU_FALLBACK", False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match=r"torch.cuda.is_available\(\) is false"):
        embedding_runtime._resolve_device()
