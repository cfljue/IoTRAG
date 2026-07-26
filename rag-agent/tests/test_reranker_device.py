import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import es_retriever


def test_cuda_device_is_resolved_to_first_gpu(monkeypatch):
    import torch

    monkeypatch.setattr(es_retriever, "RERANK_DEVICE", "cuda")
    monkeypatch.setattr(es_retriever, "RERANK_ALLOW_CPU_FALLBACK", False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert es_retriever._resolve_reranker_device() == "cuda:0"


def test_cuda_unavailable_fails_when_cpu_fallback_is_disabled(monkeypatch):
    import torch

    monkeypatch.setattr(es_retriever, "RERANK_DEVICE", "cuda")
    monkeypatch.setattr(es_retriever, "RERANK_ALLOW_CPU_FALLBACK", False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match=r"torch.cuda.is_available\(\) is false"):
        es_retriever._resolve_reranker_device()
