"""Shared, lazy and observable BGE-M3 embedding runtime."""

from __future__ import annotations

import threading
from typing import Sequence

from config import (
    EMBED_ALLOW_CPU_FALLBACK,
    EMBED_BATCH_SIZE,
    EMBED_DEVICE,
    EMBED_LOCAL_FILES_ONLY,
    EMBED_MAX_SEQ_LENGTH,
    EMBED_MODEL_NAME,
    EMBED_PRECISION,
)

_model = None
_model_lock = threading.RLock()
_actual_device: str | None = None
_actual_precision: str | None = None


def _resolve_device() -> str:
    requested = EMBED_DEVICE or "cpu"
    if not requested.startswith("cuda"):
        return requested
    import torch

    if torch.cuda.is_available():
        return "cuda:0" if requested == "cuda" else requested
    message = f"EMBED_DEVICE={requested}, but torch.cuda.is_available() is false"
    if EMBED_ALLOW_CPU_FALLBACK:
        print(f"WARNING: {message}; falling back to CPU")
        return "cpu"
    raise RuntimeError(message)


def _resolve_precision(device: str) -> str:
    if not device.startswith("cuda"):
        return "float32"
    if EMBED_PRECISION in {"float16", "fp16"}:
        return "float16"
    if EMBED_PRECISION in {"bfloat16", "bf16"}:
        return "bfloat16"
    return "float32"


def _get_model():
    global _model, _actual_device, _actual_precision
    if _model is not None:
        return _model
    with _model_lock:
        if _model is not None:
            return _model
        import torch
        from sentence_transformers import SentenceTransformer

        device = _resolve_device()
        precision = _resolve_precision(device)
        dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[precision]
        model = SentenceTransformer(
            EMBED_MODEL_NAME,
            device=device,
            local_files_only=EMBED_LOCAL_FILES_ONLY,
            trust_remote_code=True,
            model_kwargs={"torch_dtype": dtype},
        )
        model.max_seq_length = EMBED_MAX_SEQ_LENGTH
        _model = model
        _actual_device = device
        _actual_precision = precision
        return _model


def encode_queries(queries: Sequence[str]) -> list[list[float]]:
    """Encode one or more queries in one guarded GPU batch."""
    if not queries:
        return []
    with _model_lock:
        vectors = _get_model().encode(
            list(queries),
            batch_size=max(1, EMBED_BATCH_SIZE),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    return vectors.tolist()


def get_embedding_runtime_info() -> dict:
    """Return the actual runtime, loading the model only when requested."""
    _get_model()
    info = {
        "model": EMBED_MODEL_NAME,
        "device": _actual_device,
        "precision": _actual_precision,
        "batch_size": max(1, EMBED_BATCH_SIZE),
    }
    if str(_actual_device).startswith("cuda"):
        import torch

        info["allocated_mb"] = round(torch.cuda.memory_allocated() / 1024 / 1024, 1)
        info["reserved_mb"] = round(torch.cuda.memory_reserved() / 1024 / 1024, 1)
    return info
