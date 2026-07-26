"""Build the Elasticsearch knowledge index directly from portable JSONL chunks."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

import jieba
from elasticsearch import Elasticsearch, helpers


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "pre-data" / "sample" / "aliyun_iot_knowledge.jsonl"
DEFAULT_ES_HOST = os.getenv("ES_HOST", "http://localhost:9200")
DEFAULT_INDEX = os.getenv("ES_INDEX", "iot_aliyun")
DEFAULT_MODEL = os.getenv("EMBED_MODEL_NAME", "BAAI/bge-m3")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import JSONL knowledge chunks directly into Elasticsearch."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--es-host", default=DEFAULT_ES_HOST)
    parser.add_argument("--index", default=DEFAULT_INDEX)
    parser.add_argument("--recreate", action="store_true", help="Delete the target index first.")
    parser.add_argument(
        "--with-vectors",
        action="store_true",
        help="Generate BGE-M3 vectors. Requires sentence-transformers.",
    )
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def load_chunks(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Knowledge file not found: {path}. "
            "Use the bundled sample or pass --input /path/to/chunks.jsonl."
        )
    chunks: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            missing = {"chunk_id", "title", "content"} - set(item)
            if missing:
                raise ValueError(f"{path}:{line_number} missing fields: {sorted(missing)}")
            chunk_id = str(item["chunk_id"]).strip()
            if not chunk_id or chunk_id in seen:
                raise ValueError(f"{path}:{line_number} duplicate or empty chunk_id: {chunk_id!r}")
            seen.add(chunk_id)
            chunks.append(item)
    if not chunks:
        raise ValueError(f"Knowledge file is empty: {path}")
    return chunks


def _resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def encode_vectors(
    texts: list[str],
    *,
    model_name: str,
    device: str,
    batch_size: int,
) -> list[list[float]]:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "--with-vectors requires sentence-transformers. "
            "Run this command in the IoTRAG backend environment."
        ) from exc
    actual_device = _resolve_device(device)
    print(f"Loading embedding model {model_name} on {actual_device}...")
    model = SentenceTransformer(model_name, device=actual_device, trust_remote_code=True)
    model.max_seq_length = 512
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=max(1, batch_size),
    )
    return vectors.tolist()


def index_mapping(vector_dims: int = 1024) -> dict[str, Any]:
    return {
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {
            "properties": {
                "chunk_id": {"type": "keyword"},
                "title": {"type": "text", "fields": {"keyword": {"type": "keyword"}}},
                "section": {"type": "text", "fields": {"keyword": {"type": "keyword"}}},
                "source_url": {"type": "keyword"},
                "category": {"type": "keyword"},
                "handbook_type": {"type": "keyword"},
                "content": {"type": "text", "analyzer": "standard"},
                "keywords": {"type": "text", "analyzer": "standard"},
                "vector": {
                    "type": "dense_vector",
                    "dims": vector_dims,
                    "index": True,
                    "similarity": "cosine",
                },
            }
        },
    }


def wait_for_elasticsearch(es: Elasticsearch, host: str, attempts: int = 30) -> None:
    """Wait through the short period where the container is healthy but HTTP is settling."""
    for attempt in range(1, attempts + 1):
        try:
            if es.ping():
                return
        except Exception:
            pass
        if attempt < attempts:
            time.sleep(2)
    raise RuntimeError(f"Elasticsearch is not reachable after {attempts * 2}s: {host}")


def main() -> None:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    chunks = load_chunks(input_path)
    texts = [str(chunk["content"]) for chunk in chunks]
    keywords = [" ".join(jieba.cut(text, cut_all=False)) for text in texts]
    vectors = (
        encode_vectors(
            texts,
            model_name=args.embedding_model,
            device=args.device,
            batch_size=args.batch_size,
        )
        if args.with_vectors
        else None
    )

    es = Elasticsearch(args.es_host, request_timeout=60)
    wait_for_elasticsearch(es, args.es_host)
    if args.recreate and es.indices.exists(index=args.index):
        es.indices.delete(index=args.index)
    if not es.indices.exists(index=args.index):
        dims = len(vectors[0]) if vectors else 1024
        es.indices.create(index=args.index, **index_mapping(dims))

    def actions():
        for index, chunk in enumerate(chunks):
            source = {
                **chunk,
                "keywords": keywords[index],
            }
            if vectors is not None:
                source["vector"] = vectors[index]
            yield {
                "_op_type": "index",
                "_index": args.index,
                "_id": chunk["chunk_id"],
                "_source": source,
            }

    succeeded, failed = helpers.bulk(es, actions(), raise_on_error=False, stats_only=True)
    es.indices.refresh(index=args.index)
    total = es.count(index=args.index)["count"]
    mode = "BM25 + vector" if vectors is not None else "BM25 sample"
    print(
        f"Imported {succeeded} chunks ({failed} failed) from {input_path} "
        f"into {args.index}; total={total}; mode={mode}."
    )


if __name__ == "__main__":
    main()
