from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter
from typing import Any

from config import DEEPSEEK_MODEL, ES_INDEX, PROJECT_ROOT, RERANK_MODEL, VLLM_MODEL
from lab.store import now, store, uid


_PROCESSES: dict[str, subprocess.Popen] = {}


def _start_worker(run_id: str) -> None:
    # A daemon child is isolated from Uvicorn's GIL and is terminated with the
    # API process instead of blocking graceful shutdown. The API rejects a
    # second active run, so a local single-machine demo never oversubscribes.
    finished = [key for key, process in _PROCESSES.items() if process.poll() is not None]
    for key in finished:
        _PROCESSES.pop(key, None)
    log_path = PROJECT_ROOT / "rag-agent" / "evals" / "reports" / "benchmarks" / f"{run_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["IOTRAG_BENCHMARK_WORKER"] = "1"
    source_path = str(PROJECT_ROOT / "rag-agent" / "src")
    environment["PYTHONPATH"] = source_path + os.pathsep + environment.get("PYTHONPATH", "")
    with log_path.open("ab") as output:
        process = subprocess.Popen(
            [sys.executable, "-m", "lab.benchmark_worker", run_id],
            cwd=PROJECT_ROOT / "rag-agent",
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    _PROCESSES[run_id] = process
DEFAULT_RETRIEVAL_VARIANTS = [
    {"key": "bm25", "label": "BM25", "retrieval_mode": "lexical", "rerank": False},
    {"key": "hybrid", "label": "BM25 + BGE-M3 + RRF", "retrieval_mode": "hybrid", "rerank": False},
    {"key": "hybrid_rerank", "label": "混合检索 + Qwen3-Reranker", "retrieval_mode": "hybrid", "rerank": True},
]
SUPPORTED_SUITE_TYPES = {"retrieval", "tool_execution", "memory_ablation", "structured_generation"}


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * percentile) - 1)]


def _retrieval_metrics(ranked_ids: list[str], relevant_ids: list[str], top_k: int = 5) -> dict[str, float]:
    ranked = ranked_ids[:top_k]
    relevant = set(relevant_ids)
    matches = [1 if doc_id in relevant else 0 for doc_id in ranked]
    first_rank = next((index + 1 for index, value in enumerate(matches) if value), None)
    dcg = sum(value / math.log2(index + 2) for index, value in enumerate(matches))
    ideal = [1] * min(len(relevant), top_k)
    idcg = sum(value / math.log2(index + 2) for index, value in enumerate(ideal))
    return {
        "hit_rate_at_1": float(any(matches[:1])),
        "hit_rate_at_3": float(any(matches[:3])),
        "hit_rate_at_5": float(any(matches[:5])),
        "precision_at_5": round(sum(matches) / max(1, len(ranked)), 6),
        "recall_at_5": round(sum(matches) / max(1, len(relevant)), 6),
        "mrr_at_5": round(0.0 if first_rank is None else 1.0 / first_rank, 6),
        "ndcg_at_5": round(0.0 if idcg == 0 else dcg / idcg, 6),
    }


def _bootstrap_mean_ci(values: list[float], *, samples: int = 1000) -> list[float]:
    if not values:
        return [0.0, 0.0]
    rng = random.Random(42)
    means = []
    for _ in range(samples):
        draw = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(draw) / len(draw))
    means.sort()
    return [round(means[int(samples * 0.025)], 6), round(means[min(samples - 1, int(samples * 0.975))], 6)]


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
            text=True, timeout=3, check=True,
        ).stdout.strip()
    except Exception:
        return "unavailable"


def _runtime_snapshot(dataset: dict[str, Any], suite: dict[str, Any]) -> dict[str, Any]:
    hardware: dict[str, Any] = {}
    try:
        import torch
        hardware = {
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except Exception as exc:
        hardware = {"probe_error": str(exc)[:200]}
    prompt_versions = {
        row["prompt_key"]: row["prompt_version_id"]
        for row in store.query(
            """SELECT b.prompt_key,b.prompt_version_id FROM config_aliases a
               JOIN config_prompt_bindings b ON b.config_version_id=a.config_version_id
               WHERE a.alias='production' ORDER BY b.prompt_key"""
        )
    }
    suite_type = suite["suite_type"]
    models: dict[str, Any]
    if suite_type == "retrieval":
        models = {"embedding": "BAAI/bge-m3", "reranker": RERANK_MODEL}
    elif suite_type == "memory_ablation":
        models = {"generation": DEEPSEEK_MODEL, "location": "API"}
    elif suite_type == "structured_generation":
        models = {"generation": VLLM_MODEL, "location": "GPU", "structured_backend": "outlines"}
    else:
        models = {"tool_provider": "MockIoTDAProvider", "location": "local"}
    return {
        "captured_at": now(),
        "git_commit": _git_commit(),
        "dataset_version_id": suite["dataset_version_id"],
        "dataset_sha256": dataset["content_sha256"],
        "dataset_schema_version": dataset["schema_version"],
        "suite_type": suite["suite_type"],
        "prompt_versions": prompt_versions,
        "models": models,
        "benchmark_config": {
            "index": ES_INDEX if suite_type == "retrieval" else None,
            "top_k": 5 if suite_type == "retrieval" else None,
            "variants": json.loads(suite["variant_specs_json"]),
        },
        "hardware": hardware,
        "warmup": True,
        "repeat_count": suite["repeat_count"],
    }


def _labeled_turns(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    labeled = []
    for case in snapshot.get("cases") or []:
        for index, turn in enumerate(case.get("turns") or []):
            expected = turn.get("expected") or {}
            relevant = expected.get("relevant_doc_ids") or expected.get("relevant_document_ids") or []
            if not relevant:
                continue
            labeled.append({
                "case_id": case["case_id"],
                "turn_id": turn.get("turn_id") or f"t{index + 1}",
                "query": turn.get("user_input") or turn.get("query") or "",
                "relevant_doc_ids": list(dict.fromkeys(str(value) for value in relevant)),
            })
    return labeled


def _search(query: str, variant: dict[str, Any]) -> list[dict[str, Any]]:
    from es_retriever import es_hybrid_search, es_lexical_search
    if variant.get("retrieval_mode") == "hybrid":
        return es_hybrid_search(query, top_k=5, rerank=bool(variant.get("rerank")))
    return es_lexical_search(query, top_k=5, rerank=bool(variant.get("rerank")))


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_variant.setdefault(row["variant"], []).append(row)
    result: dict[str, Any] = {}
    for variant, items in by_variant.items():
        metric_names = list(items[0]["metrics"])
        metrics = {
            name: round(sum(item["metrics"][name] for item in items) / len(items), 6)
            for name in metric_names
        }
        metrics["latency_p50_ms"] = round(_percentile([item["latency_ms"] for item in items], 0.5), 3)
        metrics["latency_p95_ms"] = round(_percentile([item["latency_ms"] for item in items], 0.95), 3)
        confidence_intervals = {
            name: _bootstrap_mean_ci([item["metrics"][name] for item in items])
            for name in metric_names
        }
        result[variant] = {
            "labeled_query_count": len({(item["case_id"], item["turn_id"]) for item in items}),
            "sample_count": len(items),
            "metrics": metrics,
            "bootstrap_95ci": confidence_intervals,
        }
    return result


def _persist_specialized_rows(run_id: str, rows: list[dict[str, Any]]) -> None:
    for row in rows:
        store.execute(
            """INSERT INTO benchmark_case_results
               (id,run_id,case_id,turn_id,variant,repeat_index,status,ranked_doc_ids_json,metrics_json,latency_ms,error_summary)
               VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            (
                uid("bcr"), run_id, row["case_id"], row["turn_id"], row["variant"],
                row["repeat_index"], row["status"],
                json.dumps(row.get("output") or {}, ensure_ascii=False),
                json.dumps(row.get("metrics") or {}, ensure_ascii=False),
                row["latency_ms"], row.get("error_summary"),
            ),
        )


def _run_specialized(
    run: dict[str, Any],
    suite: dict[str, Any],
    dataset: dict[str, Any],
) -> dict[str, Any]:
    from lab.specialized_benchmarks import (
        MEMORY_VARIANTS,
        STRUCTURED_VARIANTS,
        TOOL_EXECUTION_VARIANTS,
        run_memory_ablation,
        run_structured_generation,
        run_tool_execution,
    )

    snapshot = json.loads(dataset["snapshot_json"])
    configured = json.loads(suite["variant_specs_json"]) or []
    repeats = max(1, min(5, int(suite["repeat_count"])))
    suite_type = suite["suite_type"]
    if suite_type == "tool_execution":
        report = run_tool_execution(snapshot, configured or TOOL_EXECUTION_VARIANTS, repeats)
    elif suite_type == "memory_ablation":
        report = run_memory_ablation(snapshot, configured or MEMORY_VARIANTS, repeats)
    elif suite_type == "structured_generation":
        report = run_structured_generation(snapshot, configured or STRUCTURED_VARIANTS, repeats)
    else:
        raise ValueError(f"暂不支持的 Benchmark 类型: {suite_type}")
    rows = report["case_results"]
    _persist_specialized_rows(run["id"], rows)
    scored = [row for row in rows if row.get("metrics")]
    if not scored:
        failures = [row.get("error_summary") for row in rows if row.get("error_summary")]
        raise RuntimeError(f"所有专项样本均执行失败：{(failures or ['unknown'])[0]}")
    report["repeat_count"] = repeats
    report["failed_sample_count"] = sum(row["status"] != "completed" for row in rows)
    report["variant_results"] = _aggregate(scored)
    if suite_type == "tool_execution":
        serial = report["variant_results"].get("serial", {}).get("metrics", {}).get("latency_p50_ms", 0)
        parallel = report["variant_results"].get("parallel", {}).get("metrics", {}).get("latency_p50_ms", 0)
        report["comparison"] = {
            "parallel_speedup": round(serial / parallel, 3) if parallel else 0.0,
            "latency_reduction_rate": round((serial - parallel) / serial, 6) if serial else 0.0,
        }
        parallel_metrics = report["variant_results"].get("parallel", {}).get("metrics")
        if parallel_metrics is not None:
            parallel_metrics["parallel_speedup"] = report["comparison"]["parallel_speedup"]
            parallel_metrics["latency_reduction_rate"] = report["comparison"]["latency_reduction_rate"]
    return report


def _run_retrieval(run: dict[str, Any], suite: dict[str, Any], dataset: dict[str, Any]) -> dict[str, Any]:
    snapshot = json.loads(dataset["snapshot_json"])
    labeled = _labeled_turns(snapshot)
    if not labeled:
        raise ValueError("该 Dataset Version 没有 relevant_doc_ids 标注，无法计算真实检索指标")
    variants = json.loads(suite["variant_specs_json"]) or DEFAULT_RETRIEVAL_VARIANTS
    repeats = max(1, min(5, int(suite["repeat_count"])))

    # Warmup is excluded from latency and metrics.
    for variant in variants:
        _search(labeled[0]["query"], variant)

    report_rows: list[dict[str, Any]] = []
    for repeat_index in range(1, repeats + 1):
        for item in labeled:
            for variant in variants:
                started = perf_counter()
                try:
                    documents = _search(item["query"], variant)
                    latency_ms = (perf_counter() - started) * 1000
                    ranked_ids = [str(row.get("chunk_id") or "") for row in documents]
                    metrics = _retrieval_metrics(ranked_ids, item["relevant_doc_ids"])
                    status, error = "completed", None
                except Exception as exc:
                    latency_ms = (perf_counter() - started) * 1000
                    ranked_ids, metrics, status, error = [], {}, "failed", str(exc)[:500]
                row = {
                    **item,
                    "variant": variant["key"],
                    "repeat_index": repeat_index,
                    "ranked_doc_ids": ranked_ids,
                    "metrics": metrics,
                    "latency_ms": round(latency_ms, 3),
                    "status": status,
                    "error_summary": error,
                }
                report_rows.append(row)
                store.execute(
                    """INSERT INTO benchmark_case_results
                       (id,run_id,case_id,turn_id,variant,repeat_index,status,ranked_doc_ids_json,metrics_json,latency_ms,error_summary)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                    (uid("bcr"), run["id"], item["case_id"], item["turn_id"], variant["key"], repeat_index,
                     status, json.dumps(ranked_ids, ensure_ascii=False), json.dumps(metrics, ensure_ascii=False), latency_ms, error),
                )
    completed = [row for row in report_rows if row["status"] == "completed"]
    if not completed:
        raise RuntimeError("所有检索基准样本均执行失败")
    return {
        "suite_type": "retrieval",
        "labeled_query_count": len(labeled),
        "repeat_count": repeats,
        "variants": variants,
        "variant_results": _aggregate(completed),
        "failed_sample_count": len(report_rows) - len(completed),
        "case_results": report_rows,
    }


def _report_path(run_id: str) -> Path:
    return PROJECT_ROOT / "rag-agent" / "evals" / "reports" / "benchmarks" / f"{run_id}.json"


def _run_benchmark(run_id: str) -> None:
    benchmark_started = perf_counter()
    # Keep the API process responsive even when CPU fallback is used. The
    # benchmark itself runs in a spawned process and receives a bounded share
    # of CPU threads instead of competing with Uvicorn for every core.
    try:
        import torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    run = store.one("SELECT * FROM benchmark_runs WHERE id=?", (run_id,))
    if not run:
        return
    suite = store.one("SELECT * FROM benchmark_suites WHERE id=?", (run["suite_id"],))
    dataset = store.one("SELECT * FROM eval_dataset_versions WHERE id=?", (suite["dataset_version_id"],)) if suite else None
    if not suite or not dataset:
        store.execute(
            "UPDATE benchmark_runs SET status='failed',error_summary=?,completed_at=?,duration_ms=? WHERE id=?",
            ("Suite 或 Dataset Version 不存在", now(), round((perf_counter() - benchmark_started) * 1000, 3), run_id),
        )
        return
    started_at = now()
    runtime = _runtime_snapshot(dataset, suite)
    store.execute(
        "UPDATE benchmark_runs SET status='running',git_commit=?,runtime_snapshot_json=?,started_at=? WHERE id=?",
        (runtime["git_commit"], json.dumps(runtime, ensure_ascii=False), started_at, run_id),
    )
    try:
        if suite["suite_type"] == "retrieval":
            report = _run_retrieval(run, suite, dataset)
        else:
            report = _run_specialized(run, suite, dataset)
        duration_ms = round((perf_counter() - benchmark_started) * 1000, 3)
        report.update({"run_id": run_id, "suite_id": suite["id"], "dataset_version_id": suite["dataset_version_id"], "dataset_sha256": dataset["content_sha256"], "runtime_snapshot": runtime, "duration_ms": duration_ms, "generated_at": datetime.now(timezone.utc).isoformat()})
        path = _report_path(run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        store.execute(
            "UPDATE benchmark_runs SET status='completed',metrics_json=?,report_path=?,completed_at=?,duration_ms=? WHERE id=?",
            (json.dumps(report["variant_results"], ensure_ascii=False), str(path.relative_to(PROJECT_ROOT)), now(), duration_ms, run_id),
        )
    except Exception as exc:
        store.execute(
            "UPDATE benchmark_runs SET status='failed',error_summary=?,completed_at=?,duration_ms=? WHERE id=?",
            (str(exc)[:1000], now(), round((perf_counter() - benchmark_started) * 1000, 3), run_id),
        )


def create_benchmark_suite(
    *,
    name: str,
    dataset_version_id: str,
    suite_type: str = "retrieval",
    repeat_count: int = 3,
    variants: list[dict[str, Any]] | None = None,
) -> tuple[str, str]:
    if suite_type not in SUPPORTED_SUITE_TYPES:
        raise ValueError(f"不支持的 Benchmark 类型: {suite_type}")
    suite_id, run_id, created = uid("bench_suite"), uid("bench"), now()
    if variants:
        specs = variants
    elif suite_type == "retrieval":
        specs = DEFAULT_RETRIEVAL_VARIANTS
    else:
        from lab.specialized_benchmarks import (
            MEMORY_VARIANTS,
            STRUCTURED_VARIANTS,
            TOOL_EXECUTION_VARIANTS,
        )
        specs = {
            "tool_execution": TOOL_EXECUTION_VARIANTS,
            "memory_ablation": MEMORY_VARIANTS,
            "structured_generation": STRUCTURED_VARIANTS,
        }[suite_type]
    with store.conn() as db:
        db.execute(
            "INSERT INTO benchmark_suites(id,name,suite_type,dataset_version_id,variant_specs_json,repeat_count,created_at) VALUES(?,?,?,?,?,?,?)",
            (suite_id, name, suite_type, dataset_version_id, json.dumps(specs, ensure_ascii=False), max(1, min(5, repeat_count)), created),
        )
        db.execute("INSERT INTO benchmark_runs(id,suite_id,status,created_at) VALUES(?,?,?,?)", (run_id, suite_id, "queued", created))
    _start_worker(run_id)
    return suite_id, run_id


def create_retrieval_suite(*, name: str, dataset_version_id: str, repeat_count: int = 3, variants: list[dict[str, Any]] | None = None) -> tuple[str, str]:
    return create_benchmark_suite(
        name=name,
        dataset_version_id=dataset_version_id,
        suite_type="retrieval",
        repeat_count=repeat_count,
        variants=variants,
    )


def submit_benchmark(run_id: str) -> None:
    _start_worker(run_id)
