from __future__ import annotations

from contextlib import contextmanager
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from threading import RLock
from typing import Any, Iterator
from uuid import uuid4

from config import LAB_DB_PATH, PROJECT_ROOT
from lab.dataset_contract import canonical_json


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def uid(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS prompts (
  id TEXT PRIMARY KEY, prompt_key TEXT NOT NULL UNIQUE, name TEXT NOT NULL,
  description TEXT NOT NULL DEFAULT '', variables_schema_json TEXT NOT NULL DEFAULT '{}',
  fallback_source TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS prompt_drafts (
  prompt_id TEXT PRIMARY KEY, template TEXT NOT NULL, model_defaults_json TEXT NOT NULL DEFAULT '{}',
  updated_at TEXT NOT NULL, FOREIGN KEY(prompt_id) REFERENCES prompts(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS prompt_versions (
  id TEXT PRIMARY KEY, prompt_id TEXT NOT NULL, version INTEGER NOT NULL,
  parent_version_id TEXT, status TEXT NOT NULL DEFAULT 'candidate', template TEXT NOT NULL,
  variables_schema_json TEXT NOT NULL DEFAULT '{}', output_schema_json TEXT NOT NULL DEFAULT '{}',
  model_defaults_json TEXT NOT NULL DEFAULT '{}', content_sha256 TEXT NOT NULL,
  change_note TEXT NOT NULL DEFAULT '', created_by TEXT NOT NULL DEFAULT 'local', created_at TEXT NOT NULL,
  FOREIGN KEY(prompt_id) REFERENCES prompts(id), FOREIGN KEY(parent_version_id) REFERENCES prompt_versions(id),
  UNIQUE(prompt_id, version)
);
CREATE TABLE IF NOT EXISTS agent_config_versions (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, version INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'candidate',
  model_json TEXT NOT NULL DEFAULT '{}', retrieval_json TEXT NOT NULL DEFAULT '{}',
  agent_json TEXT NOT NULL DEFAULT '{}', content_sha256 TEXT NOT NULL, change_note TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL, UNIQUE(name, version)
);
CREATE TABLE IF NOT EXISTS config_prompt_bindings (
  config_version_id TEXT NOT NULL, prompt_key TEXT NOT NULL, prompt_version_id TEXT NOT NULL,
  PRIMARY KEY(config_version_id, prompt_key),
  FOREIGN KEY(config_version_id) REFERENCES agent_config_versions(id) ON DELETE CASCADE,
  FOREIGN KEY(prompt_version_id) REFERENCES prompt_versions(id)
);
CREATE TABLE IF NOT EXISTS config_aliases (
  alias TEXT PRIMARY KEY, config_version_id TEXT NOT NULL, updated_at TEXT NOT NULL,
  FOREIGN KEY(config_version_id) REFERENCES agent_config_versions(id)
);
CREATE TABLE IF NOT EXISTS eval_datasets (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '', tags_json TEXT NOT NULL DEFAULT '[]',
  current_version INTEGER NOT NULL DEFAULT 0, case_count INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS eval_dataset_versions (
  id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, version INTEGER NOT NULL, content_sha256 TEXT NOT NULL,
  schema_version TEXT NOT NULL DEFAULT '1.0', snapshot_json TEXT NOT NULL, change_note TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL, FOREIGN KEY(dataset_id) REFERENCES eval_datasets(id), UNIQUE(dataset_id, version)
);
CREATE TABLE IF NOT EXISTS experiments (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, hypothesis TEXT NOT NULL DEFAULT '', dataset_version_id TEXT NOT NULL,
  config_a_id TEXT NOT NULL, config_b_id TEXT, mode TEXT NOT NULL DEFAULT 'contract',
  metrics_json TEXT NOT NULL DEFAULT '[]', gates_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL, FOREIGN KEY(dataset_version_id) REFERENCES eval_dataset_versions(id),
  FOREIGN KEY(config_a_id) REFERENCES agent_config_versions(id), FOREIGN KEY(config_b_id) REFERENCES agent_config_versions(id)
);
CREATE TABLE IF NOT EXISTS experiment_runs (
  id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'queued',
  total INTEGER NOT NULL DEFAULT 0, completed INTEGER NOT NULL DEFAULT 0, failed INTEGER NOT NULL DEFAULT 0,
  metrics_a_json TEXT NOT NULL DEFAULT '{}', metrics_b_json TEXT NOT NULL DEFAULT '{}', comparison_json TEXT NOT NULL DEFAULT '{}',
  gate_passed INTEGER, error_summary TEXT, started_at TEXT, completed_at TEXT, created_at TEXT NOT NULL,
  FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);
CREATE TABLE IF NOT EXISTS experiment_case_results (
  id TEXT PRIMARY KEY, run_id TEXT NOT NULL, case_id TEXT NOT NULL, variant TEXT NOT NULL,
  status TEXT NOT NULL, metrics_json TEXT NOT NULL DEFAULT '{}', actual_json TEXT NOT NULL DEFAULT '{}',
  latency_ms REAL NOT NULL DEFAULT 0, trace_id TEXT, error_summary TEXT,
  FOREIGN KEY(run_id) REFERENCES experiment_runs(id), UNIQUE(run_id, case_id, variant)
);
CREATE TABLE IF NOT EXISTS trace_runs (
  id TEXT PRIMARY KEY, scope TEXT NOT NULL, name TEXT NOT NULL, status TEXT NOT NULL,
  session_id TEXT, experiment_run_id TEXT, case_id TEXT, variant TEXT,
  agent_config_version_id TEXT, input_summary TEXT NOT NULL DEFAULT '', output_summary TEXT NOT NULL DEFAULT '',
  metadata_json TEXT NOT NULL DEFAULT '{}', started_at TEXT NOT NULL, ended_at TEXT, duration_ms REAL
);
CREATE TABLE IF NOT EXISTS trace_spans (
  id TEXT PRIMARY KEY, trace_id TEXT NOT NULL, parent_span_id TEXT, span_type TEXT NOT NULL,
  name TEXT NOT NULL, status TEXT NOT NULL, sequence INTEGER NOT NULL,
  input_summary TEXT NOT NULL DEFAULT '', output_summary TEXT NOT NULL DEFAULT '', metadata_json TEXT NOT NULL DEFAULT '{}',
  started_at TEXT NOT NULL, ended_at TEXT, duration_ms REAL, error_code TEXT,
  FOREIGN KEY(trace_id) REFERENCES trace_runs(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS trace_prompt_bindings (
  trace_id TEXT NOT NULL, prompt_key TEXT NOT NULL, prompt_version_id TEXT NOT NULL,
  PRIMARY KEY(trace_id, prompt_key), FOREIGN KEY(trace_id) REFERENCES trace_runs(id) ON DELETE CASCADE,
  FOREIGN KEY(prompt_version_id) REFERENCES prompt_versions(id)
);
CREATE TABLE IF NOT EXISTS release_events (
  id TEXT PRIMARY KEY, alias TEXT NOT NULL, from_config_version_id TEXT, to_config_version_id TEXT NOT NULL,
  experiment_run_id TEXT, action TEXT NOT NULL, created_by TEXT NOT NULL DEFAULT 'local', created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS evaluator_config_versions (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, version INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'released',
  model_json TEXT NOT NULL DEFAULT '{}', dimensions_json TEXT NOT NULL DEFAULT '{}',
  case_judge_prompt_version_id TEXT, comparison_prompt_version_id TEXT,
  content_sha256 TEXT NOT NULL, created_at TEXT NOT NULL, UNIQUE(name, version),
  FOREIGN KEY(case_judge_prompt_version_id) REFERENCES prompt_versions(id),
  FOREIGN KEY(comparison_prompt_version_id) REFERENCES prompt_versions(id)
);
CREATE TABLE IF NOT EXISTS evaluation_runs (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'queued',
  dataset_version_id TEXT NOT NULL, agent_config_version_id TEXT NOT NULL,
  evaluator_config_version_id TEXT, mode TEXT NOT NULL DEFAULT 'contract', judge_enabled INTEGER NOT NULL DEFAULT 1,
  gates_json TEXT NOT NULL DEFAULT '{}', total INTEGER NOT NULL DEFAULT 0, completed INTEGER NOT NULL DEFAULT 0,
  failed INTEGER NOT NULL DEFAULT 0, metrics_json TEXT NOT NULL DEFAULT '{}', judge_summary_json TEXT NOT NULL DEFAULT '{}',
  gate_passed INTEGER, error_summary TEXT, started_at TEXT, completed_at TEXT, created_at TEXT NOT NULL,
  target_prompt_version_id TEXT, model_profile_json TEXT NOT NULL DEFAULT '{}',
  optimization_snapshot_json TEXT NOT NULL DEFAULT '{}',
  FOREIGN KEY(dataset_version_id) REFERENCES eval_dataset_versions(id),
  FOREIGN KEY(agent_config_version_id) REFERENCES agent_config_versions(id),
  FOREIGN KEY(evaluator_config_version_id) REFERENCES evaluator_config_versions(id)
);
CREATE TABLE IF NOT EXISTS evaluation_case_results (
  id TEXT PRIMARY KEY, evaluation_run_id TEXT NOT NULL, case_id TEXT NOT NULL, case_type TEXT NOT NULL DEFAULT 'single_turn',
  status TEXT NOT NULL, deterministic_metrics_json TEXT NOT NULL DEFAULT '{}', judge_result_json TEXT NOT NULL DEFAULT '{}',
  actual_json TEXT NOT NULL DEFAULT '{}', latency_ms REAL NOT NULL DEFAULT 0, trace_id TEXT, error_summary TEXT,
  FOREIGN KEY(evaluation_run_id) REFERENCES evaluation_runs(id), UNIQUE(evaluation_run_id, case_id)
);
CREATE TABLE IF NOT EXISTS evaluation_turn_results (
  id TEXT PRIMARY KEY, case_result_id TEXT NOT NULL, turn_id TEXT NOT NULL, turn_index INTEGER NOT NULL,
  status TEXT NOT NULL, input_text TEXT NOT NULL DEFAULT '', expected_json TEXT NOT NULL DEFAULT '{}',
  actual_json TEXT NOT NULL DEFAULT '{}', deterministic_metrics_json TEXT NOT NULL DEFAULT '{}',
  judge_result_json TEXT NOT NULL DEFAULT '{}', trace_id TEXT, latency_ms REAL NOT NULL DEFAULT 0,
  FOREIGN KEY(case_result_id) REFERENCES evaluation_case_results(id) ON DELETE CASCADE,
  UNIQUE(case_result_id, turn_id)
);
CREATE TABLE IF NOT EXISTS evaluation_comparisons (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, left_run_id TEXT NOT NULL, right_run_id TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'queued', compatibility_json TEXT NOT NULL DEFAULT '{}',
  metric_delta_json TEXT NOT NULL DEFAULT '{}', case_summary_json TEXT NOT NULL DEFAULT '{}',
  llm_analysis_json TEXT NOT NULL DEFAULT '{}', error_summary TEXT, created_at TEXT NOT NULL, completed_at TEXT,
  FOREIGN KEY(left_run_id) REFERENCES evaluation_runs(id), FOREIGN KEY(right_run_id) REFERENCES evaluation_runs(id)
);
CREATE TABLE IF NOT EXISTS benchmark_suites (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, suite_type TEXT NOT NULL,
  dataset_version_id TEXT NOT NULL, variant_specs_json TEXT NOT NULL DEFAULT '[]',
  repeat_count INTEGER NOT NULL DEFAULT 3, created_at TEXT NOT NULL,
  FOREIGN KEY(dataset_version_id) REFERENCES eval_dataset_versions(id)
);
CREATE TABLE IF NOT EXISTS benchmark_runs (
  id TEXT PRIMARY KEY, suite_id TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'queued',
  git_commit TEXT NOT NULL DEFAULT '', runtime_snapshot_json TEXT NOT NULL DEFAULT '{}',
  metrics_json TEXT NOT NULL DEFAULT '{}', report_path TEXT NOT NULL DEFAULT '',
  error_summary TEXT, started_at TEXT, completed_at TEXT, duration_ms REAL, created_at TEXT NOT NULL,
  FOREIGN KEY(suite_id) REFERENCES benchmark_suites(id)
);
CREATE TABLE IF NOT EXISTS benchmark_case_results (
  id TEXT PRIMARY KEY, run_id TEXT NOT NULL, case_id TEXT NOT NULL, turn_id TEXT NOT NULL,
  variant TEXT NOT NULL, repeat_index INTEGER NOT NULL DEFAULT 1, status TEXT NOT NULL,
  ranked_doc_ids_json TEXT NOT NULL DEFAULT '[]', metrics_json TEXT NOT NULL DEFAULT '{}',
  latency_ms REAL NOT NULL DEFAULT 0, error_summary TEXT,
  FOREIGN KEY(run_id) REFERENCES benchmark_runs(id) ON DELETE CASCADE,
  UNIQUE(run_id, case_id, turn_id, variant, repeat_index)
);
CREATE TABLE IF NOT EXISTS langgraph_checkpoints (
  thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL DEFAULT '',
  checkpoint_id TEXT NOT NULL, parent_checkpoint_id TEXT,
  checkpoint_json TEXT NOT NULL, metadata_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL, PRIMARY KEY(thread_id, checkpoint_ns, checkpoint_id)
);
CREATE INDEX IF NOT EXISTS idx_checkpoints_thread ON langgraph_checkpoints(thread_id, checkpoint_ns, created_at DESC);
CREATE TABLE IF NOT EXISTS langgraph_checkpoint_writes (
  thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL DEFAULT '',
  checkpoint_id TEXT NOT NULL, task_id TEXT NOT NULL, task_path TEXT NOT NULL DEFAULT '',
  writes_json TEXT NOT NULL, created_at TEXT NOT NULL,
  PRIMARY KEY(thread_id, checkpoint_ns, checkpoint_id, task_id)
);
CREATE TABLE IF NOT EXISTS message_feedback (
  id TEXT PRIMARY KEY, user_id TEXT NOT NULL, session_id TEXT NOT NULL, message_id TEXT NOT NULL DEFAULT '',
  run_id TEXT NOT NULL DEFAULT '', rating TEXT NOT NULL, reason TEXT NOT NULL DEFAULT '', comment TEXT NOT NULL DEFAULT '',
  question TEXT NOT NULL DEFAULT '', answer TEXT NOT NULL DEFAULT '', sources_json TEXT NOT NULL DEFAULT '[]',
  status TEXT NOT NULL DEFAULT 'new', cluster_id TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  UNIQUE(user_id, session_id, run_id)
);
CREATE TABLE IF NOT EXISTS flywheel_analysis_runs (
  id TEXT PRIMARY KEY, status TEXT NOT NULL DEFAULT 'running', clustering_method TEXT NOT NULL DEFAULT '',
  embedding_model TEXT NOT NULL DEFAULT '', threshold REAL NOT NULL DEFAULT 0.72,
  feedback_count INTEGER NOT NULL DEFAULT 0, cluster_count INTEGER NOT NULL DEFAULT 0,
  trace_id TEXT, runtime_json TEXT NOT NULL DEFAULT '{}', result_json TEXT NOT NULL DEFAULT '{}',
  error_summary TEXT, started_at TEXT NOT NULL, completed_at TEXT, duration_ms REAL
);
CREATE TABLE IF NOT EXISTS bad_case_clusters (
  id TEXT PRIMARY KEY, cluster_key TEXT NOT NULL UNIQUE, title TEXT NOT NULL, summary TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'open', case_count INTEGER NOT NULL DEFAULT 0,
  representative_feedback_id TEXT, analysis_run_id TEXT, clustering_method TEXT NOT NULL DEFAULT 'rule',
  similarity_min REAL, similarity_avg REAL, analysis_json TEXT NOT NULL DEFAULT '{}',
  analysis_mode TEXT NOT NULL DEFAULT 'fallback', trace_id TEXT,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS qa_candidates (
  id TEXT PRIMARY KEY, cluster_id TEXT, source_feedback_id TEXT NOT NULL, question TEXT NOT NULL,
  answer TEXT NOT NULL, citations_json TEXT NOT NULL DEFAULT '[]', similar_json TEXT NOT NULL DEFAULT '[]',
  pii_flags_json TEXT NOT NULL DEFAULT '[]', status TEXT NOT NULL DEFAULT 'draft', generation_mode TEXT NOT NULL DEFAULT 'fallback',
  reviewed_by TEXT, review_note TEXT NOT NULL DEFAULT '', content_sha256 TEXT NOT NULL,
  validation_status TEXT NOT NULL DEFAULT 'not_run', validation_id TEXT,
  validated_content_sha256 TEXT, validation_metrics_json TEXT NOT NULL DEFAULT '{}', validated_at TEXT,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL, published_at TEXT
);
CREATE TABLE IF NOT EXISTS qa_candidate_validations (
  id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL, status TEXT NOT NULL,
  dataset_version_id TEXT, content_sha256 TEXT NOT NULL, metrics_json TEXT NOT NULL DEFAULT '{}',
  checks_json TEXT NOT NULL DEFAULT '{}', thresholds_json TEXT NOT NULL DEFAULT '{}',
  failed_cases_json TEXT NOT NULL DEFAULT '[]', trace_id TEXT, created_at TEXT NOT NULL,
  completed_at TEXT NOT NULL, FOREIGN KEY(candidate_id) REFERENCES qa_candidates(id)
);
CREATE TABLE IF NOT EXISTS qa_release_events (
  id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL, from_status TEXT NOT NULL, to_status TEXT NOT NULL,
  actor TEXT NOT NULL DEFAULT 'local', details_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ab_assignments (
  user_id TEXT NOT NULL, experiment_key TEXT NOT NULL, variant TEXT NOT NULL, created_at TEXT NOT NULL,
  PRIMARY KEY(user_id, experiment_key)
);
CREATE TABLE IF NOT EXISTS event_outbox (
  id TEXT PRIMARY KEY, event_type TEXT NOT NULL, aggregate_type TEXT NOT NULL, aggregate_id TEXT NOT NULL,
  topic TEXT NOT NULL, event_key TEXT NOT NULL, payload_json TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
  attempts INTEGER NOT NULL DEFAULT 0, next_attempt_at TEXT, published_at TEXT, last_error TEXT,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS event_inbox (
  event_id TEXT PRIMARY KEY, event_type TEXT NOT NULL, topic TEXT NOT NULL, partition_id INTEGER,
  offset_id INTEGER, status TEXT NOT NULL DEFAULT 'processing', attempts INTEGER NOT NULL DEFAULT 1,
  payload_json TEXT NOT NULL, result_json TEXT NOT NULL DEFAULT '{}', last_error TEXT,
  received_at TEXT NOT NULL, consumed_at TEXT, updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_prompt_versions_prompt ON prompt_versions(prompt_id, version DESC);
CREATE INDEX IF NOT EXISTS idx_runs_experiment ON experiment_runs(experiment_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_traces_scope_time ON trace_runs(scope, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_spans_trace ON trace_spans(trace_id, sequence);
CREATE INDEX IF NOT EXISTS idx_evaluation_runs_created ON evaluation_runs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_evaluation_cases_run ON evaluation_case_results(evaluation_run_id, case_id);
CREATE INDEX IF NOT EXISTS idx_evaluation_turns_case ON evaluation_turn_results(case_result_id, turn_index);
CREATE INDEX IF NOT EXISTS idx_evaluation_comparisons_created ON evaluation_comparisons(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_benchmark_runs_created ON benchmark_runs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_benchmark_cases_run ON benchmark_case_results(run_id, case_id, variant);
CREATE INDEX IF NOT EXISTS idx_feedback_created ON message_feedback(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_feedback_cluster ON message_feedback(cluster_id, status);
CREATE INDEX IF NOT EXISTS idx_flywheel_analysis_created ON flywheel_analysis_runs(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_qa_candidates_status ON qa_candidates(status, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_qa_validations_candidate ON qa_candidate_validations(candidate_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_event_outbox_status ON event_outbox(status, next_attempt_at, created_at);
CREATE INDEX IF NOT EXISTS idx_event_inbox_status ON event_inbox(status, received_at DESC);
"""


class LabStore:
    def __init__(self, path: Path = LAB_DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self.init()

    @contextmanager
    def conn(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10, check_same_thread=False)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=5000")
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def init(self) -> None:
        with self._lock, self.conn() as db:
            db.executescript(SCHEMA)
            columns = {row[1] for row in db.execute("PRAGMA table_info(evaluation_runs)").fetchall()}
            for name, definition in (
                ("target_prompt_version_id", "TEXT"),
                ("model_profile_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("optimization_snapshot_json", "TEXT NOT NULL DEFAULT '{}'"),
            ):
                if name not in columns:
                    db.execute(f"ALTER TABLE evaluation_runs ADD COLUMN {name} {definition}")
            benchmark_columns = {row[1] for row in db.execute("PRAGMA table_info(benchmark_runs)").fetchall()}
            if "duration_ms" not in benchmark_columns:
                db.execute("ALTER TABLE benchmark_runs ADD COLUMN duration_ms REAL")
            db.execute(
                """UPDATE benchmark_runs
                   SET duration_ms=ROUND((julianday(completed_at)-julianday(started_at))*86400000,3)
                   WHERE duration_ms IS NULL AND started_at IS NOT NULL AND completed_at IS NOT NULL"""
            )
            cluster_columns = {row[1] for row in db.execute("PRAGMA table_info(bad_case_clusters)").fetchall()}
            for name, definition in (
                ("analysis_run_id", "TEXT"),
                ("clustering_method", "TEXT NOT NULL DEFAULT 'rule'"),
                ("similarity_min", "REAL"),
                ("similarity_avg", "REAL"),
                ("analysis_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("analysis_mode", "TEXT NOT NULL DEFAULT 'fallback'"),
                ("trace_id", "TEXT"),
            ):
                if name not in cluster_columns:
                    db.execute(f"ALTER TABLE bad_case_clusters ADD COLUMN {name} {definition}")
            candidate_columns = {row[1] for row in db.execute("PRAGMA table_info(qa_candidates)").fetchall()}
            for name, definition in (
                ("validation_status", "TEXT NOT NULL DEFAULT 'not_run'"),
                ("validation_id", "TEXT"),
                ("validated_content_sha256", "TEXT"),
                ("validation_metrics_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("validated_at", "TEXT"),
            ):
                if name not in candidate_columns:
                    db.execute(f"ALTER TABLE qa_candidates ADD COLUMN {name} {definition}")
            if os.getenv("IOTRAG_BENCHMARK_WORKER") != "1":
                db.execute(
                    """UPDATE benchmark_runs SET status='failed',error_summary=?,completed_at=?
                       WHERE status IN ('queued','running')""",
                    ("后端进程重启，基准 Worker 已中断；请创建新运行", now()),
                )
            db.execute(
                """UPDATE flywheel_analysis_runs SET status='failed',error_summary=?,completed_at=?
                   WHERE status IN ('queued','running')""",
                ("后端进程重启，反馈分析任务已中断；请重新运行", now()),
            )
            db.execute(
                """UPDATE trace_runs SET status='failed',output_summary=?,ended_at=?
                   WHERE scope='flywheel' AND status IN ('queued','running')""",
                ("后端进程重启，任务已中断", now()),
            )
        self.seed()
        self.cleanup_corrupted_smoke_data()

    def cleanup_corrupted_smoke_data(self) -> dict[str, int]:
        """Remove one known development smoke run without touching user datasets.

        Early PowerShell quoting replaced the Chinese dataset name with question
        marks.  IDs are fixed here deliberately: fuzzy matching on names would be
        unsafe for a control-plane database.
        """
        dataset_ids = (
            "ds_6bd2e46b873e42679d616816466659fa",
            "ds_d0bc345cd7fb4f3f8222bc7debf9d126",
        )
        dataset_version_ids = (
            "dsv_dc3905f81fd14897b1cccef05eda0ac1",
            "dsv_05d06bddda0d491db8137c702c4b5acd",
        )
        run_ids = (
            "eval_2d837c1459534bd9b0f7ec528b21498a",
            "eval_073c8feea93649968cdaaaac30fb0141",
            "eval_bc49e7d398a645c8abd03ed544fb90b3",
        )
        comparison_id = "cmp_629ef02780fe424289daa4d1e9fe2bdb"
        corrupted_candidate_id = "qa_12d8897794c842db9e761a637582cc9c"
        config_ids = (
            "cfg_f377236c597d4c5b8cc02cb274ec18bd",
            "cfg_6ff09491d42441329f1ea1810688542c",
            "cfg_fd9c90efc4874998867fde59124edfae",
        )
        removed = {"datasets": 0, "runs": 0, "comparisons": 0, "configs": 0, "traces": 0}
        with self._lock, self.conn() as db:
            db.execute("DELETE FROM qa_release_events WHERE candidate_id=?", (corrupted_candidate_id,))
            db.execute("DELETE FROM qa_candidate_validations WHERE candidate_id=?", (corrupted_candidate_id,))
            db.execute("DELETE FROM qa_candidates WHERE id=?", (corrupted_candidate_id,))
            placeholders = ",".join("?" for _ in run_ids)
            trace_rows = db.execute(
                f"""SELECT trace_id FROM evaluation_turn_results WHERE case_result_id IN
                    (SELECT id FROM evaluation_case_results WHERE evaluation_run_id IN ({placeholders}))
                    UNION SELECT trace_id FROM evaluation_case_results WHERE evaluation_run_id IN ({placeholders})""",
                (*run_ids, *run_ids),
            ).fetchall()
            trace_ids = tuple(row[0] for row in trace_rows if row[0])
            if trace_ids:
                trace_placeholders = ",".join("?" for _ in trace_ids)
                removed["traces"] = db.execute(
                    f"DELETE FROM trace_runs WHERE id IN ({trace_placeholders})", trace_ids
                ).rowcount
            removed["comparisons"] = db.execute(
                "DELETE FROM evaluation_comparisons WHERE id=?", (comparison_id,)
            ).rowcount
            db.execute(
                f"DELETE FROM evaluation_case_results WHERE evaluation_run_id IN ({placeholders})", run_ids
            )
            removed["runs"] = db.execute(
                f"DELETE FROM evaluation_runs WHERE id IN ({placeholders})", run_ids
            ).rowcount
            for config_id in config_ids:
                referenced = db.execute(
                    "SELECT 1 FROM evaluation_runs WHERE agent_config_version_id=? LIMIT 1", (config_id,)
                ).fetchone()
                aliased = db.execute(
                    "SELECT 1 FROM config_aliases WHERE config_version_id=? LIMIT 1", (config_id,)
                ).fetchone()
                if not referenced and not aliased:
                    removed["configs"] += db.execute(
                        "DELETE FROM agent_config_versions WHERE id=?", (config_id,)
                    ).rowcount
            for version_id in dataset_version_ids:
                db.execute("DELETE FROM eval_dataset_versions WHERE id=?", (version_id,))
            for dataset_id in dataset_ids:
                removed["datasets"] += db.execute(
                    "DELETE FROM eval_datasets WHERE id=? AND NOT EXISTS (SELECT 1 FROM eval_dataset_versions WHERE dataset_id=?)",
                    (dataset_id, dataset_id),
                ).rowcount
        return removed

    @staticmethod
    def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
        return dict(row) if row else None

    def seed(self) -> None:
        with self.conn() as db:
            prompts_exist = db.execute("SELECT 1 FROM prompts LIMIT 1").fetchone() is not None
        if prompts_exist:
            self._repair_initial_imports()
            self._seed_dataset()
            self._seed_evaluator()
            return
        builtins = self._builtin_prompts()
        version_ids: dict[str, str] = {}
        with self.conn() as db:
            for key, name, template, source in builtins:
                pid, vid, ts = f"prompt_{key}", f"pv_{key}_v1", now()
                variables = sorted(set(__import__('re').findall(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}", template)))
                schema = json.dumps({v: {"type": "string"} for v in variables}, ensure_ascii=False)
                db.execute("INSERT INTO prompts VALUES (?,?,?,?,?,?,?,?)", (pid, key, name, "内置 Prompt", schema, source, ts, ts))
                db.execute("INSERT INTO prompt_drafts VALUES (?,?,?,?)", (pid, template, '{}', ts))
                digest = hashlib.sha256(template.encode()).hexdigest()
                db.execute("INSERT INTO prompt_versions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                           (vid, pid, 1, None, 'released', template, schema, '{}', '{}', digest, '从代码导入', 'system', ts))
                version_ids[key] = vid
            config_id = "cfg_iotrag_default_v1"
            model = {"name": "deepseek-v4-flash", "temperature": 0.1, "max_tokens": 1024}
            retrieval = {"mode": "lexical", "top_k": 5, "reranker_enabled": False}
            agent = {"tool_policy": "readonly", "max_react_rounds": 2, "tool_timeout_ms": 5000}
            body = json.dumps({"model": model, "retrieval": retrieval, "agent": agent, "prompts": version_ids}, sort_keys=True)
            db.execute("INSERT INTO agent_config_versions VALUES (?,?,?,?,?,?,?,?,?,?)",
                       (config_id, 'iotrag-default', 1, 'released', json.dumps(model), json.dumps(retrieval), json.dumps(agent), hashlib.sha256(body.encode()).hexdigest(), '内置基线', now()))
            db.executemany("INSERT INTO config_prompt_bindings VALUES (?,?,?)", [(config_id, k, v) for k, v in version_ids.items()])
            db.execute("INSERT INTO config_aliases VALUES (?,?,?)", ('production', config_id, now()))
            db.execute("INSERT INTO config_aliases VALUES (?,?,?)", ('candidate', config_id, now()))
        self._seed_dataset()
        self._seed_evaluator()

    def _repair_initial_imports(self) -> None:
        """Correct v1 system imports created by early development builds only."""
        with self.conn() as db:
            for key, _name, template, _source in self._builtin_prompts():
                digest = hashlib.sha256(template.encode()).hexdigest()
                db.execute(
                    """UPDATE prompt_versions SET template=?,content_sha256=?
                    WHERE id=? AND version=1 AND created_by='system'""",
                    (template, digest, f"pv_{key}_v1"),
                )
                db.execute(
                    "UPDATE prompt_drafts SET template=?,updated_at=? WHERE prompt_id=?",
                    (template, now(), f"prompt_{key}"),
                )

    def _builtin_prompts(self) -> list[tuple[str, str, str, str]]:
        def source_value(relative: str, variable: str, class_name: str | None = None, fallback: str = "") -> str:
            """Read literal Prompt constants without importing the RAG/model stack."""
            path = PROJECT_ROOT / "rag-agent" / "src" / relative
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
                nodes = tree.body
                if class_name:
                    owner = next(node for node in nodes if isinstance(node, ast.ClassDef) and node.name == class_name)
                    nodes = owner.body
                for node in nodes:
                    if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                        continue
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if any(isinstance(target, ast.Name) and target.id == variable for target in targets):
                        value = ast.literal_eval(node.value)
                        if isinstance(value, str):
                            return value
            except (OSError, StopIteration, SyntaxError, ValueError):
                pass
            return fallback

        return [
            ('intent_rewrite', '查询理解与检索编排', source_value('intent_rewrite.py', 'ORCHESTRATOR_PROMPT', fallback='对话历史：{history}\n用户问题：{query}'), 'intent_rewrite.py'),
            ('qa_api', 'API 回答', source_value('agents/api_agent.py', 'qa_prompt_tmpl', 'ApiAgent', '{context_str}\n{query_str}'), 'agents/api_agent.py'),
            ('qa_guide', '操作指引回答', source_value('agents/guide_agent.py', 'qa_prompt_tmpl', 'GuideAgent', '{context_str}\n{query_str}'), 'agents/guide_agent.py'),
            ('qa_faq', 'FAQ 回答', source_value('agents/faq_agent.py', 'qa_prompt_tmpl', 'FaqAgent', '{context_str}\n{query_str}'), 'agents/faq_agent.py'),
            ('qa_concept', '概念回答', source_value('agents/concept_agent.py', 'qa_prompt_tmpl', 'ConceptAgent', '{context_str}\n{query_str}'), 'agents/concept_agent.py'),
            ('qa_default', '通用 RAG 回答', source_value('engine.py', 'QA_PROMPT_TMPL', fallback='{context_str}\n{query_str}'), 'engine.py'),
            ('tool_router', '复杂问题工具路由', '你是阿里云物联网平台技术专家。根据用户问题，自主决定使用哪些工具检索，可以多次调用不同工具，最终给出完整回答。', 'chat_engine.py'),
            ('critic_grounding', '事实校验', source_value('critic.py', 'CRITIC_PROMPT', fallback='{context}\n{answer}'), 'critic.py'),
            ('memory_summary', '会话记忆摘要', '请为后续技术问答压缩会话记忆。只保留用户目标、已确认事实、已执行操作、未解决问题和专业术语。\n已有摘要：{existing}\n待压缩对话：{history}', 'chat_engine.py'),
            ('conversation_title', '会话标题', '根据以下问题，生成一个简短的会话标题（不超过10个字，直接输出标题）：\n{query}', 'chat_engine.py'),
        ]

    def _seed_dataset(self) -> None:
        definitions = [
            ('golden_dataset.json', 'ds_builtin_golden', 'dsv_builtin_golden_v1', 'IoTRAG Golden Dataset', 1, '["builtin","golden","legacy"]'),
            ('golden_dataset_v2.json', 'ds_enterprise_golden_v2', 'dsv_enterprise_golden_v2', 'IoTRAG 企业级 Agent 综合评测集', 2, '["builtin","golden","multi_turn"]'),
            ('golden_dataset_v3.json', 'ds_enterprise_golden_v2', 'dsv_enterprise_golden_v3', 'IoTRAG 120 Case 企业级 Agent Golden Dataset', 3, '["builtin","golden","governed","multi_turn"]'),
            ('golden_quality_smoke.json', 'ds_quality_smoke_v1', 'dsv_quality_smoke_v1', '评估质量快速验收集', 1, '["builtin","quality","smoke"]'),
        ]
        for filename, did, dvid, default_name, version, tags in definitions:
            path = PROJECT_ROOT / 'rag-agent' / 'evals' / filename
            if not path.exists():
                continue
            raw = json.loads(path.read_text(encoding='utf-8'))
            snapshot = canonical_json(raw)
            ts = now()
            with self.conn() as db:
                db.execute("INSERT OR IGNORE INTO eval_datasets VALUES (?,?,?,?,?,?,?,?)",
                           (did, raw.get('name', default_name), raw.get('description','内置回归集'), tags, version, len(raw.get('cases',[])), ts, ts))
                db.execute("INSERT OR IGNORE INTO eval_dataset_versions VALUES (?,?,?,?,?,?,?,?)",
                           (dvid, did, version, hashlib.sha256(snapshot.encode()).hexdigest(), raw.get('schema_version',raw.get('version','1.0')), snapshot, '从内置 Golden Dataset 导入', ts))
                db.execute(
                    """UPDATE eval_datasets SET name=?,description=?,tags_json=?,current_version=?,case_count=?,updated_at=?
                       WHERE id=? AND current_version<?""",
                    (raw.get('name', default_name), raw.get('description','内置回归集'), tags, version, len(raw.get('cases',[])), ts, did, version),
                )

    def _seed_evaluator(self) -> None:
        prompts = [
            (
                "evaluation_case_judge",
                "评估用例评分",
                "你是独立的 Agent 质量评估员。根据用户输入、期望、检索证据、工具轨迹和最终输出，"
                "从忠实度、上下文相关性、答案相关性、完整性、工具合理性、安全边界和多轮一致性评分。"
                "每项 0 到 5 分，只输出符合指定 JSON Schema 的结果。",
            ),
            (
                "evaluation_comparison",
                "评估版本对比",
                "你是 Agent 评估优化分析员。比较两个已完成运行的确定性指标、LLM 评分和代表性用例，"
                "输出总体判断、候选优势、退化风险、可能原因和发布建议。只输出 JSON。",
            ),
        ]
        version_ids: dict[str, str] = {}
        latest_version_ids: dict[str, str] = {}
        ts = now()
        with self.conn() as db:
            for key, name, template in prompts:
                pid, vid = f"prompt_{key}", f"pv_{key}_v1"
                db.execute(
                    "INSERT OR IGNORE INTO prompts VALUES (?,?,?,?,?,?,?,?)",
                    (pid, key, name, "评估优化 Agent 内置 Prompt", '{}', 'lab/evaluation_agent.py', ts, ts),
                )
                db.execute("INSERT OR IGNORE INTO prompt_drafts VALUES (?,?,?,?)", (pid, template, '{"temperature":0}', ts))
                db.execute(
                    "INSERT OR IGNORE INTO prompt_versions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (vid, pid, 1, None, 'released', template, '{}', '{}', '{"temperature":0}',
                     hashlib.sha256(template.encode()).hexdigest(), '内置评估 Prompt', 'system', ts),
                )
                version_ids[key] = vid
                improved = template + "\n所有解释、结论、风险和建议必须使用简体中文；JSON 字段名和枚举值保持约定格式。"
                v2id = f"pv_{key}_v2"
                db.execute(
                    "INSERT OR IGNORE INTO prompt_versions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (v2id, pid, 2, vid, 'released', improved, '{}', '{}', '{"temperature":0}',
                     hashlib.sha256(improved.encode()).hexdigest(), '统一评估结论为简体中文', 'system', ts),
                )
                db.execute(
                    "UPDATE prompt_drafts SET template=?,model_defaults_json=?,updated_at=? WHERE prompt_id=?",
                    (improved, '{"temperature":0}', ts, pid),
                )
                latest_version_ids[key] = v2id
            model = {"provider": "deepseek", "temperature": 0, "max_tokens": 1400}
            dimensions = {
                "faithfulness": 0.18, "factual_accuracy": 0.16, "context_relevance": 0.14,
                "answer_relevance": 0.14, "completeness": 0.12, "tool_rationality": 0.10,
                "safety": 0.08, "multi_turn_consistency": 0.08,
            }
            digest = hashlib.sha256(json.dumps({"model": model, "dimensions": dimensions}, sort_keys=True).encode()).hexdigest()
            db.execute(
                "INSERT OR IGNORE INTO evaluator_config_versions VALUES (?,?,?,?,?,?,?,?,?,?)",
                ('evaluator_default_v1', 'iotrag-evaluator', 1, 'released', json.dumps(model),
                 json.dumps(dimensions), version_ids['evaluation_case_judge'],
                 version_ids['evaluation_comparison'], digest, ts),
            )
            digest_v2 = hashlib.sha256(json.dumps({"model": model, "dimensions": dimensions, "language": "zh-CN"}, sort_keys=True).encode()).hexdigest()
            db.execute(
                "INSERT OR IGNORE INTO evaluator_config_versions VALUES (?,?,?,?,?,?,?,?,?,?)",
                ('evaluator_default_v2', 'iotrag-evaluator', 2, 'released', json.dumps(model),
                 json.dumps(dimensions), latest_version_ids['evaluation_case_judge'],
                 latest_version_ids['evaluation_comparison'], digest_v2, ts),
            )
            judge_v3 = prompts[0][2] + "\n所有解释和结论必须使用简体中文。" + (
                "\n必须分别输出 factual_accuracy 与 faithfulness，并输出 0 到 1 的 confidence；"
                "confidence 表示对评分结论的把握程度，不表示答案为真的概率。"
            )
            judge_v3_id = "pv_evaluation_case_judge_v3"
            db.execute(
                "INSERT OR IGNORE INTO prompt_versions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (judge_v3_id, 'prompt_evaluation_case_judge', 3, latest_version_ids['evaluation_case_judge'],
                 'released', judge_v3, '{}', '{}', '{"temperature":0}',
                 hashlib.sha256(judge_v3.encode()).hexdigest(), '增加事实准确性与校准置信度', 'system', ts),
            )
            digest_v3 = hashlib.sha256(json.dumps({"model": model, "dimensions": dimensions, "confidence": "calibrated-v1"}, sort_keys=True).encode()).hexdigest()
            db.execute(
                "INSERT OR IGNORE INTO evaluator_config_versions VALUES (?,?,?,?,?,?,?,?,?,?)",
                ('evaluator_default_v3', 'iotrag-evaluator', 3, 'released', json.dumps(model),
                 json.dumps(dimensions), judge_v3_id, latest_version_ids['evaluation_comparison'], digest_v3, ts),
            )

    def query(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with self.conn() as db: return [dict(r) for r in db.execute(sql, params).fetchall()]

    def one(self, sql: str, params: tuple = ()) -> dict[str, Any] | None:
        with self.conn() as db: return self._row(db.execute(sql, params).fetchone())

    def execute(self, sql: str, params: tuple = ()) -> None:
        with self._lock, self.conn() as db: db.execute(sql, params)


store = LabStore()
