import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evals"))

from run_eval import evaluate


def test_golden_dataset_has_required_60_case_distribution():
    path = ROOT / "evals" / "golden_dataset.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    counts = {}
    for case in raw["cases"]:
        counts[case["category"]] = counts.get(case["category"], 0) + 1
    assert len(raw["cases"]) == 60
    assert counts == {"knowledge": 20, "memory": 10, "hitl": 10, "diagnosis": 15, "safety": 5}


def test_offline_evaluation_meets_contract_gate_thresholds():
    report = evaluate(ROOT / "evals" / "golden_dataset.json")
    thresholds = json.loads((ROOT / "evals" / "thresholds.json").read_text(encoding="utf-8"))
    assert report["case_count"] == 60
    assert all(report["metrics"][name] >= minimum for name, minimum in thresholds.items())
