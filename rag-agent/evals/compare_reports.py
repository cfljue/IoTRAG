"""Compare retrieval/Reranker experiment reports without inventing percentages."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    keys = sorted(set(baseline["metrics"]) & set(candidate["metrics"]))
    comparison = {
        key: {
            "baseline": baseline["metrics"][key],
            "candidate": candidate["metrics"][key],
            "delta": round(candidate["metrics"][key] - baseline["metrics"][key], 4),
        }
        for key in keys
        if isinstance(baseline["metrics"][key], (int, float))
    }
    print(json.dumps({"baseline_mode": baseline["mode"], "candidate_mode": candidate["mode"], "metrics": comparison}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
