from __future__ import annotations

import sys

from lab.benchmark_runner import _run_benchmark


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python -m lab.benchmark_worker <run_id>", file=sys.stderr)
        return 2
    _run_benchmark(sys.argv[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
