"""Fail CI when known orchestration files grow back into larger monoliths.

The initial limits deliberately sit just above the current refactored sizes.
They are a ratchet, not a claim that every file has reached its final shape:
lower a limit whenever another responsibility is extracted.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LINE_BUDGETS = {
    "agent-web/src/pages/ChatPage.tsx": 1_200,
    "agent-web/src/pages/LabPage.tsx": 950,
    "rag-agent/src/server.py": 1_050,
    "rag-agent/src/chat_engine.py": 1_250,
}


def source_line_count(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines())


def main() -> int:
    violations: list[str] = []
    for relative_path, limit in LINE_BUDGETS.items():
        path = ROOT / relative_path
        if not path.exists():
            violations.append(f"{relative_path}: file is missing")
            continue
        actual = source_line_count(path)
        if actual > limit:
            violations.append(
                f"{relative_path}: {actual} lines exceeds the {limit}-line budget"
            )

    if violations:
        print("Architecture budget failed:")
        for violation in violations:
            print(f"- {violation}")
        print("Extract a responsibility into a focused module, or lower existing complexity.")
        return 1

    print("Architecture budgets passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
