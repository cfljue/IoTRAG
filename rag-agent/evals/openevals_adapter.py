"""Optional OpenEvals LLM-as-judge adapter for subjective RAG metrics."""

from __future__ import annotations

from typing import Any


GROUNDEDNESS_PROMPT = """
你是物联网诊断回答评估员。只根据 context 判断 outputs 是否有事实依据。
评分范围 0 到 1：1 表示所有关键结论均有证据；0 表示关键结论无依据。

<context>{context}</context>
<outputs>{outputs}</outputs>
"""


class OpenEvalsJudge:
    """Lazy adapter so deterministic CI never depends on a judge service."""

    def __init__(self, *, model: str, client: Any):
        from openevals.llm import create_llm_as_judge
        self._judge = create_llm_as_judge(
            prompt=GROUNDEDNESS_PROMPT,
            model=model,
            judge=client,
            feedback_key="groundedness",
            continuous=True,
        )

    def groundedness(self, *, output: str, context: list[str]) -> dict[str, Any]:
        return self._judge(outputs=output, context={"documents": context})
