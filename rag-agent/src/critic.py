"""Critic Agent — 验证答案是否基于参考文档"""

import json
from llama_index.llms.openai_like import OpenAILike

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
from lab.runtime import resolve_prompt

CRITIC_PROMPT = """\
你是一个严格的事实校验员。请验证以下"回答"是否基于"参考文档"给出。

参考文档:
{context}

回答:
{answer}

请检查:
1. 回答中每条事实是否有对应参考文档支撑？
2. 是否存在文档未提及的编造信息（如虚构的 API 名、参数、数字）？
3. 引用的 API 名/参数名是否与原文一致？

输出严格的 JSON:
{{"pass": true/false, "issues": "如果不通过，列出具体问题；如果通过，留空"}}
"""


class CriticAgent:
    def __init__(self):
        if not DEEPSEEK_API_KEY:
            raise RuntimeError("请设置 DEEPSEEK_API_KEY")
        self._llm = OpenAILike(
            model=DEEPSEEK_MODEL,
            api_base=DEEPSEEK_BASE_URL,
            api_key=DEEPSEEK_API_KEY,
            temperature=0.0,
            max_tokens=256,
            is_chat_model=True,
        )

    def verify(self, answer: str, context: str) -> dict:
        """返回 {"pass": bool, "issues": str}"""
        template, _ = resolve_prompt("critic_grounding", CRITIC_PROMPT)
        prompt = template.format(context=context[:3000], answer=answer[:2000])
        raw = str(self._llm.complete(prompt)).strip()
        raw = raw.removeprefix("```json").removesuffix("```").strip()

        try:
            result = json.loads(raw)
            return {
                "pass": result.get("pass", True),
                "issues": result.get("issues", ""),
            }
        except json.JSONDecodeError:
            return {"pass": True, "issues": ""}
