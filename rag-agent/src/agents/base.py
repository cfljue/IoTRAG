"""Agent 基类 — 使用 LlamaIndex RetrieverQueryEngine"""

from typing import AsyncGenerator
import asyncio

from openai import AsyncOpenAI
from llama_index.core import PromptTemplate
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.llms.openai_like import OpenAILike

from config import (
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL,
    LLM_TEMPERATURE, LLM_MAX_TOKENS,
    CHAT_RETRIEVAL_MODE, LLM_TIMEOUT_SECONDS,
)
from es_retriever import ESRetriever
from lab.runtime import resolve_prompt


class BaseAgent:
    filter_expr: str | None = None
    qa_prompt_tmpl: str = ""
    name: str = "Base"
    prompt_key: str = "qa_default"

    def __init__(self):
        if not DEEPSEEK_API_KEY:
            raise RuntimeError("请设置 DEEPSEEK_API_KEY")

        self._llm = OpenAILike(
            model=DEEPSEEK_MODEL,
            api_base=DEEPSEEK_BASE_URL,
            api_key=DEEPSEEK_API_KEY,
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
            is_chat_model=True,
        )

        # Raw OpenAI client for true streaming (DeepSeek content in reasoning_content)
        self._client = AsyncOpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
            timeout=LLM_TIMEOUT_SECONDS,
        )

        self._retriever = ESRetriever(mode=CHAT_RETRIEVAL_MODE)

        active_prompt, _ = resolve_prompt(self.prompt_key, self.qa_prompt_tmpl)
        self._active_prompt_template = active_prompt
        prompt = PromptTemplate(active_prompt)

        self._engine = RetrieverQueryEngine.from_args(
            retriever=self._retriever,
            llm=self._llm,
            text_qa_template=prompt,
            response_mode="compact",
        )

    def answer(self, query: str) -> dict:
        """检索 + 生成答案 + 返回来源。"""
        response = self._engine.query(query)

        if not response.source_nodes:
            return {
                "query": query,
                "answer": "未在知识库中找到相关内容，请尝试换个方式提问。",
                "sources": [],
            }

        sources = []
        for n in response.source_nodes:
            meta = n.node.metadata
            text = n.node.text or ""
            sources.append({
                "chunk_id": meta.get("chunk_id", ""),
                "title": meta.get("title", ""),
                "section": meta.get("section", ""),
                "source_url": meta.get("source_url", ""),
                "score": meta.get("relevance_score"),
                "retrieval_score": meta.get("retrieval_score", n.score or 0),
                "score_type": meta.get("score_type"),
                "recall_methods": meta.get("recall_methods", []),
                "recall_details": meta.get("recall_details", {}),
                "source_type": meta.get("source_type", "knowledge"),
                "text": text[:200],
            })

        return {
            "query": query,
            "answer": str(response).strip(),
            "sources": sources,
            "_nodes": response.source_nodes,
        }

    def retrieve(
        self,
        query: str,
        *,
        semantic_queries: list[str] | None = None,
        rerank: bool | None = None,
        relevance_threshold: float = 0.3,
        include_published_qa: bool = False,
    ) -> list:
        """检索全量知识库，返回 source_nodes 列表。"""
        if hasattr(self._retriever, "retrieve_with_options"):
            return self._retriever.retrieve_with_options(
                query,
                semantic_queries=semantic_queries,
                rerank=rerank,
                relevance_threshold=relevance_threshold,
                include_published_qa=include_published_qa,
            )
        return self._retriever.retrieve(query)

    async def stream_generate(self, context_str: str, query_str: str) -> AsyncGenerator[dict, None]:
        """流式生成答案——分开返回 thinking 和 content。"""
        template, _ = resolve_prompt(self.prompt_key, self._active_prompt_template)
        prompt = template.format(context_str=context_str, query_str=query_str)
        stream = await self._client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta:
                if delta.content:
                    yield {"type": "delta", "content": delta.content}
                # 关闭思考模式：不再向前端发送 think 事件
                # elif delta.reasoning_content:
                #     yield {"type": "think", "content": delta.reasoning_content}
                await asyncio.sleep(0)  # yield to event loop for SSE flush
