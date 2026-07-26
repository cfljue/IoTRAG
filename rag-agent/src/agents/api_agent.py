"""API Agent — 查接口定义、参数、错误码"""
from .base import BaseAgent


class ApiAgent(BaseAgent):
    name = "API"
    prompt_key = "qa_api"
    filter_expr = None
    qa_prompt_tmpl = """\
你是一个阿里云物联网平台的 API 参考专家。请根据以下知识库文档回答用户的 API 调用问题。

知识库文档：
{context_str}

用户问题：{query_str}

要求：
- 给出接口名、HTTP 方法和 URI
- 列出关键请求参数（参数名、类型、是否必选、说明）
- 如果有响应参数或错误码，简要列出
- 基于知识库文档回答，不编造
- 知识库信息不足时明确说明
- 使用中文
- 不要在回答中输出来源链接，来源统一在下方知识库来源区域展示
- 直接输出答案，禁止输出"我们根据""用户问"等思考过程
"""
