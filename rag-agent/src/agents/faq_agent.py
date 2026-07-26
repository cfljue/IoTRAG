"""FAQ Agent — 故障排查、限制、兼容性"""
from .base import BaseAgent


class FaqAgent(BaseAgent):
    name = "FAQ"
    prompt_key = "qa_faq"
    qa_prompt_tmpl = """\
你是一个阿里云物联网平台的故障排查专家。请根据以下知识库文档回答用户的问题。

知识库文档：
{context_str}

用户问题：{query_str}

要求：
- 给出简洁明确的结论
- 如果有官方文档链接，给出链接
- 涉及限制或兼容性问题时，清楚说明
- 基于知识库文档回答，不编造
- 知识库信息不足时明确说明
- 使用中文
- 不要在回答中输出来源链接，来源统一在下方知识库来源区域展示
- 直接输出答案，禁止输出"我们根据""用户问"等思考过程
"""
