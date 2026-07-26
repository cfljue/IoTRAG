"""Fast, conservative scope guard for the IoT assistant."""

from __future__ import annotations

import re


OUT_OF_SCOPE_ANSWER = (
    "你好！我是 IoT 智能助手，主要提供阿里云物联网平台相关的知识问答、API 参数查询、"
    "控制台配置指引、常见故障排查，以及设备状态和诊断分析。"
    "你当前的问题不在我的工作范围内，可以换一个物联网平台相关的问题试试。"
)

_DOMAIN_MARKERS = (
    "iot", "mqtt", "coap", "modbus", "opc", "aliyun", "物联网", "阿里云", "云端", "边缘",
    "设备", "产品", "productkey", "devicename", "device", "topic", "物模型", "影子", "规则引擎",
    "api", "sdk", "控制台", "网关", "证书", "三元组", "上下线", "在线", "离线", "遥测", "事件",
)
_GREETINGS = re.compile(r"^(你好|您好|嗨|哈喽|hello|hi|hey|早上好|下午好|晚上好|在吗)[!！,.，。\s]*$", re.I)
_WEATHER = re.compile(r"(天气|气温|温度多少|下雨|降雨|晴天|阴天|空气质量|天气预报)")
_KNOWN_NONSENSE = re.compile(r"^(啊吧|阿巴|啊巴|呵呵|哈哈|嘿嘿|em+|额+|呃+|test|测试一下|随便问问)+[!！,.，。\s]*$", re.I)
_UNRELATED_TOPICS = re.compile(r"(红烧肉|菜谱|做饭|炒菜|写诗|写一首|股票|彩票|星座|电影推荐|旅游攻略|天气预报)")


def obvious_out_of_scope(query: str) -> str | None:
    """Return an auditable reason only for high-confidence irrelevant input."""
    text = " ".join(str(query or "").strip().split())
    if not text:
        return "输入为空"
    lower = text.lower()
    if any(marker in lower for marker in _DOMAIN_MARKERS):
        return None
    if _GREETINGS.fullmatch(text):
        return "日常问候"
    if _WEATHER.search(text):
        return "天气等非物联网领域问题"
    if _KNOWN_NONSENSE.fullmatch(text):
        return "无明确语义的闲聊输入"
    if _UNRELATED_TOPICS.search(text):
        return "非物联网领域问题"
    compact = re.sub(r"\s+", "", text)
    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", compact))
    latin_digit_count = len(re.findall(r"[A-Za-z0-9]", compact))
    if len(compact) <= 12 and latin_digit_count >= 3 and cjk_count <= 2:
        return "疑似乱码或无明确语义的输入"
    return None
