"""RAG Agent 配置"""

import os
from pathlib import Path

from dotenv import load_dotenv

# 自动加载 .env
_env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_env_path)

# ── 路径 ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CHAT_HISTORY_DIR = PROJECT_ROOT / "rag-agent" / "sessions"  # 对话持久化目录
LAB_DB_PATH = Path(os.getenv("LAB_DB_PATH", str(PROJECT_ROOT / "rag-agent" / "data" / "iotrag_control_plane.db")))

# ── LLM (DeepSeek API) ──
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "DeepSeek")
LLM_LOCATION = os.getenv("LLM_LOCATION", "API").strip().upper()
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 1024

# ── Optional local structured generation (vLLM OpenAI-compatible API) ──
# Normal chat keeps using the configured cloud LLM. This profile is deliberately
# opt-in because the demo GPU cannot host embedding, reranker and vLLM together.
STRUCTURED_GENERATION_ENABLED = os.getenv(
    "STRUCTURED_GENERATION_ENABLED", "false"
).lower() in {"1", "true", "yes", "on"}
VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8001/v1")
VLLM_API_KEY = os.getenv("VLLM_API_KEY", "local")
VLLM_MODEL = os.getenv("VLLM_MODEL", "Qwen3-0.6B")
VLLM_PROFILE = os.getenv("VLLM_PROFILE", "structured-local")
VLLM_STRUCTURED_BACKEND = os.getenv("VLLM_STRUCTURED_BACKEND", "outlines")
VLLM_STRUCTURED_API = os.getenv("VLLM_STRUCTURED_API", "structured_outputs").strip().lower()
VLLM_TIMEOUT_SECONDS = float(os.getenv("VLLM_TIMEOUT_SECONDS", "25"))
VLLM_STRUCTURED_MAX_TOKENS = int(os.getenv("VLLM_STRUCTURED_MAX_TOKENS", "1400"))
VLLM_STRUCTURED_MAX_ATTEMPTS = int(os.getenv("VLLM_STRUCTURED_MAX_ATTEMPTS", "2"))
VLLM_ENABLE_THINKING = os.getenv("VLLM_ENABLE_THINKING", "false").lower() in {
    "1", "true", "yes", "on"
}
REACT_LLM_ENABLED = os.getenv("REACT_LLM_ENABLED", "false").lower() in {
    "1", "true", "yes", "on"
}
REACT_RUNTIME_PROFILE = os.getenv("REACT_RUNTIME_PROFILE", "deepseek-api").strip()
REACT_TIMEOUT_SECONDS = float(os.getenv("REACT_TIMEOUT_SECONDS", "20"))
REACT_MAX_ROUNDS = int(os.getenv("REACT_MAX_ROUNDS", "2"))
REACT_MAX_CALLS_PER_ROUND = int(os.getenv("REACT_MAX_CALLS_PER_ROUND", "2"))
REACT_MAX_TOTAL_CALLS = int(os.getenv("REACT_MAX_TOTAL_CALLS", "6"))
REACT_MAX_PLANNING_DURATION_MS = int(
    os.getenv("REACT_MAX_PLANNING_DURATION_MS", "12000")
)
REACT_MAX_TOKENS = int(os.getenv("REACT_MAX_TOKENS", "500"))

# ── Embedding (复用 BGE-M3) ──
EMBED_MODEL_NAME = "BAAI/bge-m3"
EMBED_DEVICE = os.getenv("EMBED_DEVICE", "cuda").strip().lower()
EMBED_ALLOW_CPU_FALLBACK = os.getenv("EMBED_ALLOW_CPU_FALLBACK", "true").lower() in {"1", "true", "yes", "on"}
EMBED_PRECISION = os.getenv("EMBED_PRECISION", "float16").strip().lower()
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "2"))
RERANK_DEVICE = os.getenv("RERANK_DEVICE", EMBED_DEVICE).strip().lower()
RERANK_ALLOW_CPU_FALLBACK = os.getenv("RERANK_ALLOW_CPU_FALLBACK", "true").lower() in {"1", "true", "yes", "on"}
EMBED_MAX_SEQ_LENGTH = 512
EMBED_LOCAL_FILES_ONLY = os.getenv("EMBED_LOCAL_FILES_ONLY", "true").lower() in {"1", "true", "yes", "on"}

# ── 检索 ──
RETRIEVER_TOP_K = 5
RETRIEVER_DENSE_LIMIT = 20
RETRIEVER_LEXICAL_LIMIT = 20
RRF_K = 60
DENSE_SIMILARITY_THRESHOLD = 0.3  # 余弦相似度阈值，低于此值的结果丢弃
CHAT_RETRIEVAL_MODE = os.getenv("CHAT_RETRIEVAL_MODE", "lexical").lower()
INTENT_ROUTER_MODE = os.getenv("INTENT_ROUTER_MODE", "llm").lower()
CHAT_TARGET_SECONDS = float(os.getenv("CHAT_TARGET_SECONDS", "15"))
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))

# ── Re-rank ──
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "false").lower() in {"1", "true", "yes", "on"}
RERANK_MODEL = os.getenv(
    "RERANK_MODEL",
    str(PROJECT_ROOT / ".runtime" / "models" / "Qwen3-Reranker-0.6B"),
)
RERANK_LOCAL_FILES_ONLY = os.getenv("RERANK_LOCAL_FILES_ONLY", "true").lower() in {"1", "true", "yes", "on"}
RERANK_MAX_LENGTH = int(os.getenv("RERANK_MAX_LENGTH", "2048"))
RERANK_CANDIDATE_POOL = int(os.getenv("RERANK_CANDIDATE_POOL", "20"))
RERANK_BATCH_SIZE = int(os.getenv("RERANK_BATCH_SIZE", "2"))
RERANK_INPUT_MAX_CHARS = int(os.getenv("RERANK_INPUT_MAX_CHARS", "600"))
COMPLEX_RERANK_CANDIDATE_POOL = int(os.getenv("COMPLEX_RERANK_CANDIDATE_POOL", "6"))
COMPLEX_RETRIEVAL_CANDIDATES_PER_TASK = int(os.getenv("COMPLEX_RETRIEVAL_CANDIDATES_PER_TASK", "10"))

# ── ElasticSearch ──
STARTUP_WARMUP = os.getenv("STARTUP_WARMUP", "true").lower() in {"1", "true", "yes", "on"}
ES_HOST = os.getenv("ES_HOST", "http://localhost:9200")
ES_INDEX = os.getenv("ES_INDEX", "iot_aliyun")
MEMORY_ES_INDEX = os.getenv("MEMORY_ES_INDEX", "iotrag_user_memory")
QA_STAGING_ES_INDEX = os.getenv("QA_STAGING_ES_INDEX", "iotrag_qa_staging_v1")
QA_PRODUCTION_ES_INDEX = os.getenv("QA_PRODUCTION_ES_INDEX", "iotrag_qa_production_v1")
QA_ACTIVE_ALIAS = os.getenv("QA_ACTIVE_ALIAS", "iotrag_qa_active")
DEFAULT_USER_ID = os.getenv("DEFAULT_USER_ID", "demo-user")
LONG_TERM_MEMORY_ENABLED = os.getenv("LONG_TERM_MEMORY_ENABLED", "true").lower() in {"1", "true", "yes", "on"}
LONG_TERM_MEMORY_TOP_K = int(os.getenv("LONG_TERM_MEMORY_TOP_K", "3"))

# ── Session memory (Redis primary, local JSON mirror/fallback) ──
REDIS_ENABLED = os.getenv("REDIS_ENABLED", "true").lower() in {"1", "true", "yes", "on"}
REDIS_REQUIRED = os.getenv("REDIS_REQUIRED", "false").lower() in {"1", "true", "yes", "on"}
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
REDIS_KEY_PREFIX = os.getenv("REDIS_KEY_PREFIX", "iotrag")
REDIS_SESSION_TTL = int(os.getenv("REDIS_SESSION_TTL", "0"))

# ── Kafka event bus (data flywheel only; never blocks online chat) ──
KAFKA_ENABLED = os.getenv("KAFKA_ENABLED", "true").lower() in {"1", "true", "yes", "on"}
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:29092")
KAFKA_FLYWHEEL_TOPIC = os.getenv("KAFKA_FLYWHEEL_TOPIC", "iotrag.flywheel.events.v1")
KAFKA_CONSUMER_GROUP = os.getenv("KAFKA_CONSUMER_GROUP", "iotrag-flywheel-worker-v1")
KAFKA_CLIENT_ID = os.getenv("KAFKA_CLIENT_ID", "iotrag-backend")
KAFKA_PUBLISH_INTERVAL_SECONDS = float(os.getenv("KAFKA_PUBLISH_INTERVAL_SECONDS", "1"))

# ── LangGraph checkpoint ──
LANGGRAPH_CHECKPOINT_BACKEND = os.getenv("LANGGRAPH_CHECKPOINT_BACKEND", "redis")
LANGGRAPH_CHECKPOINT_TTL_MINUTES = int(os.getenv("LANGGRAPH_CHECKPOINT_TTL_MINUTES", "1440"))

# ── IoTDA provider (mock first; Alibaba Cloud adapter follows the same contract) ──
IOTDA_PROVIDER = os.getenv("IOTDA_PROVIDER", "mock")
IOTDA_MOCK_SCENARIO = os.getenv("IOTDA_MOCK_SCENARIO", "default")
DIAGNOSTIC_RETRIEVAL_MODE = os.getenv("DIAGNOSTIC_RETRIEVAL_MODE", "lexical").lower()
IOTDA_MOCK_DATA_PATH = Path(
    os.getenv("IOTDA_MOCK_DATA_PATH", str(PROJECT_ROOT / "rag-agent" / "data" / "mock_iotda.json"))
)

# ── Conversation summary memory ──
MEMORY_RECENT_MESSAGE_COUNT = int(os.getenv("MEMORY_RECENT_MESSAGE_COUNT", "6"))
MEMORY_SUMMARY_MIN_MESSAGES = int(os.getenv("MEMORY_SUMMARY_MIN_MESSAGES", "16"))
MEMORY_SUMMARY_MIN_CHARS = int(os.getenv("MEMORY_SUMMARY_MIN_CHARS", "2400"))
