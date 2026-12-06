"""全局配置：路径、模型、Agent 循环上限、安全阈值。

设计要点（面试话术）：
- 所有魔法数字集中在一处，改实验配置不动代码逻辑；
- 语料路径默认指向本仓库 data/corpus（与 RAG 项目同一套知识库，
  三个项目共享语料可以让面试叙事互相印证：同一份知识，
  mini-gpt 讲懂了原理、RAG 检索它、Agent 把它当工具用）；
- 自己加载 .env（不引入 python-dotenv），并过滤占位 key —— 与 RAG 项目同款设计，
  避免用户 `copy .env.example .env` 后跳过离线兜底、每次真实请求 401。
"""
from __future__ import annotations

import os
from pathlib import Path

# ── 路径 ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
EVAL_FILE = PROJECT_ROOT / "eval" / "tasks.jsonl"
EVAL_CHALLENGE_FILE = PROJECT_ROOT / "eval" / "tasks_challenge.jsonl"
RUNS_DIR = PROJECT_ROOT / "runs"
TRACE_FILE = RUNS_DIR / "traces.jsonl"


def _load_dotenv() -> None:
    """极简 .env 加载器。已存在的环境变量优先，避免覆盖外部注入的配置。"""
    env_file = PROJECT_ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()


def _valid_key(raw: str) -> str:
    """过滤 .env.example 的占位 key / 明显无效的 key，保证零成本路径永远可达。"""
    key = raw.strip().strip('"').strip("'")
    low = key.lower()
    if not key or "xxxx" in low or key.startswith("sk-xxx") or low in {
        "your-key", "your_api_key", "changeme", "todo", "none", "null",
    }:
        return ""
    return key


# ── DeepSeek（生成端，可插拔）─────────────────────────
DEEPSEEK_API_KEY = _valid_key(os.environ.get("DEEPSEEK_API_KEY", ""))
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat").strip()

# ── Agent 循环 ────────────────────────────────────────
MAX_STEPS = 6              # ReAct 最大步数（防死循环）
MAX_RETRIES = 2            # 工具调用失败/解析失败的连续重试次数
MAX_TOOL_CALLS = 4         # 一次决策里允许并行调用的工具数上限
MAX_PARALLEL_WORKERS = 4   # 并行工具调用的线程池大小

# ── 工具执行的工业约束 ────────────────────────────────
# 没有超时的工具调用是线上最常见的事故源：一个卡住的 HTTP / 死循环
# 会让整个 Agent 请求挂到网关超时，且线程无法被回收。
TOOL_TIMEOUT_S = 10        # 单个工具执行超时（可在 Tool 上按工具覆盖）
MAX_OBS_CHARS = 2000       # 单条观测的最大字符数（工具输出不能撑爆上下文）
MAX_REPEAT_CALLS = 2       # 同一 (工具, 参数) 允许重复的次数，超过视为死循环征兆

# ── LLM 调用的可靠性 ──────────────────────────────────
LLM_TIMEOUT_S = 30
LLM_MAX_RETRIES = 2
LLM_BACKOFF_BASE_S = 0.5

# ── 安全计算器阈值（AST 白名单之外的资源上限）─────────
MAX_EXPR_LEN = 200         # 表达式最大字符数
MAX_EXPR_NODES = 80        # AST 节点数上限（防深层嵌套）
MAX_EXPONENT = 100         # 幂运算右操作数上限
MAX_ABS_RESULT = 1e12      # 结果绝对值上限

BM25_K1 = 1.5
BM25_B = 0.75
RETRIEVE_TOPK = 3
DOC_TRUNC = 1200           # read_doc 返回原文的最大字符数（控制上下文长度）
