"""LLM 抽象层（与 RAG 项目同款设计：可插拔、无 key 零成本）。

两条决策路径共用这一层：
- ``generate``：普通文本补全（JSON prompt 模式的 ReAct 决策 / 兜底）；
- ``generate_with_tools``：原生 function calling，模型直接输出结构化
  ``tool_calls``，不用再从自由文本里正则抠 JSON。工具定义由
  ``ToolRegistry.openai_tools()`` 提供，与 prompt 里的清单同源。

没有 key 时完全不 import openai，规则基线 / 评测 / 自测链路零成本可跑。
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field

from . import config
from .observability import Timer, debug, warn


@dataclass
class LLMResult:
    answer: str
    model_name: str
    usage: dict = field(default_factory=dict)   # {prompt_tokens, completion_tokens, total_tokens}


@dataclass
class LLMToolResult:
    """一次 function-calling 响应：可能同时带自然语言内容与多个工具调用。"""
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)   # [{"id","name","args"}]
    model_name: str = ""
    usage: dict = field(default_factory=dict)


def _with_retry(fn, *, op: str, retries: int, base_s: float):
    """指数退避重试；鉴权/参数类错误不重试（重试只会把错误拖慢三倍）。"""
    fatal = ("AuthenticationError", "PermissionDeniedError", "BadRequestError")
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception as e:                      # noqa: BLE001
            last = e
            if type(e).__name__ in fatal or attempt >= retries:
                raise
            delay = base_s * (2 ** attempt) + random.uniform(0, 0.1)
            warn("llm_retry", op=op, attempt=attempt + 1, delay_s=round(delay, 2),
                 error=f"{type(e).__name__}: {str(e)[:120]}")
            time.sleep(delay)
    raise last  # pragma: no cover


def _usage_of(resp) -> dict:
    u = getattr(resp, "usage", None)
    return {
        "prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
        "completion_tokens": getattr(u, "completion_tokens", 0) or 0,
        "total_tokens": getattr(u, "total_tokens", 0) or 0,
    }


class DeepSeekLLM:
    """OpenAI 兼容接口调用 DeepSeek。延迟导入 openai，无 key 时不加载。

    工业要点：显式 timeout + 应用层重试（SDK 自带重试关掉，避免两层叠乘），
    并把 token 用量带回上层 —— Agent 的成本核算必须按 task 维度可追踪。
    """

    is_offline = False
    supports_tools = True

    def __init__(self, api_key: str = "", base_url: str = "", model: str = "",
                 timeout: float = config.LLM_TIMEOUT_S,
                 max_retries: int = config.LLM_MAX_RETRIES, client=None):
        from openai import OpenAI

        self.model = model or config.DEEPSEEK_MODEL
        self.model_name = self.model
        self.max_retries = max_retries
        # client 可注入：单测用假客户端验证「重试后成功」与「用量透传」，
        # 不需要真实网络，也不用 monkeypatch 第三方 SDK。
        self.client = client or OpenAI(
            api_key=api_key or config.DEEPSEEK_API_KEY,
            base_url=base_url or config.DEEPSEEK_BASE_URL,
            timeout=timeout,
            max_retries=0,
            # 与 RAG 项目同款：httpx2 2.16+ 的 BrotliDecoder 会向旧版 brotlicffi
            # 传 output_buffer_limit，真实 API 返回 br 响应时直接 TypeError。
            # 显式禁用 br、保留 gzip/deflate，不改全局 Python 环境、不做猴补丁。
            default_headers={"Accept-Encoding": "gzip, deflate"},
        )

    def generate(self, prompt: str, system: str = "") -> LLMResult:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        def _call():
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.2,          # 工具调用要稳，温度压低
                max_tokens=600,
            )
            content = (resp.choices[0].message.content or "").strip()
            if not content:
                raise ValueError("模型返回空内容")
            return resp

        with Timer() as t:
            resp = _with_retry(_call, op="generate", retries=self.max_retries,
                               base_s=config.LLM_BACKOFF_BASE_S)
        usage = _usage_of(resp)
        debug("llm_call", model=self.model, ms=round(t.ms, 2), **usage)
        return LLMResult(answer=resp.choices[0].message.content.strip(),
                         model_name=self.model, usage=usage)

    def generate_with_tools(self, prompt: str = "", system: str = "",
                            tools: list[dict] | None = None,
                            messages: list[dict] | None = None) -> LLMToolResult:
        """原生 function calling。传 messages 可复用完整多轮对话上下文。"""
        if messages is None:
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            if prompt:
                messages.append({"role": "user", "content": prompt})
        kwargs: dict = dict(model=self.model, messages=messages,
                            temperature=0.2, max_tokens=600)
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        def _call():
            return self.client.chat.completions.create(**kwargs)

        with Timer() as t:
            resp = _with_retry(_call, op="generate_with_tools", retries=self.max_retries,
                               base_s=config.LLM_BACKOFF_BASE_S)
        msg = resp.choices[0].message
        calls: list[dict] = []
        for tc in (getattr(msg, "tool_calls", None) or []):
            fn = getattr(tc, "function", None)
            if fn is None:
                continue
            try:
                args = json.loads(fn.arguments or "{}")
            except (json.JSONDecodeError, TypeError):
                args = {}
            if not isinstance(args, dict):
                args = {}
            calls.append({"id": getattr(tc, "id", ""), "name": fn.name, "args": args})
        usage = _usage_of(resp)
        debug("llm_call", model=self.model, ms=round(t.ms, 2),
              tool_calls=len(calls), **usage)
        return LLMToolResult(content=(msg.content or "").strip(),
                             tool_calls=calls, model_name=self.model, usage=usage)
