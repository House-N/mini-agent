"""结构化可观测性：JSON 行日志 + 计时器 + 分位数。

与 RAG 项目同款设计（两个项目刻意保持零共享代码，见 README「三个项目的组合叙事」）：
- 一行一条 JSON，写 stderr，stdout 留给业务输出；
- 默认级别 WARN，跑测试时静默；`AGENT_LOG_LEVEL=INFO` 打开；
- 事件名固定（`tool_call` / `llm_call` / `agent_step` / `agent_done`），便于聚合。

为什么 Agent 比 RAG 更需要这个：
一次任务里有 N 步决策、M 次工具调用，出错时"哪一步慢、哪个工具超时、
第几轮开始重试"必须能直接从日志复原，否则只能靠用户复述现象。
"""
from __future__ import annotations

import json
import os
import sys
import time
import uuid
from contextlib import contextmanager

_LEVELS = {"DEBUG": 10, "INFO": 20, "WARN": 30, "ERROR": 40}
_MIN_LEVEL = _LEVELS.get(os.getenv("AGENT_LOG_LEVEL", "WARN").upper(), 30)


def new_trace_id() -> str:
    return uuid.uuid4().hex[:12]


def _emit(level: str, event: str, **fields) -> None:
    if _LEVELS.get(level, 20) < _MIN_LEVEL:
        return
    print(json.dumps({
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
        "level": level,
        "event": event,
        **fields,
    }, ensure_ascii=False, default=str), file=sys.stderr, flush=True)


def log_event(event: str, level: str = "INFO", **fields) -> None:
    _emit(level, event, **fields)


def debug(event: str, **fields) -> None:
    _emit("DEBUG", event, **fields)


def warn(event: str, **fields) -> None:
    _emit("WARN", event, **fields)


class Timer:
    def __init__(self) -> None:
        self._t0 = time.perf_counter()
        self.ms: float = 0.0

    def stop(self) -> float:
        self.ms = (time.perf_counter() - self._t0) * 1000
        return self.ms

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(s) - 1)
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))
