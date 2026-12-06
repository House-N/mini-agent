"""自研 ReAct Agent 循环：Thought -> ToolCall(s) -> Observation -> ... -> Finish。

面试要点：
- 循环与规划解耦：agent.py 只管「执行决策、维护历史、处理失败重试」，
  决策来自哪个 Planner（LLM/规则）它不关心 —— 换模型/换策略不动循环代码；
- 支持**并行工具调用**：一次决策可以发出多个互不依赖的工具调用，
  用线程池并发执行，观测按原顺序回写 history（主流 Agent 框架的标准能力）；
- 防御性细节（都是真实踩坑点）：
  1) 步数上限 MAX_STEPS，超限强制收尾并如实报告（不假装答完）；
  2) 观测以 ERROR 开头时追加 reflect 提示，让下一步看到错误现场；
     **ERROR 观测绝不会被当成最终答案输出**（宁可承认失败不编造）；
  3) 连续失败计数，超过 MAX_RETRIES 直接拒答；
  4) 每次运行可导出结构化 ReAct 轨迹，便于复盘与回归对比。
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from . import config
from .observability import Timer, debug, new_trace_id, warn
from .policy import Decision, LLMPlanner, Planner, RulePlanner
from .tools import ToolRegistry, build_registry


@dataclass
class Step:
    step: int
    thought: str
    tool: str
    args: dict
    observation: str
    parallel: bool = False          # 是否来自一次多工具并行决策
    latency_ms: float = 0.0         # 本次工具调用的墙钟耗时


@dataclass
class AgentResult:
    question: str
    final_answer: str
    steps: list[Step] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    finish_reason: str = "finish"       # finish / max_steps / error
    model_name: str = "rule"
    error_obs: int = 0                  # 观测中出现 ERROR 的次数
    n_rounds: int = 0                  # 决策轮数（一次并行决策算 1 轮）
    parallel_calls: int = 0            # 并行执行过的工具调用数
    trace_id: str = ""
    total_latency_ms: float = 0.0      # 端到端耗时（含 LLM 决策与工具执行）
    usage: dict = field(default_factory=dict)   # token 用量汇总（成本核算）

    @property
    def n_steps(self) -> int:
        """工具调用次数（与旧版口径一致）；决策轮数见 n_rounds。"""
        return len(self.steps)

    def add_usage(self, usage: dict) -> None:
        for k, v in (usage or {}).items():
            self.usage[k] = self.usage.get(k, 0) + int(v or 0)

    def to_trace(self) -> dict:
        """导出结构化 ReAct 轨迹（一行一题，写进 runs/traces.jsonl）。"""
        return {
            "question": self.question,
            "model_name": self.model_name,
            "final_answer": self.final_answer,
            "finish_reason": self.finish_reason,
            "n_rounds": self.n_rounds,
            "n_tool_calls": self.n_steps,
            "parallel_calls": self.parallel_calls,
            "error_obs": self.error_obs,
            "tools_used": self.tools_used,
            "trace_id": self.trace_id,
            "latency_ms": round(self.total_latency_ms, 2),
            "usage": self.usage,
            "steps": [{"round": s.step, "thought": s.thought, "tool": s.tool,
                       "args": s.args, "observation": s.observation,
                       "parallel": s.parallel, "latency_ms": round(s.latency_ms, 2)}
                      for s in self.steps],
        }


def dump_traces(results: list[AgentResult], path: Path | None = None) -> Path:
    """把一批运行结果写成 JSONL 轨迹文件，供复盘 / diff / 回归对比。"""
    path = path or config.TRACE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r.to_trace(), ensure_ascii=False) + "\n")
    return path


class Agent:
    """统一的 Agent 执行器。planner 可注入（依赖注入，方便评测不同策略）。"""

    def __init__(self, planner: Planner | None = None, registry: ToolRegistry | None = None):
        self.registry = registry or build_registry()
        if planner is None:
            planner = (LLMPlanner(registry=self.registry)
                       if config.DEEPSEEK_API_KEY else RulePlanner())
        self.planner = planner

    def _execute_calls(self, calls: list[dict]) -> list[tuple[str, float]]:
        """并行执行工具调用；返回 [(观测, 毫秒)]，顺序与入参一致。

        单调用走同步路径，多调用走线程池。工具都是只读纯函数
        （BM25 索引构建后不再修改），因此并发安全。
        计时在**每个调用内部**做，所以并行时能看到"最慢的那个工具"，
        而不是整轮的总墙钟时间。
        """
        if len(calls) == 1:
            c = calls[0]
            with Timer() as t:
                obs = self.registry.call(c["name"], c.get("args", {}))
            return [(obs, t.ms)]
        workers = min(len(calls), config.MAX_PARALLEL_WORKERS)

        def _run(c: dict) -> tuple[str, float]:
            with Timer() as t:
                obs = self.registry.call(c["name"], c.get("args", {}))
            return obs, t.ms

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run, c) for c in calls]
            return [f.result() for f in futures]

    @staticmethod
    def _call_key(call: dict) -> str:
        return f"{call.get('name', '')}|{json.dumps(call.get('args', {}), sort_keys=True, ensure_ascii=False)}"

    def run(self, question: str) -> AgentResult:
        tid = new_trace_id()
        result = AgentResult(question=question, final_answer="", model_name="rule", trace_id=tid)
        if isinstance(self.planner, LLMPlanner):
            result.model_name = self.planner.llm.model_name
        elif isinstance(self.planner, RulePlanner):
            result.model_name = "rule"

        consecutive_errors = 0
        repeat_counts: dict[str, int] = {}
        history: list[dict] = []
        t0 = time.perf_counter()

        def _finish(res: AgentResult, reason: str, answer: str) -> AgentResult:
            res.finish_reason = reason
            res.final_answer = answer
            res.total_latency_ms = (time.perf_counter() - t0) * 1000
            debug("agent_done", trace_id=res.trace_id, rounds=res.n_rounds,
                  steps=res.n_steps, errors=res.error_obs,
                  finish=reason, ms=round(res.total_latency_ms, 2), usage=res.usage)
            return res

        for round_no in range(1, config.MAX_STEPS + 1):
            result.n_rounds = round_no
            d: Decision = self.planner.decide(question, history, registry=self.registry)
            result.add_usage(getattr(d, "usage", {}) or {})
            if isinstance(d, Decision) and d.model_name:
                result.model_name = d.model_name

            # ── 决策异常（JSON 解析失败等）→ 视为错误观测，进入重试 ──
            if d.finish and d.finish.startswith("ERROR"):
                result.error_obs += 1
                consecutive_errors += 1
                history.append({"step": round_no, "tool": "(parse)", "args": {},
                                "observation": d.finish + "\n[reflect] 请输出合法 JSON 决策。"})
                if consecutive_errors > config.MAX_RETRIES:
                    return _finish(result, "error",
                                   "抱歉，我连续多次无法形成有效决策，终止作答以免输出不可靠结果。")
                continue

            # ── 决定收尾 ──
            if d.finish:
                return _finish(result, "finish", d.finish)

            # ── 组装本轮工具调用（单工具 / 并行多工具）──
            calls: list[dict] = []
            if d.tool_calls:
                calls = [{"name": c.get("name", ""), "args": c.get("args", {})}
                         for c in d.tool_calls][:config.MAX_TOOL_CALLS]
            elif d.tool:
                calls = [{"name": d.tool, "args": d.args or {}}]
            if not calls:
                # 既没 finish 也没 tool：当作决策失败，避免空转
                result.error_obs += 1
                consecutive_errors += 1
                history.append({"step": round_no, "tool": "(parse)", "args": {},
                                "observation": "ERROR: 决策既未给出答案也未指定工具"})
                if consecutive_errors > config.MAX_RETRIES:
                    return _finish(result, "error",
                                   "抱歉，我连续多次无法形成有效决策，终止作答以免输出不可靠结果。")
                continue

            # ── 重复调用守卫 ──
            # 模型在找不到出路时会反复发同一个调用（经典死循环）。工具层拿不到
            # 历史，只有循环层知道「这一步和上一步完全一样」，所以守卫放在这里：
            # 超过 MAX_REPEAT_CALLS 直接伪造一条 ERROR 观测，让 reflect 生效。
            slots: list[tuple[str, float] | None] = [None] * len(calls)
            to_run: list[tuple[int, dict]] = []
            for i, c in enumerate(calls):
                k = self._call_key(c)
                repeat_counts[k] = repeat_counts.get(k, 0) + 1
                if repeat_counts[k] > config.MAX_REPEAT_CALLS:
                    slots[i] = (f"ERROR: 重复调用 {c['name']}（相同参数第 "
                                f"{repeat_counts[k]} 次），已阻止。请换参数或换一种工具。", 0.0)
                    warn("repeat_call_blocked", tool=c["name"], round=round_no)
                else:
                    to_run.append((i, c))

            if to_run:
                done = self._execute_calls([c for _, c in to_run])
                for (i, _), outcome in zip(to_run, done):
                    slots[i] = outcome
            observations = [s if s is not None else ("ERROR: 工具未执行", 0.0) for s in slots]

            parallel = len(calls) > 1
            if parallel:
                result.parallel_calls += len(calls)
            round_has_error = False
            for call, (obs, latency_ms) in zip(calls, observations):
                is_err = obs.startswith("ERROR")
                round_has_error |= is_err
                if is_err:
                    result.error_obs += 1
                    # 把错误现场 + 修正提示一起留给下一轮决策；
                    # 仍以 ERROR 开头，规则基线据此不会把它当答案。
                    obs_for_history = (obs + "\n[reflect] 请修正参数或换一种方式，"
                                       "不要把错误文案当作最终答案。")
                else:
                    obs_for_history = obs
                step = Step(round_no, d.thought, call["name"], call["args"], obs,
                            parallel=parallel, latency_ms=latency_ms)
                result.steps.append(step)
                result.tools_used.append(call["name"])
                history.append({"step": round_no, "tool": call["name"],
                                "args": call["args"], "observation": obs_for_history})

            consecutive_errors = consecutive_errors + 1 if round_has_error else 0
            if consecutive_errors > config.MAX_RETRIES:
                return _finish(result, "error", "抱歉，工具连续失败，我无法可靠完成这个任务。")

        # 步数耗尽：如实报告，不编造
        return _finish(result, "max_steps", "达到最大步数仍未得出可靠答案，任务终止。")

    def tool_names(self) -> list[str]:
        return list(self.registry.tools)
