"""工业契约自测：Agent 的「运行期必须成立的性质」。

与 `test_correctness.py` 的分工：
- `test_correctness.py` 断言算法与决策逻辑（schema 校验、意图路由、两条 LLM 路径）；
- 本文件断言工程契约：**工具超时、观测截断、重复调用拦截、
  token 用量汇总、逐步耗时、LLM 重试**。

这五条对应线上最典型的五类事故：
工具卡死拖垮请求、工具输出撑爆上下文、模型陷入重复调用死循环、
成本不可归因、故障无法定位到具体一步。

运行：python tests/test_industrial.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from miniagent import config
from miniagent.agent import Agent, dump_traces
from miniagent.evaluate import judge
from miniagent.evaluate import Task
from miniagent.llm import DeepSeekLLM
from miniagent.observability import percentile
from miniagent.policy import Decision
from miniagent.tools import Tool, ToolRegistry

PASS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    assert cond, f"❌ {name} 未通过：{detail}"
    PASS.append(name)
    print(f"  ✓ {name}")


def reg_with(tool: Tool) -> ToolRegistry:
    r = ToolRegistry()
    r.register(tool)
    return r


# ── 1. 工具超时 ───────────────────────────────────────
def test_tool_timeout() -> None:
    print("\n[1] 工具超时：慢工具不能拖死请求")
    slow = Tool("slow", "故意慢", {"q": "string"},
                lambda q: (time.sleep(0.4), "done")[1],
                schema={"type": "object", "properties": {"q": {"type": "string"}},
                        "required": ["q"]}, timeout_s=0.05)
    reg = reg_with(slow)
    t0 = time.perf_counter()
    obs = reg.call("slow", {"q": "x"})
    cost = time.perf_counter() - t0
    assert obs.startswith("ERROR") and "超时" in obs, obs
    assert cost < 0.35, f"超时未生效，实际等待 {cost:.2f}s"
    check("超过 timeout_s 立即返回 ERROR 观测（不再同步等待）", True, f"{cost*1000:.0f}ms")

    fast = Tool("fast", "快", {}, lambda: "ok", schema={"type": "object", "properties": {}})
    assert reg_with(fast).call("fast", {}) == "ok"
    check("未设 timeout 的工具走默认超时且正常返回", True)


# ── 2. 观测截断 ───────────────────────────────────────
def test_observation_truncate() -> None:
    print("\n[2] 观测截断：工具输出不能撑爆上下文")
    big = Tool("big", "返回超长文本", {}, lambda: "字" * 5000,
               schema={"type": "object", "properties": {}})
    obs = reg_with(big).call("big", {})
    assert len(obs) <= config.MAX_OBS_CHARS + 40, len(obs)
    assert "已截断" in obs
    check(f"超长观测截断到 {config.MAX_OBS_CHARS} 字符并标注原长", True, f"len={len(obs)}")

    err_big = Tool("err_big", "超长错误", {}, lambda: "ERROR: " + "x" * 5000,
                   schema={"type": "object", "properties": {}})
    obs2 = reg_with(err_big).call("err_big", {})
    assert obs2.startswith("ERROR")
    check("截断后仍保留 ERROR 前缀（上层判断不被破坏）", True)


# ── 3. 重复调用拦截 ───────────────────────────────────
class StuckPlanner:
    """永远发同一个调用 —— 真实模型陷入死循环时的典型轨迹。"""

    def decide(self, q, h, registry=None):
        return Decision(thought="再来一次", tool="echo", args={"q": "same"})


def test_repeat_guard() -> None:
    print("\n[3] 重复调用守卫：同一 (工具, 参数) 不会无限重放")
    reg = reg_with(Tool("echo", "回显", {"q": "string"}, lambda q: f"echo:{q}",
                        schema={"type": "object", "properties": {"q": {"type": "string"}},
                                "required": ["q"]}))
    a = Agent(planner=StuckPlanner(), registry=reg)
    r = a.run("死循环测试")
    blocked = [s for s in r.steps if "重复调用" in s.observation]
    assert blocked, [s.observation[:40] for s in r.steps]
    assert r.finish_reason == "error"
    assert r.n_steps <= config.MAX_STEPS
    check("重复调用被拦下并转为 ERROR 观测，最终有限步终止", True,
          f"steps={r.n_steps}, blocked={len(blocked)}")


# ── 4. 用量与耗时 ─────────────────────────────────────
class UsagePlanner:
    def __init__(self):
        self.n = 0

    def decide(self, q, h, registry=None):
        self.n += 1
        if self.n == 1:
            return Decision(thought="算一下", tool="calculator",
                            args={"expression": "2+3"},
                            usage={"prompt_tokens": 11, "completion_tokens": 5,
                                   "total_tokens": 16})
        return Decision(finish="答案是 5",
                        usage={"prompt_tokens": 9, "completion_tokens": 4,
                               "total_tokens": 13})


def test_usage_and_latency() -> None:
    print("\n[4] 成本与耗时：token 可汇总、每步有耗时")
    reg = reg_with(Tool("calculator", "算", {"expression": "string"},
                        lambda expression: "计算结果: 5",
                        schema={"type": "object",
                                "properties": {"expression": {"type": "string"}},
                                "required": ["expression"]}))
    r = Agent(planner=UsagePlanner(), registry=reg).run("2+3 等于多少")
    assert r.usage.get("total_tokens") == 29, r.usage
    check("多轮决策的 token 用量按 task 汇总", True, str(r.usage))
    assert r.steps and all(s.latency_ms >= 0 for s in r.steps)
    assert r.total_latency_ms > 0
    check("每步与端到端耗时都被记录（能定位慢在哪一步）", True,
          f"total={r.total_latency_ms:.1f}ms")

    trace = r.to_trace()
    assert trace["usage"]["total_tokens"] == 29 and "latency_ms" in trace["steps"][0]
    check("轨迹导出包含 usage / latency（可做回归对比）", True)


# ── 5. LLM 重试 ───────────────────────────────────────
class FakeChatClient:
    def __init__(self, fail_times: int = 0):
        self.fail_times = fail_times
        self.attempts = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.attempts += 1
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("503 upstream")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"finish": "ok"}',
                                                             tool_calls=None))],
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5),
        )


def test_llm_retry() -> None:
    print("\n[5] LLM 客户端：退避重试 / 用量回填")
    old_base = config.LLM_BACKOFF_BASE_S
    config.LLM_BACKOFF_BASE_S = 0.0
    try:
        client = FakeChatClient(fail_times=1)
        llm = DeepSeekLLM(client=client, max_retries=1)
        res = llm.generate("q")
        assert client.attempts == 2 and res.answer
        check("一次 5xx 后自动重试成功", True, f"attempts={client.attempts}")
        assert res.usage["total_tokens"] == 5
        check("generate 返回 usage", True, str(res.usage))

        client2 = FakeChatClient(fail_times=3)
        try:
            DeepSeekLLM(client=client2, max_retries=1).generate("q")
            raise AssertionError("超过重试次数应抛出")
        except RuntimeError:
            pass
        check("重试耗尽后抛出，交给上层 reflect（不静默吞错）", True, f"attempts={client2.attempts}")
    finally:
        config.LLM_BACKOFF_BASE_S = old_base


# ── 6. 评测器带成本维度 ───────────────────────────────
def test_eval_metrics() -> None:
    print("\n[6] 评测报告：延迟分位与 token 成本")
    assert abs(percentile([10, 20, 30, 40], 0.5) - 25.0) < 1e-9
    assert percentile([], 0.95) == 0.0
    check("p95 计算正确、空输入不产生 NaN", True)

    task = Task(id="t", question="2+3", category="calc",
                expected_tools=["calculator"], expected_answer="5")
    reg = reg_with(Tool("calculator", "算", {"expression": "string"},
                        lambda expression: "5",
                        schema={"type": "object",
                                "properties": {"expression": {"type": "string"}},
                                "required": ["expression"]}))
    r = Agent(planner=UsagePlanner(), registry=reg).run("2+3 等于多少")
    ok, tool_ok = judge(task, r)
    assert ok and tool_ok
    check("成本改造不影响判定正确性（成功率口径不变）", True)


def main() -> None:
    test_tool_timeout()
    test_observation_truncate()
    test_repeat_guard()
    test_usage_and_latency()
    test_llm_retry()
    test_eval_metrics()
    print(f"\n全部 {len(PASS)} 项工业契约自测通过 ✅")
    print("（覆盖工具超时 / 观测截断 / 重复调用拦截 / 用量与耗时 / LLM 重试）")


if __name__ == "__main__":
    main()
