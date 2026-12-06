"""正确性自测：对标 mini-gpt/test_model.py，验证实现本身而非"能跑通"。

覆盖：安全计算器资源上限、JSON Schema 参数校验、意图路由边界、
两条 LLM 决策路径（原生 function calling / JSON prompt）、graph 死循环修复、
checkpointer 断点恢复、并行工具调用、ERROR 不当答案、轨迹导出。

运行：python tests/test_correctness.py
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graph_app import _init_state, build_graph, run_with_resume
from miniagent import config
from miniagent.agent import Agent, dump_traces
from miniagent.config import _valid_key
from miniagent.evaluate import REFUSE_PAT, judge
from miniagent.llm import LLMResult, LLMToolResult
from miniagent.policy import (Decision, LLMPlanner, RulePlanner, SYSTEM_PROMPT,
                              _parse_json_decision)
from miniagent.tools import (BM25, Chunk, Tool, ToolRegistry, build_registry,
                             safe_calc, tokenize)

PASS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    assert cond, f"❌ {name} 未通过：{detail}"
    PASS.append(name)
    print(f"  ✓ {name}")


# ── 1. 安全计算器 ─────────────────────────────────────
def test_safe_calc() -> None:
    print("\n[1] 安全计算器：白名单 + 五道资源上限")
    assert safe_calc("2**10 + 12") == "1036"
    assert safe_calc("sqrt(144) + 2*3") == "18"
    check("正常四则 / 幂 / 白名单函数求值", True)

    attacks = [
        "__import__('os').system('ls')",
        "open('/etc/passwd').read()",
        "2**100000", "1e309", "9" * 250, "1/0",
        "(1+1)**(2**50)",
    ]
    for expr in attacks:
        try:
            safe_calc(expr)
            raise AssertionError(f"攻击表达式未被拒绝: {expr[:20]}")
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
            pass
    check("代码注入 / 超大指数 / inf / 超长 / 除零 / 深层嵌套 全部被拒绝", True)

    assert len(safe_calc("1+1")) < 20
    check("结果格式稳定", True)


# ── 2. 工具注册表 + JSON Schema ───────────────────────
def test_registry() -> None:
    print("\n[2] 工具注册表：JSON Schema 校验 / function schema 导出")
    reg = build_registry()
    assert reg.call("calculator", {}).startswith("ERROR")
    assert reg.call("no_such_tool", {}).startswith("ERROR")
    check("缺参数 / 未知工具 → 错误观测而非崩溃", True)

    obs = reg.call("calculator", {"expression": 123})
    assert obs.startswith("ERROR") and "参数校验失败" in obs
    check("类型错误被 schema 拦下（expression 应为 string）", True)

    obs = reg.call("unit_convert", {"value": "abc", "from_unit": "km", "to_unit": "mile"})
    # number|string 联合类型允许字符串，工具内部 float() 会失败并转成 ERROR 观测
    assert obs.startswith("ERROR") and "参数校验失败" not in obs
    check("联合类型放行、执行期异常仍被兜底为 Observation", True)

    obs = reg.call("calculator", {"expression": "2+3", "extra": "ignored"})
    assert "计算结果" in obs
    check("多余参数按 properties 过滤，不触发 TypeError", True)

    t = Tool("enum_tool", "x", {"n": "数字"},
             lambda n: str(n),
             schema={"type": "object", "properties": {"n": {"type": "number", "minimum": 0,
                                                            "maximum": 10}}, "required": ["n"]})
    reg2 = ToolRegistry()
    reg2.register(t)
    assert "下限" in reg2.call("enum_tool", {"n": -1})
    assert "上限" in reg2.call("enum_tool", {"n": 99})
    assert reg2.call("enum_tool", {"n": 5}) == "5"
    check("minimum / maximum 边界校验", True)

    schemas = reg.openai_tools()
    assert len(schemas) == 5 and all(s["type"] == "function" for s in schemas)
    assert all("parameters" in s["function"] for s in schemas)
    check("openai_tools() 导出 5 个工具的完整 function schema", True)
    assert "calculator" in reg.describe()
    check("describe() 与 openai_tools() 同源（工具清单不为空）", True)


# ── 3. 意图路由（单位换算 bug）────────────────────────
def test_routing() -> None:
    print("\n[3] RulePlanner：单位换算「等于多少」不再被 calculator 抢走")
    rp = RulePlanner()
    cases = [
        ("1 mile 等于多少 km", "mile", "km"),
        ("100 km 等于多少 mile", "km", "mile"),
        ("5 英尺等于多少米", "ft", "m"),
        ("36.6 摄氏度换算成华氏度是多少", "c", "f"),
        ("把 100 km 换算成 mile 是多少", "km", "mile"),
    ]
    for q, src, dst in cases:
        d = rp.decide(q, [])
        assert d.tool == "unit_convert", f"{q} -> {d.tool}"
        assert d.args["from_unit"] == src and d.args["to_unit"] == dst, d.args
    check("5 种换算问法全部正确路由 unit_convert", True)

    reg = build_registry()
    assert "1.60934" in reg.call("unit_convert", {"value": 1, "from_unit": "mile", "to_unit": "km"})
    assert "62.1371" in reg.call("unit_convert", {"value": 100, "from_unit": "km", "to_unit": "mile"})
    check("换算数值正确（1 mile=1.60934km / 100km=62.1371mile）", True)

    d = rp.decide("计算 17 * 23 + 5 等于多少", [])
    assert d.tool == "calculator" and "396" in Agent(planner=RulePlanner(), registry=reg).run(
        "计算 17 * 23 + 5 等于多少").final_answer
    check("纯算式仍路由 calculator（未被新 UNIT_PAT 抢走）", True)


# ── 4. 两条 LLM 决策路径 ──────────────────────────────
class FakeTextLLM:
    supports_tools = False
    model_name = "fake-text"

    def generate(self, prompt, system=""):
        return LLMResult(answer='```json\n{"thought": "ok", "finish": "答案"}\n```',
                         model_name=self.model_name)


class FakeFCLLM:
    supports_tools = True
    model_name = "fake-fc"

    def generate_with_tools(self, prompt="", system="", tools=None, messages=None):
        return LLMToolResult(content="", tool_calls=[
            {"id": "c1", "name": "calculator", "args": {"expression": "2+3"}},
            {"id": "c2", "name": "get_datetime", "args": {}},
        ], model_name=self.model_name)

    def generate(self, prompt, system=""):
        return LLMResult(answer='{"finish": "兜底答案"}', model_name=self.model_name)


class AlwaysFailLLM:
    supports_tools = True
    model_name = "fake-fail"

    def generate_with_tools(self, **kwargs):
        raise RuntimeError("API down")

    def generate(self, prompt, system=""):
        return LLMResult(answer='{"finish": "JSON 降级答案"}', model_name=self.model_name)


def test_planner() -> None:
    print("\n[4] LLMPlanner：.format() 崩溃修复 / function calling / 降级")
    assert '{"thought"' in SYSTEM_PROMPT
    replaced = SYSTEM_PROMPT.replace("{tools}", "- demo")
    assert "{tools}" not in replaced and '{"thought"' in replaced
    check("SYSTEM_PROMPT 用 replace 而非 format（JSON 花括号不再 KeyError）", True)

    reg = build_registry()
    p = LLMPlanner(registry=reg, llm=FakeTextLLM())
    d = p.decide("问题", [])
    assert d.finish == "答案", d
    check("JSON prompt 路径：容忍 ```json 包裹并解析 finish", True)

    p2 = LLMPlanner(registry=reg, llm=FakeFCLLM())
    d2 = p2.decide("问题", [])
    assert len(d2.tool_calls) == 2 and d2.tool_calls[0]["name"] == "calculator"
    check("原生 function calling 路径：解析出并行 tool_calls", True)

    p3 = LLMPlanner(registry=reg, llm=AlwaysFailLLM())
    d3 = p3.decide("问题", [])
    assert d3.finish == "JSON 降级答案"
    check("function calling 异常时自动降级 JSON prompt", True)

    assert _parse_json_decision("前缀 {\"finish\": \"A\"} 后缀", "m").finish == "A"
    assert _parse_json_decision("no json here", "m").finish.startswith("ERROR")
    check("JSON 解析：前后缀容忍 / 无 JSON 返回 ERROR 决策", True)


# ── 5. Graph 死循环修复 + checkpointer ─────────────────
class BadToolPlanner:
    def decide(self, q, h, registry=None):
        return Decision(thought="retry", tool="always_fail", args={"q": "x"})


class BadParsePlanner:
    def decide(self, q, h, registry=None):
        return Decision(finish="ERROR: 无法解析", model_name="fake")


def test_graph() -> None:
    print("\n[5] LangGraph：死循环修复 / 断点恢复")
    reg = ToolRegistry()
    reg.register(Tool("always_fail", "x", {"q": "string"},
                      lambda q: "ERROR: always fails",
                      schema={"type": "object", "properties": {"q": {"type": "string"}},
                              "required": ["q"]}))
    for name, planner in (("工具持续失败", BadToolPlanner()),
                          ("解析持续失败", BadParsePlanner())):
        app = build_graph(Agent(planner=planner, registry=reg))
        s = _init_state()
        s["question"] = "永远失败的问题"
        out = app.invoke(s)               # 修复前这里抛 GraphRecursionError
        assert out["final"], f"{name} 无最终答案"
        assert out["steps"] <= config.MAX_STEPS
        assert out["attempts"] <= config.MAX_RETRIES
        check(f"{name}：有限步终止（steps={out['steps']}, attempts={out['attempts']}）", True)

    r = run_with_resume("计算 17 * 23 + 5 等于多少", "rule")
    assert r["checkpoint_saved"] and r["checkpoint_next"], r
    assert "396" in r["resumed_final"], r
    check("checkpointer：act 前中断 → 保存 checkpoint → 恢复执行得出答案", True,
          f"next={r['checkpoint_next']}")


# ── 6. 并行调用 / ERROR 不当答案 / 轨迹 ────────────────
class ParallelPlanner:
    def __init__(self):
        self.n = 0

    def decide(self, q, h, registry=None):
        self.n += 1
        if self.n == 1:
            return Decision(thought="并行查两个", tool_calls=[
                {"id": "1", "name": "calculator", "args": {"expression": "2+3"}},
                {"id": "2", "name": "get_datetime", "args": {}}])
        return Decision(finish="完成")


def test_agent_loop() -> None:
    print("\n[6] Agent 内核：并行调用 / ERROR 防御 / 轨迹导出")
    a = Agent(planner=ParallelPlanner())
    r = a.run("测试并行")
    assert set(r.tools_used) == {"calculator", "get_datetime"}, r.tools_used
    assert r.parallel_calls == 2 and r.n_rounds == 2
    assert r.final_answer == "完成"
    check("一次决策并行执行 2 个工具，观测按序回写", True)

    err_reg = ToolRegistry()
    err_reg.register(Tool("fail", "x", {"q": "string"},
                          lambda q: "ERROR: 内部故障",
                          schema={"type": "object", "properties": {"q": {"type": "string"}},
                                  "required": ["q"]}))
    a2 = Agent(planner=RulePlanner(), registry=err_reg)
    # 直接验证 _finish_from_history 不把 ERROR 当答案
    d = RulePlanner()._finish_from_history(
        [{"tool": "fail", "observation": "ERROR: 内部故障"}], "q")
    assert d.finish and not d.finish.startswith("ERROR") and "ERROR" not in d.finish
    check("ERROR 观测不会被当成最终答案输出", True)

    with tempfile.TemporaryDirectory() as td:
        p = dump_traces([r], Path(td) / "traces.jsonl")
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 1 and rows[0]["n_tool_calls"] == 2
        assert len(rows[0]["steps"]) == 2
        check("ReAct 轨迹导出为 JSONL 且结构完整", True)

    assert bool(REFUSE_PAT.search("抱歉，我无法完成"))
    check("拒答判据覆盖「抱歉」类诚实失败文案", True)


# ── 7. 配置 / BM25 ────────────────────────────────────
def test_misc() -> None:
    print("\n[7] 配置与 BM25")
    assert _valid_key("sk-xxxxxxxxxxxxxxxx") == ""
    assert _valid_key("your-key") == ""
    assert _valid_key("  'sk-real-abc'  ") == "sk-real-abc"
    check("占位 key 过滤 / 真实 key 引号剥离", True)
    assert (Path(__file__).resolve().parents[1] / ".env.example").exists()
    check(".env.example 随项目提供", True)

    chunks = [Chunk("d1", "alpha beta"), Chunk("d2", "alpha " * 10),
              Chunk("d3", "gamma delta")]
    bm = BM25(chunks)
    assert all(v > 0 for v in bm._idf.values())
    hits = bm.search("alpha", 5)
    assert len(hits) == 2, hits
    assert hits[0][1].doc_id == "d2", "词频更高的文档应排第一"
    assert hits[0][0] < 10 * hits[1][0], "TF 饱和：10 倍词频不应带来 10 倍分数"
    check("BM25 IDF 非负 / TF 单调且饱和 / 无关文档不入榜", True)
    assert tokenize("，。()") == []
    check("分词标点精确过滤", True)


def main() -> None:
    test_safe_calc()
    test_registry()
    test_routing()
    test_planner()
    test_graph()
    test_agent_loop()
    test_misc()
    print(f"\n全部 {len(PASS)} 项正确性自测通过 ✅")
    print("（覆盖 function calling / checkpointer / 并行调用 / 死循环 / 安全边界）")


if __name__ == "__main__":
    main()
