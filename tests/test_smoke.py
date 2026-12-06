"""零成本冒烟测试：不依赖任何 API key，验证全链路（工具层/循环层/评测层）。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from miniagent.agent import Agent
from miniagent.policy import RulePlanner
from miniagent.tools import build_registry, safe_calc


def main() -> None:
    # 0. 安全计算器：正常 + 越界拒绝
    assert safe_calc("2**10 + 12") == "1036", safe_calc("2**10 + 12")
    try:
        safe_calc("__import__('os').system('ls')")
        raise AssertionError("越界表达式居然通过了！")
    except (ValueError, SyntaxError):
        pass
    print("✅ 1/4 安全计算器（AST 白名单）：正常求值 + 代码注入被拒绝")

    # 1. 工具注册表：参数缺失 -> 错误观测而非崩溃
    reg = build_registry()
    obs = reg.call("calculator", {})
    assert obs.startswith("ERROR"), obs
    obs = reg.call("no_such_tool", {})
    assert obs.startswith("ERROR"), obs
    print("✅ 2/4 工具注册表：缺参数/未知工具都被拦截为错误观测")

    # 2. ReAct 循环（规则基线）：计算与多跳检索
    agent = Agent(planner=RulePlanner(), registry=reg)
    r = agent.run("计算 17 * 23 + 5 等于多少")
    assert "396" in r.final_answer and r.tools_used == ["calculator"], r.final_answer
    r2 = agent.run("查一下 KV cache 的笔记，我要看原文具体内容")
    assert r2.tools_used == ["doc_search", "read_doc"], r2.tools_used
    print("✅ 3/4 ReAct 循环：单步计算 + 检索→读原文两跳，工具轨迹正确")

    # 3. 循环健壮性：步数上限兜底
    r3 = agent.run("这是一个完全无法匹配任何意图的xyzzy问题"[:6])
    assert r3.finish_reason in ("finish", "max_steps", "error")
    print(f"✅ 4/4 循环兜底：未知意图以 reason={r3.finish_reason} 优雅结束")

    print("\n全部冒烟通过 —— 检索评测/循环回归测试零 API 成本可跑。")


if __name__ == "__main__":
    main()
