"""命令行单问入口。

用法:
    python scripts/run_agent.py "计算 17 * 23 + 5 等于多少"
    python scripts/run_agent.py "LoRA 的原理是什么？" --planner rule
    python scripts/run_agent.py "1 mile 等于多少 km" --trace   # 导出 ReAct 轨迹
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from miniagent import config
from miniagent.agent import Agent, dump_traces
from miniagent.policy import LLMPlanner, RulePlanner


def main() -> None:
    ap = argparse.ArgumentParser(description="MiniAgent 命令行")
    ap.add_argument("question", help="用户问题")
    ap.add_argument("--planner", choices=["auto", "rule", "llm"], default="auto")
    ap.add_argument("--trace", action="store_true", help="把本次 ReAct 轨迹写进 runs/traces.jsonl")
    args = ap.parse_args()

    if args.planner == "rule":
        agent = Agent(planner=RulePlanner())
    elif args.planner == "llm":
        agent = Agent(planner=LLMPlanner())
    else:
        agent = Agent()

    r = agent.run(args.question)
    print(f"问题: {args.question}")
    print(f"模型/策略: {r.model_name}  工具调用: {r.n_steps}  "
          f"决策轮数: {r.n_rounds}  结束原因: {r.finish_reason}")
    print("-" * 50)
    for s in r.steps:
        tag = " [并行]" if s.parallel else ""
        print(f"[第{s.step}轮{tag}] {s.thought}")
        print(f"  -> {s.tool}({s.args})")
        print(f"  <- {s.observation[:200]}")
    print("-" * 50)
    print(f"最终答案: {r.final_answer}")

    if args.trace:
        p = dump_traces([r])
        print(f"\n轨迹已写入: {p}")


if __name__ == "__main__":
    main()
