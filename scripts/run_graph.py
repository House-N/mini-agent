"""LangGraph 状态机演示脚本。

用法:
    python scripts/run_graph.py "查一下 KV cache 的笔记，我要看原文具体内容"
    python scripts/run_graph.py "计算 sqrt(144) + 2**10 等于多少" --planner rule
    python scripts/run_graph.py "计算 17 * 23 + 5 等于多少" --resume   # 断点恢复演示
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from graph_app import run_graph, run_with_resume


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--planner", choices=["auto", "rule", "llm"], default="rule")
    ap.add_argument("--resume", action="store_true",
                    help="在 act 前中断、保存 checkpoint，再恢复执行（演示断点恢复）")
    args = ap.parse_args()

    if args.resume:
        out = run_with_resume(args.question,
                              args.planner if args.planner != "auto" else "rule")
        print(f"问题: {args.question}")
        print(f"中断时步数: {out['paused_steps']}；checkpoint 已保存: {out['checkpoint_saved']}")
        print(f"待执行节点: {out['checkpoint_next']}")
        print(f"恢复后工具轨迹: {out['resumed_trace']}  步数: {out['resumed_steps']}")
        print("-" * 50)
        print(f"最终答案:\n{out['resumed_final']}")
        return

    out = run_graph(args.question, args.planner)
    print(f"问题: {args.question}")
    print(f"工具调用轨迹: {out['tool_trace']}")
    print(f"步数: {out['steps']}  重试: {out['attempts']}  错误观测: {out['error_obs']}")
    print("-" * 50)
    print(f"最终答案:\n{out['final']}")


if __name__ == "__main__":
    main()
