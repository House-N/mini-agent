"""跑全套评测并生成 runs/eval_report_<planner>.md + runs/traces.jsonl。

用法:
    python scripts/run_eval.py --planner rule   # 零成本基线 + 挑战集（默认）
    python scripts/run_eval.py --planner llm    # 需配置 DEEPSEEK_API_KEY
    python scripts/run_eval.py --planner rule --baseline-only
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from miniagent import config
from miniagent.agent import Agent, dump_traces
from miniagent.evaluate import load_tasks, run_eval, summarize
from miniagent.policy import LLMPlanner, RulePlanner


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", choices=["rule", "llm"], default="rule")
    ap.add_argument("--baseline-only", action="store_true", help="只跑基线集")
    args = ap.parse_args()

    agent = Agent(planner=RulePlanner() if args.planner == "rule" else LLMPlanner())
    base = run_eval(agent, load_tasks(config.EVAL_FILE))
    challenge = None if args.baseline_only else run_eval(
        agent, load_tasks(config.EVAL_CHALLENGE_FILE))

    config.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    trace = dump_traces([r.result for r in base] +
                        ([r.result for r in challenge] if challenge else []))
    report = summarize(base, challenge,
                       trace_path=trace.relative_to(config.PROJECT_ROOT).as_posix(),
                       planner=args.planner)

    # --baseline-only 写独立文件，不覆盖 README 引用的完整分组报告
    suffix = "_baseline" if args.baseline_only else ""
    out = config.RUNS_DIR / f"eval_report_{args.planner}{suffix}.md"
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"报告已写入: {out}")
    print(f"轨迹已写入: {trace}")


if __name__ == "__main__":
    main()
