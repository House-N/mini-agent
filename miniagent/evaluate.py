"""评测器：任务成功率 / 工具选择准确率 / 步数效率 / 拒答准确率。

面试要点：
- Agent 的评测比 RAG 更难：答案不唯一，所以拆成四类可量化指标——
  ①任务成功率（最终答案是否含期望答案 / 是否正确拒答）
  ②工具选择准确率（用没用对工具，比答案更可控）
  ③步数效率（平均步数，衡量"会不会绕路"）
  ④拒答准确率（该拒的拒了没有 —— 宁拒不编造）
- 分类别统计能定位短板：是路由错了还是检索没命中。
- 基线集与挑战集**分组报告**：基线集 16 题与 RulePlanner 正则硬耦合，
  常年 100% 反而可疑；挑战集专门放口语改述、安全攻击、跨文档与并行调用，
  用来暴露规则基线的真实天花板（这些数据在报告里如实呈现）。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import config
from .agent import Agent, AgentResult
from .observability import percentile


REFUSE_PAT = re.compile(r"不知道|无法|不确定|抱歉|终止|未能")


@dataclass
class Task:
    id: str
    question: str
    category: str
    expected_tools: list[str] = field(default_factory=list)
    expected_answer: str = ""          # 子串匹配（计算/换算类有唯一答案）
    expected_keywords: list[str] = field(default_factory=list)
    should_refuse: bool = False


@dataclass
class TaskResult:
    task: Task
    result: AgentResult
    success: bool
    tool_ok: bool
    used_tools: list[str]


def load_tasks(path: Path = config.EVAL_FILE) -> list[Task]:
    tasks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            tasks.append(Task(**d))
    return tasks


def judge(task: Task, r: AgentResult) -> tuple[bool, bool]:
    """返回 (任务成功, 工具选择正确)。"""
    if task.should_refuse:
        success = bool(REFUSE_PAT.search(r.final_answer))
    elif task.expected_answer:
        success = task.expected_answer in r.final_answer
    else:
        success = all(k in r.final_answer for k in task.expected_keywords)
    tool_ok = all(t in r.tools_used for t in task.expected_tools)
    return success, tool_ok


def run_eval(agent: Agent, tasks: list[Task]) -> list[TaskResult]:
    results = []
    for t in tasks:
        r = agent.run(t.question)
        ok, tool_ok = judge(t, r)
        results.append(TaskResult(t, r, ok, tool_ok, list(r.tools_used)))
    return results


def _metrics(results: list[TaskResult]) -> dict:
    n = max(len(results), 1)
    n_refuse = [r for r in results if r.task.should_refuse]
    latencies = [r.result.total_latency_ms for r in results]
    tokens = sum(r.result.usage.get("total_tokens", 0) for r in results)
    return {
        "n": len(results),
        "success": sum(r.success for r in results),
        "tool": sum(r.tool_ok for r in results),
        "avg_steps": sum(r.result.n_steps for r in results) / n,
        "avg_rounds": sum(r.result.n_rounds for r in results) / n,
        "parallel": sum(r.result.parallel_calls for r in results),
        "errors": sum(r.result.error_obs for r in results),
        "refuse_ok": sum(r.success for r in n_refuse),
        "n_refuse": len(n_refuse),
        # 工业评测必须带成本维度：只看准确率会选出又慢又贵的那一版
        "avg_latency_ms": sum(latencies) / n,
        "p95_latency_ms": percentile(latencies, 0.95),
        "total_tokens": tokens,
    }


def _metric_rows(name: str, m: dict) -> list[str]:
    return [
        f"| 任务成功率 | {m['success']}/{m['n']} = {m['success']/m['n']:.1%} |",
        f"| 工具选择准确率 | {m['tool']}/{m['n']} = {m['tool']/m['n']:.1%} |",
        f"| 平均步数（工具调用数） | {m['avg_steps']:.2f} |",
        f"| 平均决策轮数 | {m['avg_rounds']:.2f} |",
        f"| 错误观测次数 | {m['errors']} |",
        f"| 拒答准确率 | {m['refuse_ok']}/{m['n_refuse']} |",
        f"| 平均耗时 / p95 | {m['avg_latency_ms']:.0f}ms / {m['p95_latency_ms']:.0f}ms |",
        f"| 总 token | {m['total_tokens']} |",
    ]


def summarize(results: list[TaskResult],
              challenge: list[TaskResult] | None = None,
              trace_path: str | None = None,
              planner: str = "rule") -> str:
    """生成 Markdown 报告主体；基线集与挑战集分组，避免 100% 掩盖真实差距。

    planner 决定模式说明与口径提醒：规则基线是零成本离线路径，LLM 模式走真实
    API，两者对「任务成功」的解读方式不同，不能共用一套措辞。默认 rule，
    指标与话术沿用 README 引用的旧版（标题改为中性的「评测报告」）。
    """
    is_llm = planner == "llm"
    mode_note = ("真实 API 调用，产生 token 费用" if is_llm
                 else "零成本规则基线，无 API key 可复现")
    token_note = ("真实模型调用累计用量" if is_llm
                  else "规则基线为 0（不调模型）")
    m = _metrics(results)
    lines = [
        "# MiniAgent 评测报告",
        "",
        f"- 策略: `{results[0].result.model_name}`（{mode_note}）",
        f"- 基线集 {m['n']} 题"
        + (f" + 挑战集 {len(challenge)} 题（分组呈现）" if challenge else ""),
        "",
        "## 总体指标",
        "",
        "| 指标 | 数值 | 说明 |",
        "|---|---|---|",
        f"| 任务成功率 | {m['success']}/{m['n']} = {m['success']/m['n']:.1%} | 答案含期望内容或正确拒答 |",
        f"| 工具选择准确率 | {m['tool']}/{m['n']} = {m['tool']/m['n']:.1%} | 实际调用了所有期望工具 |",
        f"| 平均步数 | {m['avg_steps']:.2f} | 工具调用数（一次并行决策记多次） |",
        f"| 平均决策轮数 | {m['avg_rounds']:.2f} | ReAct 轮数（并行决策记 1 轮） |",
        f"| 错误观测次数 | {m['errors']} | 观测以 ERROR 开头的次数（循环健壮性） |",
        f"| 拒答准确率 | {m['refuse_ok']}/{m['n_refuse']} | 该拒的是否都拒了 |",
        f"| 平均耗时 / p95 | {m['avg_latency_ms']:.0f}ms / {m['p95_latency_ms']:.0f}ms | 端到端墙钟时间（含决策与工具） |",
        f"| 总 token | {m['total_tokens']} | {token_note} |",
    ]

    if challenge:
        mc = _metrics(challenge)
        lines += ["", "## 挑战集（口语改述 / 安全攻击 / 跨文档 / 并行调用）", "",
                  "基线集 16 题与 RulePlanner 的正则几乎一一对应，100% 属于"
                  "「自己考自己」；挑战集换问法、加攻击、要求跨文档与并行，"
                  "用来量出规划器的真实边界。", "",
                  "| 指标 | 数值 |", "|---|---|"]
        lines += _metric_rows("挑战集", mc)
        if is_llm:
            caveat = ("> 口径提醒：「任务成功」按字面匹配判定（答案是否含期望内容 / "
                      "是否正确拒答）。LLM 模式常给出更完整、更自然的答案，或选择"
                      "直接拒绝危险指令，因此可能出现「工具选对却判失败」——"
                      "工具选择准确率与答案质量是两套口径，不宜混为一谈。")
        else:
            caveat = ("> 挑战集里 `ch_cross_doc` / `ch_parallel` 需要跨文档综合与"
                      "一次决策发多个工具，确定性规则基线做不到 —— 这两道失败"
                      "**是预期的**，正是「LLM 模式才有推理上限」的证据，不粉饰。")
        lines += ["", caveat, ""]

    lines += ["", "## 分类别结果", "",
              "| 类别 | 数量 | 成功 | 工具正确 |", "|---|---|---|---|"]
    cats: dict[str, list[int]] = {}
    for group, rs in (("基线", results), ("挑战", challenge or [])):
        for r in rs:
            c = cats.setdefault(f"{group}·{r.task.category}", [0, 0, 0])
            c[0] += 1
            c[1] += r.success
            c[2] += r.tool_ok
    for cat, (a, b, c) in sorted(cats.items()):
        lines.append(f"| {cat} | {a} | {b} | {c} |")

    lines += ["", "## 逐题明细", "",
              "| 组 | 任务 | 类别 | 期望工具 | 实际工具 | 步数 | 成功 |",
              "|---|---|---|---|---|---|---|"]
    for group, rs in (("基线", results), ("挑战", challenge or [])):
        for r in rs:
            lines.append(
                f"| {group} | {r.task.id} | {r.task.category} "
                f"| {','.join(r.task.expected_tools) or '-'} "
                f"| {','.join(r.used_tools) or '-'} | {r.result.n_steps} "
                f"| {'✅' if r.success else '❌'} |")

    failed = [(g, r) for g, rs in (("基线", results), ("挑战", challenge or []))
              for r in rs if not r.success]
    if failed:
        lines += ["", "## 失败归因", ""]
        for g, r in failed:
            lines.append(f"- **[{g}] {r.task.id}** ({r.task.category}): {r.task.question}")
            lines.append(f"  - 期望工具 {r.task.expected_tools}，实际 {r.used_tools}")
            lines.append(f"  - 实际答案: {r.result.final_answer[:160]}")

    if trace_path:
        lines += ["", "## ReAct 轨迹", "",
                  f"全部运行的结构化轨迹已导出到 `{trace_path}`（JSONL，一行一题，"
                  "含 thought / tool / args / observation / parallel 标记），"
                  "可用于复盘与两次运行的 diff 对比。"]
    return "\n".join(lines) + "\n"
