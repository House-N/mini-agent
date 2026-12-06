"""LangGraph 状态机编排：plan → act → (reflect) → plan ... → finalize。

为什么外层用 LangGraph 而自研循环里已经有一套循环？（面试必问）
- agent.py 的循环是「执行内核」：保证任何决策来源（规则/LLM）都能跑，
  用于零成本回归测试；
- LangGraph 这层是「编排外骨骼」：把隐式的 while 循环显式化成状态图，
  获得 checkpoint 持久化、中断恢复、以及把"重试"变成图上一个可观测节点
  （reflect）的能力 —— 循环藏在代码里只是能跑，画在图上才能运维。

状态: question / history / decision / observation / final / steps / attempts /
error_obs / tool_trace。

**死循环修复（重要）**：原实现用 ``error_obs`` 判断是否继续 reflect，
但 reflect 节点不增加 steps、也不重置 error_obs，工具持续失败时会无限
plan→act→reflect→plan。这里改成统一的 ``attempts`` 计数器：
任何非推进轮次（解析失败 / 工具 ERROR）都 +1，且在 route 里**最先**检查
``attempts >= MAX_RETRIES`` 与 ``steps >= MAX_STEPS``，超限直接 finalize。
"""
from __future__ import annotations

import json
from typing import Any, TypedDict

from langgraph.graph import StateGraph, START, END

from miniagent import config
from miniagent.agent import Agent
from miniagent.policy import LLMPlanner, RulePlanner
from miniagent.tools import ToolRegistry, build_registry


class AgentState(TypedDict):
    question: str
    history: list[dict]
    decision: dict
    observation: str
    final: str
    steps: int              # 已执行工具调用轮数
    attempts: int           # 解析失败 / ERROR 重试的累计次数（唯一循环上限依据）
    error_obs: int
    tool_trace: list[str]
    last_error: bool        # 本轮 act 是否出现 ERROR（观测可能被拼接，不能只看字符串前缀）
    last_latency_ms: float  # 本轮 act 的工具执行耗时（含并行时最慢的那个）


def _get_agent(planner: str = "auto") -> Agent:
    if planner == "rule":
        return Agent(planner=RulePlanner())
    if planner == "llm":
        return Agent(planner=LLMPlanner())
    return Agent()          # auto: 有 key 用 LLM，无 key 用规则基线


def _init_state() -> AgentState:
    return {"question": "", "history": [], "decision": {}, "observation": "",
            "final": "", "steps": 0, "attempts": 0, "error_obs": 0,
            "tool_trace": [], "last_error": False, "last_latency_ms": 0.0}


def build_graph(agent: Agent | None = None, checkpointer=None,
                interrupt_before: list[str] | None = None) -> Any:
    """编译状态图。传 checkpointer 即可获得断点持久化能力。"""
    agent = agent or _get_agent()
    registry: ToolRegistry = agent.registry
    planner = agent.planner

    def plan(state: AgentState) -> dict:
        """决策节点：问 planner 要下一个动作（调工具 or 收尾）。"""
        d = planner.decide(state["question"], state["history"], registry=registry)
        return {"decision": {"thought": d.thought, "tool": d.tool,
                             "args": d.args or {}, "finish": d.finish,
                             "tool_calls": d.tool_calls}}

    def act(state: AgentState) -> dict:
        """执行节点：单工具或并行多工具，把观测写回状态。

        并行统一走 `Agent._execute_calls`：图里和自研循环里必须是**同一套执行语义**
        （线程池、每调用超时、观测截断），否则两条路径的行为会悄悄分叉 ——
        这是「有编排」和「有两套实现」的分界线。
        """
        d = state["decision"]
        calls = d.get("tool_calls") or (
            [{"name": d["tool"], "args": d["args"]}] if d.get("tool") else [])
        if not calls:
            return {"observation": "ERROR: 决策既未给出答案也未指定工具",
                    "error_obs": state["error_obs"] + 1}
        outcomes = agent._execute_calls(calls)
        obs_list = [obs for obs, _ in outcomes]
        latency_ms = sum(ms for _, ms in outcomes)
        history = list(state["history"])
        for i, (c, obs) in enumerate(zip(calls, obs_list)):
            history.append({"step": state["steps"] + 1, "tool": c["name"],
                            "args": c.get("args", {}), "observation": obs})
        merged = "\n".join(f"[{c['name']}] {o}" for c, o in zip(calls, obs_list))
        n_err = sum(1 for o in obs_list if o.startswith("ERROR"))
        return {"observation": merged, "history": history,
                "steps": state["steps"] + 1,
                "error_obs": state["error_obs"] + n_err,
                "tool_trace": state["tool_trace"] + [c["name"] for c in calls],
                "last_error": n_err > 0,
                "last_latency_ms": latency_ms}

    def reflect(state: AgentState) -> dict:
        """重试节点：给历史追加修正提示，并对非推进轮次计数。"""
        hint = (f"上一步失败: {state['observation'][:200]}。"
                f"请修正参数或换一种方式；累计重试 {state['attempts'] + 1}/{config.MAX_RETRIES}。")
        return {"history": state["history"] + [
                    {"step": state["steps"], "tool": "(reflect)", "args": {},
                     "observation": hint}],
                "attempts": state["attempts"] + 1}

    def finalize(state: AgentState) -> dict:
        d = state["decision"]
        finish = d.get("finish")
        if finish and not str(finish).startswith("ERROR"):
            return {"final": finish}
        if (state["steps"] >= config.MAX_STEPS
                or state["attempts"] >= config.MAX_RETRIES):
            return {"final": (f"达到循环上限（steps={state['steps']}/{config.MAX_STEPS}, "
                              f"attempts={state['attempts']}/{config.MAX_RETRIES}），"
                              "任务终止，未输出不可靠结果。")}
        obs = state["observation"]
        if obs.startswith("ERROR") or state.get("last_error"):
            return {"final": "抱歉，工具执行失败，我无法可靠完成这个任务。"}
        return {"final": f"基于工具观测的答案: {obs[:300]}"}

    def route_after_plan(state: AgentState) -> str:
        # 硬上限永远最先检查 —— 保证任何路径都能终止
        if (state["steps"] >= config.MAX_STEPS
                or state["attempts"] >= config.MAX_RETRIES):
            return "finalize"
        d = state["decision"]
        if d.get("finish"):
            return "reflect" if str(d["finish"]).startswith("ERROR") else "finalize"
        if not d.get("tool") and not d.get("tool_calls"):
            return "reflect"
        return "act"

    def route_after_act(state: AgentState) -> str:
        if (state["steps"] >= config.MAX_STEPS
                or state["attempts"] >= config.MAX_RETRIES):
            return "finalize"
        # 并行调用时 observation 是多条拼接，前缀可能不是 ERROR，
        # 所以用 act 显式写回的 last_error 标志判断
        if state.get("last_error") or state["observation"].startswith("ERROR"):
            return "reflect"
        return "plan"

    g = StateGraph(AgentState)
    g.add_node("plan", plan)
    g.add_node("act", act)
    g.add_node("reflect", reflect)
    g.add_node("finalize", finalize)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", route_after_plan,
                            {"act": "act", "reflect": "reflect", "finalize": "finalize"})
    g.add_conditional_edges("act", route_after_act,
                            {"plan": "plan", "reflect": "reflect", "finalize": "finalize"})
    g.add_edge("reflect", "plan")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer,
                     interrupt_before=interrupt_before or None)


def run_graph(question: str, planner: str = "auto",
              thread_id: str | None = None, checkpointer=None) -> AgentState:
    """一次入口：编译图并跑到底，返回最终状态（供脚本与测试使用）。"""
    cp = checkpointer
    if cp is None and thread_id:
        from langgraph.checkpoint.memory import InMemorySaver
        cp = InMemorySaver()
    app = build_graph(_get_agent(planner), checkpointer=cp)
    init = _init_state()
    init["question"] = question
    cfg = {"configurable": {"thread_id": thread_id or "default"}} if cp else None
    return app.invoke(init, config=cfg) if cfg else app.invoke(init)


def run_with_resume(question: str, planner: str = "rule") -> dict:
    """断点恢复演示：第一次在 act 前中断，读取 checkpoint，再继续执行。

    面试价值：把「LangGraph checkpointer 能做什么」变成可运行的一行命令，
    而不是口头描述。返回 {"paused":..., "resumed":..., "checkpoint":...}。
    """
    from langgraph.checkpoint.memory import InMemorySaver

    saver = InMemorySaver()
    cfg = {"configurable": {"thread_id": "demo-resume"}}
    app = build_graph(_get_agent(planner), checkpointer=saver,
                      interrupt_before=["act"])
    init = _init_state()
    init["question"] = question
    paused = app.invoke(init, config=cfg)
    snapshot = saver.get(cfg)
    # next 节点从编译图的 state snapshot 取（saver.get 的原始 dict 不保证带该字段）
    next_nodes = list(getattr(app.get_state(cfg), "next", ()) or ())
    resumed = app.invoke(None, config=cfg)
    return {
        "paused_steps": paused["steps"],
        "checkpoint_saved": snapshot is not None,
        "checkpoint_next": list(next_nodes),
        "resumed_final": resumed["final"],
        "resumed_steps": resumed["steps"],
        "resumed_trace": resumed["tool_trace"],
    }


if __name__ == "__main__":
    import sys

    q = sys.argv[1] if len(sys.argv) > 1 else "KV cache 为什么能加速生成？"
    mode = sys.argv[2] if len(sys.argv) > 2 else "auto"
    if len(sys.argv) > 3 and sys.argv[3] == "--resume":
        out = run_with_resume(q, mode if mode != "auto" else "rule")
    else:
        out = run_graph(q, mode)
        out = {"final": out["final"], "steps": out["steps"],
               "tool_trace": out["tool_trace"], "attempts": out["attempts"]}
    print(json.dumps(out, ensure_ascii=False, indent=2))
