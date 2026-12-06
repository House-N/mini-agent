"""规划器：Agent 每一步「下一个动作」的决策来源。

两种实现，同一接口 —— 这是本项目最重要的架构决策（面试话术）：
- LLMPlanner：有 DeepSeek key 时用真模型决策。优先走**原生 function calling**
  （模型输出结构化 tool_calls，可一次多个），API 不支持/异常时自动降级为
  JSON prompt 模式，保证链路不中断；
- RulePlanner：零成本规则基线，用确定性策略驱动同一套工具与循环。
  它存在的意义不是替代 LLM，而是把「工具层 / 循环层 / 评测层」的
  开发与回归测试从付费 API 解耦 —— 和 RAG 项目「检索评测零成本」
  是同一个设计哲学：先把不依赖 LLM 的 80% 打磨扎实。

两个 planner 的 ``decide`` 签名完全一致（question, history, registry），
``Decision`` 也统一支持单工具 ``tool/args`` 与并行 ``tool_calls``。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Protocol

from . import config
from .tools import ToolRegistry, build_registry


@dataclass
class Decision:
    """一步决策：调一个工具 / 并行调多个工具 / 收尾。"""
    thought: str = ""
    tool: str | None = None
    args: dict | None = None
    finish: str | None = None
    model_name: str = "rule"
    tool_calls: list[dict] = field(default_factory=list)   # [{"id","name","args"}]
    usage: dict = field(default_factory=dict)              # 本次决策的 token 用量（成本核算）


class Planner(Protocol):
    def decide(self, question: str, history: list[dict],
               registry: ToolRegistry | None = None) -> Decision: ...


# ── 1. LLM 规划器（真实 ReAct 决策）────────────────────
# 注意：这里用 str.replace 而不是 str.format —— prompt 里的 JSON 示例
# {"thought": ...} 含花括号，.format() 必然抛 KeyError('"thought"')，
# 这个 bug 只在「有 API key 的 LLM 模式」触发，离线评测全过所以一直没暴露。
SYSTEM_PROMPT = """你是一个严谨的 ReAct Agent。每一步只输出一个 JSON 对象，不要输出其它内容：
{"thought": "简要推理", "tool": "工具名", "args": {...}}   -- 调工具
{"thought": "简要推理", "finish": "给用户的最终答案"}        -- 结束作答
可用工具:
{tools}
注意：不确定的问题要如实说不知道（finish 里说明），不要编造。"""

SYSTEM_PROMPT_FC = """你是一个严谨的 ReAct Agent。
需要外部信息时调用工具（互不依赖的工具可以一次调用多个）；
信息已经足够时直接用自然语言给出最终答案，不要输出 JSON。
不确定的问题如实说不知道，不要编造。"""


class LLMPlanner:
    """优先原生 function calling，失败降级 JSON prompt。

    ``registry`` 可在构造时注入；每次 decide 都从当前 registry 重新生成工具清单，
    避免"初始为空 / 换工具后清单不更新"的问题。
    """

    def __init__(self, registry: ToolRegistry | None = None,
                 use_function_calling: bool = True, llm=None) -> None:
        if llm is None:
            from .llm import DeepSeekLLM
            llm = DeepSeekLLM()
        self.llm = llm                 # 可注入 mock，便于离线自测两条决策路径
        self.registry = registry
        self.use_function_calling = use_function_calling

    def _tools_desc(self, registry: ToolRegistry | None) -> tuple[str, list[dict]]:
        reg = registry or self.registry
        if reg is None:
            return "", []
        return reg.describe(), reg.openai_tools()

    def _fc_messages(self, question: str, history: list[dict]) -> list[dict]:
        """把 ReAct 历史喂给 function-calling 模型。

        教学实现用 assistant/user 交替描述「动作 / 观测」；生产环境应改成
        标准 tool role 消息（带 tool_call_id），这里保持与 JSON 路径同构，
        便于两条路径共用同一份 history。
        """
        msgs: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT_FC},
                            {"role": "user", "content": f"用户问题: {question}"}]
        for h in history:
            msgs.append({"role": "assistant",
                         "content": f"调用 {h['tool']}({json.dumps(h.get('args', {}), ensure_ascii=False)})"})
            msgs.append({"role": "user", "content": f"观测: {h['observation'][:500]}"})
        return msgs

    def decide(self, question: str, history: list[dict],
               registry: ToolRegistry | None = None) -> Decision:
        desc, openai_tools = self._tools_desc(registry)

        # ── 路径 A：原生 function calling ──
        if (self.use_function_calling and openai_tools
                and getattr(self.llm, "supports_tools", False)):
            try:
                r = self.llm.generate_with_tools(
                    system=SYSTEM_PROMPT_FC,
                    messages=self._fc_messages(question, history),
                    tools=openai_tools,
                )
                if r.tool_calls:
                    calls = r.tool_calls[:config.MAX_TOOL_CALLS]
                    return Decision(thought=r.content[:200] or "模型请求调用工具",
                                    tool_calls=calls, model_name=r.model_name,
                                    usage=getattr(r, "usage", {}) or {})
                if r.content:
                    # 模型直接给出最终答案（不再抠 JSON）
                    if r.content.lstrip().startswith("{"):
                        return _parse_json_decision(r.content, r.model_name,
                                                    usage=getattr(r, "usage", {}) or {})
                    return Decision(thought="", finish=r.content.strip(),
                                    model_name=r.model_name,
                                    usage=getattr(r, "usage", {}) or {})
            except Exception:                       # noqa: BLE001 —— 降级而非崩溃
                pass

        # ── 路径 B：JSON prompt（兼容不支持 tools 的接口 / 网络异常）──
        prompt = [f"用户问题: {question}\n"]
        for h in history:
            prompt.append(f"[第{h['step']}步] 调用 {h['tool']}({json.dumps(h.get('args', {}), ensure_ascii=False)})"
                          f"\n观测: {h['observation'][:500]}")
        prompt.append("请输出下一步的 JSON 决策。")
        system = SYSTEM_PROMPT.replace("{tools}", desc)
        res = self.llm.generate("\n".join(prompt), system)
        return _parse_json_decision(res.answer, self.llm.model_name,
                                    usage=getattr(res, "usage", {}) or {})


def _parse_json_decision(raw: str, model_name: str, usage: dict | None = None) -> Decision:
    """从 LLM 输出里抠出 JSON（容忍 ```json 包裹 / 前后缀文本），失败返回带 ERROR 标记的决策。"""
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return Decision(thought=raw[:200], finish=f"ERROR: 模型输出无法解析为 JSON: {raw[:120]}",
                        model_name=model_name, usage=usage or {})
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return Decision(thought=raw[:200], finish=f"ERROR: JSON 解析失败: {m.group(0)[:120]}",
                        model_name=model_name, usage=usage or {})
    if "finish" in d:
        return Decision(thought=d.get("thought", ""), finish=str(d["finish"]),
                        model_name=model_name, usage=usage or {})
    return Decision(thought=d.get("thought", ""), tool=d.get("tool"),
                    args=d.get("args", {}), model_name=model_name, usage=usage or {})


# ── 2. 规则规划器（零成本确定性基线）─────────────────────
class RulePlanner:
    """关键词 -> 工具 的确定性策略。

    策略优先级（这是「意图路由」最朴素的形态）：
    1) 单位换算句式（含「等于多少 / 是多少」）-> unit_convert，**优先于计算**；
    2) 显式"计算"指令 -> calculator；
    3) 时间询问 -> get_datetime；
    4) 需要原文/多跳确认 -> 先 doc_search 再 read_doc；
    5) 不可回答的模式（年份/人名国别等语料中不含的事实）-> 拒答；
    6) 其余知识询问 -> doc_search，命中即用最高分片段作答。
    """

    REFUSE_PAT = re.compile(r"哪一年|哪一年提出|哪国人|作者是谁|几岁|多少岁|现任|今天新闻|实时")
    CALC_PAT = re.compile(r"计算|等于多少|求值|算一下")
    TIME_PAT = re.compile(r"几点|今天几号|现在时间|星期几")
    DOC_PAT = re.compile(r"查|检索|文档|笔记|原理|是什么|怎么做|区别|为什么|哪个库|用了什么")
    READ_PAT = re.compile(r"原文|全文|具体内容|完整内容|展开讲")

    # 长单位名放前面，避免 "m" 抢先匹配 "mile"；支持中文别名。
    _UNIT_WORD = (r"(?:摄氏度|℃|华氏度|°F|°C|km|千米|公里|mile|英里|ft|英尺|"
                  r"kg|千克|lb|磅|g|克|m|米|k|开尔文)")
    UNIT_PAT = re.compile(
        rf"(-?\d+(?:\.\d+)?)\s*({_UNIT_WORD})\s*"
        rf"(?:换算成|换算为|换算|转换成|转换为|转成|转为|换成|换为|转|"
        rf"等于多少|是多少|等于|是|到)\s*(?:多少|成|为|到)?\s*({_UNIT_WORD})"
    )

    _UNIT_MAP = {"摄氏度": "c", "℃": "c", "°C": "c", "华氏度": "f", "°F": "f",
                 "英尺": "ft", "磅": "lb", "克": "g", "千米": "km", "公里": "km",
                 "英里": "mile", "米": "m", "千克": "kg", "开尔文": "k"}

    def decide(self, question: str, history: list[dict],
               registry: ToolRegistry | None = None) -> Decision:
        # ── 循环终止：已执行过确定性工具，直接基于观测收尾，避免死循环 ──
        if history:
            last_tool = history[-1]["tool"]
            if last_tool in ("read_doc", "calculator", "unit_convert", "get_datetime"):
                return self._finish_from_history(history, question)
            if last_tool == "doc_search":
                # 多步：检索命中后若用户要求原文 -> read_doc（内置多跳策略）
                if self.READ_PAT.search(question):
                    top_doc = self._top_doc(history)
                    if top_doc:
                        return Decision(thought="检索命中，用户要求看原文，读取全文",
                                        tool="read_doc", args={"doc_id": top_doc})
                return self._finish_from_history(history, question)
            if last_tool == "(parse)":            # 上一步决策解析失败 -> 直接放弃
                return Decision(finish="抱歉，我无法形成有效决策，终止作答。")

        # ── 首步意图路由：单位换算必须先于计算 ──
        # 踩坑："1 mile 等于多少 km" 里 "等于多少" 会被 CALC_PAT 抢走，
        # 答案变成 "1"。修法是让 UNIT_PAT 覆盖「等于多少/是多少」并优先匹配。
        m = self.UNIT_PAT.search(question)
        if m:
            raw_src, raw_dst = m.group(2), m.group(3)
            src = self._UNIT_MAP.get(raw_src, raw_src)
            dst = self._UNIT_MAP.get(raw_dst, raw_dst)
            return Decision(thought="识别到单位换算", tool="unit_convert",
                            args={"value": float(m.group(1)), "from_unit": src, "to_unit": dst})
        if self.CALC_PAT.search(question):
            expr = self._extract_expr(question)
            if expr:
                return Decision(thought="识别到计算指令", tool="calculator",
                                args={"expression": expr})
        if self.TIME_PAT.search(question):
            return Decision(thought="询问当前时间", tool="get_datetime", args={})
        if self.REFUSE_PAT.search(question):
            return Decision(thought="问题要求语料中不可能包含的事实（年份/人物/实时），如实拒答",
                            finish="我不知道。这个问题涉及笔记语料中没有覆盖的事实（如具体年份/人物/实时信息），我无法可靠回答，建议查证原始资料。")
        if self.DOC_PAT.search(question):
            return Decision(thought="知识询问，先检索（清洗掉指令噪声词再发查询）",
                            tool="doc_search", args={"query": self._clean_query(question) or question})
        return Decision(finish="我不确定该如何处理这个问题，请补充更多信息。")

    # ── 私有辅助 ──
    _QUERY_NOISE = re.compile(
        r"查一下|检索一下|检索|查一查|帮|一下|的笔记|的文档|我要|完整内容|具体内容"
        r"|原文|全文|看看|讲讲|展开|是什么|为什么|怎么做|有什么|区别|是多少|等于多少"
        r"|吗|呢|吧|的|了|，|。|？|\?|！|!")

    def _clean_query(self, q: str) -> str:
        """指令词清洗：只保留检索需要的实词。

        真实踩到的坑：原始问题直接当查询，"文档/内容/完整"这类指令词在
        语料高频词上把切分类文档顶到第一名（08_chunking 压过 04_lora）。
        查询质量决定检索上限 —— 与 RAG 项目的 query transform 同一思想。
        """
        return self._QUERY_NOISE.sub(" ", q).strip()

    def _extract_expr(self, q: str) -> str | None:
        """去掉指令词后提取完整表达式（含 sqrt / ** 等写法）。"""
        s = re.sub(r"(计算|求值|算一下|等于多少|是多少|等于几|求|并|然后|结果)", " ", q)
        s = re.sub(r"[?？!！。]", " ", s)
        s = s.replace("sqrt", "§")          # 占位，避免字母混入字符类
        m = re.search(r"[\d§\(][\d§\+\-\*/%\(\)\.\s\*]*", s)
        if not m:
            return None
        return m.group(0).strip().replace("§", "sqrt")

    def _top_doc(self, history: list[dict]) -> str | None:
        for h in history:
            if h["tool"] == "doc_search":
                m = re.search(r"\[([\w\-]+)\]", h["observation"])
                return m.group(1) if m else None
        return None

    def _finish_from_history(self, history: list[dict], question: str) -> Decision:
        """用最近一次工具观测收尾（离线基线不做生成，只诚实转述观测）。

        ERROR 观测绝不能被当成最终答案输出 —— 那与「错误重试 / 宁拒不编造」
        的叙事直接矛盾。这里改成显式承认失败，由上层决定是否重试。
        """
        last = history[-1]["observation"] if history else "（无观测）"
        if last.startswith("ERROR"):
            return Decision(thought="工具返回错误，不把错误文案当作答案",
                            finish="抱歉，工具执行失败，我无法可靠完成这个任务，请检查参数后重试。",
                            model_name="rule")
        return Decision(thought="已有足够观测，基于观测作答",
                        finish=f"根据工具返回：{last[:300]}", model_name="rule")
