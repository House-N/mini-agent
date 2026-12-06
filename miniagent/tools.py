"""工具层：注册表 + 五个自研工具 + JSON Schema 参数校验 + OpenAI function schema。

面试要点：
- 工具是 Agent 的手脚。每个工具 = 名字 + 描述 + 参数 JSON Schema + 纯函数，
  注册表统一做「参数校验 → 执行 → 把异常变成字符串观测」，
  这一层把所有故障（缺参数、类型错、内部异常）都拦截成 Observation，
  Agent 循环永远不直接崩溃 —— 这是 agent 工程里最重要的防御性设计；
- 计算器不用 eval()：用 ast 白名单遍历，只放行四则运算/幂/白名单函数，
  并叠加表达式长度、AST 节点数、指数上界、结果量级与 inf/nan 五道资源上限，
  杜绝任意代码执行与算力耗尽（面试高频安全问题）；
- 同一份 schema 同时喂给「原生 function calling」与「prompt 里的工具清单」，
  保证两条决策路径看到的参数定义完全一致。
"""
from __future__ import annotations

import ast
import math
import operator
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

import jieba

from . import config
from .observability import Timer, debug, warn


class ToolTimeout(RuntimeError):
    """工具执行超时（注意：线程无法被强杀，只是不再等待它的结果）。"""


_TOOL_POOL: ThreadPoolExecutor | None = None
_POOL_LOCK = threading.Lock()


def _tool_pool() -> ThreadPoolExecutor:
    """工具执行的共享线程池。

    为什么不每次 new 一个：超时控制需要「提交到池里再 result(timeout)」，
    每次新建线程池会带来额外线程创建开销，且无法限制总并发。
    """
    global _TOOL_POOL
    if _TOOL_POOL is None:
        with _POOL_LOCK:
            if _TOOL_POOL is None:
                _TOOL_POOL = ThreadPoolExecutor(
                    max_workers=max(4, config.MAX_PARALLEL_WORKERS),
                    thread_name_prefix="tool",
                )
    return _TOOL_POOL


# ── 1. 工具注册表 ─────────────────────────────────────
@dataclass
class Tool:
    name: str
    description: str
    params: dict[str, str]          # 参数名 -> 人类可读说明（prompt 用）
    func: Callable[..., str]
    schema: dict | None = None      # JSON Schema（function calling 与参数校验共用）
    timeout_s: float | None = None  # 按工具覆盖全局超时（慢工具可放宽，快工具可收紧）


_TYPE_CHECKS: dict[str, tuple[type, ...] | Callable[[Any], bool]] = {
    "string": (str,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "array": (list, tuple),
    "object": (dict,),
}


def _schema_from_params(params: dict[str, str]) -> dict:
    """未显式提供 schema 时，按参数名生成一个最小可用的 object schema。"""
    return {
        "type": "object",
        "properties": {k: {"type": "string", "description": v} for k, v in params.items()},
        "required": list(params),
    }


@dataclass
class ToolRegistry:
    tools: dict[str, Tool] = field(default_factory=dict)

    def register(self, tool: Tool) -> None:
        self.tools[tool.name] = tool

    def describe(self) -> str:
        """给 LLM prompt 用的工具清单（名、功能、参数、示例）。"""
        lines = []
        for t in self.tools.values():
            params = ", ".join(f"{k}: {v}" for k, v in t.params.items())
            lines.append(f"- {t.name}({params}): {t.description}")
        return "\n".join(lines)

    def openai_tools(self) -> list[dict]:
        """导出 OpenAI / DeepSeek 兼容的 function calling 工具定义。

        原生 function calling 让模型输出结构化的 tool_calls（而不是让人类去
        正则抠 JSON），是当前主流 Agent 框架的标准做法。本项目同时保留
        JSON prompt 降级路径，因此两种模式共用同一份参数定义。
        """
        return [{
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.schema or _schema_from_params(t.params),
            },
        } for t in self.tools.values()]

    @staticmethod
    def validate_args(tool: Tool, args: dict[str, Any]) -> str | None:
        """轻量 JSON Schema 校验（不引入 jsonschema 依赖）。

        支持 type / required / enum / minimum / maximum；返回错误说明或 None。
        LLM 输出的参数不可信，这一层把「类型塞错」变成可重试的 Observation，
        而不是让工具函数内部抛 TypeError。
        """
        if not isinstance(args, dict):
            return "参数必须是 JSON 对象"
        schema = tool.schema or _schema_from_params(tool.params)
        props: dict = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in args:
                return f"缺少必填参数 '{key}'"
        for key, value in args.items():
            spec = props.get(key)
            if spec is None:
                continue                     # 允许多余字段，执行时按 properties 过滤
            typ = spec.get("type")
            types = typ if isinstance(typ, list) else [typ]
            checks = [_TYPE_CHECKS[t] for t in types if t in _TYPE_CHECKS]
            if checks and not any(
                (c(value) if callable(c) else isinstance(value, c)) for c in checks
            ):
                return (f"参数 '{key}' 应为 {'/'.join(map(str, types))}，"
                        f"实际 {type(value).__name__}")
            if "number" in types and isinstance(value, bool):
                return f"参数 '{key}' 应为 number，实际 bool"
            if "enum" in spec and value not in spec["enum"]:
                return f"参数 '{key}' 取值 {value!r} 不在 {spec['enum']} 中"
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if "minimum" in spec and value < spec["minimum"]:
                    return f"参数 '{key}' 小于下限 {spec['minimum']}"
                if "maximum" in spec and value > spec["maximum"]:
                    return f"参数 '{key}' 超过上限 {spec['maximum']}"
        return None

    def call(self, name: str, args: dict[str, Any], timeout_s: float | None = None) -> str:
        """统一入口：schema 校验 -> 执行（带超时）-> 异常转字符串 -> 观测截断。

        工业约束三条（每一条都对应一次真实事故）：
        1) **超时**：工具卡住不能拖死整个请求，超时也要返回 Observation，
           让 Agent 有机会 reflect 换路径，而不是挂到网关超时；
        2) **截断**：工具返回几万字会直接把上下文预算吃光，必须在入口截断；
        3) **永不抛异常**：返回值永远是字符串，错误以 "ERROR" 开头，
           上层循环据此触发重试 —— 这一条保证了 Agent 主循环不需要 try/except。
        """
        if name not in self.tools:
            return f"ERROR: 未知工具 '{name}'，可用工具: {list(self.tools)}"
        tool = self.tools[name]
        err = self.validate_args(tool, args)
        if err:
            return f"ERROR: 工具 '{name}' 参数校验失败: {err}；请按 schema 修正后重试"
        schema = tool.schema or _schema_from_params(tool.params)
        props = schema.get("properties", {})
        kwargs = {k: args[k] for k in props if k in args}
        timeout = timeout_s if timeout_s is not None else (
            tool.timeout_s if tool.timeout_s is not None else config.TOOL_TIMEOUT_S)

        with Timer() as t:
            try:
                obs = self._execute(tool, kwargs, timeout)
            except ToolTimeout:
                warn("tool_timeout", tool=name, timeout_s=timeout, ms=round(t.ms, 2))
                obs = (f"ERROR: 工具 '{name}' 执行超时（>{timeout}s），已放弃等待。"
                       f"请换一种方式或缩小输入范围。")
            except Exception as e:                      # noqa: BLE001 —— 故意兜底
                obs = f"ERROR: 工具 '{name}' 执行失败: {e}"

        obs = self._truncate(obs)
        debug("tool_call", tool=name, ms=round(t.ms, 2), chars=len(obs),
              ok=not obs.startswith("ERROR"))
        return obs

    def _execute(self, tool: Tool, kwargs: dict, timeout: float | None) -> str:
        if not timeout or timeout <= 0:
            return tool.func(**kwargs)
        future = _tool_pool().submit(tool.func, **kwargs)
        try:
            return future.result(timeout=timeout)
        except FuturesTimeout as e:
            raise ToolTimeout(f"{tool.name} > {timeout}s") from e

    @staticmethod
    def _truncate(obs: str) -> str:
        """观测截断：保留 ERROR 前缀与开头（Agent 判断依据通常在最前面）。"""
        limit = config.MAX_OBS_CHARS
        if limit <= 0 or len(obs) <= limit:
            return obs
        return obs[:limit] + f"\n...(观测已截断，原长 {len(obs)} 字符)"


# ── 2. 安全计算器（AST 白名单 + 资源上限，不用 eval）─────
_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.FloorDiv: operator.floordiv,
}
_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round,
          "min": min, "max": max, "pow": pow}


def safe_calc(expression: str) -> str:
    """AST 白名单遍历求值；越界节点、超大指数、非有限结果一律拒绝。

    除了「不许执行任意代码」，还要防资源耗尽：`2**100000` 不越界但会算出
    一个天文数字并吃掉内存，所以额外加了长度 / 节点数 / 指数 / 结果量级 /
    isfinite 五道闸。
    """
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("表达式不能为空")
    if len(expression) > config.MAX_EXPR_LEN:
        raise ValueError(f"表达式过长（{len(expression)} > {config.MAX_EXPR_LEN}）")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > config.MAX_EXPR_NODES:
        raise ValueError("表达式结构过于复杂")

    def _finite(v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("计算结果不是有限数（inf/nan）")
        if abs(v) > config.MAX_ABS_RESULT:
            raise ValueError(f"结果量级过大（|v| > {config.MAX_ABS_RESULT:g}）")
        return v

    def _ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return _finite(float(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = _finite(_ev(node.operand))
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _finite(_ev(node.left))
            right = _finite(_ev(node.right))
            if type(node.op) is ast.Pow and abs(right) > config.MAX_EXPONENT:
                raise ValueError(f"指数过大（|exp|={abs(right):g} > {config.MAX_EXPONENT}）")
            return _finite(_BIN_OPS[type(node.op)](left, right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in _FUNCS and not node.keywords:
            args = [_finite(_ev(a)) for a in node.args]
            return _finite(float(_FUNCS[node.func.id](*args)))
        raise ValueError(f"不允许的表达式成分: {ast.dump(node)[:60]}")

    result = _finite(_ev(tree))
    return f"{result:g}"


# ── 3. 文档检索工具（自研 BM25，与 RAG 项目同款思路）─────
@dataclass
class Chunk:
    doc_id: str
    text: str


def tokenize(text: str) -> list[str]:
    punct = set("，。、；：？！（）()[]{}「」\n \t\r.,;:?!\"'“”‘’·—-/\\_")
    return [w for w in jieba.lcut(text.lower()) if w.strip() and w not in punct]


def load_chunks() -> list[Chunk]:
    """按标题/段落切块，chunk 携带 doc_id 可回溯。

    标题先验：把 doc_id（如 "04_lora"）拆成词并拼进每个 chunk 的文本，
    让标题关键词在 BM25 里和正文一样可被检索 —— 否则"检索 LoRA 文档"
    这类查询里"文档"这种语料高频词会盖过标题信号（真实评测踩到的坑）。
    """
    chunks: list[Chunk] = []
    for path in sorted(config.CORPUS_DIR.glob("*.md")):
        title_words = path.stem.replace("_", " ").replace("-", " ")
        lines = path.read_text(encoding="utf-8").splitlines()
        buf: list[str] = []
        for line in lines:
            if line.startswith("#") and buf:            # 标题 = 新块边界
                chunks.append(Chunk(path.stem, f"{title_words}\n" + "\n".join(buf).strip()))
                buf = []
            buf.append(line)
        if buf:
            chunks.append(Chunk(path.stem, f"{title_words}\n" + "\n".join(buf).strip()))
    return chunks


@dataclass
class BM25:
    """Okapi BM25：TF 饱和(k1) + 长度惩罚(b) + IDF 加权。纯 Python 无框架依赖。"""
    chunks: list[Chunk]
    k1: float = config.BM25_K1
    b: float = config.BM25_B

    def __post_init__(self) -> None:
        self._tf = [Counter(tokenize(c.text)) for c in self.chunks]
        self._dl = [sum(tf.values()) for tf in self._tf]
        self._avg = sum(self._dl) / max(len(self._dl), 1)
        df: dict[str, int] = {}
        for tf in self._tf:
            for w in tf:
                df[w] = df.get(w, 0) + 1
        n = len(self.chunks)
        self._idf = {w: math.log((n - d + 0.5) / (d + 0.5) + 1) for w, d in df.items()}

    def search(self, query: str, topk: int = config.RETRIEVE_TOPK) -> list[tuple[float, Chunk]]:
        q = tokenize(query)
        scores = []
        for i in range(len(self.chunks)):
            s, tf, dl = 0.0, self._tf[i], self._dl[i]
            for w in q:
                if w in tf and w in self._idf:
                    s += self._idf[w] * tf[w] * (self.k1 + 1) / (
                        tf[w] + self.k1 * (1 - self.b + self.b * dl / self._avg))
            scores.append((s, i))
        scores.sort(key=lambda x: -x[0])
        return [(s, self.chunks[i]) for s, i in scores[:topk] if s > 0]


# ── 4. 各工具实现 ─────────────────────────────────────
_CALC_SCHEMA = {
    "type": "object",
    "properties": {"expression": {"type": "string", "description": "数学表达式，如 '17 * 23 + 5'"}},
    "required": ["expression"],
}
_SEARCH_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string", "description": "检索问题或关键词"}},
    "required": ["query"],
}
_READ_SCHEMA = {
    "type": "object",
    "properties": {"doc_id": {"type": "string", "description": "来自 doc_search 返回的 doc_id"}},
    "required": ["doc_id"],
}
_UNIT_SCHEMA = {
    "type": "object",
    "properties": {
        "value": {"type": ["number", "string"], "description": "待换算的数值（LLM 常传字符串，工具内部会转 float）"},
        "from_unit": {"type": "string", "description": "源单位，如 km / mile / c"},
        "to_unit": {"type": "string", "description": "目标单位"},
    },
    "required": ["value", "from_unit", "to_unit"],
}
_DATETIME_SCHEMA = {"type": "object", "properties": {}, "required": []}


def build_registry() -> ToolRegistry:
    """构建默认工具集。检索索引在进程内只建一次。"""
    bm25 = BM25(load_chunks())
    reg = ToolRegistry()

    reg.register(Tool(
        "calculator", "计算一个数学表达式（支持 + - * / % ** ( ) sqrt abs round min max）",
        {"expression": "字符串，如 '17 * 23 + 5' 或 'sqrt(144) + 2**10'"},
        lambda expression: f"计算结果: {expression} = {safe_calc(expression)}",
        schema=_CALC_SCHEMA,
    ))

    reg.register(Tool(
        "doc_search", "在 24 篇 LLM/多模态技术笔记里检索，返回最相关的片段（含 doc_id）",
        {"query": "字符串，检索问题或关键词"},
        lambda query: _fmt_hits(bm25.search(query)),
        schema=_SEARCH_SCHEMA,
    ))

    reg.register(Tool(
        "read_doc", "按 doc_id 读取某篇笔记的原文（截断到限长）",
        {"doc_id": "字符串，来自 doc_search 返回的 doc_id"},
        lambda doc_id: _read_doc(doc_id),
        schema=_READ_SCHEMA,
    ))

    reg.register(Tool(
        "unit_convert", "单位换算：长度(m/km/mile/ft)、重量(kg/g/lb)、温度(c/f/k)",
        {"value": "数字", "from_unit": "源单位", "to_unit": "目标单位"},
        lambda value, from_unit, to_unit: _unit_convert(float(value), from_unit.lower(), to_unit.lower()),
        schema=_UNIT_SCHEMA,
    ))

    reg.register(Tool(
        "get_datetime", "获取当前的日期和时间",
        {},
        lambda: f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S (%A)')}",
        schema=_DATETIME_SCHEMA,
    ))

    return reg


def _fmt_hits(hits: list[tuple[float, Chunk]]) -> str:
    if not hits:
        return "ERROR: 检索无结果，请换个关键词"
    out = [f"检索到 {len(hits)} 条（按相关度排序）:"]
    for s, c in hits:
        head = c.text.strip().splitlines()[0][:80]
        out.append(f"[{c.doc_id}] (score={s:.2f}) {head}")
    return "\n".join(out)


def _read_doc(doc_id: str) -> str:
    path = config.CORPUS_DIR / f"{doc_id}.md"
    if not path.exists():
        return f"ERROR: 找不到文档 '{doc_id}'，doc_id 必须来自 doc_search 的返回"
    text = path.read_text(encoding="utf-8").strip()
    if len(text) > config.DOC_TRUNC:
        text = text[:config.DOC_TRUNC] + "\n...(已截断)"
    return f"[{doc_id}] 原文如下:\n{text}"


# ── 5. 单位换算 ───────────────────────────────────────
_LEN = {"m": 1.0, "km": 1000.0, "mile": 1609.344, "ft": 0.3048}
_WGT = {"kg": 1.0, "g": 0.001, "lb": 0.45359237}


def _unit_convert(v: float, src: str, dst: str) -> str:
    if src == dst:
        return f"换算结果: {v} {src} = {v} {dst}"
    if src in _LEN and dst in _LEN:
        r = v * _LEN[src] / _LEN[dst]
    elif src in _WGT and dst in _WGT:
        r = v * _WGT[src] / _WGT[dst]
    elif src == "c" and dst == "f":
        r = v * 9 / 5 + 32
    elif src == "f" and dst == "c":
        r = (v - 32) * 5 / 9
    elif src == "c" and dst == "k":
        r = v + 273.15
    elif src == "k" and dst == "c":
        r = v - 273.15
    else:
        return f"ERROR: 不支持的换算 '{src} -> {dst}'，支持: 长度/重量/温度"
    return f"换算结果: {v} {src} = {r:g} {dst}"
