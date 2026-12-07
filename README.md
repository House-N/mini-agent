# MiniAgent

一个可离线复现的轻量 Agent 系统。执行内核自研实现（工具注册表、ReAct 循环、并行工具调用、失败重试、安全计算器），外层用 LangGraph 将隐式循环显式化为可观测、可中断的状态图。决策来源可插拔：确定性规则规划器，或基于原生 function calling 的 LLM 规划器。

## 项目简介

| 层 | 实现 |
|---|---|
| 执行内核 | `Thought → ToolCall(s) → Observation` 循环；四条终止路径（正常完成 / 解析失败 / 连续工具错误 / 步数耗尽） |
| 决策层 | `Planner` 协议解耦决策来源；`LLMPlanner` 支持原生 function calling，API 异常时降级为 JSON prompt；`RulePlanner` 为确定性基线 |
| 工具协议 | 同一份 JSON Schema 同时提供给 function calling 与参数校验层；5 个只读工具：`calculator` / `doc_search` / `read_doc` / `unit_convert` / `get_datetime` |
| 并行调用 | 一次决策可发多个工具，`ThreadPoolExecutor` 并发执行，观测按序回写 history |
| 状态编排 | LangGraph：`plan → act → reflect → finalize`，`InMemorySaver` + `interrupt_before` 支持断点恢复 |
| 安全与可靠性 | 计算器基于 AST 白名单并叠加五道资源上限；工具超时、观测截断、重复调用守卫；ERROR 观测不作为最终答案输出 |
| 可观测性 | ReAct 轨迹 `runs/traces.jsonl`、每步耗时、token 用量、`trace_id` 与 p95 |
| 质量保障 | 29 项算法正确性自测 + 13 项工业契约自测；基线集 16 题 / 挑战集 9 题分组评测 |

工具集限定为只读与纯计算，能力边界由注册表声明（而非写入提示词），因此失败重试与并行执行不会引入副作用。观测统一以字符串返回，工具异常不外抛，循环可据此换路径或终止。

## 工作流程

```mermaid
flowchart TD
    Q["用户问题"] --> P["规划器决策<br/>LLMPlanner / RulePlanner"]
    P --> V["Schema 参数校验"]
    V --> E["工具执行<br/>并行 / 超时 / 观测截断"]
    E --> O["Observation 回写 history"]
    O --> P
    P -->|"finish"| F["终止，输出答案"]
    P -->|"解析失败 / 连续 ERROR / 达到上限"| X["终止，报告失败原因"]
    F --> T["轨迹导出<br/>runs/traces.jsonl"]
    X --> T
```

LangGraph 版本把上述循环拆成显式节点，`attempts` 与 `steps` 分开计数：重试不消耗步数预算，两条路由的首行均为硬上限检查，保证任何路径都能终止。

```mermaid
flowchart LR
    PLAN["plan"] --> ACT["act"]
    ACT -->|"成功"| PLAN
    ACT -->|"失败"| REFLECT["reflect<br/>attempts += 1"]
    REFLECT --> PLAN
    PLAN -->|"finish / 双上限"| FINAL["finalize"]
```

## 快速开始

```bash
pip install -r requirements.txt

# 自测
python tests/test_correctness.py
python tests/test_industrial.py

# 单问（--trace 导出本次 ReAct 轨迹）
python scripts/run_agent.py "计算 17 * 23 + 5 等于多少" --planner rule --trace
python scripts/run_agent.py "1 mile 等于多少 km" --planner rule --trace

# 分组评测：基线集 16 题 + 挑战集 9 题
python scripts/run_eval.py --planner rule
python scripts/run_eval.py --planner llm

# LangGraph 状态机与断点恢复
python scripts/run_graph.py "查一下 KV cache 的笔记，我要看原文具体内容"
python scripts/run_graph.py "计算 17 * 23 + 5 等于多少" --resume
```

接入真实模型：将 `.env.example` 复制为 `.env`，填入 `DEEPSEEK_API_KEY`（可选配置 `DEEPSEEK_MODEL`、`DEEPSEEK_BASE_URL`）。占位 key 会被自动过滤；未配置时规则基线、评测与自测可完整离线运行。

## 评测

| 指标 | 说明 |
|---|---|
| 任务成功率 / 工具选择准确率 | 分别按期望答案与期望工具序列判定 |
| 步数 / 决策轮数 / 错误观测次数 | 行为与可靠性口径 |
| 拒答准确率 | 不可回答与超纲问题的处理 |
| 平均耗时 / p95 / 总 token | 成本口径 |

基线集覆盖计算、换算、时间、检索、多跳、拒答与超纲七类；挑战集覆盖口语改述、安全攻击、跨文档综合与并行调用。报告输出至 `runs/eval_report_*.md`，按规划器区分模式说明与判分口径提醒。判分采用字面匹配，工具选择准确率与任务成功率需分开解读。

## 目录结构

```
miniagent/
├── tools.py            注册表 + JSON Schema 校验 + 5 个工具 + 安全计算器 + BM25
├── policy.py           LLMPlanner（function calling / JSON 降级）/ RulePlanner
├── agent.py            ReAct 内核：并行调用 / 超时 / 重复守卫 / 用量耗时
├── llm.py              DeepSeek 客户端：超时 + 退避重试 + function calling
├── evaluate.py         分组指标 + 延迟分位 + 失败归因 + 报告生成
├── observability.py    JSON 行日志 / trace_id / 计时 / p95
└── config.py           配置加载与全部阈值
graph_app.py            LangGraph 状态机 + checkpointer 断点恢复
eval/                   基线集 16 题 / 挑战集 9 题
scripts/                 run_agent / run_eval / run_graph（含 --resume）
tests/                   冒烟 / 算法正确性 / 工业契约
data/corpus/            笔记语料
```

## 环境

Python 3.10+；依赖见 `requirements.txt`。`.env` 与运行产物不纳入版本控制。
