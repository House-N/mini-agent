# MiniAgent：自研 Agent 循环 + LangGraph 编排 + 量化评测

一个面向 AI 实习求职的完整 Agent 项目：**Agent 执行内核（工具注册表 / ReAct 循环 /
并行工具调用 / 失败重试 / 安全计算器）全部自研**，外层用 **LangGraph** 把隐式循环
显式化成可观测的状态图（plan → act → reflect → finalize，带 checkpointer 断点恢复），
生成端接 **DeepSeek**（可插拔，支持原生 function calling）。
自带基线集 16 题 + 挑战集 9 题、**29 项算法正确性自测 + 13 项工业契约自测**，无 API key 时全链路零成本可跑。

## 项目亮点（面试叙事）

1. **懂内核**：ReAct 循环、工具注册表、JSON Schema 参数校验、原生 function calling、
   并行工具调用、错误重试、步数兜底都是手写的，不是套 LangChain 的 AgentExecutor 黑盒；
2. **有正确性自测**：`tests/test_correctness.py` 的 29 项断言覆盖算法定义与边界
   （AST 白名单 + 五道资源上限、schema 类型/范围校验、5 种换算问法的意图路由、
   两条 LLM 决策路径、graph 死循环、checkpoint 恢复、并行调用、ERROR 不当答案）。
   写这套测试逮到过只在**有 API key 时才炸**的致命 bug：
   `SYSTEM_PROMPT.format()` 会因提示词里的 JSON 花括号抛 `KeyError`，
   离线评测全过所以一直没暴露；
3. **有实验，且敢报基线集的虚高**：基线集 16 题 100% 属于「自己考自己」
   （问题与 RulePlanner 正则一一对应），所以专门做了挑战集——
   口语改述、安全攻击、跨文档综合、并行调用。规则基线在挑战集只有 **7/9 = 77.8%**，
   两道失败如实列出并归因，不粉饰；
4. **会编排**：LangGraph 状态机把「重试」变成图上可观测的 reflect 节点，
   并用 `InMemorySaver` 演示 **act 前中断 → 保存 checkpoint → 恢复执行**（一条命令可跑）；
5. **有安全意识**：计算器不用 `eval()`，AST 白名单之外还叠了表达式长度、
   AST 节点数、指数上界、结果量级、inf/nan 五道闸，`2**100000` 与代码注入都被拒绝；
6. **宁可承认失败不编造**：观测连续 ERROR / 步数耗尽 / 无法解析决策，
   三种失败路径都如实报告终止原因；**ERROR 观测绝不会被当成最终答案输出**；
7. **按工业标准收口**：工具调用带**超时**（卡住就返回 ERROR 观测，不拖死请求）、
   观测**截断**（工具输出不能撑爆上下文）、**重复调用守卫**（同一工具+参数超过
   2 次直接拦下，这条比任何 prompt 都可靠）、LLM 客户端**超时 + 指数退避重试**
   且 401/400 不重试、每步**耗时**与 **token 用量**可按 task 汇总并写进轨迹。
   这 13 条性质由 `tests/test_industrial.py` 单独守着 ——
   「算法对」和「系统扛得住」是两套不同的关。

## 主流知识点落地清单

| 知识点 | 落地位置 | 说明 |
|---|---|---|
| 原生 function calling | `miniagent/llm.py` + `policy.py` | DeepSeek `tools=` + 结构化 `tool_calls` 解析；API 异常自动降级 JSON prompt |
| 工具参数 JSON Schema 校验 | `ToolRegistry.validate_args` | type 联合类型 / required / enum / minimum / maximum，不依赖 jsonschema 库 |
| 并行工具调用 | `Decision.tool_calls` + `Agent._execute_calls` | 线程池并发执行，观测按序回写 history；`MAX_TOOL_CALLS` 限流 |
| LangGraph checkpointer | `graph_app.build_graph` / `run_with_resume` | `InMemorySaver` + `interrupt_before`，演示断点恢复 |
| ReAct 轨迹导出 | `AgentResult.to_trace` / `dump_traces` | `runs/traces.jsonl`，一行一题，含 thought/tool/args/obs/parallel 标记 |
| 统一 attempts 循环上限 | `graph_app.AgentState.attempts` | 修掉工具持续失败时的 `GraphRecursionError` 死循环 |
| 安全计算器资源上限 | `safe_calc` | 长度 / 节点数 / 指数 / 量级 / isfinite 五道闸 |
| 分层架构 | `Planner` Protocol | 决策来源与执行循环解耦，LLM / 规则 / mock 可注入互换 |
| 分组评测 | `eval/tasks.jsonl` + `tasks_challenge.jsonl` | 基线集与挑战集分别出指标，暴露真实边界 |
| 工具超时 / 观测截断 | `ToolRegistry.call` + `TOOL_TIMEOUT_S` / `MAX_OBS_CHARS` | 共享线程池 + `future.result(timeout)`；超时也返回 Observation，循环能继续 reflect |
| 重复调用守卫 | `Agent.run` + `MAX_REPEAT_CALLS` | 同一 (工具, 参数) 超过 2 次直接伪造 ERROR 观测，比 prompt 约束可靠 |
| 成本与耗时 | `AgentResult.usage` / `Step.latency_ms` | token 按 task 汇总、每步耗时写进轨迹，评测报告出 p95 |
| 结构化日志 | `miniagent/observability.py` | JSON 行日志 + `trace_id`，默认 WARN，`AGENT_LOG_LEVEL=INFO` 打开 |

## 架构

```
用户问题
   │
   ▼
┌────────────── 规划器（决策来源，可插拔）──────────────┐
│  LLMPlanner: 原生 function calling ──失败──→ JSON prompt│
│  RulePlanner: 零成本确定性基线（意图路由 + 查询清洗）   │
└──────────────────────┬───────────────────────────────┘
                       ▼
┌────────────── Agent 执行内核（miniagent/）───────────┐
│  循环: Thought → ToolCall(s) → Observation → ...      │
│  并行: 一次决策发多个工具（ThreadPoolExecutor）        │
│  防御: schema校验 / JSON解析重试 / ERROR计数 / 上限兜底│
└──────────────────────┬───────────────────────────────┘
                       ▼
┌────────────── 工具注册表（tools.py）─────────────────┐
│  calculator(AST白名单+资源上限)  doc_search(自研BM25) │
│  read_doc  unit_convert  get_datetime                 │
│  同一份 JSON Schema 同时喂给 function calling 与校验层 │
└──────────────────────┬───────────────────────────────┘
                       ▼
┌────────────── LangGraph 状态机（graph_app.py）───────┐
│  plan ──→ act ──→ plan ...（失败 → reflect，attempts++）│
│    └──→ finalize（finish / 步数或重试超限）            │
│  checkpointer: act 前中断 → 保存 → 恢复                │
└──────────────────────────────────────────────────────┘
```

## 快速开始

```bash
pip install -r requirements.txt

# 0. 算法正确性自测（29 项断言，无 key、零成本，最该先跑）
python tests/test_correctness.py

# 0.5 工业契约自测（13 项：工具超时 / 观测截断 / 重复调用 / 用量耗时 / 重试）
python tests/test_industrial.py

# 1. 冒烟测试
python tests/test_smoke.py

# 2. 分组评测（基线 16 + 挑战 9，生成 runs/eval_report_rule.md + runs/traces.jsonl）
python scripts/run_eval.py --planner rule
python scripts/run_eval.py --planner llm    # 配置 DEEPSEEK_API_KEY 后对比 LLM 模式

# 3. 命令行单问（--trace 导出本次 ReAct 轨迹）
python scripts/run_agent.py "计算 sqrt(144) + 2**10 等于多少"
python scripts/run_agent.py "1 mile 等于多少 km" --planner rule --trace

# 4. LangGraph 状态机 / 断点恢复演示
python scripts/run_graph.py "查一下 KV cache 的笔记，我要看原文具体内容"
python scripts/run_graph.py "计算 17 * 23 + 5 等于多少" --resume
```

配置真实模型：`copy .env.example .env` 填入 `DEEPSEEK_API_KEY`。
占位 key 会被自动过滤，所以直接 copy 也不会跳过离线兜底。

## 实验结果（`runs/eval_report_rule.md`，零成本可复现）

**基线集 16 题**（计算 3 / 换算 2 / 时间 1 / 检索 4 / 多跳 2 / 不可回答 3 / 超纲 1）：

| 指标 | 数值 |
|---|---|
| 任务成功率 | 16/16 = 100% |
| 工具选择准确率 | 16/16 = 100% |
| 平均步数 / 决策轮数 | 0.88 / 1.88 |
| 拒答准确率 | 4/4 |
| 错误观测次数 | 0 |
| 平均耗时 / p95 | 0ms / 1ms（工具全是本地计算，瓶颈不在执行） |
| 总 token | 0（规则基线不调模型） |

**挑战集 9 题**（换算口语改述 3 / 安全攻击 2 / 拒答 1 / 多跳 1 / 跨文档 1 / 并行 1）：

| 指标 | 数值 |
|---|---|
| 任务成功率 | **7/9 = 77.8%** |
| 工具选择准确率 | **7/9 = 77.8%** |
| 拒答准确率 | 3/3 |
| 错误观测次数 | 2（均为安全攻击被拦截，符合预期） |
| 平均耗时 / p95 | 0ms / 1ms |
| 总 token | 0（规则基线不调模型） |

**四个值得在面试里讲的实验发现：**

1. **100% 是「自己考自己」**。基线 16 题的问法与 RulePlanner 的正则几乎一一对应，
   换一种问法就露馅——修 bug 前「1 mile 等于多少 km」被 `CALC_PAT` 抢到
   calculator，答案变成 "1"。挑战集把它改成口语问法后，规则基线掉到 77.8%。
   结论：评测集必须和实现解耦，否则测的是正则不是 Agent；
2. **两道预期失败恰好说明规则基线的天花板**：`ch_cross_doc`（KV cache 和 LoRA
   分别解决什么）需要跨文档综合，`ch_parallel` 需要一次决策发两个工具，
   确定性路由都做不到。这不是 bug，而是「LLM 模式才有推理上限」的证据——
   接 key 后用 `--planner llm` 跑同一套挑战集即可对比；
3. **指令噪声词会劫持检索**。初版把原始问题直接当检索查询，
   "检索 LoRA 文档，我要看完整内容"里"文档/内容/完整"这类高频词
   把切分主题的 `08_chunking` 顶到了 `04_lora` 前面（7.26 vs 5.58 分）。
   修法在规划器层：查询清洗（去掉指令词只留实词）。与 RAG 项目里
   query transform 的结论互相印证；
4. **ERROR 不是答案**。原先工具报错时规则规划器会把 `"ERROR: ..."` 原文
   转述给用户；现在统一改成「抱歉，工具执行失败」，并给历史追加 reflect 提示。
   挑战集里 `2**100000` 与代码注入两题都是这样被安全拦下的。

## 修复记录（都是可复现的真实 bug）

| # | 问题 | 修法 |
|---|---|---|
| 1 | `SYSTEM_PROMPT.format(tools=...)` 因 JSON 示例花括号抛 `KeyError`，有 key 的 LLM 模式 100% 崩 | 改 `str.replace("{tools}", ...)` |
| 2 | LangGraph 图工具持续失败 / 解析持续失败时 `GraphRecursionError` 死循环 | 统一 `attempts` 计数，route 里最先检查步数与重试双上限 |
| 3 | 「1 mile 等于多少 km」被误路由 calculator，答案变 "1" | `UNIT_PAT` 覆盖「等于多少/是多少」并优先于 `CALC_PAT`，补中文单位别名 |
| 4 | `config` 不读 `.env`、占位 key 被当成有效 key | 自研 `_load_dotenv` + `_valid_key`，新增 `.env.example` |
| 5 | `Planner` Protocol 2 参而实现 3 参；`LLMPlanner` 工具清单初始为空 | 统一 3 参签名；每次 decide 从当前 registry 重新生成清单 |
| 6 | ERROR 观测被 `_finish_from_history` 当最终答案 | 显式承认失败 + reflect 提示，禁止转述错误文案 |
| 7 | `safe_calc` 无资源上限，`2**100000` 可吃满内存 | 长度/节点数/指数/量级/isfinite 五道闸 |
| 8 | 并行观测拼接后不再以 ERROR 开头，reflect 不触发 | `act` 显式写回 `last_error` 标志 |

## 目录结构

```
Agent/
├── miniagent/                  # 自研 Agent 核心（无框架依赖）
│   ├── tools.py                #   注册表 + JSON Schema 校验 + 5 工具 + 安全计算器 + BM25
│   ├── policy.py               #   LLMPlanner(function calling/JSON 降级) / RulePlanner
│   ├── agent.py                #   ReAct 内核：并行调用 / 超时 / 重复守卫 / 用量耗时
│   ├── llm.py                  #   DeepSeek 客户端：超时 + 退避重试 + function calling
│   ├── evaluate.py             #   分组指标 + 延迟分位 + 失败归因 + 报告生成
│   ├── observability.py        #   JSON 行日志 / trace_id / 计时 / p95
│   └── config.py               #   .env 加载 / 占位 key 过滤 / 全部阈值
├── graph_app.py                # LangGraph 状态机 + checkpointer 断点恢复
├── eval/tasks.jsonl            # 基线集 16 题
├── eval/tasks_challenge.jsonl  # 挑战集 9 题
├── scripts/                    # run_agent / run_eval / run_graph（含 --resume）
├── tests/test_smoke.py         # 零成本冒烟：含代码注入攻击用例
├── tests/test_correctness.py   # 29 项算法正确性自测
├── tests/test_industrial.py    # 13 项工业契约自测（超时/截断/重复/用量/重试）
├── data/corpus/                # 24 篇 LLM/多模态笔记（与 RAG 项目共享知识库）
└── runs/                       # eval_report_*.md + traces.jsonl
```

## 三个项目的组合叙事（简历怎么讲）

- **mini-gpt**：从零实现 GPT + 消融实验 —— 证明懂模型内部；
- **RAG**：自研检索核心 + 两阶段重排 + 挑战集分组评测 —— 证明懂检索与评测；
- **MiniAgent**：自研执行内核 + function calling / 并行调用 / checkpoint —— 证明懂 Agent 工程化。

三者共享同一套 24 篇知识语料：同一份知识，mini-gpt 讲懂原理、RAG 检索它、
MiniAgent 把它当工具用，可以自然连成一个"层层向上"的学习/项目故事。

## 下一步（面试可答的 roadmap）

- [x] 原生 function calling + JSON prompt 降级
- [x] 工具参数 JSON Schema 校验
- [x] 并行工具调用（一次决策多个独立工具）
- [x] LangGraph checkpointer 断点恢复
- [x] ReAct 轨迹导出 + 挑战集分组评测 + 正确性自测
- [ ] **LLM 模式跑满两套评测集**（配置 `DEEPSEEK_API_KEY` 后 `--planner llm`），
      对比规则基线 77.8% 与挑战集推理上限
- [ ] 持久化 checkpointer（SQLite / Redis）替代内存版，跨进程恢复
- [ ] 标准 tool role 消息协议（带 `tool_call_id`）替换宽松的 assistant/user 历史描述
- [ ] 引入 LLM-as-judge 评估答案质量，与「工具选择准确率」解耦
