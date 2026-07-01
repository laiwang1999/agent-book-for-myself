# 第 50 章 Agent Evals：评估 Agent 的执行轨迹质量

## 导读

这一章对应 LangChain 官方文档中的 Agent Evals 页面。前两章分别讲了 Unit testing 和 Integration testing：前者用 fake model 测试确定性逻辑，后者用真实模型和外部服务验证组件协作。本章进入第三层：Evals，也就是评估 Agent 的整体行为质量，尤其是它的 execution trajectory。

Agent 的正确性不只体现在最终回答。它是否调用了正确工具，工具调用顺序是否合理，是否调用了不该调用的工具，是否在需要时检索、在高风险动作前确认，这些都属于 trajectory。AgentEvals 提供两类预置评估器：deterministic trajectory match 和 LLM-as-judge。前者适合你已经知道期望轨迹的场景，后者适合开放任务和语义质量评估。

本章会把 Evals 放进完整测试体系里：unit tests 验证代码机制，integration tests 验证真实组件能协作，evals 则回答“这个 Agent 的行为是否符合我们定义的质量标准”。

## 50.1 本章要解决的问题

Integration tests 常常只能回答“Agent 是否调用了某个工具”“最终是否返回了消息”。但生产 Agent 的质量要求通常更细：

- 是否先查 policy，再执行授权动作；
- 是否至少调用了必要的检索工具；
- 是否没有超出允许工具范围；
- 多个独立工具是否都被调用，顺序是否重要；
- 最终回答是否建立在工具结果上；
- 整条执行路径是否合理；
- 修改 prompt、tools 或 model 后，行为是否退化。

这些问题很难靠简单 assert 覆盖。Evals 的作用是把 Agent 行为放到一组 reference 或 rubric 下评分，并把结果长期记录下来，便于比较不同版本。

官方文档给出的 evaluator 形式很简单：它接收 agent outputs，以及可选的 reference outputs，返回一个带 key 和 score 的结果。

```python
def evaluator(*, outputs: dict, reference_outputs: dict):
    output_messages = outputs["messages"]
    reference_messages = reference_outputs["messages"]
    score = compare_messages(output_messages, reference_messages)
    return {"key": "evaluator_score", "score": score}
```

这说明 eval 的本质是“把实际行为与标准进行比较”。标准可以是确定的参考轨迹，也可以是一段由 LLM judge 使用的评分规则。

## 50.2 AgentEvals 的两种评估方法

AgentEvals 提供两类核心 evaluator。

| 方法 | 适合场景 | 成本与稳定性 |
| --- | --- | --- |
| Trajectory match | 已知期望工具调用和消息结构 | 快、确定、无需额外 LLM 成本 |
| LLM-as-judge | 评估整体质量、推理路径或开放任务 | 灵活，但需要 judge 模型，有成本和评审偏差 |

这两种方法解决的问题不同。Trajectory match 适合明确规则，例如“必须调用 `get_weather`”“不能多调用工具”“这两个工具都要调用但顺序无所谓”。LLM-as-judge 适合无法用固定轨迹表达的质量判断，例如“这个 Agent 的路径是否足够准确”“是否合理使用了工具”“最终回答是否忠实于上下文”。

工程上，优先用确定性 evaluator 覆盖明确要求，再用 LLM judge 评估语义质量。不要把所有评估都交给 LLM judge；能精确判断的行为，用程序判断更便宜、更稳定。

## 50.3 安装 AgentEvals

使用 AgentEvals 需要安装 `agentevals` 包：

```bash
pip install agentevals
```

也可以直接 clone AgentEvals repository。对于大多数应用，直接安装包即可。

安装后，可以从两个模块导入评估器：

```python
from agentevals.trajectory.match import create_trajectory_match_evaluator
from agentevals.trajectory.llm import create_trajectory_llm_as_judge
```

如果使用 LLM-as-judge，还需要对应 judge model 的 API key。Trajectory match 本身不需要额外模型调用。

## 50.4 Trajectory Match：确定性比较执行轨迹

`create_trajectory_match_evaluator` 用于把实际 trajectory 与 reference trajectory 进行确定性比较。官方文档列出四种匹配模式：`strict`、`unordered`、`subset`、`superset`。

| 模式 | 含义 | 适合场景 |
| --- | --- | --- |
| `strict` | 消息结构和工具调用顺序必须完全一致，消息内容可不同 | 强制特定步骤，例如先查 policy 再授权 |
| `unordered` | 消息结构和工具调用一致，但工具调用顺序可以不同 | 多源检索或多工具并行，顺序不重要 |
| `subset` | Agent 只能调用 reference 中列出的工具，不能多调用 | 限制工具使用范围，防止越权 |
| `superset` | Agent 至少调用 reference 中的工具，可以额外调用 | 验证最低必要动作已经发生 |

这四种模式对应不同安全和质量要求。选择错误会让 eval 要么过严，要么过松。

例如，一个审批 Agent 必须先调用 `lookup_policy`，再调用 `authorize_action`，这适合 `strict`。一个城市信息 Agent 需要同时查天气和活动，但顺序无所谓，这适合 `unordered`。一个高风险工具集需要确保 Agent 没有调用额外工具，这适合 `subset`。一个研究 Agent 至少要检索文档，但可以额外查新闻，这适合 `superset`。

## 50.5 Strict Match：强制轨迹顺序

`strict` 模式要求实际 trajectory 与 reference trajectory 在消息结构和工具调用顺序上匹配。消息自然语言内容可以不同，但工具调用结构必须一致。

它适合流程顺序不可随意变化的场景。例如：

- 先做权限检查，再执行动作；
- 先检索文档，再生成答案；
- 先读取 schema，再生成 SQL；
- 先请求人工审批，再调用高风险工具。

官方示例中，一个天气 Agent 的参考轨迹包含：

1. `HumanMessage`：用户询问天气；
2. `AIMessage`：模型调用 `get_weather`；
3. `ToolMessage`：工具返回天气；
4. `AIMessage`：模型生成最终回答。

`strict` 会检查这些步骤是否按顺序出现。它适合把关键业务流程锁住，但不适合顺序本来就可以变化的多工具任务。

## 50.6 Unordered Match：工具调用顺序无关时使用

`unordered` 模式允许相同工具调用以任意顺序出现。它适合多个工具彼此独立、执行顺序不影响语义的场景。

例如用户问“今天 SF 有什么活动，天气如何？” Agent 可以先查 `get_weather` 再查 `get_events`，也可以反过来。只要两个工具都调用了，顺序就不重要。

这种模式在多源 retrieval、并行 fan-out、Router 结果验证中很常见。它减少了不必要的测试脆弱性：我们关心是否检索了必要来源，而不是工具调用的自然顺序。

## 50.7 Subset 与 Superset：控制工具使用范围

`subset` 和 `superset` 用于 partial trajectories。

`subset` 表示 Agent 调用的工具不能超出 reference。它适合限制范围，例如：

- 一个只读 Agent 不应调用写入工具；
- 一个 billing Agent 不应调用 support escalation；
- 一个普通用户流程不应调用 admin tool。

`superset` 表示 Agent 至少调用 reference 中的工具，但允许额外调用。它适合验证最低动作，例如：

- 研究任务至少要调用 `search_docs`；
- RAG 任务至少要调用 retriever；
- 旅行规划至少要查天气和交通，但可以额外查酒店。

二者的区别是安全策略不同。`subset` 更保守，防止越界；`superset` 更宽松，保证必要步骤发生。

## 50.8 Tool arguments 的匹配

默认情况下，Trajectory match 会认为同名工具且参数相同的 tool call 才相等。官方文档提到，可以通过 `tool_args_match_mode` 和 `tool_args_match_overrides` 自定义工具参数相等规则。

这在真实 Agent 中很重要。比如城市参数可能出现：

- `"San Francisco"`
- `"SF"`
- `"san francisco, ca"`

如果任务语义允许这些都表示同一个城市，严格参数相等可能过于脆弱。相反，对于付款金额、数据库表名、用户 ID 等高风险参数，应该严格匹配，不应模糊处理。

可以按风险选择参数匹配策略：

| 参数类型 | 推荐匹配方式 |
| --- | --- |
| 城市、自然语言 query | 可适当放宽或自定义 |
| 用户 ID、订单 ID | 精确匹配 |
| 金额、权限、SQL | 精确匹配 |
| 检索 query | 可结合语义评估 |

## 50.9 LLM-as-judge：用模型评估轨迹质量

`create_trajectory_llm_as_judge` 用于让 LLM 评估 Agent 的执行路径。它不一定需要 reference trajectory，但如果有 reference，也可以一起提供。

最小使用方式：

```python
from agentevals.trajectory.llm import (
    create_trajectory_llm_as_judge,
    TRAJECTORY_ACCURACY_PROMPT,
)

evaluator = create_trajectory_llm_as_judge(
    model="openai:o3-mini",
    prompt=TRAJECTORY_ACCURACY_PROMPT,
)

evaluation = evaluator(outputs=result["messages"])
```

如果有 reference trajectory，可以使用 `TRAJECTORY_ACCURACY_PROMPT_WITH_REFERENCE`。

LLM-as-judge 的优势是灵活。它可以评估“轨迹是否合理”“是否使用了足够信息”“是否存在多余动作”“最终回答是否与工具结果一致”等难以写成固定规则的问题。

它的代价是成本和不确定性。Judge model 本身也可能误判。因此，LLM judge 应使用清晰 prompt、明确 rubric，并对重要任务做人工抽样复核。

## 50.10 什么时候用 reference trajectory

Reference trajectory 是你期望 Agent 产生的消息和工具调用序列。

适合提供 reference 的场景：

- 你知道正确工具集合；
- 你知道必要顺序；
- 你想做回归测试；
- 你希望比较实际轨迹与标准答案；
- 你要评估关键业务流程是否被遵守。

不适合强 reference 的场景：

- 任务开放性强，多个路径都合理；
- 工具选择依赖实时数据；
- Agent 可以用多种等价方式完成任务；
- 你只关心最终质量而非具体路径。

没有 reference 时，可以让 LLM judge 根据 rubric 评估。对于关键安全路径，最好仍然结合 deterministic checks，例如禁止工具、必要工具和参数边界。

## 50.11 Async support：异步 Agent 也能评估

AgentEvals 支持 Python asyncio。异步版本的函数命名是在 `create_` 后加入 `async`。

例如：

```python
from agentevals.trajectory.llm import (
    create_async_trajectory_llm_as_judge,
    TRAJECTORY_ACCURACY_PROMPT,
)
from agentevals.trajectory.match import create_async_trajectory_match_evaluator

async_judge = create_async_trajectory_llm_as_judge(
    model="openai:o3-mini",
    prompt=TRAJECTORY_ACCURACY_PROMPT,
)

async_evaluator = create_async_trajectory_match_evaluator(
    trajectory_match_mode="strict",
)
```

异步评估适合异步 Agent、并发评估和大规模 eval suite。它可以与 `agent.ainvoke(...)` 配合，避免在异步代码中阻塞事件循环。

## 50.12 在 LangSmith 中运行 Evals

本地 pytest 可以运行 evals，但如果要长期跟踪实验结果，官方文档建议把评估结果记录到 LangSmith。

首先设置环境变量：

```bash
export LANGSMITH_API_KEY="your_langsmith_api_key"
export LANGSMITH_TRACING="true"
```

LangSmith 支持两种主要方式：

| 方式 | 适合场景 |
| --- | --- |
| pytest integration | 把评估嵌入现有测试流程 |
| `evaluate` function | 基于 LangSmith dataset 批量评估 |

pytest integration 适合少量测试用例和 CI。`evaluate` function 更适合系统化评估数据集、比较 experiments、跟踪长期趋势。

## 50.13 Pytest integration：把评估结果写入 LangSmith

使用 pytest integration 时，可以通过 `langsmith.testing` 记录 inputs、outputs 和 reference outputs。

核心结构是：

```python
from langsmith import testing as t

t.log_inputs({})
t.log_outputs({"messages": result["messages"]})
t.log_reference_outputs({"messages": reference_trajectory})
```

然后运行：

```bash
pytest test_trajectory.py --langsmith-output
```

这种方式适合把现有 pytest 流程升级为可追踪评估。团队可以在 LangSmith 中查看每次测试的轨迹、评分和失败原因。

## 50.14 evaluate function：用数据集批量评估

如果已经有 LangSmith dataset，可以使用 `client.evaluate(...)` 批量运行。

官方文档要求 dataset 至少有两个字段：

| 字段 | 含义 |
| --- | --- |
| `input` | 调用 Agent 的输入，通常是 `{"messages": [...]}` |
| `output` | 期望输出或参考消息历史，trajectory evaluation 可只保留 assistant messages |

运行方式大致是：

```python
from langsmith import Client

client = Client()

def run_agent(inputs):
    return agent.invoke(inputs)["messages"]

experiment_results = client.evaluate(
    run_agent,
    data="your_dataset_name",
    evaluators=[trajectory_evaluator],
)
```

这种方式适合版本比较。例如你修改了 prompt、换了模型或调整了工具描述，可以在同一数据集上跑评估，比较新旧实验分数和失败样本。

## 50.15 Evals 数据集应该包含什么

高质量 eval 依赖高质量数据集。一个好的 Agent eval case 不只是用户输入，还应包含参考轨迹或评分标准。

建议字段：

| 字段 | 作用 |
| --- | --- |
| input messages | 用户输入或多轮上下文 |
| reference messages | 期望消息历史或关键 assistant/tool messages |
| required tools | 必须调用的工具 |
| forbidden tools | 不允许调用的工具 |
| expected arguments | 关键工具参数 |
| rubric | LLM judge 的评分标准 |
| tags | 任务类型，例如 RAG、memory、handoff、safety |
| difficulty | 简单、边界、困难或回归样本 |

数据集应来自真实失败样本、关键业务路径和边界场景。不要只评估 happy path。Evals 的价值在于长期捕捉回归，所以每次修复重要问题，都应把对应案例加入评估集。

## 50.16 实现检查表

设计 Agent Evals 时，可以按下面顺序检查。

| 检查项 | 推荐判断 |
| --- | --- |
| 是否安装 AgentEvals | `pip install agentevals` |
| 评估对象是什么 | 最终回答、工具轨迹、消息结构还是整体质量 |
| 能否确定性判断 | 能用 trajectory match 就不要先用 LLM judge |
| 选择哪种 match mode | `strict`、`unordered`、`subset`、`superset` 按需求选择 |
| 工具参数是否严格 | 高风险参数严格匹配，低风险自然语言参数可自定义 |
| 是否需要 LLM judge | 开放任务、语义质量、复杂推理才使用 |
| Judge prompt 是否清晰 | 明确评分标准，避免含糊要求 |
| 是否支持 async | 异步 Agent 使用 async evaluator |
| 是否接入 LangSmith | 需要长期跟踪和实验比较时接入 |
| 数据集是否真实 | 覆盖关键路径、失败样本和边界场景 |
| 是否结合测试分层 | Evals 补充 unit/integration，不替代它们 |

Evals 的目标不是让所有测试都变成模型评分，而是为 Agent 的非确定性行为建立可持续的质量度量。

## 本章小结

Agent Evals 用于评估 Agent 的 execution trajectory 和整体行为质量。与 integration tests 只验证基本正确性不同，evals 会根据 reference trajectory 或 rubric 给行为评分，用于发现 prompt、tool 或 model 修改带来的回归。

本章最重要的判断有三点。第一，Trajectory match 是快速、确定、无额外 LLM 成本的评估方式，适合已知期望工具调用的场景；`strict`、`unordered`、`subset`、`superset` 分别表达不同约束。第二，LLM-as-judge 适合开放性质量评估，但需要清晰 rubric，并接受一定成本和评审不确定性。第三，LangSmith 可以把 evals 变成长期实验跟踪体系，通过 pytest integration 或 `evaluate` function 记录结果、比较版本、分析失败样本。

读完这一章后，读者应该能为 LangChain Agent 建立轨迹评估体系：知道什么时候用确定性匹配，什么时候用 LLM judge，如何组织 reference trajectory，如何异步评估，以及如何把评估结果接入 LangSmith 做长期质量跟踪。

## 参考资料

- LangChain Docs: Agent Evals  
  https://docs.langchain.com/oss/python/langchain/test/evals
- AgentEvals repository  
  https://github.com/langchain-ai/agentevals
- LangChain Docs: Test  
  https://docs.langchain.com/oss/python/langchain/test
- LangChain Docs: Integration testing  
  https://docs.langchain.com/oss/python/langchain/test/integration-testing
- LangSmith Evaluation Docs  
  https://docs.smith.langchain.com/evaluation
- LangSmith Dataset Docs  
  https://docs.smith.langchain.com/evaluation/how_to_guides/manage_datasets
