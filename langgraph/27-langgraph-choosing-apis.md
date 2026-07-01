# 第 27 章 Choosing APIs：在 Graph API 与 Functional API 之间做工程选择

## 导读

这一章对应 LangGraph 官方文档中的 Choosing between Graph and Functional APIs 页面。前面章节主要围绕 Graph API 展开：节点、边、状态、持久化、中断、时间旅行、前端渲染和部署。但 LangGraph 不只有一种写法。它还提供 Functional API，让开发者用更接近普通 Python 控制流的方式构建可持久化、可中断、可流式运行的 workflow。

Graph API 和 Functional API 共用同一个底层 LangGraph runtime，也都可以使用 persistence、streaming、human-in-the-loop 和 memory。区别不在“哪个更高级”，而在编程范式：Graph API 把 workflow 显式建成图；Functional API 把 LangGraph 能力嵌入过程式函数。选错 API 不一定导致功能不能实现，但会影响可维护性、可视化、团队协作、测试和迁移成本。

## 27.1 本章要解决的问题

开发者在开始一个 LangGraph 项目时常会问：

- 应该直接写 `StateGraph`，还是用 `@entrypoint` 和 `@task`？
- 现有 Python 函数要不要重构成 graph nodes？
- 简单线性流程用 Graph API 会不会过度设计？
- 多分支、多并行、多团队协作时 Functional API 是否会变难维护？
- 两种 API 能否混用？
- 后续复杂度变化时能否迁移？

本章给出一个工程判断框架：不是看偏好，而是看 workflow 的结构、状态共享方式、可视化需求、演进路径和团队协作方式。

## 27.2 快速决策表

官方文档给出的快速判断可以整理为：

| 如果你需要 | 优先选择 |
| --- | --- |
| 复杂 workflow 可视化，便于调试和文档化 | Graph API |
| 多个节点共享显式 state | Graph API |
| 多个条件分支和决策点 | Graph API |
| 并行路径之后再合并 | Graph API |
| 团队需要通过图结构理解系统 | Graph API |
| 对现有过程式代码做最小改造 | Functional API |
| 使用标准 Python `if/else`、循环、函数调用 | Functional API |
| 状态主要局限在函数作用域 | Functional API |
| 快速原型，减少样板代码 | Functional API |
| 线性 workflow，只带简单分支 | Functional API |

这个表已经足够处理大多数初始选择。更复杂的项目可以混用两者。

## 27.3 两种 API 的共同底层

Graph API 和 Functional API 的差异不在 runtime 能力。官方文档明确说明，两者共享同一个 underlying runtime。

这意味着两者都能使用：

- Persistence。
- Streaming。
- Human-in-the-loop。
- Memory。
- Checkpoint。
- LangSmith trace。

差异在于你如何表达 workflow：

| API | 表达方式 |
| --- | --- |
| Graph API | 声明 nodes、edges 和 shared state。 |
| Functional API | 写 `@entrypoint` 函数，用 `@task` 包裹可 checkpoint 的工作。 |

因此，选择 API 的本质是选择“结构显式”还是“控制流自然”。

## 27.4 Graph API 的基本特点

Graph API 使用 declarative approach。你定义：

- State schema。
- Nodes。
- Edges。
- Conditional edges。
- Start / End。

示意：

```python
from typing import TypedDict
from langgraph.graph import StateGraph

class AgentState(TypedDict):
    messages: list
    current_tool: str
    retry_count: int

workflow = StateGraph(AgentState)
workflow.add_node("call_llm", call_llm_node)
workflow.add_node("process_search", search_node)
workflow.add_conditional_edges("call_llm", should_continue)
```

它适合把 workflow 当作“可视化状态机”来建模。每个节点承担明确职责，状态通过 shared state 在节点之间传递，条件分支通过 edge 表达。

## 27.5 适合 Graph API 的场景一：复杂决策树

当 workflow 有多个决策点，并且分支依赖不同状态条件时，Graph API 更清楚。

例如：

```python
def should_continue(state):
    if state["retry_count"] > 3:
        return "end"
    elif state["current_tool"] == "search":
        return "process_search"
    else:
        return "call_llm"
```

在 Graph API 中，这个决策函数连接到 conditional edges。读者可以从 graph 结构中看到哪些路径存在，而不是在长函数里追踪嵌套 `if`。

适合：

- 多轮工具调用 Agent。
- 审批流。
- 错误重试流程。
- 多策略 fallback。
- 业务规则复杂的 decision workflow。

## 27.6 适合 Graph API 的场景二：共享 State 管理

Graph API 要求显式定义 state schema。这在简单场景中是样板代码，但在复杂系统中是优势。

例如：

```python
class WorkflowState(TypedDict):
    user_input: str
    search_results: list
    generated_response: str
    validation_status: str
```

不同节点可以读写同一个 state：

- `search_node` 写入 `search_results`。
- `generation_node` 读取 `user_input` 和 `search_results`。
- `validation_node` 读取 `generated_response` 并写入 `validation_status`。

这种显式 state 让数据流更容易审查、测试和前端展示。第 24 章 Frontend Overview 中提到，state keys 还会成为 UI 布局依据。

## 27.7 适合 Graph API 的场景三：并行处理与汇合

当多个任务可以并行执行，并在后续节点合并结果时，Graph API 更自然。

示例结构：

```python
workflow.add_node("fetch_news", fetch_news)
workflow.add_node("fetch_weather", fetch_weather)
workflow.add_node("fetch_stocks", fetch_stocks)
workflow.add_node("combine_data", combine_all_data)

workflow.add_edge(START, "fetch_news")
workflow.add_edge(START, "fetch_weather")
workflow.add_edge(START, "fetch_stocks")

workflow.add_edge("fetch_news", "combine_data")
workflow.add_edge("fetch_weather", "combine_data")
workflow.add_edge("fetch_stocks", "combine_data")
```

这种图结构直观表达：

1. 三个 fetch 节点并行运行。
2. `combine_data` 等待它们都完成。
3. 合并后的结果进入后续流程。

如果用普通函数写并行和同步，很容易把运行时控制、错误处理和结果合并混在一起。

## 27.8 适合 Graph API 的场景四：团队协作和文档化

Graph API 的可视化结构对团队很有价值。

例如：

```python
workflow.add_node("data_ingestion", data_team_function)
workflow.add_node("ml_processing", ml_team_function)
workflow.add_node("business_logic", product_team_function)
workflow.add_node("output_formatting", frontend_team_function)
```

每个团队可以负责一个节点或一组节点。系统设计讨论时，graph 本身就是文档：谁负责什么、数据如何流动、错误在哪里处理、哪些路径需要人工介入。

这类场景中，即使 Functional API 能实现功能，也可能让系统结构隐藏在过程式代码里，增加沟通成本。

## 27.9 Functional API 的基本特点

Functional API 使用 imperative approach。它把 LangGraph 的能力嵌入普通函数：

- `@entrypoint` 定义 workflow 入口。
- `@task` 定义可 checkpoint 的任务。
- 普通 Python `if/else`、循环和函数调用表达控制流。

示意：

```python
from langgraph.func import entrypoint, task

@task
def process_user_input(user_input: str) -> dict:
    return {"processed": user_input.lower().strip()}

@entrypoint(checkpointer=checkpointer)
def workflow(user_input: str) -> str:
    processed = process_user_input(user_input).result()

    if "urgent" in processed["processed"]:
        response = handle_urgent_request(processed).result()
    else:
        response = handle_normal_request(processed).result()

    return response
```

这更像普通 Python 程序，只是在关键任务上加了 LangGraph 的 checkpoint 能力。

## 27.10 适合 Functional API 的场景一：已有过程式代码

如果你已经有一套过程式代码，只想加入 LangGraph 的持久化、streaming 或 human-in-the-loop，Functional API 的改造成本更低。

你可以把原有函数标记为 `@task`，再用 `@entrypoint` 包住 workflow。相比重新设计 state schema、拆 nodes、画 edges，这种方式更适合渐进引入。

适合：

- 已有批处理脚本。
- 已有文档处理 pipeline。
- 简单 agent 原型。
- 想快速接入 checkpoint 的函数链。

这里的关键是“最小改造”。如果流程本身已经复杂到难以读懂，继续堆 Functional API 可能只是延迟重构。

## 27.11 适合 Functional API 的场景二：线性流程和简单分支

官方文档给出 essay workflow 示例：

```python
@entrypoint(checkpointer=checkpointer)
def essay_workflow(topic: str) -> dict:
    outline = create_outline(topic).result()

    if len(outline["points"]) < 3:
        outline = expand_outline(outline).result()

    draft = write_draft(outline).result()

    feedback = interrupt({"draft": draft, "action": "Please review"})
    if feedback == "approve":
        final_essay = draft
    else:
        final_essay = revise_essay(draft, feedback).result()

    return {"essay": final_essay}
```

这个流程很自然：

1. 生成 outline。
2. 如果 outline 太短，就扩展。
3. 生成 draft。
4. 让人类 review。
5. 批准则结束，否则修改。

用 Graph API 也可以写，但可能显得啰嗦。对于线性流程，Functional API 更贴近开发者思维。

## 27.12 适合 Functional API 的场景三：快速原型

如果目标是快速验证想法，Functional API 可以减少样板代码：

```python
@entrypoint(checkpointer=checkpointer)
def quick_prototype(data: dict) -> dict:
    step1_result = process_step1(data).result()
    step2_result = process_step2(step1_result).result()
    return {"final_result": step2_result}
```

此时你不必先设计完整 state schema 和 graph topology。原型阶段的目标是验证：

- 输入输出是否合理。
- LLM 或工具组合是否有效。
- 是否需要 checkpoint 或 interrupt。
- 整体流程是否值得继续投入。

但如果原型成功并开始扩展，就要重新评估是否应迁移到 Graph API。

## 27.13 适合 Functional API 的场景四：函数作用域状态

有些任务的 state 天然局限在函数内部，不需要被多个节点共享。

例如文档分析：

```python
@task
def analyze_document(document: str) -> dict:
    sections = extract_sections(document)
    summaries = [summarize(section) for section in sections]
    key_points = extract_key_points(summaries)
    return {
        "sections": len(sections),
        "summaries": summaries,
        "key_points": key_points,
    }
```

这里的 `sections`、`summaries`、`key_points` 只在函数内部形成局部数据流。把它们拆成 graph state keys 未必带来收益。

当状态没有跨多个组件协调需求时，Functional API 更简洁。

## 27.14 两种 API 可以组合使用

官方文档强调：Graph API 和 Functional API 可以在同一个应用中组合。

典型模式是：

- 用 Graph API 做复杂 orchestration。
- 用 Functional API 做局部数据处理。

示意：

```python
coordination_graph = StateGraph(CoordinationState)
coordination_graph.add_node("orchestrator", orchestrator_node)
coordination_graph.add_node("agent_a", agent_a_node)
coordination_graph.add_node("agent_b", agent_b_node)

@entrypoint()
def data_processor(raw_data: dict) -> dict:
    cleaned = clean_data(raw_data).result()
    transformed = transform_data(cleaned).result()
    return transformed

def orchestrator_node(state):
    processed_data = data_processor.invoke(state["raw_data"])
    return {"processed_data": processed_data}
```

这样，外层 graph 负责 multi-agent coordination，内层 functional workflow 负责简单数据处理。不要把选择理解为二选一；更好的架构经常是分层组合。

## 27.15 从 Functional API 迁移到 Graph API

当 Functional workflow 逐渐长出复杂分支时，就应该考虑迁移到 Graph API。

迁移信号包括：

- `@entrypoint` 函数中嵌套多层 `if/else`。
- 多个 task 之间共享中间状态。
- 需要并行路径和汇合。
- 调试时很难看出当前执行到哪一步。
- 团队成员需要独立维护不同阶段。
- 前端想按节点展示进度。

迁移方式通常是：

1. 把隐式局部变量提升为 state keys。
2. 把主要步骤拆成 nodes。
3. 把 `if/else` 路由函数变成 conditional edges。
4. 把并行任务变成并行 edges。
5. 用 Graph API 重新表达结构。

这不是失败，而是 workflow 成熟后的正常演进。

## 27.16 从 Graph API 迁移到 Functional API

反过来，有些 graph 也可能过度设计。

如果流程只是：

```text
step1 -> step2 -> finalize
```

却定义了大量 state schema、nodes 和 edges，Functional API 可能更清晰。

迁移信号包括：

- Graph 基本是线性的。
- state 只是函数之间传参。
- 没有复杂分支或并行。
- 前端不需要按节点展示。
- 团队不需要图结构作为协作边界。

这时可以把 nodes 合并回 `@task`，用一个 `@entrypoint` 串起来。目标是让代码复杂度匹配业务复杂度。

## 27.17 选择 API 时的工程判断表

可以用下面这张表做决策：

| 维度 | Graph API | Functional API |
| --- | --- | --- |
| Workflow 结构 | 多节点、多分支、多并行 | 线性、简单分支 |
| 状态管理 | 显式 shared state | 函数作用域或局部传参 |
| 可视化 | 强，天然适合 graph / Studio / 前端 cards | 弱一些，更像函数调用链 |
| 团队协作 | 节点可分工，结构易讨论 | 适合小团队或单人快速开发 |
| 样板代码 | 较多 | 较少 |
| 原型速度 | 较慢 | 较快 |
| 长期可维护性 | 复杂系统更好 | 简单系统更好 |
| 前端 Graph execution UI | 更自然 | 需要额外抽象 |
| 并行与汇合 | 更自然 | 需要过程式管理 |

如果两个方向都说得通，建议问一个问题：这个 workflow 的“结构”是不是产品和团队必须理解的东西？如果是，Graph API 更合适；如果不是，Functional API 更轻。

## 27.18 与前面章节的关系

API 选择会影响前面章节讨论的很多能力：

| 能力 | API 选择影响 |
| --- | --- |
| Frontend Graph execution | Graph API 的 node structure 更容易映射成 UI。 |
| Backward compatibility | Functional API 更要注意 `@task` 和 `interrupt` 顺序稳定。 |
| Testing | Graph API 更容易做 node/path test；Functional API 更接近普通函数测试。 |
| Subgraphs | Graph API 的组合边界更显式。 |
| Time travel | 两者都支持，但 Graph API 的 checkpoint 位置更直观。 |
| Studio 调试 | Graph API 的可视化结构更清楚。 |

尤其要记住第 19 章 Backward Compatibility 的结论：Functional API 中，resume point 之前的 `@task` 和 `interrupt` 顺序是兼容性风险点。Graph API 则更关注 node name 和 state schema 稳定性。

## 27.19 常见误区

选择 API 时常见误区包括：

| 误区 | 问题 |
| --- | --- |
| Graph API 一定更专业 | 简单线性流程可能被过度设计。 |
| Functional API 只适合 demo | 对简单生产流程也可以很好维护。 |
| 一旦选定不能更改 | 两者可以组合，也可以迁移。 |
| 只看代码行数 | 应同时看可调试性、可视化和团队协作。 |
| 忽略前端需求 | 需要 workflow UI 时，Graph API 的结构更有价值。 |
| 忽略兼容性 | 两种 API 的升级风险点不同。 |

好的选择不是追求某个 API 的纯粹性，而是让 workflow 的表达方式和复杂度相匹配。

## 27.20 本章在整组资料中的位置

Choosing APIs 是 LangGraph 深入使用前的分岔口。

- 前面章节主要展示 Graph API 的能力。
- 后续 Graph API 章节会详细展开 graph 构建方式。
- Functional API 则适合过程式代码、快速原型和简单线性 workflow。
- 两者共享 runtime，因此可以在同一系统中组合。

学完本章后，读者应该能在新项目开始时做出清晰选择，也能在项目演进中识别何时需要迁移。

## 本章小结

Graph API 和 Functional API 都建立在同一个 LangGraph runtime 上，都能使用 persistence、streaming、human-in-the-loop 和 memory。Graph API 用 nodes、edges 和 shared state 显式表达 workflow，适合复杂分支、并行处理、团队协作、可视化调试和前端 graph execution UI。Functional API 用 `@entrypoint` 和 `@task` 把 LangGraph 能力嵌入普通过程式代码，适合已有代码、线性流程、函数作用域状态和快速原型。

工程上不要把两者理解为排他选择。可以用 Graph API 做整体编排，用 Functional API 处理局部线性任务；也可以随着复杂度变化在两者之间迁移。选择标准很简单：如果 workflow 结构本身需要被清楚表达、调试、协作和展示，用 Graph API；如果流程主要是过程式函数链，Functional API 更轻。

## 参考资料

- LangChain Docs: [Choosing between Graph and Functional APIs](https://docs.langchain.com/oss/python/langgraph/choosing-apis)
- LangChain Docs: [Graph API overview](https://docs.langchain.com/oss/python/langgraph/graph-api)
- LangChain Docs: [Use the graph API](https://docs.langchain.com/oss/python/langgraph/use-graph-api)
- LangChain Docs: [Frontend Graph execution](https://docs.langchain.com/oss/python/langgraph/frontend/graph-execution)
- LangChain Docs: [Backward compatibility](https://docs.langchain.com/oss/python/langgraph/backward-compatibility)
