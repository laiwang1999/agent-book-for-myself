# 第 18 章 Testing：为 LangGraph Agent 建立可重复的测试边界

## 导读

这一章对应 LangGraph 官方文档中的 Test 页面。前面的章节已经覆盖 graph 的结构、状态持久化、memory、subgraphs、interrupts 和 time travel。到了生产阶段，下一步不是继续堆功能，而是给这些行为建立可重复验证的测试边界。

LangGraph Agent 和普通函数不同。它们通常依赖 state、checkpoint、thread、conditional edge、interrupt 和外部工具调用。如果测试只验证一次完整输出，很容易漏掉中间状态、局部路径和恢复逻辑。本章关注的不是“如何安装 pytest”本身，而是如何用 LangGraph 的运行模型写出可维护的单元测试。

## 18.1 本章要解决的问题

当 LangGraph 原型可以跑通后，测试会遇到几个实际问题：

| 问题 | 测试策略 |
| --- | --- |
| Graph 有内部 state，测试之间会互相污染 | 每个测试创建新的 graph 和新的 checkpointer。 |
| 只想测试某个 node，不想跑完整 graph | 通过 `compiled_graph.nodes["node"].invoke(...)` 调用单节点。 |
| 只想测试 graph 中间一段路径 | 用 `update_state(..., as_node=...)` 模拟已运行到某个节点后。 |
| 想在某个节点后停止，不跑完整流程 | 使用 `interrupt_after` 让执行在指定节点后暂停。 |
| Graph 结构过大，局部测试不自然 | 考虑把那部分结构重构为 subgraph 后单独测试。 |

这些策略背后的共同思想是：测试不一定只能从 `START` 跑到 `END`。你可以选择测试整图、单节点，或某段 partial execution path。

## 18.2 前置条件：pytest 与测试环境

官方文档首先要求安装 `pytest`：

```bash
pip install -U pytest
```

这只是测试运行器。真正重要的是测试环境的隔离：

- 不要复用生产 checkpointer。
- 不要复用生产 store。
- 不要在测试中调用真实不可控外部服务。
- 对 LLM、工具、数据库和时间等不稳定依赖做替身或隔离。

对于 LangGraph 测试，内存 checkpointer 通常足够：

```python
from langgraph.checkpoint.memory import MemorySaver

checkpointer = MemorySaver()
```

它适合单元测试，因为每个测试可以创建一份新的内存状态，测试结束后自然释放。

## 18.3 最小测试图：每个测试重新创建 Graph

官方文档推荐的基本模式是：在测试中创建 graph，并用新的 checkpointer 编译它。

示例结构如下：

```python
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

def create_graph() -> StateGraph:
    class MyState(TypedDict):
        my_key: str

    graph = StateGraph(MyState)
    graph.add_node("node1", lambda state: {"my_key": "hello from node1"})
    graph.add_node("node2", lambda state: {"my_key": "hello from node2"})
    graph.add_edge(START, "node1")
    graph.add_edge("node1", "node2")
    graph.add_edge("node2", END)
    return graph

def test_basic_agent_execution() -> None:
    checkpointer = MemorySaver()
    graph = create_graph()
    compiled_graph = graph.compile(checkpointer=checkpointer)

    result = compiled_graph.invoke(
        {"my_key": "initial_value"},
        config={"configurable": {"thread_id": "1"}},
    )

    assert result["my_key"] == "hello from node2"
```

这个测试验证了完整 graph 从 `START` 到 `END` 的最终状态。`node1` 先把 `my_key` 改成 `"hello from node1"`，`node2` 再覆盖成 `"hello from node2"`。

## 18.4 为什么不要复用 Compiled Graph 和 Checkpointer

LangGraph 测试最容易忽略的是 state 污染。只要 graph 使用 checkpointer，`thread_id` 就会对应一条可恢复的状态轨迹。如果多个测试复用同一个 checkpointer 和同一个 `thread_id`，后一个测试可能会读到前一个测试留下的 checkpoint。

因此，推荐做法是：

| 对象 | 测试中推荐策略 |
| --- | --- |
| Graph builder | 可以通过 `create_graph()` 每次新建。 |
| Compiled graph | 每个测试内单独 compile。 |
| Checkpointer | 每个测试创建新实例。 |
| `thread_id` | 每个测试使用独立值，或在隔离 checkpointer 下使用固定值。 |

如果你的测试需要共享 fixture，也要确保 fixture 的 scope 不会让状态跨测试泄露。对多数单元测试来说，function scope 是最稳的默认选择。

## 18.5 测试完整 Graph：验证最终状态

完整 graph 测试适合回答：“从给定输入出发，整个流程最终是否到达正确状态？”

适合覆盖：

- 线性流程。
- 关键 conditional edge 是否走对。
- reducer 是否按预期合并 state。
- graph 最终输出是否满足合同。
- 关键节点组合后是否出现状态覆盖问题。

但完整 graph 测试也有局限：

- 失败时不一定容易定位是哪一个节点的问题。
- 会执行所有下游节点，可能触发外部依赖。
- 如果包含 LLM 调用，结果可能不稳定。
- 难以只验证中间状态。

因此，完整 graph 测试应该保留，但不应该是唯一测试层级。

## 18.6 测试单个 Node

Compiled LangGraph 会暴露每个 node 的引用，可以通过 `compiled_graph.nodes` 单独调用某个节点：

```python
def test_individual_node_execution() -> None:
    checkpointer = MemorySaver()
    graph = create_graph()
    compiled_graph = graph.compile(checkpointer=checkpointer)

    result = compiled_graph.nodes["node1"].invoke(
        {"my_key": "initial_value"},
    )

    assert result["my_key"] == "hello from node1"
```

这个测试只运行 `node1`，不会执行 `node2`，也不会沿着 edges 继续走。

单节点测试适合：

- 复杂 node function 的输入输出验证。
- 工具调用参数构造。
- prompt 组装逻辑。
- state update 形状检查。
- 错误分支或空输入处理。

它让节点像普通函数一样被测试，是定位问题最快的测试层级。

## 18.7 单节点测试会绕过 Checkpointer

官方文档明确提醒：通过 `compiled_graph.nodes["node"].invoke(...)` 调用单节点时，会绕过编译 graph 时传入的 checkpointer。

这意味着：

- 不会写入 checkpoint。
- 不会恢复 thread state。
- 不会执行 graph edges。
- 不会测试 durable execution。
- 不会测试 interrupt resume。

因此，单节点测试适合验证 node 的局部逻辑，不适合验证 graph 运行时语义。

如果一个 node 的行为依赖 runtime、store、context、checkpointer 或 thread state，单节点测试就需要更谨慎。你可能需要构造对应依赖，或者把纯逻辑抽成普通函数单测，把 LangGraph 运行时行为留给 graph-level 测试。

## 18.8 Edge 与路由逻辑的测试方式

文档标题提到 testing individual nodes and edges，但示例主要展示单节点测试。对 edge 和 conditional edge，工程上通常有两种测试方式。

第一种是把路由函数作为普通函数测试：

```python
def route(state):
    return "retry" if state["error"] else "done"

def test_route_retry():
    assert route({"error": True}) == "retry"
```

第二种是通过 partial execution 或完整 graph 测试验证实际路径：

- 给定某个 state。
- 从某个节点后恢复。
- 让 graph 执行到某个目标节点后停止。
- 断言最终 state 或 interrupt 位置。

如果路由函数很复杂，建议先把它独立单测；再用一两个 graph-level 测试确认它已经正确接入 edges。

## 18.9 Partial Execution：测试 Graph 的中间路径

对于大 graph，完整跑完往往成本高、定位慢。Partial execution 的目标是只执行 graph 中的一段路径。

官方文档给出三步：

1. 用 checkpointer 编译 agent，测试中内存 checkpointer 就够。
2. 调用 `update_state`，并把 `as_node` 设置为目标起点之前的 node。
3. 用同一个 `thread_id` 调用 agent，并设置 `interrupt_after` 到想停止的 node。

核心思想是：先伪造一个 checkpoint，让 graph 认为“某个前置节点已经执行完”；然后从下一个节点继续执行；最后在指定节点后暂停。

## 18.10 用 `update_state` 模拟前置状态

`update_state` 在 partial execution 中承担“造起点”的作用。

示例结构：

```python
compiled_graph.update_state(
    config={
        "configurable": {
            "thread_id": "1",
        }
    },
    values={"my_key": "initial_value"},
    as_node="node1",
)
```

这里的语义是：把 `values` 写入 thread state，并告诉 LangGraph 这次 state update 像是由 `node1` 产生的。

为什么要写 `as_node="node1"`？因为 LangGraph 需要知道接下来应该从哪里继续。若 state 被视为 `node1` 的输出，那么下一个节点就是 `node1` 的后继节点，例如 `node2`。

这和 Time Travel 章节中的 fork 语义一致：`as_node` 不是注释，它影响后续执行路径。

## 18.11 用 `interrupt_after` 控制停止点

构造起点后，可以调用 graph 并指定 `interrupt_after`：

```python
result = compiled_graph.invoke(
    None,
    config={"configurable": {"thread_id": "1"}},
    interrupt_after="node3",
)
```

这里的 `None` 表示不提供新的外部输入，而是从 checkpointer 中保存的状态继续执行。

`interrupt_after="node3"` 表示执行完 `node3` 后暂停，因此下游的 `node4` 不会运行。

完整测试示意：

```python
def test_partial_execution_from_node2_to_node3() -> None:
    checkpointer = MemorySaver()
    graph = create_graph()
    compiled_graph = graph.compile(checkpointer=checkpointer)

    compiled_graph.update_state(
        config={"configurable": {"thread_id": "1"}},
        values={"my_key": "initial_value"},
        as_node="node1",
    )

    result = compiled_graph.invoke(
        None,
        config={"configurable": {"thread_id": "1"}},
        interrupt_after="node3",
    )

    assert result["my_key"] == "hello from node3"
```

这个测试实际执行的是 `node2 -> node3`，不会执行 `node1`，也不会执行 `node4`。

## 18.12 Partial Execution 与 Subgraph 重构

官方文档提醒：如果你经常想测试某段大 graph 中的局部路径，有时更合理的做法是把那一段重构为 subgraph，然后像普通 graph 一样独立测试它。

这背后有一个设计信号：如果某段流程需要被独立测试、独立复用、独立调试，它可能已经是一个模块边界。

两种做法的取舍如下：

| 做法 | 优点 | 代价 |
| --- | --- | --- |
| Partial execution | 不改变现有 graph 结构，适合少量测试 | 需要理解 `update_state`、`as_node`、`interrupt_after` |
| Subgraph 重构 | 模块边界更清楚，可直接 invoke 子图 | 需要调整 graph 结构和 state 接口 |

如果只是偶尔测试中间路径，用 partial execution 就够。如果某段路径反复被单独测试，应该考虑 subgraph。

## 18.13 三层测试结构

结合官方模式，可以把 LangGraph 测试分成三层：

| 层级 | 测试对象 | 工具 | 适合验证 |
| --- | --- | --- | --- |
| Node unit test | 单个 node function | `compiled_graph.nodes[name].invoke` 或直接调用函数 | 局部 state update、prompt、工具参数 |
| Path test | graph 的一段路径 | `update_state` + `interrupt_after` | 中间流程、路由、局部组合 |
| Graph test | 从 `START` 到 `END` | `compiled_graph.invoke` | 端到端状态、整体 wiring |

这三层不是互相替代。成熟项目通常同时保留三类测试：单节点测试用于快速定位，路径测试用于覆盖关键分支，整图测试用于确认整体流程没有断。

## 18.14 对 LLM 和 Tool 的测试隔离

官方页面聚焦 LangGraph 自身机制，没有展开 LLM 和工具替身。但在真实 Agent 项目中，这是测试稳定性的核心。

建议：

- 把 LLM client 注入 graph，而不是在 node 内部硬编码。
- 测试中使用 fake model 或固定响应模型。
- 对外部工具使用 stub 或 mock。
- 不在单元测试中调用真实支付、邮件、数据库写操作。
- 对不可避免的集成测试单独标记，例如 `@pytest.mark.integration`。

这样 graph 测试才能稳定、快速、可重复。否则测试失败可能只是模型随机性、网络抖动或第三方 API 限流，而不是 graph 逻辑错误。

## 18.15 Checkpointer、Thread 与测试确定性

只要测试涉及 checkpointer，就要明确 `thread_id`。

常见做法：

```python
config = {"configurable": {"thread_id": "test-thread"}}
```

如果每个测试都有自己的 checkpointer，固定 thread ID 通常没问题。如果多个测试共享 checkpointer，就必须使用唯一 thread ID，或者在测试前后清理 checkpoint。

推荐策略：

| 场景 | 推荐做法 |
| --- | --- |
| 单元测试 | 每个测试新建 `MemorySaver`，固定 thread ID 也可以。 |
| fixture 复用 checkpointer | 每个测试生成唯一 thread ID。 |
| 测试 time travel / history | 显式断言 checkpoint 数量和 `next`。 |
| 测试 interrupt | 使用同一个 thread ID resume。 |
| 测试并行路径 | 避免共享 mutable state，必要时隔离 namespace。 |

测试的确定性来自隔离，而不是来自“希望状态不会互相影响”。

## 18.16 测试 Interrupt 和恢复流程

虽然官方 Test 页面没有详细展开 interrupts，但它使用了 `interrupt_after` 来控制部分执行。对于真正的 `interrupt()`，测试思路类似：

1. 使用 checkpointer 编译 graph。
2. 用固定 `thread_id` 调用 graph。
3. 断言 graph 暂停并暴露 interrupt payload。
4. 用同一个 `thread_id` 传入 `Command(resume=...)`。
5. 断言恢复后的 state。

这种测试重点不是只看最终输出，而是确认暂停点和 resume value 的语义正确。

对于 human-in-the-loop agent，interrupt 测试很关键。否则你可能只在 happy path 中验证了自动流程，却没有验证人工审批、拒绝、编辑和重复恢复。

## 18.17 测试中如何处理 State Schema

LangGraph 测试应该尽量使用真实 state schema，而不是临时拼一个相似 dict。原因是：

- reducer 行为依赖 state schema。
- messages 合并与删除依赖 reducer。
- routing 可能依赖可选字段是否存在。
- subgraph 通信依赖共享 key。

如果为了测试而过度简化 schema，测试可能通过，但真实 graph 失败。

更好的做法是：

- 小图示例可以定义测试专用 schema。
- 项目真实 graph 应复用生产 schema。
- 给复杂 state 提供 fixture 工厂，例如 `make_state(...)`。
- 对必填字段、默认值和 reducer 行为单独覆盖。

这会让测试更接近运行时真实行为。

## 18.18 常见误区

测试 LangGraph Agent 时，常见误区包括：

| 误区 | 风险 |
| --- | --- |
| 只测最终答案 | 漏掉中间 state、路由和恢复逻辑。 |
| 所有测试复用同一个 checkpointer | 测试之间互相污染。 |
| 单节点测试后以为 persistence 已验证 | 单节点调用会绕过 checkpointer。 |
| Partial execution 忘记 `as_node` | Graph 不知道应该从哪里继续。 |
| `invoke(None, config=...)` 忘记同一个 thread ID | 无法从预设 checkpoint 继续。 |
| 在单元测试中调用真实 LLM | 测试不稳定且成本高。 |
| 忽略 side effects | 重试、partial execution 或 interrupt 可能重复触发外部动作。 |

这些问题大多不是 pytest 问题，而是没有把 LangGraph 当作“有状态运行时”来测试。

## 18.19 本章在整组资料中的位置

Testing 是生产化章节的一部分。它把前面能力转换成可验证的工程纪律：

- Persistence 让测试可以构造和恢复 thread state。
- Time Travel 的 `update_state` 思路帮助测试中间路径。
- Interrupts 让测试可以验证暂停和恢复。
- Subgraphs 提醒我们把可独立测试的流程拆成模块。
- Memory 要求测试隔离 checkpointer、store 和 thread。

学完本章后，读者应该能把 LangGraph 测试分成三层：节点级、路径级和整图级，并能用 `update_state`、`as_node`、`interrupt_after` 等机制构造可重复的局部执行测试。

## 本章小结

LangGraph Agent 的测试重点是控制状态边界。官方文档推荐每个测试创建新的 graph 和 checkpointer，避免 checkpoint 污染；单节点测试可以通过 `compiled_graph.nodes[name].invoke(...)` 快速验证局部逻辑，但它会绕过 checkpointer；局部路径测试可以用 `update_state(..., as_node=...)` 模拟前置状态，再用 `interrupt_after` 控制停止点。

工程上，不要只测从 `START` 到 `END` 的最终输出。对复杂 Agent，应同时覆盖 node、path 和 graph 三个层级，并隔离 LLM、工具、数据库和 thread state。这样测试才能真正验证 LangGraph 的运行语义，而不只是验证某次原型演示是否刚好跑通。

## 参考资料

- LangChain Docs: [Test](https://docs.langchain.com/oss/python/langgraph/test)
- LangChain Docs: [Subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs)
- LangChain Docs: [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- LangChain Docs: [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- LangChain Docs: [Use time-travel](https://docs.langchain.com/oss/python/langgraph/use-time-travel)
