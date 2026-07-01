# 第 17 章 Subgraphs：把复杂 Agent 拆成可组合的图

## 导读

这一章对应 LangGraph 官方文档中的 Subgraphs 页面。前面几章已经讲过 persistence、memory、interrupts 和 time travel；这些能力让单个 graph 可以保存状态、暂停恢复、回放历史。Subgraphs 解决的是另一个层面的问题：当一个 Agent 系统越来越复杂时，如何把大图拆成多个小图，并让它们以清晰的接口组合起来。

在 LangGraph 中，subgraph 是“被另一个 graph 当作 node 使用的 graph”。它可以表示一个专家 Agent、一段可复用工作流、一个团队独立维护的模块，或者一个更小粒度的业务流程。Subgraph 的价值不只是代码复用，更重要的是把系统边界变清楚：父图负责整体编排，子图负责局部任务。

## 17.1 本章要解决的问题

复杂 Agent 系统通常不会永远保持一个平面 graph。随着节点增加，常见问题会出现：

- 多个业务流程复用同一组节点。
- 多 Agent 系统需要把不同专家能力独立建模。
- 不同团队希望分别维护 graph 的不同部分。
- 某些子流程需要自己的 state、memory 或 interrupt。
- 调试时需要看到嵌套 graph 的执行过程。

Subgraphs 提供的回答是：把一组节点编译成 graph，再把这个 graph 接入父图。接入方式取决于父图和子图的 state schema 是否共享 key，以及是否需要手动转换输入输出。

## 17.2 Subgraph 的核心定义

Subgraph 可以理解为一个有自己 state schema、nodes 和 edges 的 graph，只是它被父 graph 当作一个节点来调用。

```mermaid
flowchart LR
  A["父图节点 A"] --> B["Subgraph 作为节点"]
  B --> C["父图节点 C"]

  subgraph S["Subgraph 内部"]
    S1["子图节点 1"] --> S2["子图节点 2"]
  end
```

从父图视角看，subgraph 是一个 node；从子图内部看，它仍然是完整 graph。这种双重视角是理解 subgraph 的关键。

它适合三类场景：

| 场景 | 为什么适合 Subgraph |
| --- | --- |
| Multi-agent systems | 每个专家 Agent 可以作为一个子图。 |
| 复用节点集合 | 同一段 workflow 可在多个父图中复用。 |
| 分布式开发 | 团队只需约定输入输出 schema，内部实现可独立演进。 |

## 17.3 两种通信模式

官方文档把 subgraph 接入父图分成两种模式：

| 模式 | 适用条件 | 接入方式 |
| --- | --- | --- |
| Call a subgraph inside a node | 父图和子图 state schema 不同，或需要转换 state | 写一个 wrapper node，在里面调用 `subgraph.invoke(...)`。 |
| Add a subgraph as a node | 父图和子图共享 state keys | 把编译后的 subgraph 直接传给 `add_node`。 |

这不是语法偏好，而是接口设计问题。

如果父图和子图没有共享 state key，父图不能直接把自己的 state 交给子图，因为子图读不懂。此时需要 wrapper node 做转换。

如果父图和子图共享 key，例如都使用 `messages` 或都更新 `foo`，就可以把子图直接作为节点添加进父图。

## 17.4 模式一：在 Node 中调用 Subgraph

当父图和子图使用不同 state schema 时，应该在父图的某个 node function 中调用 subgraph。

基本结构如下：

```python
def call_subgraph(state: ParentState):
    subgraph_input = {"bar": state["foo"]}
    subgraph_output = subgraph.invoke(subgraph_input)
    return {"foo": subgraph_output["bar"]}
```

这个 wrapper node 做了两件事：

1. 把父图 state 转换成子图 input。
2. 把子图 output 转换回父图 state update。

这种模式适合：

- 子图有私有 state，不希望暴露给父图。
- 子图代表一个独立 Agent，有自己的 message history。
- 父图和子图属于不同团队维护，需要稳定接口。
- 子图输入输出需要清洗、裁剪或重命名。

工程上，wrapper node 就是父图和子图之间的 adapter。它让两个 graph 不必共享内部字段，只需约定输入输出。

## 17.5 多层 Subgraph：Parent、Child、Grandchild

Subgraph 可以嵌套多层。文档中展示了 parent -> child -> grandchild 的结构。

多层嵌套时，每一层只能直接访问自己的 state。父图不能直接访问孙图 state，孙图也不能直接读取父图字段。跨层传递必须通过调用方显式映射。

```mermaid
flowchart TD
  P["ParentState: my_key"] --> W1["call_child_graph"]
  W1 --> C["ChildState: my_child_key"]
  C --> W2["call_grandchild_graph"]
  W2 --> G["GrandChildState: my_grandchild_key"]
```

这带来一个重要设计原则：嵌套越深，接口越要清楚。不要让深层子图依赖父图的全局 state；如果某个字段是子图必需的，就把它作为子图 input 明确传入。

## 17.6 模式二：把 Subgraph 直接作为 Node

当父图和子图共享 state keys 时，可以把编译后的 subgraph 直接传给 `add_node`：

```python
subgraph = subgraph_builder.compile()

builder = StateGraph(State)
builder.add_node("node_1", subgraph)
builder.add_edge(START, "node_1")
graph = builder.compile()
```

这种模式不需要 wrapper function。子图会直接读取和写入父图共享的 state channels。

例如父图 state 有 `foo`，子图 state 也有 `foo`。子图内部节点可以读取 `foo`，并把更新写回父图。

但要注意：子图可以有自己的私有 key，例如 `bar`。这些私有 key 只在子图内部使用；只有共享 key 的更新会回到父图。

## 17.7 何时直接添加，何时写 Wrapper

选择 subgraph 接入方式时，可以使用下面的判断表：

| 判断问题 | 推荐方式 |
| --- | --- |
| 父图和子图是否共享核心 state key | 共享时可直接 `add_node(subgraph)`。 |
| 子图是否需要私有 message history | 通常用 wrapper 调用，隔离内部状态。 |
| 是否需要输入输出字段转换 | 用 wrapper node。 |
| 是否希望子图像普通节点一样更新共享 state | 直接作为 node。 |
| 是否希望父图不关心子图内部 schema | 用 wrapper，暴露更窄接口。 |

直接添加 subgraph 更简洁，但耦合更强。Wrapper 写法多一层代码，但边界更清晰。

在多 Agent 系统中，如果多个专家 Agent 只通过外层 Agent 工具接口沟通，wrapper 往往更自然；如果多个子图共同维护一个 `messages` 或共享工作流 state，直接作为 node 更方便。

## 17.8 Subgraph Persistence：子图状态能否跨调用保留

Subgraph 的持久化由 `.compile(checkpointer=...)` 参数控制。官方文档把它分成三类：

| 模式 | `checkpointer` | 行为 |
| --- | --- | --- |
| Per-invocation | `None`，默认值 | 每次调用子图都从新状态开始；单次调用内继承父图 checkpointer，支持 interrupt 和 durable execution。 |
| Per-thread | `True` | 同一 thread 上多次调用会累积子图 state；下一次调用接着上一次状态继续。 |
| Stateless | `False` | 不做 checkpointing；像普通函数调用，不支持 interrupt 和 durable execution。 |

这三个模式的差别非常关键，因为它们决定子图是“每次独立执行”，还是“在同一 thread 中记住过去”。

父图必须编译时带有 checkpointer，子图的 persistence 特性才能真正工作。否则子图没有可依附的持久化上下文。

## 17.9 Per-Invocation：默认且最常用

Per-invocation 是默认模式，也是多数应用推荐模式。省略 `checkpointer` 或设置为 `None` 即可：

```python
subgraph = subgraph_builder.compile()
```

它的语义是：

- 每次调用子图都从 fresh state 开始。
- 单次调用内部可以继承父图 checkpointer。
- 可以在子图中使用 `interrupt()` 暂停和恢复。
- 多次调用同一个子图不会共享内部 memory。
- 多个子图调用可以拥有各自 checkpoint namespace，减少冲突。

这适合把子图当作一次性专家调用，例如“查一下订单”“总结这个文档”“分析这条日志”。每次任务独立，不需要子图记住上一次被问了什么。

## 17.10 Per-Thread：让子图在同一 Thread 中积累状态

如果子图需要跨多次调用记住自己的历史，就使用 per-thread persistence：

```python
subgraph = subgraph_builder.compile(checkpointer=True)
```

这种模式适合：

- 子 Agent 要维护自己的 multi-turn conversation。
- 研究助手需要逐步积累资料。
- 编码助手需要记住已经检查或修改过的文件。
- 一个专家子图在同一 thread 中多次被调用，且上下文应该连续。

但它有明显限制：per-thread subgraphs 不支持 parallel tool calls。原因是同一个子图的并行调用会写入同一个 checkpoint namespace，容易产生冲突。

如果外层 LLM 可能同时调用同一个 per-thread subagent，比如同时问 fruit expert 苹果和香蕉，就要限制并行调用。文档示例使用 `ToolCallLimitMiddleware` 限制某个工具每轮只调用一次；如果使用纯 LangGraph，则需要自己禁用模型 parallel tool calling 或在逻辑上防止并发调用同一个子图。

## 17.11 Namespace Isolation：避免子图状态互相覆盖

当你有多个 per-thread subgraphs，例如 fruit expert 和 veggie expert，每个子图都需要自己的 checkpoint namespace。否则它们可能把状态写到同一个位置，导致记忆混乱。

如果在 node function 中按顺序调用多个子图，LangGraph 可能根据调用顺序分配 namespace。这样一旦你重排调用顺序，就可能让“水果专家”读到“蔬菜专家”的状态。

文档推荐的做法是：把每个 subagent 包在一个带唯一 node name 的 `StateGraph` 中。

```python
def create_sub_agent(model, *, name, **kwargs):
    agent = create_agent(model=model, name=name, **kwargs)
    return (
        StateGraph(MessagesState)
        .add_node(name, agent)
        .add_edge("__start__", name)
        .compile()
    )
```

稳定的 node name 会形成稳定 namespace。这样不同专家子图可以在同一 thread 中独立积累状态。

如果 subgraph 是直接通过 `add_node("name", subgraph)` 添加进父图，LangGraph 已经可以基于节点名提供 namespace 隔离，通常不需要额外 wrapper。

## 17.12 Stateless：像普通函数一样运行子图

如果你明确不需要 checkpointing，可以把子图编译成 stateless：

```python
subgraph = subgraph_builder.compile(checkpointer=False)
```

这种模式下：

- 子图没有 checkpointing 开销。
- 子图不能 pause / resume。
- 子图不支持 durable execution。
- 进程中断时，子图内部执行无法从中间恢复。
- 子图 state 无法通过 `get_state(..., subgraphs=True)` 查看。

Stateless 适合纯计算、无外部副作用、无需人类介入、失败后从头重跑成本低的子流程。只要子图里需要 interrupt、恢复、状态检查或跨调用记忆，就不应该用 stateless。

## 17.13 三种持久化模式的工程选择

可以用下面的表做决策：

| 需求 | 推荐模式 |
| --- | --- |
| 子图每次都是独立任务 | Per-invocation，默认。 |
| 子图需要 `interrupt()`，但不需要跨调用记忆 | Per-invocation。 |
| 子图要在同一 thread 中记住历史 | Per-thread。 |
| 同一个子图可能被并行调用多次 | Per-invocation 或 stateless，避免 per-thread。 |
| 子图只是无状态计算函数 | Stateless。 |
| 想查看子图 state | Stateful 模式，并使用 `subgraphs=True`。 |
| 想进入子图内部做 time travel | 子图需要自己的 checkpointing。 |

默认优先选 per-invocation。只有当子图确实需要跨调用累积状态时，再使用 per-thread，并同步处理并发调用与 namespace 隔离问题。

## 17.14 查看 Subgraph State

启用 persistence 后，可以通过 `get_state(config, subgraphs=True)` 查看子图状态。

```python
subgraph_state = graph.get_state(config, subgraphs=True).tasks[0].state
```

这里的 `subgraphs=True` 表示不仅返回父图状态，也尝试返回当前任务中的子图状态。

但官方文档给了一个重要限制：LangGraph 必须能静态发现这个 subgraph。也就是说，子图需要作为节点添加，或在节点中以可发现方式调用。如果子图藏在 tool function 或其他间接封装里，`get_state(..., subgraphs=True)` 不一定能看到它。

不过，interrupt 仍然会向顶层 graph 传播。也就是说，即使你不能直接查看某个间接子图的 state，子图里的 `interrupt()` 仍然可以让外层运行暂停并等待恢复。

## 17.15 Per-Invocation 与 Per-Thread 的 State Inspection 差异

查看子图 state 时，per-invocation 和 per-thread 看到的范围不同。

| 模式 | `subgraphs=True` 返回什么 |
| --- | --- |
| Per-invocation | 当前 invocation 中的子图 state；每次调用 fresh。 |
| Per-thread | 同一 thread 中累积的子图 state。 |
| Stateless | 没有保存的子图 checkpoint，无法查看。 |

这意味着如果你看到子图 state 中没有历史消息，不一定是 bug。可能只是子图使用默认 per-invocation 模式，设计上每次调用都从新状态开始。

反过来，如果你发现子图 state 不断膨胀，也要检查是否误用了 per-thread，把本应独立的子任务变成了长期累积上下文。

## 17.16 Stream Subgraph Outputs：观察嵌套执行

当 graph 中包含 subgraphs，调试时只看顶层输出往往不够。你需要知道子图内部哪些节点运行了、产生了什么更新。

官方推荐使用 event streaming，并通过 `stream.subgraphs` 观察嵌套执行：

```python
stream = graph.stream_events({"foo": "foo"}, version="v3")

for subgraph in stream.subgraphs:
    print(subgraph.graph_name, subgraph.path)

    for snapshot in subgraph.values:
        print(subgraph.path, snapshot)
```

这种方式比手动解析 raw event 的 namespace 更稳。它会暴露每个 nested run 的：

| 字段 | 作用 |
| --- | --- |
| `graph_name` | 子图名称。 |
| `path` | 子图在嵌套结构中的路径。 |
| `messages` | 子图消息流。 |
| `values` | 子图 state snapshots。 |

如果确实需要底层协议事件，也可以直接迭代 stream，并按 `event["method"]` 与 `event["params"]["namespace"]` 过滤。但对大多数应用来说，`stream.subgraphs` 更符合业务调试视角。

## 17.17 Subgraph 与 Interrupts

Subgraph 可以包含 `interrupt()`。只要子图处于 stateful persistence 模式，并且父图带有 checkpointer，interrupt 就可以暂停嵌套执行，并在外层通过 `Command(resume=...)` 恢复。

这让子 Agent 也可以拥有 human-in-the-loop 能力。例如一个 fruit expert 子图在调用工具前请求人工确认，外层 Agent 不需要知道它内部的具体节点，只需要处理顶层 stream 中的 pending interrupts。

但要注意上一章讨论过的恢复语义：如果子图 interrupt 后恢复，相关父节点和子图节点可能从头重新执行。因此，父节点调用子图前、子图 interrupt 前的副作用仍然需要幂等。

## 17.18 Subgraph 与 Memory

Subgraph 和 memory 的关系主要取决于 checkpointer 模式：

| 子图模式 | Memory 行为 |
| --- | --- |
| Per-invocation | 子图每次调用 fresh，不保留上次调用的短期消息。 |
| Per-thread | 子图在同一 thread 中累积自己的 state，可形成子 Agent 的短期记忆。 |
| Stateless | 不保留 checkpoint，也就没有 durable short-term memory。 |

这和上一章 Memory 的原则一致：`thread_id` 决定短期记忆轨迹，checkpointer 决定状态能否持久化。子图只是把这套机制放进嵌套结构中。

工程上，不要为了“让子图更聪明”就默认给所有子图 per-thread memory。很多专家子图应该是无记忆的一次性执行器，否则会把旧任务上下文带入新任务，造成难以定位的行为漂移。

## 17.19 Subgraph 与 Time Travel

Subgraph 的 time travel 粒度也由 checkpointer 模式决定。

如果子图只是默认继承父图 checkpointer，父图可以知道子图作为一个 super-step 运行过，但不一定能进入子图内部任意节点回放。要想进入子图内部进行更细粒度的 state inspection、replay 或 fork，子图通常需要自己的 checkpointing。

这和第 15 章的结论一致：父图层级 checkpoint 适合回到“调用子图之前”；子图内部 checkpoint 才适合回到“子图节点之间”。

因此，设计子图时要提前判断：

- 是否需要调试子图内部节点？
- 是否需要从子图内部 interrupt 前后恢复？
- 是否需要对子图内部 state 做 time travel？
- 是否需要子图跨调用积累自己的状态？

如果答案都是否，默认 per-invocation 往往更合适。

## 17.20 本章在整组资料中的位置

Subgraphs 把 LangGraph 从“单个执行图”扩展为“可组合的图系统”。

- 它依赖 StateGraph 的 state schema 设计。
- 它和 persistence 一起决定子图是否有 durable execution。
- 它和 interrupts 一起支持嵌套 human-in-the-loop。
- 它和 memory 一起决定子 Agent 是否保留跨调用上下文。
- 它和 time travel 一起决定调试和回放能进入多深。
- 它和 event streaming 一起让嵌套执行可观察。

学完本章后，读者应该能区分三个边界：

| 边界 | 关键问题 |
| --- | --- |
| 通信边界 | 父图和子图是否共享 state key，是否需要 wrapper。 |
| 持久化边界 | 子图每次 fresh、跨 thread 记忆，还是完全 stateless。 |
| 可观察边界 | 是否能查看子图 state、stream 子图输出、进入子图内部调试。 |

## 本章小结

Subgraph 是 LangGraph 中组织复杂 Agent 系统的重要机制。它可以把一组节点封装为可复用图，再接入父图。父图和子图 schema 不同时，应在 node 中调用 subgraph 并手动转换输入输出；父图和子图共享 state keys 时，可以把编译后的 subgraph 直接作为 node 添加。

Subgraph 的工程重点在 persistence。默认 per-invocation 让每次调用独立，但仍支持单次调用内的 interrupt 和 durable execution；`checkpointer=True` 让子图在同一 thread 中累积 state，但要处理 parallel call 和 namespace 冲突；`checkpointer=False` 则让子图像普通函数一样运行，不支持暂停恢复和持久化。设计 subgraph 时，先问清楚它是否需要跨调用记忆、是否会并发调用、是否需要内部调试，再决定接入方式和 checkpointer 模式。

## 参考资料

- LangChain Docs: [Subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs)
- LangChain Docs: [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- LangChain Docs: [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- LangChain Docs: [Memory](https://docs.langchain.com/oss/python/langgraph/add-memory)
- LangChain Docs: [Use time-travel](https://docs.langchain.com/oss/python/langgraph/use-time-travel)
- LangChain Docs: [Event streaming](https://docs.langchain.com/oss/python/langgraph/event-streaming)
