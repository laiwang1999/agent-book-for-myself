# 第 32 章 Pregel Runtime：理解 LangGraph 的底层执行模型

## 导读

这一章对应 LangGraph 官方文档中的 LangGraph runtime 页面，也就是 Pregel runtime 说明。前面几章分别介绍了 Graph API 和 Functional API：Graph API 让你显式定义 State、Node、Edge；Functional API 让你用 `@entrypoint` 和 `@task` 在普通 Python 函数中获得可恢复运行时能力。本章进入更底层的问题：这些高级 API 编译或创建之后，真正运行的是什么？

答案是 `Pregel`。在 LangGraph 中，编译一个 `StateGraph`，或者创建一个 `@entrypoint`，最终都会产生一个可以被 invoke 的 `Pregel` instance。它负责管理 LangGraph application 的执行：决定哪些 actor 应该运行、如何并行执行、如何把写入合并到 channel、什么时候进入下一步、什么时候结束。

本章不是要求读者直接使用底层 `Pregel` API。大多数工程代码仍应优先使用 Graph API 或 Functional API。但理解 Pregel runtime 能帮助你解释许多看似“框架行为”的现象：为什么并行节点看不到同一步的写入，为什么 reducer 需要稳定，为什么 checkpoint 以 step 为边界，为什么 channel 类型会影响状态合并与存储成本。

## 32.1 本章要解决的问题

Pregel runtime 主要回答这几个问题：

| 问题 | Pregel 层的解释 |
| --- | --- |
| Graph API 和 Functional API 底层如何执行？ | 它们都会产生 `Pregel` instance。 |
| Node 或 task 为什么可以并行执行？ | Pregel 在每个 step 中选择一批 actor 并行运行。 |
| 为什么同一步的写入不能立刻被其他 actor 看到？ | Pregel 使用 Bulk Synchronous Parallel 模型，写入在 Update 阶段统一提交。 |
| StateGraph 的 reducer 和 channel 有什么关系？ | Graph API 的 state 字段最终映射为 Pregel channels。 |
| 为什么 checkpoint 与 step 强相关？ | Pregel 的执行以 step 为推进单位。 |
| `LastValue`、`Topic`、`BinaryOperatorAggregate`、`DeltaChannel` 有何差异？ | 它们定义 channel 如何保存值、接收 update、合并写入。 |
| 什么时候需要直接使用 Pregel API？ | 很少。通常只有在需要构建底层 runtime 结构或理解高级 API 编译结果时才需要。 |

可以把本章理解为 LangGraph 的“运行时剖面图”。它不替代 Graph API 或 Functional API，而是解释这两套 API 共同依赖的执行机制。

## 32.2 Pregel 这个名字从哪里来

LangGraph 的 `Pregel` runtime 名字来自 Google 的 Pregel algorithm。Pregel algorithm 是一种面向大规模图计算的并行计算模型，典型思想是把计算拆成多个同步 step，在每个 step 中并行处理一批节点，并在 step 边界统一交换消息或更新状态。

LangGraph 并不是在做传统图计算，例如 PageRank 或社交图遍历；但它借用了 Pregel 的关键思想：

- 计算由多个 actor 组成。
- actor 通过 channel 交换信息。
- 执行按 step 推进。
- 每个 step 分为 plan、execution、update。
- 同一步中写入不会立刻影响同一步的其他 actor。
- 系统在没有 actor 可执行时结束，或在达到最大 step 数时停止。

这套模型非常适合 Agent workflow。Agent 系统天然包含多个独立工作单元：LLM call、tool call、human review、memory read、retrieval、routing、subgraph 等。Pregel runtime 为这些工作单元提供了一个可并行、可恢复、可观察的执行框架。

## 32.3 Pregel 的两个基本构件：Actor 与 Channel

Pregel 把 LangGraph application 看成 actor 和 channel 的组合。

| 构件 | 含义 | 在高级 API 中的对应 |
| --- | --- | --- |
| Actor | 可执行单元，读取 channel，写入 channel。 | Graph API 中的 node，Functional API 中的 entrypoint/task 内部节点。 |
| Channel | actor 之间交换数据的介质，定义值类型、update 类型和合并方式。 | StateGraph 的 state key、内部控制 channel、输入输出 channel。 |

Actor 不直接把数据传给另一个 actor，而是写入 channel。订阅了相关 channel 的 actor 会在后续 step 中被调度执行。这个设计让运行时可以统一管理并行、checkpoint、streaming 和错误恢复。

可以用一个简化模型理解：

```text
input channel
  -> actor A
  -> channel b
  -> actor B
  -> output channel
```

这里 actor A 不需要知道 actor B 的具体实现。它只负责读取输入、产生写入。Pregel runtime 根据 channel 更新决定下一步谁应该运行。

## 32.4 三阶段执行：Plan、Execution、Update

Pregel 每个 step 分为三个阶段。

| 阶段 | 作用 |
| --- | --- |
| Plan | 决定本 step 哪些 actor 要执行。第一步通常选择订阅输入 channel 的 actor，后续步骤选择订阅了上一 step 被更新 channel 的 actor。 |
| Execution | 并行执行被选中的 actor，直到全部完成、某个 actor 失败，或达到 timeout。 |
| Update | 把本 step 中 actor 写出的 update 应用到 channel。 |

这三阶段解释了 LangGraph 的许多行为。

首先，Execution 阶段的 actor 是并行执行的。它们看到的是 step 开始时的 channel 快照，而不是其他 actor 刚刚写出的新值。其次，actor 的写入会在 Update 阶段统一提交，因此这些写入要到下一 step 才能影响其他 actor。最后，如果没有新的 actor 被选中，应用就结束。

这也是为什么 Graph API 中常说“super-step”。每个 super-step 都有清晰的读取边界和写入边界。这个边界让并行执行更可预测，也让 checkpoint 更容易定义。

## 32.5 Actor：PregelNode 与 Runnable

在 Pregel 中，一个 actor 是 `PregelNode`。它订阅 channel，从 channel 读取数据，执行自己的逻辑，然后写入 channel。`PregelNode` 实现 LangChain 的 `Runnable` interface，因此它可以与 LangChain 生态中的 runnable 能力衔接。

从 Graph API 看，一个 node 函数最终会被包装成 Pregel runtime 能调度的 actor。从 Functional API 看，一个 entrypoint 也会变成 Pregel application 中的可执行节点结构。

Actor 的职责应该保持清晰：

- 它读取自己订阅的输入。
- 它执行一个明确的工作单元。
- 它把结果写入一个或多个 channel。
- 它不应依赖同一步中其他 actor 的未提交写入。

在工程上，如果一个 actor 需要读取另一个 actor 的输出，应该让前者在后续 step 被触发，而不是假设同一步内可以直接看到结果。

## 32.6 Channel：值、更新与合并函数

Channel 是 Pregel 中最关键的抽象之一。每个 channel 都有三层语义：

| 语义 | 含义 |
| --- | --- |
| Value type | channel 当前保存的值是什么类型。 |
| Update type | actor 写入这个 channel 的 update 是什么类型。 |
| Update function | 多个 update 如何修改 channel 当前值。 |

这与 Graph API 中 reducer 的概念非常接近。Graph API 的 State schema 看起来像普通 `TypedDict`，但在 runtime 层，每个 state key 都会变成一个 channel；如果 state key 带 reducer，channel 的更新逻辑就不再是简单覆盖。

Channel 可以用于：

- 把输入从一个 actor 传给另一个 actor。
- 保存输出值。
- 在多个 step 之间累积状态。
- 让 actor 在未来 step 再次触发自己。
- 表达 pub/sub 或 aggregate 语义。

不同 channel 类型的差异，会直接影响状态合并、并行写入、checkpoint 大小和 replay 成本。

## 32.7 `LastValue`：默认的覆盖式 Channel

`LastValue` 是默认 channel 类型。它保存最后一次写入的值，新的写入会覆盖旧值。

适合场景：

- 输入值。
- 输出值。
- 从一个 step 传到下一个 step 的中间值。
- 某个字段天然只有一个当前值，例如 `status`、`score`、`route`。

示意：

```python
from langgraph.channels import LastValue

channel: LastValue[int] = LastValue(int)
```

`LastValue` 的好处是语义简单。缺点是当多个 actor 并行写同一个 channel 时，需要非常明确谁的写入应该保留。如果业务语义是“累积多个结果”，就不应使用覆盖式 channel，而应选择 `Topic` 或 aggregate 类型。

## 32.8 `Topic`：用于多值传递和累积输出

`Topic` 是一种 PubSub 风格的 channel，适合在 actor 之间发送多个值，或在一个 run 中累积多个输出。它可以配置是否去重，也可以配置是否跨 step 累积所有写入。

示意：

```python
from langgraph.channels import Topic

channel: Topic[str] = Topic(str, accumulate=True)
```

适合场景：

- 并行分支都向同一个输出集合写入结果。
- 一个 actor 需要把多个消息广播给后续 actor。
- 需要保留某个 run 中产生的一组事件或结果。

例如一个 fan-out workflow 中，多个分支都生成候选答案，最后统一评估。用 `Topic` 表达“多个候选值”会比用 `LastValue` 更自然。

需要注意的是，`Topic` 的累积语义会影响内存和 checkpoint 大小。如果一个 channel 会长期增长，应评估是否需要压缩、分页、清理，或使用更适合增量存储的机制。

## 32.9 `BinaryOperatorAggregate`：用二元操作维护聚合值

`BinaryOperatorAggregate` 保存一个持久值，并通过二元操作把每个新 update 合并进去。它适合做 running aggregate。

示意：

```python
import operator
from langgraph.channels import BinaryOperatorAggregate

total = BinaryOperatorAggregate(int, operator.add)
```

常见用途：

- 计数。
- 累加分数。
- 拼接日志摘要。
- 合并状态片段。
- 用自定义 reducer 累积结果。

与 `Topic` 相比，`BinaryOperatorAggregate` 不是保存所有原始值，而是保存聚合后的当前值。它更适合“最终只关心合并结果”的场景。

这也解释了 Graph API 中 reducer 的工程要求：如果多个并行分支都写同一个字段，合并逻辑必须稳定。否则同样的输入在不同批次、不同顺序下可能得到不同结果，导致 replay 或并行执行不可靠。

## 32.10 `DeltaChannel`：为大而频繁增长的 Channel 降低 Checkpoint 成本

`DeltaChannel` 是较新的 channel 类型，需要 `langgraph>=1.2`，文档标注为 beta，未来 API 可能变化。它的目标是减少某些频繁写入、持续增长字段的 checkpoint 成本。

普通累积 channel 可能在每个 checkpoint 中重新序列化完整值。例如一个长对话中的 `messages` 列表，每轮都追加新消息。如果每次 checkpoint 都保存完整消息列表，checkpoint 大小会随 thread 长度线性增长。

`DeltaChannel` 的思路是：每个 step 只保存增量写入，而不是保存完整累积值。需要读取时，再通过 reducer 把历史增量重建为当前值。

适合考虑 `DeltaChannel` 的信号：

- 某个 channel 被频繁写入。
- channel 的值持续变大。
- checkpoint 体积随 thread 长度明显增长。
- 读取频率可控，或可以接受重建成本。

示意：

```python
from typing import Annotated, Sequence
from typing_extensions import TypedDict
from langgraph.channels import DeltaChannel

def my_reducer(state: list[str], writes: Sequence[list[str]]) -> list[str]:
    result = list(state)
    for write in writes:
        result.extend(write)
    return result

class State(TypedDict):
    messages: Annotated[list[str], DeltaChannel(my_reducer)]
```

工程上，`DeltaChannel` 更像性能和存储优化工具，而不是默认选择。只有当 checkpoint 体积真的成为问题时，才值得引入它。

## 32.11 DeltaChannel 的 Bulk Reducer 要求

`DeltaChannel` 的 reducer 与普通 `Annotated` reducer 不同。普通 StateGraph reducer 通常按 update 调用；`DeltaChannel` 的 reducer 是 bulk reducer，它接收当前 state 和当前 step 的所有 writes 序列，一次性完成合并。

它必须满足 batching-invariant，也就是分批处理和合并处理应该得到同样结果：

```python
reducer(reducer(state, [xs]), [ys]) == reducer(state, [xs, ys])
```

这条规则很重要。因为 `DeltaChannel` 的 reducer 在重建值时运行，而不是写入时运行。如果 reducer 不稳定，重建出来的 channel 值可能因为批次边界不同而变化。

设计 bulk reducer 时要遵守几条原则：

- reducer 应是纯函数，只依赖 `state` 和 `writes`。
- 不要在 reducer 中读取当前时间、生成随机数或调用外部系统。
- 不要依赖对 incoming writes 的原地修改会被持久化。
- 如果下游需要稳定 ID，应在写入 channel 前就生成 ID，而不是在 reducer 中补。

常见安全 reducer 包括 list append 和 dict merge。它们的共同特点是：处理一批 writes 和逐批处理得到的结果一致。

## 32.12 `snapshot_frequency`：在存储成本和读取延迟之间取舍

`DeltaChannel` 只保存增量，会降低写 checkpoint 的体积，但读取时需要重放历史增量。如果一个 thread 有 N 个 step，完全不做快照时，读取可能需要重建 N 步历史，延迟是 O(N)。

`snapshot_frequency` 用来限制读取深度。例如设置为 5，表示每 5 个 Pregel step 写入一次完整快照：

```python
class State(TypedDict):
    messages: Annotated[
        list[str],
        DeltaChannel(my_reducer, snapshot_frequency=5),
    ]
```

取舍如下：

| 设置 | 优点 | 代价 |
| --- | --- | --- |
| 不设快照 | 存储最省。 | 长 thread 读取可能变慢。 |
| 较小频率 | 读取延迟更稳定。 | checkpoint 体积增加。 |
| 较大频率 | 存储较省。 | 读取可能需要重放更多增量。 |

这是一类典型系统设计权衡：写入成本、存储成本和读取延迟不能同时最小化。应根据应用访问模式选择，而不是机械套用。

## 32.13 DeltaChannel 的版本兼容风险

文档明确提示：使用 `DeltaChannel` 后，不支持直接回滚到不认识 DeltaChannel checkpoint 格式的旧版本 LangGraph。`langgraph>=1.2` 会写入新的 delta channel checkpoint 格式，旧 runtime 无法读取这些 checkpoint，也无法重建 channel state。

这意味着，在生产环境启用 `DeltaChannel` 前需要考虑：

- 当前部署是否允许快速回滚。
- 是否已有持久化 thread 会使用 DeltaChannel。
- 回滚时是否能迁移或丢弃受影响 checkpoint。
- 是否准备好使用官方提供的恢复脚本处理受影响 thread。

普通功能开发可以更多关注 API 语义；但引入新的 checkpoint 格式属于运行时数据兼容性决策，应纳入发布与回滚计划。

## 32.14 直接使用 Pregel API：为什么大多数人不需要

官方页面给出了一组直接使用 Pregel API 的示例，包括 single node、multiple nodes、`Topic`、`BinaryOperatorAggregate` 和 cycle。这些示例的目的不是建议业务代码都这么写，而是帮助读者理解 Pregel 的结构。

一个最小 Pregel application 包含：

| 部分 | 作用 |
| --- | --- |
| `nodes` | actor 名称到 `PregelNode` 的映射。 |
| `channels` | channel 名称到 channel 实例的映射。 |
| `input_channels` | 外部输入写入哪些 channel。 |
| `output_channels` | invoke 结束后读取哪些 channel 作为输出。 |

示意结构：

```python
from langgraph.channels import EphemeralValue
from langgraph.pregel import Pregel, NodeBuilder

node1 = (
    NodeBuilder()
    .subscribe_only("a")
    .do(lambda x: x + x)
    .write_to("b")
)

app = Pregel(
    nodes={"node1": node1},
    channels={
        "a": EphemeralValue(str),
        "b": EphemeralValue(str),
    },
    input_channels=["a"],
    output_channels=["b"],
)
```

这段代码直接暴露了 Graph API 平时替你隐藏的事情：订阅哪个 channel、执行什么逻辑、写入哪个 channel、哪些 channel 是输入输出。

## 32.15 多节点示例：Channel 如何连接 Actor

多个 Pregel node 可以通过 channel 串起来：

```text
a -> node1 -> b -> node2 -> c
```

在直接 Pregel API 中，`node1` 订阅 `a`，写入 `b`；`node2` 订阅 `b`，写入 `c`。运行时第一步根据输入 `a` 触发 `node1`，更新 `b`；下一步根据 `b` 更新触发 `node2`，更新 `c`。

这解释了 Graph API 中 edge 的本质。`add_edge("node1", "node2")` 并不只是画一条线，它最终会影响 runtime 的 channel 和订阅关系，使得一个节点的完成能够触发另一个节点在后续 step 执行。

因此，理解 channel 有助于理解为什么某些 graph 看起来有边，但实际执行时还受 state 更新、条件路由和触发 channel 的影响。

## 32.16 Topic 与 Aggregate 示例：并行写入的两种合并思路

官方示例中，一个 node 可以同时写入多个 channel，多个 node 也可以写入同一个 channel。此时 channel 类型决定合并结果。

如果输出 channel 是 `Topic(accumulate=True)`，多个写入会保留为一组值：

```text
c = ["foofoo", "foofoofoofoo"]
```

如果输出 channel 是 `BinaryOperatorAggregate`，多个写入会被 reducer 合并成一个值：

```text
c = "foofoo | foofoofoofoo"
```

这两者代表两种不同业务语义：

| 合并方式 | 适合语义 |
| --- | --- |
| 保留多个值 | 后续还要逐个处理、排序、评估、展示。 |
| 合并成一个值 | 后续只关心聚合结果，例如总分、拼接摘要、累计状态。 |

在 Graph API 中，当多个并行分支写同一个 state key 时，你面对的也是同一个问题：到底是要保留所有写入，还是用 reducer 聚合成一个值。Pregel channel 只是把这个问题暴露得更底层。

## 32.17 Cycle 示例：Actor 可以通过 Channel 触发自己

Pregel 也可以表达 cycle。一个 actor 可以订阅某个 channel，同时写回同一个 channel。只要每一步写入了新值，它就会在下一步再次被触发。

示意：

```text
value -> example_node -> value -> example_node -> ...
```

官方示例中，节点会不断把字符串翻倍，直到长度达到条件后写入 `None`，并通过 `skip_none=True` 避免继续写入，从而终止循环。

这与 Graph API 中 loop 的原理一致：循环不是在同一个函数调用栈里无限递归，而是在 Pregel step 之间反复触发节点。终止条件必须明确，否则会达到最大 step 数或 recursion limit。

工程启示是：所有循环型 Agent workflow 都要有可解释的终止条件，例如：

- 达到任务完成状态。
- 达到最大迭代次数。
- 模型不再提出 tool call。
- 外部审核拒绝继续。
- 评分达到阈值。

不要只依赖 runtime limit 作为业务终止机制。它应该是安全阀，不是流程设计。

## 32.18 High-level API：StateGraph 如何编译成 Pregel

官方页面最后展示了 StateGraph 的高层 API 如何编译成 Pregel instance。一个简单的 essay graph 包含 `topic`、`content`、`score` 三个 state 字段，以及 `write_essay`、`score_essay` 两个节点。

编译后，`graph.nodes` 中会出现类似：

- `__start__`
- `write_essay`
- `score_essay`

`graph.channels` 中不仅会有 state 字段 channel，如 `topic`、`content`、`score`，还会有内部控制 channel，例如 start channel、branch channel、节点触发 channel 等。

这说明 Graph API 是对 Pregel 的高层封装。你写的是：

```python
builder.add_node(write_essay)
builder.add_node(score_essay)
builder.add_edge(START, "write_essay")
builder.add_edge("write_essay", "score_essay")
graph = builder.compile()
```

运行时看到的则是 nodes、channels、subscriptions、input channels、output channels 的组合。

这也解释了为什么有时调试复杂 graph 时，查看 `graph.nodes` 和 `graph.channels` 能帮助理解编译后的实际结构。

## 32.19 Functional API 如何创建 Pregel Application

Functional API 也会创建 Pregel application。用 `@entrypoint` 装饰一个函数后，可以查看它的 nodes 和 channels。

典型结构中会看到：

- 一个以 entrypoint 函数命名的 node。
- `__start__` channel。
- `__end__` channel。
- `__previous__` channel。

这与第 30、31 章中的解释一致：Functional API 看起来像普通函数，但运行时仍然需要 channel 来表达输入、输出、previous state、checkpoint 和恢复。

`__previous__` 特别值得注意。它对应 Functional API 中的 `previous` 参数，用于把同一 thread 上一次保存的值注入下一次 invocation。

因此，Functional API 并不是绕过 LangGraph runtime。它只是提供了不同的建模方式，底层仍然通过 Pregel runtime 管理执行。

## 32.20 什么时候应该关心 Pregel

大多数开发者不需要直接写 Pregel API。优先选择：

- Graph API：当你需要显式 graph、状态 schema、可视化和复杂路由。
- Functional API：当你希望保留普通 Python 控制流，同时接入 checkpoint、HIL、streaming 和 task。

但在这些情况下，理解 Pregel 很有价值：

| 场景 | 为什么 Pregel 知识有用 |
| --- | --- |
| 并行节点合并结果异常 | 需要理解 channel 更新和 reducer。 |
| resume 行为不符合预期 | 需要理解 step、checkpoint 和 replay。 |
| checkpoint 体积过大 | 需要理解 channel 存储方式，可能考虑 `DeltaChannel`。 |
| graph 执行顺序不符合直觉 | 需要理解 plan/execution/update 三阶段。 |
| 需要调试编译后的结构 | 可以查看 nodes 和 channels。 |
| 需要构建底层 runtime 扩展 | 可能直接使用 Pregel API。 |

Pregel 不是日常开发入口，但它是解释 LangGraph 行为的底层语言。

## 32.21 本章在整组资料中的位置

本章承接第 27 到 31 章：

- 第 27 章帮助选择 Graph API 或 Functional API。
- 第 28 章解释 Graph API 的概念。
- 第 29 章展示 Graph API 的使用。
- 第 30 章解释 Functional API 的概念。
- 第 31 章展示 Functional API 的使用。
- 本章解释两套 API 共同依赖的 Pregel runtime。

理解这一层后，读者会更容易把 LangGraph 看成一个可恢复、可并行、以 channel 为状态边界的 workflow runtime，而不只是一个“画节点和边”的框架。

## 本章小结

Pregel 是 LangGraph 的底层运行时。编译 `StateGraph` 或创建 `@entrypoint` 后，最终都会得到一个 Pregel application。它由 actors 和 channels 组成，并按 Plan、Execution、Update 三阶段循环执行。Actor 读取 channel 并写入 channel；channel 决定值如何保存、update 如何合并，以及 checkpoint 如何记录状态。

`LastValue` 适合覆盖式当前值，`Topic` 适合多值传递和累积输出，`BinaryOperatorAggregate` 适合聚合状态，`DeltaChannel` 则用于减少频繁增长字段的 checkpoint 成本，但要注意 bulk reducer、snapshot frequency 和版本兼容风险。大多数工程代码应继续使用 Graph API 或 Functional API；但当你需要解释并行、reducer、checkpoint、resume、循环和存储成本时，Pregel 是最重要的底层模型。

## 参考资料

- LangChain Docs: [LangGraph runtime](https://docs.langchain.com/oss/python/langgraph/pregel)
- LangChain Reference: [Pregel](https://reference.langchain.com/python/langgraph/pregel/)
- LangChain Docs: [Graph API overview](https://docs.langchain.com/oss/python/langgraph/graph-api)
- LangChain Docs: [Functional API overview](https://docs.langchain.com/oss/python/langgraph/functional-api)
- LangChain Docs: [Use the graph API](https://docs.langchain.com/oss/python/langgraph/use-graph-api)
- LangChain Docs: [Use the functional API](https://docs.langchain.com/oss/python/langgraph/use-functional-api)
