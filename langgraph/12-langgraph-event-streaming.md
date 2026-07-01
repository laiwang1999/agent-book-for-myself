# 第 12 章 Event Streaming：用类型化投影视图消费 LangGraph 运行事件

## 导读

这一章对应 LangGraph 官方文档中的 Event streaming 页面。前一章讲的是 fault tolerance，即节点失败后如何重试、超时、恢复和优雅停止。本章关注另一类运行时能力：如何在 graph 运行过程中把消息、状态、子图、interrupt 和自定义事件流式暴露给应用代码。

Event streaming 是 LangGraph 推荐的大多数应用代码使用的 in-process streaming 模型。它不是直接让开发者处理底层 Pregel 原始事件，而是在底层 streaming 之上做一层标准化和投影，把原始事件转换成更容易消费的 typed projections，例如 `stream.messages`、`stream.values`、`stream.subgraphs` 和 `stream.output`。

## 12.1 本章要解决的问题

复杂 Agent 运行时间可能很长，用户和开发者都不应该只等待最终结果。Event streaming 要解决的是：如何在运行过程中观察和消费不同层次的输出。

| 需求 | Event streaming 的回答 |
| --- | --- |
| 展示模型 token 输出 | 使用 `stream.messages`。 |
| 观察每一步 state | 使用 `stream.values`。 |
| 观察 subgraph 或 subagent | 使用 `stream.subgraphs`。 |
| 获取最终结果 | 使用 `stream.output`。 |
| 处理 human-in-the-loop 暂停 | 使用 `stream.interrupted` 和 `stream.interrupts`。 |
| 同时消费多种视图 | async 中并发消费，sync 中用 `stream.interleave(...)`。 |
| 需要底层协议事件 | 直接迭代 `stream`。 |
| 应用需要自定义投影 | 编写 stream transformer，并通过 `stream.extensions` 暴露。 |

本章的核心是理解：同一个底层事件流可以被多个 projection 同时消费，而不会互相抢走事件。

## 12.2 Event Streaming 与 Raw Streaming 的层次关系

官方文档把 streaming stack 分成两层：

1. Streaming：Pregel engine 发出 raw graph execution events。
2. Event streaming：把这些事件标准化，经过 stream transformers，再暴露成 typed projections。

可以用图表示：

```mermaid
flowchart TD
  A["Pregel engine\n运行 graph steps"] --> B["Raw Pregel events\nupdates / values / messages / custom / checkpoints / tasks / debug"]
  B --> C["Event router\n标准化并分发事件"]
  C --> D["Stream transformers\nValues / Messages / Custom"]
  D --> E["Event Stream\ntyped projections"]
  E --> F["stream.messages"]
  E --> G["stream.values"]
  E --> H["stream.subgraphs"]
  E --> I["stream.output"]
  E --> J["stream.extensions"]
```

这一区分很重要。如果应用只是要展示模型消息、状态快照、子图执行和最终输出，应该优先使用 event streaming。如果需要直接处理低层 `stream_mode`，例如 `updates`、`custom`、`checkpoints`、`tasks` 或 `debug`，则可以使用更底层的 streaming 能力。

换句话说，event streaming 是面向应用开发者的便利层；raw streaming 是面向底层事件处理和更细控制的接口。

## 12.3 Quickstart：从 `stream_events` 开始

最小用法是调用：

```python
stream = graph.stream_events(
    {"messages": [{"role": "user", "content": "What is 42 * 17?"}]},
    version="v3",
)
```

然后可以通过 `stream.messages` 消费模型输出：

```python
for message in stream.messages:
    for token in message.text:
        print(token, end="", flush=True)
```

最终状态可以通过：

```python
final_state = stream.output
```

这段代码展示了 event streaming 的基本形态：`stream_events` 返回的是一个 run stream object，这个对象既可以被当作整体事件流消费，也可以通过不同投影视图读取特定类型内容。

如果 graph 部署在 Agent Server 后面，文档建议参考 LangSmith Streaming API。这意味着本页讨论的是 in-process 模型；远程服务调用的 streaming 语义需要通过 Agent Server / LangSmith API 处理。

## 12.4 Typed Projections：同一事件流的多个视图

Event streaming 的核心能力是 typed projections。官方文档列出的主要 projection 包括：

| Projection | 用途 |
| --- | --- |
| `stream` | 直接迭代每个 protocol event。 |
| `stream.messages` | 流式读取 chat model messages 和 token deltas。 |
| `stream.values` | 读取 state snapshots，并等待最终值。 |
| `stream.output` | 等待最终输出。 |
| `stream.subgraphs` | 发现并观察 nested graph executions。 |
| `stream.interrupts` | 查看 human-in-the-loop interrupt payloads。 |
| `stream.interrupted` | 判断 run 是否因为 human input 暂停。 |
| `stream.extensions` | 消费自定义 stream transformer projections。 |

这些 projections 共享同一个底层事件流，但可以被多个消费者同时读取。读取 `stream.messages` 不会消耗掉 `stream.values`、`stream.subgraphs` 或 `stream.output` 需要的事件。

这对 UI 很有价值。前端或后端可以同时：

- 展示模型 token。
- 更新进度条。
- 记录 state snapshots。
- 监控 subgraph。
- 等待最终结果。

## 12.5 Stream Messages：模型输出与 token 流

`stream.messages` 用于消费 chat model output。每个 message 对象包含文本、usage metadata、reasoning deltas 和 tool-call argument chunks 等信息。

如果只需要完整文本，可以使用：

```python
text = str(message.text)
```

如果需要 token-by-token 输出，可以迭代：

```python
for token in message.text:
    print(token, end="", flush=True)
```

如果需要 text、reasoning 和 tool-call chunks 的精确到达顺序，文档建议不要分别消费 projection，而是迭代 message stream 的 raw events。原因是不同 projection 可能把同一个底层事件拆成更友好的视图，但不一定保留所有事件类型之间的精确交错顺序。

工程上可以这样判断：

| 需求 | 建议 |
| --- | --- |
| 普通聊天 UI token 输出 | 使用 `stream.messages`。 |
| 需要 usage metadata | 从 message output 读取。 |
| 同时展示 text、reasoning、tool-call chunk 的严格顺序 | 处理 raw message events。 |

## 12.6 Stream Subgraphs：观察嵌套图与子 Agent

`stream.subgraphs` 用于观察 nested graph work，而不需要开发者手动解析 namespace 字符串。

每个 subgraph projection 通常包含：

- `graph_name`
- `path`
- 该 subgraph 下的 messages 等子 projection

文档说明，如果一个 named agent 通过 tool dispatch 启动，例如 Deep Agents 的 `task` tool 调用带 name 的 agent，它也会在这里以对应名称出现。打开这个子 scope 的 lifecycle event 会带有 `cause`，用于关联它是由哪个工具调用触发的。

这对多 Agent 或 subgraph 系统非常重要。没有 subgraph projection 时，开发者只能从 raw namespace 中解析嵌套路径；有了 projection，就可以直接按子图视角消费输出。

## 12.7 Stream State：状态快照

`stream.values` 用于在每一步后流式读取完整 state snapshots：

```python
for snapshot in stream.values:
    print(snapshot)
```

最终状态可以通过：

```python
final_state = stream.output
```

State streaming 适合调试和 UI 状态同步。比如一个 Agent 正在处理文档，state 中可能包含当前步骤、检索结果、草稿、审核状态和最终输出。通过 state snapshots，开发者可以看到每个 step 后状态如何变化。

不过要注意，完整 state snapshots 可能很大。生产 UI 不一定应该把整个 state 都发给前端；可以通过自定义 projection 或 lower-level streaming 只暴露必要字段。

## 12.8 同时消费多个 Projection

在 async 代码中，可以使用 `astream_events` 并通过 `asyncio.gather` 并发消费多个 projection：

```python
stream = await graph.astream_events(input, version="v3")

async def consume_messages():
    async for message in stream.messages:
        print(message.node)

async def consume_subgraphs():
    async for subgraph in stream.subgraphs:
        print(subgraph.path)

await asyncio.gather(consume_messages(), consume_subgraphs())
```

在同步代码中，如果需要严格按到达顺序消费多个 projection，可以使用：

```python
for name, item in stream.interleave("values", "messages", "subgraphs"):
    ...
```

这个区别很实用：

- 并发消费适合多个独立处理逻辑，例如一个写日志，一个更新 UI。
- `interleave` 适合需要保持事件到达顺序的同步代码。

## 12.9 Interrupt 后恢复

当 graph 因 human-in-the-loop 暂停时，可以使用：

- `stream.interrupted`
- `stream.interrupts`

来判断是否暂停以及查看 interrupt payload。

恢复时，再次调用 `stream_events(..., version="v3")`，输入 `Command(resume=...)`：

```python
from langgraph.types import Command

stream = graph.stream_events(
    Command(resume={"decisions": [{"type": "approve"}]}),
    version="v3",
)
```

文档提醒：resume 需要 graph 编译时带 checkpointer，并且 config 中带有 thread ID。这和 Persistence、Checkpointers、Interrupts 章节直接相关。没有 checkpoint，系统无法知道应该恢复哪一个暂停点。

## 12.10 直接消费 Protocol Events

如果需要底层事件，可以直接迭代 `stream`：

```python
for event in stream:
    namespace = event["params"]["namespace"]
    print(namespace, event["method"], event["params"]["data"])
```

每个事件是一个 `ProtocolEvent` envelope，包含：

| 字段 | 含义 |
| --- | --- |
| `seq` | run 内严格递增的序号，应用应使用它判断顺序。 |
| `method` | channel 名称，例如 `messages`、`values`、`updates`、`custom`、`tools`、`lifecycle`。 |
| `params.namespace` | 从 root graph 到事件来源 scope 的路径。 |
| `params.timestamp` | wall-clock milliseconds，可能漂移，不应依赖它排序。 |
| `params.data` | channel-specific payload。 |

这里最重要的是 `seq` 与 `namespace`。`seq` 是排序依据，`namespace` 表示事件来自哪个 graph/subgraph/tool scope。不要用 timestamp 判断事件顺序，因为 wall-clock 可能漂移。

## 12.11 Channels 与事件生命周期

Raw events 通过不同 channel 流动，channel 名称会出现在事件的 `method` 字段中。

主要 channel 包括：

| Channel | 作用 |
| --- | --- |
| `values` | 完整 graph state snapshots。 |
| `updates` | 每个 node 的 state deltas。 |
| `messages` | 以 content block 为中心的 chat model output。 |
| `tools` | 工具开始、输出 delta、完成和错误事件。 |
| `lifecycle` | run、subgraph、subagent 的状态变化。 |
| `checkpoints` | 用于 branching 和 time travel 的 lightweight checkpoint envelopes。 |
| `input` | human-in-the-loop 输入请求和响应。 |
| `tasks` | Pregel task 创建和结果事件。 |
| `custom` | graph code 发出的用户自定义 payload。 |
| `custom:<name>` | 应用自定义 stream transformer output。 |

Typed projections 就是从这些 channels 构建出来的。如果现有 projections 不够用，可以直接消费 raw events，或者写 custom transformer。

## 12.12 Messages Channel：Content Block 边界

`messages` channel 以 content block 为核心建模模型输出。它的事件类型包括：

- `message-start`
- `content-block-start`
- `content-block-delta`
- `content-block-finish`
- `message-finish`

Content block 有明确边界：一个 block 开始，发出零个或多个 delta，然后结束，再进入下一个 block。这个模型能统一表达：

- text token streaming
- reasoning blocks
- tool-call blocks
- multimodal content

这比直接暴露各 provider 的原始格式更稳定。不同模型供应商的 streaming 细节可能不一样，content block 让应用可以用统一方式消费。

## 12.13 Tools Channel：工具执行事件

`tools` channel 用于暴露工具执行事件，事件类型包括：

- `tool-started`
- `tool-output-delta`
- `tool-finished`
- `tool-error`

工具事件会通过 tool call ID 关联回 `messages` channel 中对应的 tool-call content block。这样，应用既能看到模型发起了哪个 tool call，也能看到工具执行的开始、输出、完成或错误。

这对 Agent UI 很有价值。用户不只想看最终答案，也可能需要看到：

- Agent 正在调用哪个工具。
- 工具是否仍在运行。
- 工具输出了哪些中间内容。
- 工具是否失败。

## 12.14 Lifecycle Channel：运行范围的状态变化

`lifecycle` channel 跟踪 root run、subgraph 和 subagent 的状态。事件类型包括：

- `started`
- `running`
- `completed`
- `failed`
- `interrupted`

Lifecycle data 还可能包含：

- `graph_name`
- `error`
- `cause`

其中 `cause` 很有用，它可以解释一个 child scope 为什么启动，例如由 parent tool call、fan-out send 或 edge transition 触发。

在复杂系统中，lifecycle events 是构建运行时间线和调试嵌套执行的基础。

## 12.15 Stream Transformers：构建自己的 Projection

Stream transformers 是 event streaming 的投影层。它们观察 protocol events，维护自己的内部状态，并把派生视图暴露给应用。

可以把 transformer 理解为：

```text
raw protocol events -> transformer -> application-specific projection
```

官方文档强调：transformers 是 observational。它们不会回调 graph runtime，也不会改变 graph 执行。它们只消费事件，并把派生值推入 `StreamChannel`、promise 或其他 projection 对象。

适合自定义 transformer 的场景包括：

- 工具活动面板。
- token usage 汇总。
- 进度事件。
- artifact 输出。
- 转换为另一种协议的 message stream。
- 对外暴露产品特定 projection。

## 12.16 Transformer 接口

自定义 transformer 实现 `StreamTransformer` 接口：

```python
class MyTransformer(StreamTransformer):
    def init(self) -> dict:
        ...

    def process(self, event: ProtocolEvent) -> bool:
        ...

    def finalize(self) -> None:
        ...

    def fail(self, err: BaseException) -> None:
        ...
```

这些方法的职责是：

| 方法 | 作用 |
| --- | --- |
| `init()` | 创建 projection 对象，用户 projection 会出现在 `stream.extensions` 下。 |
| `process(event)` | 观察每个 protocol event，必要时推送派生值。返回 false 会压制原始事件。 |
| `finalize()` | stream 成功结束时关闭或解析非 channel projection。 |
| `fail(err)` | stream 失败时把错误传播给非 channel projection。 |

通常不应该随意返回 false，除非你确实想从主事件流中隐藏原始事件。

## 12.17 `required_stream_modes`：打开底层事件源

Transformer 必须声明它需要哪些底层 Pregel stream modes。运行时会取所有 transformer 的 `required_stream_modes` 并集合作为 graph `.stream()` 的 `stream_mode` 参数。

例如要处理 custom events：

```python
class CustomTransformer(StreamTransformer):
    required_stream_modes = ("custom",)
```

这里有一个容易误解的点：`required_stream_modes` 只是告诉底层 graph 要发出哪些模式的事件，不会过滤 `process()` 收到的事件。`process()` 仍然会收到 graph 发出的每个事件，并需要自己检查 `event["method"]`。

如果某个 transformer 忘记声明需要的 mode，那么对应事件根本不会从底层 graph 发出，也就不会到达 `process()`。

## 12.18 StreamChannel：命名和非命名通道

`StreamChannel` 是 transformer 发布 streaming values 的基础对象。它总会在 `stream.extensions.<name>` 中暴露可迭代流，但构造参数会决定这些值是否也进入主事件流。

| 用法 | 行为 |
| --- | --- |
| `StreamChannel()` | 只作为 side-channel projection，不进入主 protocol event stream。 |
| `StreamChannel("tool_activity")` | 既出现在 `stream.extensions`，也作为 `custom:tool_activity` 事件进入主流。 |

命名 channel 的 payload 必须可序列化，因为每个 push 也会成为 `custom:<name>` protocol event。非命名 channel 适合保存无法序列化的 in-process handles，例如 promise、async iterable 或类实例。

这个设计让 transformer 可以同时服务两类需求：

- 应用内部消费的 side-channel。
- 需要进入主事件流、可被下游协议或远程消费者看到的 custom events。

## 12.19 注册 Transformer：调用时或编译时

Transformer 可以在两处注册：

| 注册方式 | 适合场景 |
| --- | --- |
| 调用时传入 `transformers=[...]` | 本地实验、某次 run 需要特殊 projection。 |
| 编译 graph 时传入 `transformers=[...]` | 每次 run 都应该产生该 projection。 |

调用时注册更灵活，编译时注册更一致。生产应用中，如果某个 projection 是 API 契约的一部分，建议在 compile 时注册；如果只是临时调试或某个实验功能，则可以在调用时注册。

## 12.20 Built-in ToolCallTransformer

LangGraph 提供内置 `ToolCallTransformer`。注册后，可以在普通 `StateGraph` 上暴露 `stream.tool_calls`：

```python
from langgraph.prebuilt import ToolCallTransformer

stream = graph.stream_events(
    input,
    version="v3",
    transformers=[ToolCallTransformer],
)

for tool_call in stream.tool_calls:
    print(tool_call.tool_name, tool_call.input)
```

这说明很多常见投影并不需要手写。只有当内置 projection 不能满足应用形态时，才需要自己写 transformer。

## 12.21 Event Streaming 的工程选择

可以按下面规则选择接口：

| 需求 | 建议 |
| --- | --- |
| 应用代码消费消息、状态、子图、最终输出 | 使用 event streaming。 |
| 需要直接处理 `updates`、`debug`、`tasks` 等 raw modes | 使用 lower-level streaming。 |
| 需要远程 Agent Server streaming | 使用 LangSmith Streaming API。 |
| 需要产品特定视图 | 使用 stream transformer。 |
| 需要严格事件总顺序 | 迭代 raw `stream` 或使用 `interleave`。 |
| 只需要最终结果 | 直接等待 `stream.output` 或用普通 invoke。 |

Event streaming 的价值在于把复杂事件流转成应用能直接消费的多种视图。不要为了展示聊天 token 而解析所有 raw events，也不要为了需要底层 debug 信息而强行只用 typed projection。

## 12.22 本章在整组资料中的位置

Fault tolerance 章节讲“失败后如何处理”，event streaming 章节讲“运行中如何观察”。两者都是生产级 Agent 的运行时能力。

后续学习 Streaming 页面时，需要记住本章的边界：Event streaming 是 typed projection 层，Streaming 是底层 raw graph execution events。Interrupts、subgraphs、memory 和 frontend patterns 也会依赖 streaming，因为用户界面和调试工具都需要持续观察运行状态。

## 本章小结

Event streaming 是 LangGraph 推荐的大多数应用代码使用的 in-process streaming 模型。它把 Pregel engine 产生的 raw execution events 标准化，并通过 stream transformers 暴露成 typed projections，例如 messages、values、subgraphs、interrupts、output 和 extensions。应用可以同时消费多个 projection，而不会互相消耗事件。

当你只需要展示模型输出、状态快照、子图进展或最终结果时，event streaming 比 raw streaming 更直接。当你需要底层协议事件、debug channel、tasks 或自定义 stream modes 时，可以直接迭代 protocol events 或构建 stream transformer。这个分层让 LangGraph 同时适合普通应用 UI 和复杂运行时观测。

## 参考资料

- LangChain Docs: [Event streaming](https://docs.langchain.com/oss/python/langgraph/event-streaming)
- LangChain Docs: [Streaming](https://docs.langchain.com/oss/python/langgraph/streaming)
- LangChain Docs: [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- LangChain Docs: [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- LangSmith Docs: [Streaming API](https://docs.langchain.com/langsmith/streaming)
- LangGraph Reference: [StreamTransformer](https://reference.langchain.com/python/langgraph/stream/#langgraph.stream.StreamTransformer)
