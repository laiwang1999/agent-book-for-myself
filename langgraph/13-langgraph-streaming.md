# 第 13 章 Streaming：直接消费 LangGraph 的 Stream Modes

## 导读

这一章对应 LangGraph 官方文档中的 Streaming 页面。上一章 Event Streaming 讲的是更推荐的新接口：通过 `stream_events()` 把底层事件投影成 `messages`、`values`、`subgraphs`、`output` 等类型化视图。本章讲的是更底层的 stream-mode API：通过 `graph.stream()` 和 `graph.astream()` 直接指定 `stream_mode`，消费 `updates`、`values`、`messages`、`custom`、`checkpoints`、`tasks`、`debug` 等运行时输出。

官方文档明确建议：新应用优先使用 event streaming。Streaming 页面适合在你需要直接访问 graph runtime 事件、需要指定 stream modes、需要兼容旧代码，或需要细粒度控制输出格式时阅读。

## 13.1 本章要解决的问题

Streaming API 解决的是“我要直接从 graph 运行过程中取哪些事件”的问题。它比 event streaming 更贴近底层运行模式。

| 需求 | 推荐 stream mode |
| --- | --- |
| 获取每个节点返回的 state update | `updates` |
| 获取每一步后的完整 state | `values` |
| 获取 LLM token 流 | `messages` |
| 从 node 或 tool 发出自定义进度 | `custom` |
| 观察 checkpoint 事件 | `checkpoints` |
| 观察 task 开始、结束、错误 | `tasks` |
| 获取尽可能多的调试信息 | `debug` |
| 同时拿多种事件 | 传入 `stream_mode=[...]` |

本章重点不是替代 event streaming，而是解释底层 stream modes 如何工作，以及何时直接使用它们更合适。

## 13.2 与 Event Streaming 的关系

Event streaming 和 streaming 都能让应用观察 graph 运行过程，但抽象层次不同：

| 维度 | Event streaming | Streaming |
| --- | --- | --- |
| 推荐程度 | 新应用默认推荐 | 需要底层控制时使用 |
| 入口 | `stream_events()` / `astream_events()` | `stream()` / `astream()` |
| 输出形态 | Typed projections，如 `stream.messages`、`stream.values` | Stream modes，如 `updates`、`values`、`messages` |
| 消费方式 | 分别迭代 projection | 根据 `chunk["type"]` 分支处理 |
| 适合场景 | 应用 UI、常规 token/state/subgraph 输出 | Debug、迁移、直接处理 runtime events |

可以理解为：event streaming 是更上层的“视图接口”，streaming 是更底层的“模式接口”。

## 13.3 基本用法：`stream()` 与 `astream()`

LangGraph graph 暴露两个主要 streaming 方法：

- `stream()`：同步迭代器。
- `astream()`：异步迭代器。

调用时可以传入一个或多个 stream modes：

```python
for chunk in graph.stream(
    {"topic": "ice cream"},
    stream_mode=["updates", "custom"],
    version="v2",
):
    if chunk["type"] == "updates":
        ...
    elif chunk["type"] == "custom":
        ...
```

这里有三个关键点：

1. `stream_mode` 决定要接收哪些类型的运行事件。
2. `version="v2"` 让所有输出使用统一的 `StreamPart` 格式。
3. 多个 modes 同时使用时，通过 `chunk["type"]` 区分事件来源。

## 13.4 v2 StreamPart：统一输出格式

官方文档强调，`version="v2"` 需要 LangGraph >= 1.1。v2 的核心价值是统一输出格式。无论使用一个 mode、多个 modes，还是开启 subgraph streaming，输出都是同一类结构：

```python
{
    "type": "values" | "updates" | "messages" | "custom" | "checkpoints" | "tasks" | "debug",
    "ns": (),
    "data": ...,
}
```

三个字段分别表示：

| 字段 | 含义 |
| --- | --- |
| `type` | 当前 chunk 属于哪个 stream mode。 |
| `ns` | namespace tuple；subgraph 事件会带有路径。 |
| `data` | 该 mode 的实际 payload。 |

v2 的好处是类型收窄更清楚。代码可以先判断 `chunk["type"]`，然后在对应分支里得到该 mode 的正确数据结构。

## 13.5 v1 到 v2 的迁移差异

v1 的输出会随着 stream 配置变化：

- 单一 mode 返回 raw data。
- 多 modes 返回 `(mode, data)` tuples。
- subgraph streaming 返回 `(namespace, data)` tuples。
- 多 modes + subgraphs 返回更复杂的 triples。

v2 则统一成 `StreamPart` dict。迁移时可以按这个原则改写：

| 场景 | v1 | v2 |
| --- | --- | --- |
| 单一 stream mode | raw data | `{"type", "ns", "data"}` |
| 多个 stream modes | `(mode, data)` | 通过 `chunk["type"]` 区分 |
| subgraph streaming | `(namespace, data)` | 通过 `chunk["ns"]` 区分 |
| interrupt 信息 | `__interrupt__` key | `interrupts` 字段或 `GraphOutput.interrupts` |
| Pydantic/dataclass output | plain dict | 自动转换为模型或 dataclass 实例 |

对于新代码，应直接使用 `version="v2"`，避免写依赖 v1 形态的解析逻辑。

## 13.6 Graph State：`updates` 与 `values`

`updates` 和 `values` 都用于观察 graph state，但粒度不同。

| Mode | 输出内容 | 适合场景 |
| --- | --- | --- |
| `updates` | 每个节点返回的 state delta | 看哪个节点写了什么。 |
| `values` | 每一步之后的完整 state | 看当前全局状态是什么。 |

如果一个 graph 有两个节点：

```text
refine_topic -> generate_joke
```

`updates` 可能依次输出：

```text
refine_topic updated: {"topic": "..."}
generate_joke updated: {"joke": "..."}
```

`values` 则会输出每一步后的完整 state。它更适合 UI 同步和最终状态观察，但 state 很大时也会更重。

工程上可以这样选择：

- 想调试节点写入：用 `updates`。
- 想展示完整状态：用 `values`。
- 想减少数据量：优先 `updates`。

## 13.7 LLM Tokens：`messages`

`messages` mode 用于从 graph 的任意位置流式输出 LLM token，包括 node、tool、subgraph 或 task 中的 LLM 调用。

每个 `messages` chunk 的 `data` 是：

```python
(message_chunk, metadata)
```

其中：

- `message_chunk` 是 token 或 message segment。
- `metadata` 包含 graph node、LLM invocation 等信息。

即使 LLM 调用使用 `.invoke()` 而不是 `.stream()`，LangGraph 也可以在 `messages` mode 中发出 message events。

如果某个 LLM 不是 LangChain integration，不能自动进入 `messages` mode，也可以使用 `custom` mode 手动发出 token。

## 13.8 按 LLM 调用过滤 token

当一个 graph 内有多个 LLM 调用时，`messages` mode 会把这些 token 都输出。为了区分来源，可以给 LLM invocation 加 tags。

例如一个 model 标记为 `joke`，另一个标记为 `poem`，消费时检查：

```python
if metadata["tags"] == ["joke"]:
    ...
```

这适合并行或多节点 LLM 应用。比如同一个 graph 同时生成摘要、标题和风险评估，UI 只想展示其中一部分 token，就可以按 tag 过滤。

## 13.9 排除不应流给用户的模型输出

有些 LLM 调用只是内部处理，例如结构化输出、内部笔记、路由判断。它们不应该出现在用户可见的 token stream 中。

官方文档提供了 `nostream` tag。带有 `nostream` 的 LLM invocation 仍然会执行并产生结果，但不会在 `stream_mode="messages"` 中输出 token。

适合使用 `nostream` 的场景包括：

- 内部分类或 routing。
- 结构化输出解析。
- 私有思考或中间草稿。
- 同一内容已经通过 custom channel 展示，避免重复输出。

这对产品 UI 很重要。不是所有模型输出都应该让用户看到。

## 13.10 按节点过滤 token

除了按 tags 过滤，还可以按 `metadata["langgraph_node"]` 过滤 token。这样可以只展示来自特定节点的 LLM 输出。

例如 graph 中有 `write_joke` 和 `write_poem` 两个节点，消费时只处理：

```python
metadata["langgraph_node"] == "write_poem"
```

这种方式适合节点职责清晰的 graph。它比 tag 更依赖 graph 结构；tag 更适合跨节点、跨模型标注同一类输出。

## 13.11 Custom Data：从 Node 或 Tool 发出自定义事件

`custom` mode 用于从 node 或 tool 中发出用户自定义数据。写入方式是：

```python
from langgraph.config import get_stream_writer

writer = get_stream_writer()
writer({"status": "thinking of a joke..."})
```

调用 graph 时设置：

```python
stream_mode="custom"
```

Custom data 适合：

- 进度提示。
- 工具中间状态。
- 非 LangChain LLM 的 token。
- 产品自定义 UI 事件。
- 业务级状态，如“已检索 20/100 条记录”。

需要注意：Python < 3.11 的 async 代码中，`get_stream_writer()` 不能正常使用，需要显式把 `writer` 参数传给 node 或 tool。

## 13.12 Subgraph Outputs：通过 namespace 区分来源

如果要把 subgraph 输出也加入 stream，需要在 `.stream()` 中设置：

```python
subgraphs=True
```

在 v2 中，subgraph events 仍然使用 `StreamPart` 格式，但 `ns` 字段会标识来源：

```python
chunk["ns"]  # () for root, ("node_name:<task_id>",) for subgraph
```

这让父图和子图输出可以在同一个 stream 中被消费，而不会混淆。

工程上，subgraph streaming 适合：

- 展示多层 workflow 进度。
- 调试 subgraph 状态更新。
- 区分 root graph 与 nested graph 输出。
- 观察 subagent 的执行路径。

## 13.13 Checkpoints、Tasks 与 Debug

当 graph 编译时带有 checkpointer，可以使用 `checkpoints` 和 `tasks` modes。

| Mode | 作用 | 前提 |
| --- | --- | --- |
| `checkpoints` | 流式接收 checkpoint events，格式类似 `get_state()` | 需要 checkpointer |
| `tasks` | 接收 task start/finish events，包括结果和错误 | 需要 checkpointer |
| `debug` | 尽可能多地输出执行信息，包含 checkpoints、tasks 和额外 metadata | 不一定只限于某个子集 |

选择建议：

- 只想观察状态恢复边界：用 `checkpoints`。
- 想知道哪个 task 启动、完成、失败：用 `tasks`。
- 需要最大量调试信息：用 `debug`。
- 生产 UI 不要默认用 `debug`，它可能输出过多内部信息。

## 13.14 多个 Modes 同时使用

`stream_mode` 可以是 list：

```python
stream_mode=["updates", "custom"]
```

在 v2 中，每个 chunk 都是统一结构，通过 `chunk["type"]` 判断它来自哪个 mode。

这很适合实际 UI：

- `updates` 更新状态面板。
- `custom` 显示进度提示。
- `messages` 展示模型 token。
- `tasks` 记录节点执行情况。

但也要避免把所有 modes 都打开。Streaming 输出越多，处理逻辑越复杂，数据量越大。应该只打开 UI 或调试真正需要的 modes。

## 13.15 使用任意 LLM：用 `custom` 桥接

如果某个 LLM API 不实现 LangChain chat model interface，就不能直接通过 `messages` mode 自动流式输出。但可以用 `custom` mode 手动桥接。

模式是：

1. 在 node 中调用任意 streaming LLM client。
2. 迭代该 client 返回的 chunks。
3. 使用 `get_stream_writer()` 把 chunk 写入 `custom` stream。
4. 调用 graph 时使用 `stream_mode="custom"`。

这种方式让 LangGraph 不被某个 LLM SDK 限制。即使使用自定义模型服务、内部模型网关或原生 OpenAI client，也可以把 token 或中间输出接入 LangGraph stream。

## 13.16 禁用特定 Chat Model 的 Streaming

有些应用会混用支持 streaming 和不支持 streaming 的模型。对不支持 streaming 的模型，需要显式禁用 streaming：

```python
model = init_chat_model("claude-sonnet-4-6", streaming=False)
```

如果某个 chat model integration 不支持 `streaming` 参数，可以使用 base class 上的 `disable_streaming=True`。

这避免了系统错误地尝试从不支持 streaming 的模型拉取 token，也能让内部模型调用保持非流式执行。

## 13.17 v2 Invoke Format：`GraphOutput`

当 `invoke()` 或 `ainvoke()` 传入 `version="v2"` 时，返回的是 `GraphOutput` 对象，而不是普通 dict。

它包含：

| 属性 | 含义 |
| --- | --- |
| `.value` | graph 输出，可以是 dict、Pydantic model 或 dataclass。 |
| `.interrupts` | interrupt tuple，没有 interrupt 时为空。 |

旧的 dict-style 访问仍然为了兼容保留，但已经 deprecated。新代码应该使用：

```python
result.value
result.interrupts
```

这让输出 state 和 interrupt metadata 分离，避免把 `__interrupt__` 混在业务 state 中。

## 13.18 Pydantic 与 Dataclass State Coercion

在 v2 `values` mode 中，如果 graph state 是 Pydantic model 或 dataclass，输出会自动转换成正确类型。

这让类型化 state 的开发体验更好。开发者不需要手动把 dict 转换回 model，也能让编辑器和类型检查更容易理解输出结构。

这也强化了一个方向：LangGraph v2 更强调统一输出、类型清晰和 interrupt metadata 分离。

## 13.19 Python < 3.11 的 Async 限制

Python 3.11 之前，`asyncio` tasks 不支持 `context` 参数，会影响 LangGraph 自动传播 context。这对 streaming 有两个影响：

1. Async LLM 调用中必须显式传入 `RunnableConfig`，否则 callbacks 无法正确传播。
2. Async node 或 tool 中不能使用 `get_stream_writer()`，需要显式声明 `writer: StreamWriter` 参数，由 LangGraph 注入。

因此，工程上建议使用 Python 3.11+。如果必须使用更旧版本，就要在 async node 中按文档方式显式传递 config 或 writer。

## 13.20 Streaming 的工程选择

选择 streaming 接口时，可以按下面规则判断：

| 需求 | 建议 |
| --- | --- |
| 新应用常规 UI 输出 | 优先 event streaming。 |
| 需要直接处理 runtime stream modes | 使用本章的 streaming API。 |
| 需要完整 state 每步更新 | `values`。 |
| 需要节点级 delta | `updates`。 |
| 需要 LLM token | `messages`。 |
| 需要自定义进度或外部 LLM token | `custom`。 |
| 需要 checkpoint/task/debug 数据 | `checkpoints`、`tasks`、`debug`。 |
| 需要 subgraph 输出 | `subgraphs=True` 并读取 `ns`。 |

Event streaming 让应用更容易消费常见投影；stream-mode API 则让你更直接控制底层事件类型。二者不是互斥关系，而是不同抽象层次。

## 13.21 本章在整组资料中的位置

上一章 Event streaming 讲 typed projections；本章 Streaming 讲 stream modes。它们共同构成 LangGraph 的运行时观察能力。

后续学习 interrupts、time travel、memory、subgraphs 和 frontend patterns 时，这些 streaming 能力会反复出现。用户界面需要 token 和进度，调试工具需要 state 和 tasks，生产观测需要 checkpoint、debug 和 custom events。

## 本章小结

Streaming 页面讲的是 LangGraph 的 stream-mode API。通过 `graph.stream()` 或 `graph.astream()`，开发者可以选择 `updates`、`values`、`messages`、`custom`、`checkpoints`、`tasks`、`debug` 等模式，直接消费 graph 执行过程中的不同数据。`version="v2"` 提供统一的 `StreamPart` 输出格式，用 `type` 区分 mode，用 `ns` 区分 root graph 与 subgraph，用 `data` 承载实际 payload。

新应用一般优先使用 event streaming；当你需要直接处理底层 stream modes、调试细节、custom events、checkpoint/task/debug 输出，或迁移旧代码时，本章的 streaming API 就是正确入口。

## 参考资料

- LangChain Docs: [Streaming](https://docs.langchain.com/oss/python/langgraph/streaming)
- LangChain Docs: [Event streaming](https://docs.langchain.com/oss/python/langgraph/event-streaming)
- LangChain Docs: [Subgraphs](https://docs.langchain.com/oss/python/langgraph/subgraphs)
- LangChain Docs: [Checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers)
- LangChain Docs: [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- LangGraph Reference: [StreamPart](https://reference.langchain.com/python/langgraph/types/#langgraph.types.StreamPart)
