# 第 11 章 Streaming：理解 Agent 运行时的底层流模式

## 导读

这一章对应 LangChain 官方文档中的 Streaming 页面。上一章讲 Event Streaming，也就是 `stream_events(..., version="v3")` 提供的 typed projection API。官方文档明确建议：新应用优先使用 Event Streaming，因为它把 messages、tool calls、values、subgraphs 等视图拆成独立迭代器，更适合前端和应用消费。

本章仍然重要，因为它解释了更底层的 streaming modes：`updates`、`messages` 和 `custom`。这些模式直接反映 Agent 或 LangGraph 运行中的状态更新、LLM token、工具进度、自定义信号、human-in-the-loop interrupt、sub-agent 输出，以及 v2 统一 chunk 格式。

可以把上一章理解为“应用层 streaming API”，把本章理解为“运行时 stream modes 手册”。当你需要调试底层 graph、理解工具调用 chunk、组合多个 stream mode，或兼容旧代码时，本章非常有用。

## 11.1 本章要解决的问题

Streaming 页面主要回答这些问题：

| 问题 | 对应机制 |
| --- | --- |
| 新应用应该用什么？ | 优先用 Event Streaming。 |
| 底层 streaming 支持哪些 mode？ | `updates`、`messages`、`custom`。 |
| 如何观察 Agent 进度？ | `stream_mode="updates"`。 |
| 如何流式读取 LLM token？ | `stream_mode="messages"`。 |
| 如何从工具或节点发出自定义进度？ | `get_stream_writer()` + `stream_mode="custom"`。 |
| 如何同时看多类事件？ | `stream_mode=["updates", "custom"]` 等列表形式。 |
| 如何处理 reasoning、tool calls、HITL、sub-agents？ | 通过 messages、updates、subgraphs 和 interrupt 数据组合。 |
| 什么时候禁用 streaming？ | 多 Agent 控制、模型不支持 streaming、部署时不想暴露某些输出。 |
| v2 streaming format 解决什么？ | 用统一 `StreamPart` 格式替代不同 mode 的 tuple 拆包。 |

本章重点是理解 stream mode 的语义，而不是把它作为新前端的首选 API。

## 11.2 Event Streaming 与 Streaming 的分工

两页文档容易混淆，可以先明确边界。

| 页面 | 主要接口 | 适合读者 |
| --- | --- | --- |
| Event Streaming | `stream_events(..., version="v3")` | 构建 Agent UI、应用事件流、typed projections。 |
| Streaming | `stream(...)` / `astream(...)` + `stream_mode` | 理解底层模式、调试 graph、兼容旧代码。 |

Event Streaming 给你的是 typed projections，例如 `stream.messages`、`stream.tool_calls`、`stream.values`、`stream.subagents`。Streaming 页面讲的是 mode chunk，例如 `updates`、`messages`、`custom`。

新应用优先 Event Streaming；当你需要理解 projection 背后的 stream modes，或需要直接使用 `agent.stream(...)` 时，再看本章。

## 11.3 三种核心 Stream Mode

Streaming 页面列出三种主要 stream mode：

| Mode | 含义 | 典型用途 |
| --- | --- | --- |
| `updates` | 每个 Agent step 后的 state update。 | 展示 Agent progress、工具调用完成、最终消息。 |
| `messages` | 任意 graph node 中 LLM 调用产生的 token 和 metadata。 | 流式文本、tool call chunks、reasoning blocks。 |
| `custom` | 由 graph node 或 tool 通过 stream writer 发出的任意数据。 | 工具进度、业务状态、长任务进度条。 |

这三类信息回答的是不同问题：

- `updates` 回答“Agent 到哪一步了”。
- `messages` 回答“模型正在生成什么”。
- `custom` 回答“我的业务逻辑想额外告诉外部什么”。

复杂 Agent 通常需要组合使用，而不是只选一个。

## 11.4 `updates`：按 Agent Step 观察进度

使用 `stream_mode="updates"` 可以在每个 Agent step 后收到更新。一个最小工具调用流程通常会出现三类更新：

1. Model node：模型生成 tool call。
2. Tools node：工具执行并返回 `ToolMessage`。
3. Model node：模型基于工具结果生成最终回答。

示意：

```python
stream = agent.stream(
    {"messages": [{"role": "user", "content": "What is the weather in SF?"}]},
    config={"configurable": {"thread_id": "some-thread"}},
    stream_mode="updates",
)

for chunk in stream:
    print(chunk)
```

在生产中，`thread_id` 与 streaming mode 是独立概念。你可以同时传：

- `thread_id`：用于 checkpoint 和 follow-up turn。
- `context`：用于每次运行传入工具可读取的上下文。
- `stream_mode`：用于选择本次想观察什么。

如果希望 conversation history 被持久化，Agent 必须配置 checkpointer。本地需要显式传入，例如 `InMemorySaver()`；部署到 LangSmith 时通常自动配置。

## 11.5 `messages`：流式读取 LLM Token 和 Metadata

使用 `stream_mode="messages"` 可以读取 LLM 生成过程中的 message chunks。

```python
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "What is the weather in SF?"}]},
    stream_mode="messages",
    version="v2",
):
    if chunk["type"] == "messages":
        token, metadata = chunk["data"]
        print(metadata["langgraph_node"], token.content_blocks)
```

这里返回的不是单纯字符串，而是 token/message chunk 加 metadata。Metadata 可以告诉你：

- 这个 token 来自哪个 graph node。
- 在 sub-agent 场景中，可能来自哪个 agent。
- 当前输出是否属于 tool call chunk。
- 内容块类型是什么。

这也是为什么前端不应该假设 streaming 一定只是文本 token。模型可能先流出 tool call JSON 片段，再流出最终文本。

## 11.6 Tool Call Chunk：工具参数是逐步生成的

当模型流式生成工具调用时，`messages` mode 中可能看到 `tool_call_chunk`。工具名、ID、参数 JSON 往往不是一次完整出现，而是多个 chunk 逐步拼出。

示意输出可能类似：

```text
tool_call_chunk: name=get_weather, args=""
tool_call_chunk: args="{"
tool_call_chunk: args="city"
tool_call_chunk: args=":"
tool_call_chunk: args="San Francisco"
tool_call_chunk: args="}"
```

这意味着：

- 不要把每个 chunk 当完整工具调用。
- 不要在参数 JSON 未完整时执行工具。
- 如果需要最终 parsed tool call，应等待 completed message 或从 state update 中读取。
- 如果要自己聚合 chunk，需要等 `chunk_position == "last"` 或对应结束信号。

Event Streaming 的 `message.tool_calls` 和 `stream.tool_calls` 对这类细节做了更友好的封装；底层 Streaming 则让你看到原始流动过程。

## 11.7 `custom`：工具和节点主动发出业务进度

工具执行过程中，有时需要主动告诉外部“我正在做什么”。可以使用 `get_stream_writer()`。

```python
from langgraph.config import get_stream_writer

def get_weather(city: str) -> str:
    """Get weather for a given city."""
    writer = get_stream_writer()
    writer(f"Looking up data for city: {city}")
    writer(f"Acquired data for city: {city}")
    return f"It's always sunny in {city}!"
```

调用：

```python
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "What is the weather in SF?"}]},
    stream_mode="custom",
    version="v2",
):
    if chunk["type"] == "custom":
        print(chunk["data"])
```

适合 custom updates 的场景：

- 文件上传进度。
- 多文档处理进度。
- 数据抓取进度。
- 长时间工具执行阶段。
- 外部 API 分页查询。
- 后台任务状态。

注意：如果工具内部调用 `get_stream_writer()`，该工具需要运行在 LangGraph execution context 中。离开 Agent/Graph 单独调用该工具时，writer 可能不可用。

## 11.8 多 Stream Mode：同时看状态和业务进度

可以一次指定多个 stream mode：

```python
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "What is the weather in SF?"}]},
    stream_mode=["updates", "custom"],
    version="v2",
):
    print(chunk["type"])
    print(chunk["data"])
```

在 v2 格式中，每个 chunk 都是统一的 `StreamPart` dict：

| 字段 | 含义 |
| --- | --- |
| `type` | 当前 chunk 属于哪个 mode，例如 `updates` 或 `custom`。 |
| `ns` | namespace，用于区分 subgraph 或 nested run。 |
| `data` | 当前 mode 的实际 payload。 |

这比旧版 tuple 形式更容易处理。应用可以根据 `chunk["type"]` 分发到不同处理函数。

## 11.9 Reasoning Tokens：推理内容也是 Content Block

某些模型会在最终回答前输出 thinking / reasoning tokens。Streaming 页面说明，可以通过过滤标准 content blocks 中 `type == "reasoning"` 的内容读取这些 tokens。

使用 Event Streaming 时可以直接：

```python
stream = agent.stream_events(input, version="v3")

for message in stream.messages:
    for token in message.reasoning:
        print(f"[thinking] {token}", end="")
    for token in message.text:
        print(token, end="", flush=True)
```

底层 `messages` mode 中，也可以检查 token 的 `content_blocks`。

工程上要注意：

- Reasoning output 需要模型支持并显式开启。
- 不同 provider 的原始格式不同，LangChain 会标准化为 reasoning content block。
- 产品上是否展示 reasoning，需要考虑安全、隐私和用户体验。
- 如果模型不支持 reasoning，不应把缺失视为错误。

## 11.10 获取 Completed Messages 的两条路径

流式 token 不等于完整 message。很多时候你既想展示增量，又想在消息完成后拿到完整 `AIMessage` 或 `ToolMessage`。

文档给出两种思路：

| 场景 | 做法 |
| --- | --- |
| 完整消息会写入 Agent state | 使用 `stream_mode=["messages", "updates"]`，从 `updates` 中读取 completed messages。 |
| 完整消息不在 state updates 中 | 使用 custom updates，或在 streaming loop 内聚合 `AIMessageChunk`。 |

这对 tool call 特别重要。模型生成工具参数时你会看到多个 `tool_call_chunk`，但真正执行工具前需要完整 parsed tool call。最稳妥的方法是从 completed message 或 state update 读取。

如果你手工聚合 chunk，要在消息结束时检查完整对象，例如：

```python
full_message = token if full_message is None else full_message + token
if token.chunk_position == "last":
    if full_message.tool_calls:
        print(full_message.tool_calls)
    full_message = None
```

## 11.11 Streaming with Human-in-the-loop

Human-in-the-loop 场景下，streaming 要能处理 interrupts。文档中的流程是：

1. 创建带 `HumanInTheLoopMiddleware` 和 checkpointer 的 agent。
2. 用 `stream_mode=["messages", "updates"]` 运行。
3. 在 `updates` 中收集 `__interrupt__`。
4. 根据 interrupt 生成人工决策。
5. 用 `Command(resume=decisions)` 恢复同一个 streaming loop。

关键点是：HITL 需要 checkpointer 和 thread id。否则暂停后无法可靠恢复。

人工决策顺序也很重要。文档特别说明，decision 的顺序必须和收集到的 action order 一致。例如模型并行提出两个工具调用，人工可以对第一个 edit，对第二个 approve；恢复时这两个 decision 必须按原顺序对应。

这说明 streaming 不只是展示 token。它也承载 Agent 控制流：暂停、展示审批项、收集决策、恢复执行。

## 11.12 Streaming from Sub-agents

当一个 Agent 内部调用另一个 Agent 时，多个 LLM 可能同时或连续输出。为了区分来源，应给每个 agent 设置 `name`。

```python
weather_agent = create_agent(
    model=weather_model,
    tools=[get_weather],
    name="weather_agent",
)

supervisor = create_agent(
    model=supervisor_model,
    tools=[call_weather_agent],
    name="supervisor",
)
```

调用 stream 时设置 `subgraphs=True`：

```python
for chunk in supervisor.stream(
    {"messages": [{"role": "user", "content": "What is the weather in Boston?"}]},
    stream_mode=["messages", "updates"],
    subgraphs=True,
    version="v2",
):
    ...
```

在 `messages` mode 的 metadata 中，可以读取 `lc_agent_name`，从而知道当前 token 来自 `supervisor` 还是 `weather_agent`。

这对 multi-agent UI 很重要。没有 agent name，用户和开发者都很难判断当前输出来自哪个模型调用。

## 11.13 Disable Streaming：不是所有模型输出都应该流出

有些场景需要禁用单个模型的 token streaming：

- Multi-agent 系统中，只希望 supervisor 输出给用户，内部 specialist 不直接流出。
- 混用支持 streaming 和不支持 streaming 的模型。
- 部署到 LangSmith 时，不希望某些模型输出流到客户端。
- Guardrail、审查模型、分类模型等内部调用不应展示给用户。

可以初始化模型时设置：

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="gpt-5.5",
    streaming=False,
)
```

不是所有 chat model integration 都支持 `streaming` 参数。如果不支持，可以使用 base class 提供的 `disable_streaming=True`。

工程上，内部模型是否 streaming 是产品和安全决策，不只是技术开关。

## 11.14 v2 Streaming Format：统一 Chunk 结构

Streaming 页面说明，`version="v2"` 需要 LangGraph 1.1+。它把不同 stream modes 统一成同一种输出结构：

```python
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "What is the weather in SF?"}]},
    stream_mode=["updates", "custom"],
    version="v2",
):
    print(chunk["type"])
    print(chunk["data"])
```

统一格式的好处是：

- 不再根据 mode 写不同 tuple unpacking。
- 多 mode 时更容易分发。
- `type`、`ns`、`data` 结构一致。
- 子图和 namespace 信息更容易处理。

v2 还改进了 `invoke()`，它会返回 `GraphOutput`，用 `.value` 和 `.interrupts` 分离最终 state 与 interrupt metadata。

如果新代码仍直接使用 `stream()` 而不是 Event Streaming，建议使用 v2 格式。

## 11.15 v1、v2 与 v3：如何理解版本关系

可以用三个层次理解：

| 版本/接口 | 定位 |
| --- | --- |
| v1 stream format | 旧格式，不同 mode 可能有不同输出形状。 |
| v2 stream format | `stream()` / `astream()` 的统一 `StreamPart` dict。 |
| v3 Event Streaming | `stream_events()` 的 typed projection API。 |

新应用优先 v3 Event Streaming。如果你需要底层 mode，选择 v2。尽量避免在新代码中围绕 v1 tuple shape 做复杂逻辑。

## 11.16 实践清单：选择正确 Streaming 方式

| 目标 | 推荐 |
| --- | --- |
| 构建前端 Agent UI | Event Streaming。 |
| 展示模型文本 | `stream.messages` 或 `stream_mode="messages"`。 |
| 展示工具执行生命周期 | Event Streaming 的 `stream.tool_calls`，或底层 `updates`。 |
| 展示工具内部进度 | `custom` stream mode 或 Event Streaming extensions。 |
| 调试每个 Agent step | `stream_mode="updates"`。 |
| 同时看 state 和 custom progress | `stream_mode=["updates", "custom"]` + v2。 |
| HITL 审批流 | `updates` 中收集 interrupts，`Command(resume=...)` 恢复。 |
| 多 Agent 输出区分 | 设置 agent `name`，并开启 `subgraphs=True`。 |
| 不想暴露内部模型输出 | 对内部模型设置 `streaming=False` 或 `disable_streaming=True`。 |

Streaming 的设计应服务用户体验、调试和安全边界，而不是为了“能流式就流式”。

## 11.17 本章在整组资料中的位置

上一章 Event Streaming 是应用层首选接口。本章解释底层 stream modes 和旧/新格式关系。后续 Structured output、Middleware、Human-in-the-loop、Frontend、Observability 等章节都会用到 streaming 的概念。

理解本章后，读者应能回答：

- `updates`、`messages`、`custom` 有什么区别。
- 为什么工具调用参数会以 chunk 形式出现。
- 如何同时看 token 和 completed messages。
- Human-in-the-loop 为什么依赖 `updates` 和 checkpoint。
- 多 Agent streaming 为什么要设置 `name` 和 `subgraphs=True`。
- 什么时候应禁用某个模型的 streaming。

## 本章小结

LangChain Streaming 页面讲的是底层 stream modes：`updates` 用于 Agent step 进度，`messages` 用于 LLM token 和 metadata，`custom` 用于用户定义的工具或节点进度。它还展示了 reasoning tokens、tool call chunks、completed messages、human-in-the-loop interrupts、sub-agent streaming、禁用 streaming，以及 v2 统一 `StreamPart` 格式。

新应用应优先使用 Event Streaming 的 typed projections；但理解本章能帮助你调试底层 Agent 运行、兼容旧代码、处理多 mode 流、读取 completed messages、管理 interrupt 恢复和区分多 Agent 输出。Streaming 不只是 token 输出，它是 Agent 运行时状态、控制流和用户体验之间的桥梁。

## 参考资料

- LangChain Docs: [Streaming](https://docs.langchain.com/oss/python/langchain/streaming)
- LangChain Docs: [Event streaming](https://docs.langchain.com/oss/python/langchain/event-streaming)
- LangChain Docs: [Messages](https://docs.langchain.com/oss/python/langchain/messages)
- LangChain Docs: [Tools](https://docs.langchain.com/oss/python/langchain/tools)
- LangChain Docs: [Short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)
- LangChain Docs: [Human-in-the-loop](https://docs.langchain.com/oss/python/langchain/human-in-the-loop)
- LangChain Docs: [Frontend streaming](https://docs.langchain.com/oss/python/langchain/frontend/overview)
- LangGraph Docs: [Streaming](https://docs.langchain.com/oss/python/langgraph/streaming)
