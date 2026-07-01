# 第 10 章 Event Streaming：用 Typed Projections 观察 Agent 运行

## 导读

这一章对应 LangChain 官方文档中的 Event streaming 页面。前面第 9 章讲 Short-term memory，解释 Agent 如何在 thread 中保存 state 和 messages；本章讲另一件同样关键的事：Agent 运行时，应用如何实时看到发生了什么。

LangChain agents 构建在 LangGraph 之上，因此继承了 LangGraph 的 streaming stack。但在应用和前端开发中，直接解析底层 stream-mode tuple 往往太底层。Event Streaming 提供了更适合 Agent 的接口：`stream_events(..., version="v3")` 返回一个 run object，这个对象暴露一组 typed projections，例如 `stream.messages`、`stream.tool_calls`、`stream.values`、`stream.output`、`stream.subagents` 和 `stream.extensions`。

本章的核心问题是：如何把一个正在运行的 Agent 转成可消费、可展示、可调试的事件流。它不是只为了逐字输出文本，更重要的是把模型消息、reasoning、tool call、工具执行生命周期、state snapshots、子 Agent 和自定义进度拆成独立通道。

## 10.1 本章要解决的问题

Event streaming 页面主要回答这些问题：

| 问题 | 对应机制 |
| --- | --- |
| 推荐使用哪个事件流接口？ | `stream_events(..., version="v3")`。 |
| 什么是 projection？ | 从同一事件流中抽出的 typed view，例如 messages、tool_calls、values。 |
| 如何流式读取模型文本？ | 使用 `stream.messages` 和 `message.text`。 |
| 如何读取 reasoning 内容？ | 使用 `message.reasoning`，前提是模型提供 reasoning blocks。 |
| 如何观察 tool call？ | 用 `message.tool_calls` 看模型生成 tool call，用 `stream.tool_calls` 看工具执行生命周期。 |
| 如何观察 sub-agents？ | 使用 `stream.subagents` 或更通用的 `stream.subgraphs`。 |
| 如何读取 state 和最终输出？ | 使用 `stream.values` 和 `stream.output`。 |
| 如何同时消费多个 projection？ | async 用 `asyncio.gather`，sync 用 `stream.interleave(...)`。 |
| 如何扩展事件流？ | 使用 custom stream transformers 或 middleware-registered transformers。 |

这章把 streaming 当作运行时可观测性和 UI 数据管道，而不仅是文本打字机效果。

## 10.2 为什么 Event Streaming 是 Agent 应用的默认选择

官方页面明确建议：对于大多数 application 和 frontend use cases，使用 Event Streaming，即：

```python
stream = agent.stream_events(input, version="v3")
```

原因是 Agent 运行时包含多类事件：

- 模型开始输出文本。
- 模型生成 tool call 参数。
- 工具开始执行。
- 工具输出增量。
- 工具报错。
- State 更新。
- 子 Agent 或 subgraph 运行。
- 自定义进度事件。

如果只用一个普通 token stream，前端只能看到文本；如果直接消费底层 protocol events，应用又需要自己解析 envelope、namespace 和 data。Event Streaming 通过 typed projections 把这些不同信号拆开，让每个 UI 或后端消费者只关心自己需要的视图。

这也是它和底层 Streaming 页的区别：底层 streaming modes 更接近 Pregel runtime；Event Streaming 更接近 Agent 应用消费层。

## 10.3 最小示例：流式读取 Agent 回复

一个最小 weather agent：

```python
from langchain.agents import create_agent

def get_weather(city: str) -> str:
    """Get weather for a city."""
    return f"It's always sunny in {city}!"

agent = create_agent(
    model="gpt-5-nano",
    tools=[get_weather],
)
```

使用 event streaming：

```python
stream = agent.stream_events({
    "messages": [{"role": "user", "content": "What is the weather in SF?"}],
}, version="v3")

for message in stream.messages:
    for delta in message.text:
        print(delta, end="", flush=True)

final_state = stream.output
```

这里有两个输出层次：

| 输出 | 含义 |
| --- | --- |
| `message.text` | 每次模型调用的文本增量。 |
| `stream.output` | Agent 运行结束后的最终 state。 |

这说明 Event Streaming 同时支持“边生成边显示”和“结束后读取最终状态”。

## 10.4 Projection：同一事件流的不同视图

Event Streaming 的核心概念是 projection。一个 run object 可以暴露多种 typed projections：

| Projection | 用途 |
| --- | --- |
| `for event in stream` | 原始 protocol events，包含完整 envelope 和所有 channel。 |
| `stream.messages` | 每次 LLM 调用的模型消息流。 |
| `message.text` | 某条模型消息的文本增量和最终文本。 |
| `message.reasoning` | 支持 reasoning blocks 的模型输出的推理增量。 |
| `message.tool_calls` | 模型生成 tool call 时的参数 chunk 和最终 tool calls。 |
| `message.output` | 模型调用完成后的最终 message object。 |
| `stream.values` | Agent state snapshots。 |
| `stream.output` | 最终 Agent state。 |
| `stream.subgraphs` | 嵌套 graph runs，包括 sub-agents 和普通 subgraphs。 |
| `stream.subagents` | 命名 `create_agent` 子 Agent 的聚焦视图。 |
| `stream.tool_calls` | 工具执行生命周期、输入、输出增量、最终输出和错误。 |
| `stream.extensions` | 自定义 transformer projection。 |

Projection 的价值在于隔离关注点。前端消息面板可以只消费 `stream.messages`；工具面板可以消费 `stream.tool_calls`；调试面板可以消费 `stream.values`；监控系统可以消费 raw events 或 custom projection。

## 10.5 `stream.messages`：每次 LLM 调用的消息流

如果只关心模型输出，用 `stream.messages`。

```python
stream = agent.stream_events(input, version="v3")

for message in stream.messages:
    print(f"[{message.node}] ", end="")
    for delta in message.text:
        print(delta, end="", flush=True)

    full_message = message.output
    usage = full_message.usage_metadata
    if usage:
        print(usage)
```

`stream.messages` 会产生 `ChatModelStream` 对象。每个对象对应一次 LLM 调用，并暴露：

| 属性 | 含义 |
| --- | --- |
| `message.node` | 哪个 node 产生了这次模型调用。 |
| `message.text` | 文本增量和最终文本。 |
| `message.reasoning` | reasoning 增量。 |
| `message.tool_calls` | tool call chunk 和最终 tool calls。 |
| `message.output` | 最终 `AIMessage`。 |

`message.output` 很重要，因为它包含 provider-specific content blocks 和 usage metadata。实时 UI 可能只需要 `message.text`；成本统计和调试通常要读取 `message.output.usage_metadata`。

## 10.6 Reasoning Content：不是所有模型都有

Reasoning content 使用与 text 类似的流式形状，但只有在选定模型暴露 reasoning blocks 时才可用。

```python
stream = agent.stream_events(input, version="v3")

for message in stream.messages:
    for delta in message.reasoning:
        print(f"[thinking] {delta}", end="", flush=True)

    for delta in message.text:
        print(delta, end="", flush=True)
```

工程上要注意：

- 不是所有模型支持 reasoning output。
- 有的 provider 需要额外配置 reasoning mode 或 reasoning effort。
- Reasoning 内容可能有安全、隐私或产品展示限制。
- 前端是否展示 reasoning，应根据产品策略决定。

不要把 reasoning projection 当成稳定存在的字段。应用应做好无 reasoning 输出的情况。

## 10.7 Tool Calls：模型生成和工具执行是两条不同 Projection

Event Streaming 中有两个与工具相关的 projection：

| Projection | 观察对象 |
| --- | --- |
| `message.tool_calls` | 模型正在生成 tool call 参数时的 chunk，以及最终 tool calls。 |
| `stream.tool_calls` | 工具开始执行后的 lifecycle，包括输入、输出增量、最终输出和错误。 |

模型生成 tool call：

```python
stream = agent.stream_events(input, version="v3")

for message in stream.messages:
    for chunk in message.tool_calls:
        print(f"tool call chunk: {chunk}")

    finalized = message.tool_calls.get()
    if finalized:
        print(f"finalized tool calls: {finalized}")
```

工具执行生命周期：

```python
for call in stream.tool_calls:
    print(f"{call.tool_name}({call.input})")
    for delta in call.output_deltas:
        print(delta, end="", flush=True)
    print(call.output, call.error)
```

这一区分很关键。`message.tool_calls` 说明模型“想调用什么”；`stream.tool_calls` 说明系统“实际执行了什么以及结果如何”。二者都需要观察，才能完整解释 Agent 行为。

## 10.8 Tool Call UI：从黑盒变成可解释步骤

对于前端来说，工具调用事件可以用来构建更透明的 Agent UI：

- 显示“正在搜索资料”。
- 显示工具名称和输入摘要。
- 显示工具输出进度。
- 在工具失败时展示错误。
- 对高风险工具调用弹出审批。
- 把工具结果折叠为可展开面板。

一个成熟 Agent UI 不应只显示最后回答。用户需要知道 Agent 做了哪些外部动作，尤其是搜索、文件写入、数据库修改、发消息、下单、付款等高影响操作。

Event Streaming 的 `stream.tool_calls` 为这种 UI 提供了结构化数据，而不是让前端从自然语言里猜 Agent 正在做什么。

## 10.9 Streaming Sub-agents：区分主 Agent 与子 Agent

当一个 `create_agent` 调用另一个具名 `create_agent` 时，内部 Agent 的事件会在嵌套 namespace 中流出。给子 Agent 设置 `name=` 后，可以通过 `stream.subagents` 聚焦读取。

示例结构：

```python
weather_agent = create_agent(
    model=init_chat_model("openai:gpt-5.5"),
    tools=[get_weather],
    name="weather_agent",
)

def call_weather(query: str) -> str:
    """Query the weather agent."""
    result = weather_agent.invoke({"messages": [{"role": "user", "content": query}]})
    return result["messages"][-1].text

supervisor = create_agent(
    model=init_chat_model("openai:gpt-5.5"),
    tools=[call_weather],
    name="supervisor",
)
```

读取子 Agent：

```python
stream = supervisor.stream_events(
    {"messages": [{"role": "user", "content": "What's the weather in Boston?"}]},
    version="v3",
)

for subagent in stream.subagents:
    print(f"{subagent.name}: ", end="")
    for message in subagent.messages:
        for token in message.text:
            print(token, end="", flush=True)
    print()
```

每个 subagent handle 暴露自己的：

- `messages`。
- `values`。
- `tool_calls`。
- `output`。
- `name`。
- `cause`，也就是触发这个子 Agent 的 tool call。

这对 multi-agent UI 很重要。你可以给不同 Agent 独立标签，展示谁在执行什么，而不是把所有 token 混成一条流。

## 10.10 `stream.subagents` 与 `stream.subgraphs`

页面区分了两个 projection：

| Projection | 覆盖范围 |
| --- | --- |
| `stream.subagents` | 只关注命名 `create_agent` 子 Agent。 |
| `stream.subgraphs` | 覆盖所有 nested graph runs，包括普通 `StateGraph` subgraph。 |

如果你的 UI 只想展示“子 Agent”，用 `stream.subagents` 更干净；如果你在工具内部调用了普通 LangGraph subgraph，并需要观察它的运行，就用 `stream.subgraphs`。

普通 `StateGraph` subgraph 可以在 `.compile(name=...)` 时设置名称，这样事件流中会有可读标签。

## 10.11 State Snapshots 与 Final Output

如果需要观察 state，可以使用 `stream.values`：

```python
stream = agent.stream_events(input, version="v3")

for snapshot in stream.values:
    print(snapshot)

final_state = stream.output
```

`stream.values` 适合：

- 调试 state 更新。
- 观察 messages 如何增长。
- 检查工具是否写入了自定义 state。
- 构建 state-driven UI。
- 记录运行中间状态。

`stream.output` 是最终 Agent state。通常包括最终 messages，也可能包括自定义 state 字段。

注意，state snapshots 可能包含敏感信息、工具结果和中间推理。生产中对外暴露 `stream.values` 前应考虑 PII redaction、权限和最小化展示。

## 10.12 Multiple Projections：同时消费多个视图

异步代码中，可以用 `astream_events` 配合 `asyncio.gather` 同时消费多个 projection：

```python
import asyncio

stream = await agent.astream_events(input, version="v3")

async def consume_messages():
    async for message in stream.messages:
        print(await message.text)

async def consume_tool_calls():
    async for call in stream.tool_calls:
        print(call.tool_name, call.input)

await asyncio.gather(consume_messages(), consume_tool_calls())
```

同步代码中，可以使用 `stream.interleave(...)`：

```python
stream = agent.stream_events(input, version="v3")

for name, item in stream.interleave("messages", "tool_calls", "values"):
    if name == "messages":
        print(item.text)
    elif name == "tool_calls":
        print(item.tool_name, item.input)
    elif name == "values":
        print(item)
```

Interleave 适合把多个 projection 合并成一个顺序流，供简单 CLI、日志或单通道 UI 使用。复杂前端通常会分别消费不同 projection，并映射到不同 UI 区域。

## 10.13 Raw Protocol Events：最后的调试入口

如果 typed projections 没有覆盖你的需求，或你需要检查完整 event envelope，可以直接遍历原始 events：

```python
for event in stream:
    print(event["method"], event["params"]["namespace"], event["params"]["data"])
```

Raw events 适合：

- 调试 transformer。
- 检查 namespace。
- 查看 projection 没暴露的 channel。
- 对接自定义协议。
- 追踪复杂嵌套 graph。

但日常应用不建议从 raw events 开始。Typed projections 已经覆盖大多数 Agent UI 和应用场景，直接解析 raw protocol 会增加耦合和维护成本。

## 10.14 Custom Updates：构建应用专属 Projection

有些应用需要内置 projections 之外的事件，例如：

- Retrieval progress。
- 文档 chunk 处理进度。
- Artifact 上传状态。
- 业务步骤状态。
- 文件分析进度。
- 自定义审计事件。

可以使用 custom stream transformers：

```python
stream = agent.stream_events(
    input,
    version="v3",
    transformers=[ToolActivityTransformer],
)

for activity in stream.extensions["tool_activity"]:
    print(activity)
```

自定义 projection 的价值在于把业务事件变成 typed stream，而不是把所有状态都塞进文本输出或日志。这样 UI 可以稳定渲染，后端也可以独立消费。

## 10.15 Middleware 注册 Transformers

页面说明，middleware-registered transformers 需要 `langchain>=1.3.2`。Middleware 可以声明 stream transformer factories，与它的 hooks 和 tools 一起注册。

示意：

```python
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware

class ToolActivityMiddleware(AgentMiddleware):
    transformers = (ToolActivityTransformer,)

agent = create_agent(
    model="gpt-5-nano",
    tools=[get_weather],
    middleware=[ToolActivityMiddleware()],
)
```

编译时，`create_agent` 会把 middleware 注册的 factories 与调用方传入的 `transformers=` 合并。最终顺序是：

1. 内置 `ToolCallTransformer`。
2. Middleware-registered factories，按 middleware 顺序。
3. `create_agent` 调用方传入的 `transformers=`。

这个顺序保证内置 tool-call projection 先于消费者 transformer，同时让调用方拥有最后覆盖权。

## 10.16 PII Redaction：为什么 Streaming 也需要 Guardrail

页面提到内置 `PIIMiddleware` 使用 transformer hook 对 streamed wire output 做脱敏。当设置 `apply_to_output=True` 时，它可以在文本增量、tool-call 参数、tool output 和 state snapshots 离开 run 前进行 redaction。

示例：

```python
from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware

agent = create_agent(
    model="gpt-5-nano",
    tools=[],
    middleware=[
        PIIMiddleware("email", strategy="redact", apply_to_output=True),
    ],
)
```

这点非常重要。`after_model` 之类 state-level redaction 可能在模型输出完成后才处理；但 live readers of stream events 可能已经看到原始 PII。Streaming guardrail 必须发生在事件离开 run 之前。

生产系统如果向前端、日志系统或外部消费者暴露 event stream，应认真设计 streamed output 的脱敏策略。

## 10.17 Event Streaming 与 Streaming 页的关系

Event streaming 页面最后指向 Streaming 页面。可以这样区分：

| 页面 | 关注点 |
| --- | --- |
| Event streaming | Agent-focused typed projections，适合应用和前端消费。 |
| Streaming | 更底层的 Pregel stream modes，适合理解 runtime streaming 机制。 |

如果你在构建 Agent UI、日志面板、工具调用展示、子 Agent 展示，优先使用 Event Streaming。如果你在调试底层 graph、理解 updates/values/messages/custom stream modes，则阅读 Streaming 页面。

这两个不是替代关系，而是不同层次。

## 10.18 实践清单：如何设计 Agent Event Stream

设计前端或应用事件流时，可以按下面清单检查：

| 检查项 | 建议 |
| --- | --- |
| 文本展示 | 使用 `stream.messages` 和 `message.text`。 |
| 工具调用展示 | 同时使用 `message.tool_calls` 和 `stream.tool_calls`。 |
| 状态调试 | 使用 `stream.values`，但生产暴露前要脱敏。 |
| 最终结果 | 使用 `stream.output`。 |
| 子 Agent | 命名 `create_agent(name=...)`，用 `stream.subagents` 展示。 |
| 普通 subgraph | 使用 `stream.subgraphs`。 |
| 多 Projection | Async 用 `astream_events` + `asyncio.gather`，sync 用 `interleave`。 |
| 自定义业务事件 | 使用 stream transformers，挂到 `stream.extensions`。 |
| PII 与敏感数据 | 使用 middleware transformer 在 wire output 前脱敏。 |
| 调试底层事件 | 最后再遍历 raw `stream`。 |

一个好的 Agent UI 应该让用户看到 Agent 的行动过程，而不只是最后一句回答。

## 10.19 本章在整组资料中的位置

第 9 章解释了 thread state 和 short-term memory。本章解释如何实时观察运行中的 state、messages、tool calls 和 nested runs。

后续 Streaming 页面会继续讲更底层的 Pregel streaming modes；Structured output 页面会讲最终响应如何稳定成 schema；Middleware 章节会讲如何插入 transformer、guardrail 和自定义 runtime 行为。

Event Streaming 是把 Agent runtime 暴露给应用层的关键接口。它连接了后端执行、前端体验和可观测性。

## 本章小结

LangChain Event Streaming 推荐使用 `stream_events(..., version="v3")`。它返回 run object，并提供 typed projections：`stream.messages` 用于模型消息，`message.text` 用于文本增量，`message.reasoning` 用于 reasoning，`message.tool_calls` 用于模型生成工具调用，`stream.tool_calls` 用于工具执行生命周期，`stream.values` 用于 state snapshots，`stream.output` 用于最终状态，`stream.subagents` 和 `stream.subgraphs` 用于嵌套运行，`stream.extensions` 用于自定义 projection。

它的核心价值是避免应用解析底层 stream tuple，让前端和服务端分别消费自己需要的结构化视图。生产中尤其要注意：tool calls 和 state snapshots 可能包含敏感信息，live streaming 会在最终清理前把数据发给消费者，因此需要在事件离开 run 前做 PII redaction 或其他 guardrail。

## 参考资料

- LangChain Docs: [Event streaming](https://docs.langchain.com/oss/python/langchain/event-streaming)
- LangChain Docs: [Streaming](https://docs.langchain.com/oss/python/langchain/streaming)
- LangChain Docs: [Messages](https://docs.langchain.com/oss/python/langchain/messages)
- LangChain Docs: [Tools](https://docs.langchain.com/oss/python/langchain/tools)
- LangChain Docs: [Short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)
- LangChain Docs: [Middleware overview](https://docs.langchain.com/oss/python/langchain/middleware)
- LangChain Docs: [PII detection](https://docs.langchain.com/oss/python/langchain/guardrails)
- LangChain Docs: [Frontend streaming patterns](https://docs.langchain.com/oss/python/langchain/frontend/overview)
