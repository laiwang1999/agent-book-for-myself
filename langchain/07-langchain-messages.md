# 第 7 章 LangChain Messages：Agent 上下文的基本数据结构

## 导读

这一章对应 LangChain 官方文档中的 Messages 页面。前面第 5 章讲 Agent loop，第 6 章讲模型接口；本章解释模型和 Agent 之间真正传递的上下文单位：Message。

在 LangChain 中，Messages 是模型上下文的基本单元。它们既代表模型输入，也代表模型输出；既承载文本、图片、音频、文件等内容，也承载 tool call、token usage、provider metadata、message id 等运行信息。Agent 的对话历史、工具调用链、流式输出、结构化内容和多模态输入，最终都会落到 messages 这一层。

本章的重点不是背诵 `SystemMessage`、`HumanMessage`、`AIMessage`、`ToolMessage` 四个类名，而是理解：为什么 Agent state 以 messages 为核心，为什么 tool result 必须以 `ToolMessage` 回写，为什么 `content` 和 `content_blocks` 要共存，以及为什么 message history 管理会直接影响 Agent 的可靠性、成本和可观测性。

## 7.1 本章要解决的问题

Messages 页面主要回答这些问题：

| 问题 | 对应内容 |
| --- | --- |
| Message 是什么？ | 模型上下文的标准单位，包含 role、content、metadata。 |
| 如何给模型传入消息？ | 可以传 string、message objects 或 OpenAI-style dict。 |
| 有哪些 message 类型？ | `SystemMessage`、`HumanMessage`、`AIMessage`、`ToolMessage`。 |
| Tool call 如何进入对话历史？ | `AIMessage.tool_calls` 表示模型请求，`ToolMessage` 表示工具执行结果。 |
| 如何处理多模态内容？ | 使用 `content` 或标准 `content_blocks` 表示 text、image、audio、video、file 等。 |
| 如何观察成本和响应信息？ | 读取 `usage_metadata`、`response_metadata` 和 message id。 |
| Streaming 时消息如何构成？ | 接收 `AIMessageChunk`，多个 chunk 可合并成完整消息。 |

理解 Messages，才能理解 LangChain Agent 的 state、memory、streaming、tool calling 和 context management。

## 7.2 Message 的三层结构：Role、Content、Metadata

LangChain message 对象包含三类信息：

| 信息 | 含义 |
| --- | --- |
| Role | 消息类型，例如 system、user、assistant、tool。 |
| Content | 消息负载，例如文本、图片、音频、文件、reasoning、citations 等。 |
| Metadata | 可选信息，例如响应信息、message id、token usage、provider-specific data。 |

Role 让模型知道这条信息来自谁、应该如何解释；content 是真正送给模型或从模型返回的数据；metadata 则让应用和调试系统理解这条消息的来源、成本和运行细节。

LangChain 的目标是提供跨 provider 的标准 message type。不同 provider 的原始消息格式可能不同，但 LangChain 尽量把它们映射到统一消息结构中。这样开发者可以在 OpenAI、Anthropic、Google 等 provider 之间切换，而不用重写所有对话状态处理逻辑。

## 7.3 三种输入方式：String、Message Object、Dict

调用 chat model 时，最简单的输入是字符串：

```python
response = model.invoke("Write a haiku about spring")
```

这种方式适合一次性任务：没有多轮历史，没有 system instruction，也没有多模态内容。

更正式的方式是传入 message objects：

```python
from langchain.messages import SystemMessage, HumanMessage, AIMessage

messages = [
    SystemMessage("You are a poetry expert"),
    HumanMessage("Write a haiku about spring"),
    AIMessage("Cherry blossoms bloom..."),
]

response = model.invoke(messages)
```

也可以使用 OpenAI chat completions 风格的 dict：

```python
messages = [
    {"role": "system", "content": "You are a poetry expert"},
    {"role": "user", "content": "Write a haiku about spring"},
    {"role": "assistant", "content": "Cherry blossoms bloom..."},
]

response = model.invoke(messages)
```

三种方式的选择原则：

| 输入方式 | 适合场景 |
| --- | --- |
| String | 单次、简单、无历史任务。 |
| Message objects | 多轮对话、类型明确、需要 metadata 或多模态内容。 |
| Dict | 与 OpenAI-style 格式兼容，或从外部系统直接接收消息。 |

工程上，Agent 和生产对话系统通常应使用 message list，而不是裸字符串。因为 Agent 需要保存历史、插入 tool result、管理 system prompt 和追踪每一步输出。

## 7.4 SystemMessage：定义模型行为边界

`SystemMessage` 表示系统指令，用于设置模型行为、角色和响应原则。

示例：

```python
from langchain.messages import SystemMessage, HumanMessage

messages = [
    SystemMessage("You are a helpful coding assistant."),
    HumanMessage("How do I create a REST API?"),
]

response = model.invoke(messages)
```

也可以写更详细的人设和约束：

```python
system_msg = SystemMessage("""
You are a senior Python developer with expertise in web frameworks.
Always provide code examples and explain your reasoning.
Be concise but thorough in your explanations.
""")
```

System message 适合放稳定约束：

- 角色。
- 输出风格。
- 工具使用原则。
- 安全边界。
- 不确定时的回答策略。
- 是否需要基于工具结果而不是猜测。

不要把频繁变化的用户数据、权限、租户配置全部塞进 system message。那些更适合通过 context、middleware 或 memory 管理。

## 7.5 HumanMessage：用户输入与多模态请求

`HumanMessage` 表示用户输入。它不只支持文本，也可以包含图片、音频、文件等多模态内容。

文本输入：

```python
from langchain.messages import HumanMessage

response = model.invoke([
    HumanMessage("What is machine learning?")
])
```

可以给 human message 加 metadata：

```python
human_msg = HumanMessage(
    content="Hello!",
    name="alice",
    id="msg_123",
)
```

这里的 `name` 可用于标识不同用户，但不同 provider 对该字段的处理不同：有的用于 user identification，有的可能忽略。因此不要把关键权限逻辑建立在模型是否理解 `name` 上。权限和身份应由应用层或 middleware 明确控制。

`id` 对 tracing 和消息追踪很有价值。对于生产系统，稳定 message id 能帮助你定位某次对话、某条工具结果或某个 UI 展示异常。

## 7.6 AIMessage：模型输出不只是文本

`AIMessage` 表示模型调用的输出。它可以包含：

- 文本内容。
- Tool calls。
- 多模态内容。
- Provider-specific metadata。
- Usage metadata。
- Response metadata。

基础调用：

```python
response = model.invoke("Explain AI")
print(type(response))
```

`AIMessage` 常用字段包括：

| 字段 | 含义 |
| --- | --- |
| `text` | 消息中的文本内容。 |
| `content` | 原始内容，可能是 string 或 dict list。 |
| `content_blocks` | 标准化后的内容块。 |
| `tool_calls` | 模型请求调用的工具列表。 |
| `id` | 消息唯一标识，可能由 LangChain 或 provider 生成。 |
| `usage_metadata` | token 用量等成本信息。 |
| `response_metadata` | provider 返回的响应元数据。 |

有时你也可以手动创建 `AIMessage` 并插入 conversation history，模拟它来自模型。这在恢复对话历史、迁移旧消息、写测试数据时很有用。但要谨慎：不同 provider 对不同角色消息的权重和处理方式可能不同，手工插入的消息也会影响后续模型行为。

## 7.7 Tool Calls：AIMessage 中的行动请求

当模型决定调用工具时，tool call 会出现在 `AIMessage.tool_calls` 中。

示意：

```python
def get_weather(location: str) -> str:
    """Get the weather at a location."""
    ...

model_with_tools = model.bind_tools([get_weather])
response = model_with_tools.invoke("What's the weather in Paris?")

for tool_call in response.tool_calls:
    print(tool_call["name"])
    print(tool_call["args"])
    print(tool_call["id"])
```

每个 tool call 至少要关注三项：

| 字段 | 含义 |
| --- | --- |
| `name` | 模型请求调用哪个工具。 |
| `args` | 模型为工具生成的参数。 |
| `id` | 这次 tool call 的唯一 ID。 |

`id` 很关键。后续 `ToolMessage` 必须用 `tool_call_id` 对应这个 ID，模型才能知道哪个工具结果回应了哪个调用。

如果你使用 `create_agent`，tool execution loop 会由 agent harness 管理。如果你直接使用模型并 `bind_tools`，就必须自己执行工具、构造 `ToolMessage`、把结果加回 messages，并再次调用模型。

## 7.8 ToolMessage：把工具执行结果回写给模型

`ToolMessage` 表示工具执行结果。它不是给用户看的最终回答，而是给模型看的工具返回值。

手工构造示例：

```python
from langchain.messages import AIMessage, ToolMessage, HumanMessage

ai_message = AIMessage(
    content=[],
    tool_calls=[{
        "name": "get_weather",
        "args": {"location": "San Francisco"},
        "id": "call_123",
    }],
)

tool_message = ToolMessage(
    content="Sunny, 72 F",
    tool_call_id="call_123",
    name="get_weather",
)

messages = [
    HumanMessage("What's the weather in San Francisco?"),
    ai_message,
    tool_message,
]

response = model.invoke(messages)
```

`ToolMessage` 的关键字段：

| 字段 | 含义 |
| --- | --- |
| `content` | 发送给模型的工具输出，通常是字符串化内容。 |
| `tool_call_id` | 必须匹配 `AIMessage.tool_calls` 中的 id。 |
| `name` | 被调用工具的名称。 |
| `artifact` | 不发送给模型、但应用可读取的附加数据。 |

`artifact` 很实用。例如检索工具可以把 passage 文本放进 `content`，把 `document_id`、页码、score、source URL 放进 `artifact`。模型只看到回答所需文本，下游 UI 或审计系统仍能读取完整来源信息。

## 7.9 Token Usage 与成本观测

`AIMessage.usage_metadata` 可以保存 token 用量。例如：

```python
response = model.invoke("Hello!")
usage = response.usage_metadata
```

典型字段包括：

- `input_tokens`。
- `output_tokens`。
- `total_tokens`。
- `input_token_details`。
- `output_token_details`。

Token usage 对生产 Agent 很重要：

- 成本监控。
- 模型对比。
- 长对话裁剪。
- Prompt caching 评估。
- 发现异常输出。
- 估算上下文窗口风险。

如果只看最终文本，不看 usage metadata，你很难解释为什么某个请求变贵、变慢，或为什么长对话突然失败。

## 7.10 Streaming 与 AIMessageChunk

Streaming 时，模型不会一次性返回完整 `AIMessage`，而是返回多个 `AIMessageChunk`。这些 chunk 可以累加成完整消息。

```python
full_message = None

for chunk in model.stream("Hi"):
    print(chunk.text)
    full_message = chunk if full_message is None else full_message + chunk
```

流式输出不只是文本 token。对于支持 tool calling 或 reasoning 的模型，stream 中也可能出现：

- 文本片段。
- Tool call chunk。
- Server-side tool call chunk。
- Reasoning block。
- Provider-specific content。

这意味着前端和后端都要能处理“消息逐渐构成”的过程。不要假设每个 chunk 都是完整 JSON，也不要假设 tool call 参数在第一块里就完整。

## 7.11 Message Content：`content` 与 `content_blocks`

Message 的 `content` 是发送给模型的数据负载。它是 loosely-typed，可以是字符串，也可以是 dict 列表。这样 LangChain 可以直接支持 provider-native 结构。

例如：

```python
from langchain.messages import HumanMessage

human_message = HumanMessage("Hello, how are you?")

human_message = HumanMessage(content=[
    {"type": "text", "text": "Hello, how are you?"},
    {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}},
])
```

同时，LangChain 提供 `content_blocks`，用于以标准化、类型更清晰的方式表达内容：

```python
human_message = HumanMessage(content_blocks=[
    {"type": "text", "text": "Hello, how are you?"},
    {"type": "image", "url": "https://example.com/image.jpg"},
])
```

可以这样理解二者：

| 字段 | 定位 |
| --- | --- |
| `content` | 原始负载，兼容 provider-native 格式。 |
| `content_blocks` | 标准化视图，便于跨 provider 读取和处理。 |

指定 `content_blocks` 初始化 message 时，LangChain 仍会填充 `content`。这让新旧代码可以兼容。

## 7.12 Standard Content Blocks：跨 Provider 的统一视图

不同 provider 对 reasoning、citations、多模态和 server-side tool use 的原始格式不同。LangChain v1 引入 `content_blocks`，用于把这些内容解析成一致的标准格式。

例如，Anthropic 的 `thinking` block 和 OpenAI 的 `reasoning` block，可以被解析成统一的 reasoning content block。这样应用层不必为每个 provider 写一套解析逻辑。

文档也说明，如果外部应用需要把标准 content block 直接序列化进 message content，可以设置：

```bash
LC_OUTPUT_VERSION=v1
```

或初始化模型时：

```python
model = init_chat_model("gpt-5-nano", output_version="v1")
```

工程上，`content_blocks` 的价值在于跨 provider 可移植性。它不是替代 `content`，而是提供一个标准化访问层。

## 7.13 Multimodal：图片、音频、视频与文件

Multimodal 指模型可以处理多种数据形式，例如文本、图片、音频、视频和 PDF 文件。LangChain 为这些数据提供标准 content block 类型。

图片输入示例：

```python
message = {
    "role": "user",
    "content": [
        {"type": "text", "text": "Describe the content of this image."},
        {"type": "image", "url": "https://example.com/path/to/image.jpg"},
    ],
}
```

也可以使用 base64：

```python
message = {
    "role": "user",
    "content": [
        {"type": "text", "text": "Describe the content of this image."},
        {
            "type": "image",
            "base64": "AAAAIGZ0eXBtcDQyAAAAAGlzb21tcDQyAAAC...",
            "mime_type": "image/jpeg",
        },
    ],
}
```

也可以引用 provider-managed file id：

```python
message = {
    "role": "user",
    "content": [
        {"type": "text", "text": "Describe the content of this image."},
        {"type": "image", "file_id": "file-abc123"},
    ],
}
```

不同模型支持的文件类型、大小限制和字段要求不同。OpenAI 等 provider 对 PDF 可能要求 filename 或额外字段。工程上应始终查对应 provider reference，而不是假设所有多模态 block 都能跨模型使用。

## 7.14 Content Block 类型总览

Messages 页面列出了一组标准 content block。可以按用途理解：

| 类别 | 类型 | 用途 |
| --- | --- | --- |
| Core | `text` | 标准文本输出。 |
| Core | `reasoning` | 模型推理或 reasoning summary。 |
| Multimodal | `image` | 图片数据，支持 URL、base64、id 等。 |
| Multimodal | `audio` | 音频数据。 |
| Multimodal | `video` | 视频数据。 |
| Multimodal | `file` | 通用文件，例如 PDF。 |
| Multimodal | `text-plain` | 文本文档，例如 `.txt`、`.md`。 |
| Tool Calling | `tool_call` | 模型请求调用客户端工具。 |
| Tool Calling | `tool_call_chunk` | 流式工具调用片段。 |
| Tool Calling | `invalid_tool_call` | 无法解析或格式错误的工具调用。 |
| Server-side Tool | `server_tool_call` | provider 服务器侧执行的工具调用。 |
| Server-side Tool | `server_tool_call_chunk` | 流式 server-side 工具调用片段。 |
| Server-side Tool | `server_tool_result` | server-side 工具执行结果。 |
| Provider-specific | `non_standard` | provider 独有或实验性结构。 |

这个表能帮助你判断某段模型输出应该怎么处理。如果你看到 `tool_call_chunk`，不要把它当完整工具参数；如果看到 `server_tool_result`，不要再创建 `ToolMessage` 回传；如果看到 `non_standard`，说明这个内容需要 provider-specific 处理。

## 7.15 Client-side Tool 与 Server-side Tool 的消息差异

Client-side tool calling 和 server-side tool use 在 messages 中表现不同。

| 模式 | 消息表现 | 应用职责 |
| --- | --- | --- |
| Client-side tool calling | `AIMessage.tool_calls` 或 `tool_call` content block，然后应用创建 `ToolMessage`。 | 应用执行工具、回传结果、控制权限和审计。 |
| Server-side tool use | `server_tool_call`、`server_tool_result` 出现在 content blocks 中。 | Provider 侧执行工具，应用读取结果和 citations。 |

这一区别很重要。对于业务工具，例如查询订单、发邮件、修改数据库，应使用 client-side tool calling，因为你需要权限、日志、幂等和审批。对于 provider 内置搜索、代码解释器等能力，server-side tool use 可以更方便，但控制力较弱。

## 7.16 Message History：Stateless 调用与 Growing List

Chat models 通常是 stateless 的。一个简单对话循环就是：每次调用模型时，把不断增长的 message list 传进去。

```text
[SystemMessage, HumanMessage]
  -> AIMessage
[SystemMessage, HumanMessage, AIMessage, HumanMessage]
  -> AIMessage
```

Agent 和 memory 系统会自动管理这条历史，但底层仍然是 messages。随着多轮对话增长，message history 会带来三个问题：

- 成本上升。
- 延迟增加。
- 上下文窗口可能溢出。

因此，后续 short-term memory 和 context management 章节会讲 trimming、summarization 和 persistence。Messages 是基础结构，memory 是管理这些结构的策略。

## 7.17 LangSmith：Message 是 Trace 的骨架

LangSmith 会记录每轮对话、tool result 和 model response。对多轮 Agent 来说，这些 messages 构成 trace 的骨架。

调试时应关注：

- System message 是否正确。
- Human message 是否包含完整输入。
- AIMessage 是否生成了正确 tool call。
- ToolMessage 的 `tool_call_id` 是否匹配。
- ToolMessage content 是否足够简洁，artifact 是否保存了下游所需 metadata。
- Usage metadata 是否异常。
- Content blocks 是否被正确解析。

如果 trace 中 message history 错了，Agent 后续行为通常也会偏离。很多 Agent 问题不是模型推理失败，而是 messages 组织错误。

## 7.18 本章在整组资料中的位置

第 5 章讲 Agent loop，第 6 章讲模型接口。本章解释这两者之间交换上下文的标准数据结构。

后续章节会继续基于 messages 展开：

- Tools：工具调用如何定义、执行并回写为 `ToolMessage`。
- Short-term memory：如何持久化和管理 message history。
- Streaming：如何处理 `AIMessageChunk` 和中间步骤。
- Structured output：结构化响应如何进入 `AIMessage` 和 agent result。
- Middleware：如何在模型调用前后修改 messages。
- Context engineering：如何管理模型真正看到的上下文。

Messages 看似基础，但它是 Agent 系统最重要的数据边界之一。

## 本章小结

LangChain Messages 是模型上下文的基本单位。它们由 role、content 和 metadata 组成，既可以表示 system instruction、用户输入、模型输出，也可以表示工具执行结果。`SystemMessage` 定义行为边界，`HumanMessage` 承载用户请求，`AIMessage` 承载模型输出、tool calls、token usage 和 provider metadata，`ToolMessage` 把工具执行结果回写给模型。

`content` 提供 provider-native 兼容性，`content_blocks` 提供跨 provider 的标准化视图，支持 text、reasoning、多模态、tool call、server-side tool use 和 provider-specific 内容。Agent 的对话历史、memory、streaming、tool calling、LangSmith trace 和 context management 都建立在 messages 之上。掌握 messages，才能真正理解 LangChain Agent 如何组织上下文。

## 参考资料

- LangChain Docs: [Messages](https://docs.langchain.com/oss/python/langchain/messages)
- LangChain Docs: [Models](https://docs.langchain.com/oss/python/langchain/models)
- LangChain Docs: [Agents](https://docs.langchain.com/oss/python/langchain/agents)
- LangChain Docs: [Tools](https://docs.langchain.com/oss/python/langchain/tools)
- LangChain Docs: [Short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)
- LangChain Docs: [Streaming](https://docs.langchain.com/oss/python/langchain/streaming)
- LangChain Docs: [Context engineering](https://docs.langchain.com/oss/python/langchain/context-engineering)
- LangSmith Docs: [Tracing quickstart](https://docs.smith.langchain.com/observability/how_to_guides/trace_with_langchain)
