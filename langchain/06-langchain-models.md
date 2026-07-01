# 第 6 章 LangChain Models：Agent 的推理引擎与标准接口

## 导读

这一章对应 LangChain 官方文档中的 Models 页面。前一章讲 Agent：模型在 harness 中循环调用工具，直到任务完成。本章把视角收回到模型本身，解释 LangChain 如何初始化模型、如何用统一接口调用不同 provider、如何处理 streaming、batch、tool calling、structured output，以及如何面对多模态、reasoning、本地模型、prompt caching、server-side tool use、rate limiting 和动态模型选择。

模型是 Agent 的推理引擎。它决定什么时候调用工具、如何解释工具结果、何时给出最终回答。Agent 的可靠性首先受模型能力影响：有的模型更擅长复杂指令，有的更擅长结构化推理，有的上下文窗口更大，有的 tool calling 更可靠。LangChain 的价值在于提供标准模型接口，让开发者可以在多个 provider 之间实验和切换；但标准接口并不消除 provider 能力差异，工程上仍要基于任务选择模型。

## 6.1 本章要解决的问题

Models 页面主要回答这些问题：

| 问题 | 对应内容 |
| --- | --- |
| 模型在 Agent 中承担什么角色？ | 它是 reasoning engine，驱动决策、tool routing 和最终回答。 |
| 如何初始化模型？ | 使用 `init_chat_model` 或 provider-specific model class。 |
| 模型接口有哪些调用方式？ | `invoke`、`stream`、`batch`、`batch_as_completed`。 |
| 关键参数有哪些？ | `model`、`api_key`、`temperature`、`max_tokens`、`timeout`、`max_retries`。 |
| Tool calling 与 Agent 有何关系？ | 独立模型要手写工具执行循环，Agent 会替你管理。 |
| 如何获得结构化输出？ | 使用 `with_structured_output`，配合 Pydantic、TypedDict 或 JSON Schema。 |
| 高级能力如何处理？ | Model profiles、多模态、reasoning、本地模型、prompt caching、rate limiting、动态模型选择。 |

本章不是 provider 选型排名，而是模型接口和模型能力边界的工程手册。

## 6.2 模型是 Agent 的推理引擎

LLM 可以理解和生成文本，也可以支持 tool calling、structured output、多模态和 reasoning。LangChain 文档强调：模型是 agents 的 reasoning engine。

在 Agent loop 中，模型负责：

- 解释用户输入。
- 读取 system prompt 和消息历史。
- 判断是否需要调用工具。
- 生成 tool call 名称和参数。
- 解释 tool result。
- 决定是否继续循环。
- 生成最终回答。

因此，选择模型不是随便填一个字符串。模型能力直接影响 agent baseline reliability。一个工具调用不稳定的模型，会让 Agent 经常选错工具或填错参数；一个上下文窗口太小的模型，无法处理长文档任务；一个 structured output 支持弱的模型，会增加输出解析和重试成本。

LangChain 的标准接口让你更容易切换模型，但“能切换”不等于“任何模型都适合任何任务”。

## 6.3 两种使用方式：Agent 内部或 Standalone

LangChain 模型可以用在两种场景：

| 使用方式 | 说明 |
| --- | --- |
| With agents | 创建 `create_agent` 时指定模型，由 agent loop 管理消息、工具调用和状态。 |
| Standalone | 直接调用模型，用于文本生成、分类、抽取、翻译等不需要 agent loop 的任务。 |

同一个 model interface 可以同时服务这两种场景。开发者可以从 standalone 模型调用开始，等任务需要工具、memory、middleware 和多轮控制时，再升级到 agent。

一个简单判断：

- 任务是一次输入、一次输出：直接调用模型。
- 任务需要动态选择工具、多轮推理、外部动作或状态管理：放进 agent。

不要为了所有问题都引入 Agent。Agent loop 会增加成本、延迟和不确定性；只有当任务确实需要动态决策和外部工具时，它才值得。

## 6.4 初始化模型：`init_chat_model`

LangChain 推荐使用 `init_chat_model` 快速初始化 chat model。

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("gpt-5.5")
```

不同 provider 的模型可以用统一入口初始化。常见模式如下：

```python
model = init_chat_model("openai:gpt-5.5")
model = init_chat_model("claude-sonnet-4-6")
model = init_chat_model("google_genai:gemini-2.5-flash-lite")
```

有些 provider 需要额外参数。例如 Azure OpenAI 需要 endpoint、API version 和 deployment name；AWS Bedrock 需要 AWS credential 配置；HuggingFace、OpenRouter 等也有各自的认证和参数。

安装上也要注意：LangChain 使用 dedicated integration packages。某个 provider 的模型初始化失败，常见原因不是模型名写错，而是 provider integration 没有安装或环境变量没配置。

## 6.5 Provider 与 Model Name 的边界

LangChain 支持主流 model providers，并通过 provider package 实现同一标准接口。文档提到一个重要细节：新模型名通常可以立即使用，因为 provider package 会把 model name 直接传给 provider API，不一定需要 LangChain 核心包更新。

这带来两个工程启示。

第一，model name 和 provider package 是两个不同层次。`langchain` 核心包提供接口；`langchain-openai`、`langchain-anthropic` 等 provider package 负责具体 API 适配；模型名是 provider 侧资源。

第二，标准接口不等于统一能力。不同 provider 对以下能力支持不同：

- Tool calling。
- Native structured output。
- Streaming。
- Reasoning output。
- 多模态输入输出。
- Server-side tool use。
- Token usage metadata。
- Prompt caching。

因此，选择模型时不仅要看“能不能调用”，还要看它是否支持你的 Agent 所需能力。

## 6.6 关键方法：`invoke`、`stream`、`batch`

LangChain chat model 有三个核心调用方法。

| 方法 | 作用 | 适合场景 |
| --- | --- | --- |
| `invoke` | 单次调用，返回完整消息。 | 普通问答、分类、抽取、同步流程。 |
| `stream` | 流式调用，逐步返回 chunk。 | 长回答、实时 UI、观察生成过程。 |
| `batch` | 批量调用多个独立输入。 | 多条独立任务并行处理。 |

基础 `invoke` 示例：

```python
response = model.invoke("Why do parrots have colorful feathers?")
print(response)
```

也可以传入 messages 列表表达对话历史：

```python
conversation = [
    {"role": "system", "content": "You translate English to French."},
    {"role": "user", "content": "Translate: I love programming."},
    {"role": "assistant", "content": "J'adore la programmation."},
    {"role": "user", "content": "Translate: I love building applications."},
]

response = model.invoke(conversation)
```

如果返回类型是 string，通常说明你用的是 legacy text-completion LLM，而不是 chat model。LangChain chat model 会返回 message 对象，例如 `AIMessage`。

## 6.7 参数：控制行为、成本与可靠性

Chat model 的完整参数因 provider 而异，但常见标准参数包括：

| 参数 | 含义 |
| --- | --- |
| `model` | 具体模型名称或标识。 |
| `api_key` | provider 认证密钥，常通过环境变量读取。 |
| `temperature` | 控制随机性，越高越发散，越低越稳定。 |
| `max_tokens` | 限制响应 token 数。 |
| `timeout` | 请求最长等待时间。 |
| `max_retries` | 请求失败时最大重试次数。 |

示例：

```python
model = init_chat_model(
    "claude-sonnet-4-6",
    temperature=0.7,
    timeout=30,
    max_tokens=1000,
    max_retries=6,
)
```

参数设计应服务任务，而不是固定模板。

| 任务 | 参数倾向 |
| --- | --- |
| 数据抽取、分类、结构化输出 | 低 temperature，明确 `max_tokens`。 |
| 创意写作 | 可适当提高 temperature。 |
| 长任务 Agent | 更长 timeout，更高重试次数，配合 checkpointer。 |
| 成本敏感任务 | 控制 max tokens，跟踪 token usage。 |
| 低延迟 UI | 使用 streaming，降低输出长度。 |

## 6.8 Connection Resilience：默认重试与边界

LangChain chat models 会自动重试部分失败请求，默认最多 6 次。通常会重试：

- 网络错误。
- Rate limit，通常是 429。
- 服务端错误，通常是 5xx。

不会重试的典型错误：

- 401 unauthorized。
- 404 not found。
- 参数错误。
- 业务或权限错误。

可以调整 `max_retries` 和 `timeout`：

```python
model = init_chat_model(
    "google_genai:gemini-3.5-flash",
    max_retries=10,
    timeout=120,
)
```

对于长时间运行的 agent graph，文档建议在网络不稳定时考虑更高 `max_retries`，并配置 checkpointer，让失败前的进度可以保存。

需要注意：模型重试只覆盖模型 API 请求本身。它不等于业务级 retry，也不能替代工具幂等设计。Agent 中如果 tool call 产生副作用，重试策略必须更谨慎。

## 6.9 Streaming：从完整消息到增量 Chunk

`stream()` 会在模型生成过程中逐步返回 `AIMessageChunk`。

```python
for chunk in model.stream("Why do parrots have colorful feathers?"):
    print(chunk.text, end="|", flush=True)
```

与 `invoke()` 一次性返回完整 `AIMessage` 不同，streaming 返回多个 chunk。Chunk 可以累加成完整消息：

```python
full = None
for chunk in model.stream("What color is the sky?"):
    full = chunk if full is None else full + chunk

print(full.content_blocks)
```

Streaming 的价值包括：

- 用户更快看到响应。
- 长回答体验更好。
- 可以观察 reasoning、tool call chunk 等中间内容。
- LangGraph agent streaming 可以向外暴露模型生成过程。

但 streaming 也要求下游程序能处理增量输出。如果应用必须拿到完整结果后才能处理，streaming 的收益会下降。

## 6.10 Streaming Events 与 Auto-streaming

除了文本 chunk，LangChain 还支持 `astream_events()`，用于流式返回语义事件。事件可以区分：

- model start。
- model stream。
- model end。
- 其他 callback 事件。

示意：

```python
async for event in model.astream_events("Hello"):
    if event["event"] == "on_chat_model_stream":
        print(event["data"]["chunk"].text)
```

文档还提到 auto-streaming：当整体应用处于 streaming mode 时，即使代码内部调用的是 `model.invoke()`，LangChain 也可能自动切换到内部 streaming，以便 LangGraph `stream()` 或 `astream_events()` 能实时暴露模型输出。

工程上，这意味着模型层和应用层 streaming 要一起设计。不要只看某一行是 `invoke()` 还是 `stream()`，还要看它运行在什么 agent/graph streaming 上下文里。

## 6.11 Batch：并行处理独立请求

`batch()` 用于并行处理多个独立输入：

```python
responses = model.batch([
    "Why do parrots have colorful feathers?",
    "How do airplanes fly?",
    "What is quantum computing?",
])
```

`batch_as_completed()` 会在每个请求完成时返回结果。结果可能乱序，因此每个结果会包含输入 index，用于还原顺序。

```python
for response in model.batch_as_completed(inputs):
    print(response)
```

需要控制并发度时，可以设置 `max_concurrency`：

```python
model.batch(
    list_of_inputs,
    config={"max_concurrency": 5},
)
```

注意：这里的 `batch()` 是 LangChain 在客户端并行模型调用，不等同于 provider 提供的离线 batch API。它适合处理多个独立请求，但仍会受到 provider rate limit、成本和网络限制影响。

## 6.12 Tool Calling：模型请求，Agent 执行

Tool calling 让模型请求外部工具，例如数据库查询、Web 搜索、代码执行。工具通常由两部分组成：

| 部分 | 含义 |
| --- | --- |
| Schema | 工具名、描述、参数定义。 |
| Function 或 coroutine | 实际执行逻辑。 |

可以用 `bind_tools` 把工具绑定给模型：

```python
from langchain.tools import tool

@tool
def get_weather(location: str) -> str:
    """Get the weather at a location."""
    return f"It's sunny in {location}."

model_with_tools = model.bind_tools([get_weather])
response = model_with_tools.invoke("What's the weather like in Boston?")
print(response.tool_calls)
```

这里要区分两种场景：

- 单独调用模型：你必须自己执行 tool call，并把 tool result 作为 `ToolMessage` 加回 messages。
- 使用 Agent：agent loop 会替你管理工具执行循环。

这也是为什么 Agent 不只是“模型绑定工具”。Agent 的 harness 管理了 tool execution loop、messages 回写、继续调用模型和最终回答。

## 6.13 工具执行循环：手写时要做什么

如果不使用 Agent，手写工具执行循环大致是：

```python
model_with_tools = model.bind_tools([get_weather])

messages = [{"role": "user", "content": "What's the weather in Boston?"}]
ai_msg = model_with_tools.invoke(messages)
messages.append(ai_msg)

for tool_call in ai_msg.tool_calls:
    tool_result = get_weather.invoke(tool_call)
    messages.append(tool_result)

final_response = model_with_tools.invoke(messages)
```

每个 `ToolMessage` 都会携带 `tool_call_id`，用来让模型把 tool result 和原始 tool call 对上。

手写循环适合学习机制或构建非常特殊的控制流程。真实 Agent 应用通常应该使用 `create_agent` 或 LangGraph，因为你还需要处理：

- 多轮 tool calls。
- 并行 tool calls。
- 错误和重试。
- human-in-the-loop。
- tool policy。
- memory。
- streaming。
- tracing。

## 6.14 强制工具调用、并行工具调用与流式工具调用

模型默认会根据输入自行决定是否调用工具。有时你需要强制模型使用某个工具或任意工具：

```python
model_with_tools = model.bind_tools([tool_1], tool_choice="any")
```

很多模型支持并行工具调用。例如用户同时问 Boston 和 Tokyo 天气，模型可能生成两个 `get_weather` 调用。多数支持 tool calling 的模型默认启用并行工具调用，部分 provider 允许关闭：

```python
model.bind_tools([get_weather], parallel_tool_calls=False)
```

Streaming 场景下，tool call 也会以 chunk 形式逐步构建。你可以从 `tool_call_chunks` 中看到工具名、ID 和参数片段。完整 tool call 需要通过 chunk 累加后得到。

工程上要注意：并行 tool calls 只适合彼此独立的操作。如果多个工具调用会修改同一个资源，就不能简单并行执行，必须引入锁、事务、顺序执行或业务幂等机制。

## 6.15 Structured Output：让模型输出可解析结构

Structured output 让模型响应匹配指定 schema。LangChain 支持 Pydantic、TypedDict 和 JSON Schema。

Pydantic 提供字段校验、描述和嵌套结构：

```python
from pydantic import BaseModel, Field

class Movie(BaseModel):
    title: str = Field(description="The title of the movie")
    year: int = Field(description="The year the movie was released")
    director: str = Field(description="The director of the movie")
    rating: float = Field(description="The movie's rating out of 10")

model_with_structure = model.with_structured_output(Movie)
response = model_with_structure.invoke("Provide details about the movie Inception")
```

TypedDict 更轻量，适合不需要 runtime validation 的场景。JSON Schema 则适合与其他系统互通，或需要最大控制力。

Structured output 的方法也因 provider 而异：

| 方法 | 含义 |
| --- | --- |
| `json_schema` | 使用 provider 原生 structured output 能力。 |
| `function_calling` | 通过强制 tool call 来得到符合 schema 的输出。 |
| `json_mode` | 生成合法 JSON，但 schema 约束通常要写进 prompt。 |

如果需要同时拿到原始 `AIMessage` 和解析结果，可以使用 `include_raw=True`。这对调试 token usage、metadata 和解析错误很有用。

## 6.16 Model Profiles：让应用理解模型能力

Model profiles 需要 `langchain>=1.1`。它通过 `model.profile` 暴露模型能力，例如：

```python
profile = model.profile
profile
```

返回值类似：

```python
{
    "max_input_tokens": 400000,
    "image_inputs": True,
    "reasoning_output": True,
    "tool_calling": True,
}
```

这些数据可以帮助应用动态适配模型能力：

- Summarization middleware 根据 context window 触发压缩。
- Structured output 策略根据模型是否支持原生能力自动推断。
- 输入根据多模态支持和最大 token 限制做 gating。
- UI 模型选择器只展示支持 tool calling 和 text I/O 的模型。

Profile 数据主要来自 models.dev，并由 LangChain integration packages 增补。文档标注 model profiles 是 beta，格式可能变化。工程上不要把它当成不可变契约，应做好缺失、过期或错误数据的兜底。

## 6.17 多模态、Reasoning 与本地模型

很多现代模型支持非文本输入输出，例如图片、音频、视频。LangChain 通过 content blocks 传递多模态数据。对于底层支持多模态的 chat model，LangChain 支持：

- 跨 provider 的标准 content block 格式。
- OpenAI chat completions 格式。
- provider native 格式。

Reasoning 模型可以输出推理过程。部分模型支持在 stream 中暴露 reasoning content blocks，也可能支持设置 reasoning effort，例如低、中、高或 token budget。

本地模型则适合：

- 数据隐私要求高。
- 想调用自定义模型。
- 想降低云模型成本。
- 离线或内网环境。

Ollama 是文档提到的本地 chat 和 embedding model 运行方式之一。需要注意，本地模型不自动等于低成本或高可靠，它会把运维、硬件、并发和模型能力管理转移给你自己。

## 6.18 Prompt Caching：降低重复上下文成本

许多 provider 支持 prompt caching，用于减少重复 token 的成本和延迟。文档整理了三层缓存方式：

| 层次 | 说明 |
| --- | --- |
| Provider implicit caching | provider 自动命中缓存并传递成本收益。 |
| Provider explicit controls | 开发者显式标注 cache points，例如 OpenAI `prompt_cache_key`、Anthropic `cache_control`。 |
| LangChain middleware | Agent 中通过 middleware 优化稳定 system prompt 和 tool content 的缓存。 |

Prompt caching 通常有最低输入 token 阈值，具体行为要看 provider 文档。缓存使用情况会反映在 model response 的 usage metadata 中。

工程上，prompt caching 适合长且稳定的上下文，例如大型 system prompt、固定工具说明、稳定知识块。不适合高度动态、每次都变化的用户输入。

## 6.19 Server-side Tool Use 与 Client-side Tool Calling 的区别

有些 provider 支持 server-side tool use：模型可以在 provider 服务器侧调用 web search、code interpreter 等工具，并在单个对话 turn 中分析结果。

这种响应会在 `content_blocks` 中包含：

- `server_tool_call`。
- `server_tool_result`。
- 最终 text 和 citations。

它与 client-side tool calling 的关键区别是：server-side tool use 不需要你把 `ToolMessage` 再传回模型；整个工具调用和分析发生在 provider 侧的单个 conversational turn 内。

对比：

| 模式 | 工具在哪里执行 | 是否需要 ToolMessage 回传 |
| --- | --- | --- |
| Client-side tool calling | 你的应用或 Agent 执行。 | 需要。 |
| Server-side tool use | Provider 服务器侧执行。 | 不需要。 |

Server-side tool use 上手简单，但控制力较弱；client-side tool calling 更可控，适合业务系统、权限控制、审计和私有工具。

## 6.20 Rate Limiting：控制请求节奏

很多 provider 限制单位时间内的调用次数。LangChain chat model integrations 可以接收 `rate_limiter` 参数。

示例：

```python
from langchain_core.rate_limiters import InMemoryRateLimiter

rate_limiter = InMemoryRateLimiter(
    requests_per_second=0.1,
    check_every_n_seconds=0.1,
    max_bucket_size=10,
)

model = init_chat_model(
    model="gpt-5.5",
    model_provider="openai",
    rate_limiter=rate_limiter,
)
```

文档提醒：这个 limiter 只能限制单位时间请求数，不能按请求大小限制。如果 provider 同时按 token-per-minute 限流，你还需要在应用层管理 token 预算。

Rate limiting 是生产系统基本能力。否则 batch、并行 agents 或多用户请求很容易触发 provider rate limit。

## 6.21 Base URL、Proxy、Logprobs 与 Token Usage

LangChain 支持自定义 base URL，用于兼容 OpenAI Chat Completions API 的 provider 或代理服务。

```python
model = init_chat_model(
    model="MODEL_NAME",
    model_provider="openai",
    base_url="BASE_URL",
    api_key="YOUR_API_KEY",
)
```

但文档提醒：如果是 OpenRouter 或 LiteLLM，应优先使用 dedicated integrations，而不是简单把它们伪装成 OpenAI provider。原因是 provider-specific 字段可能不会被完整保留。

某些 provider 支持 `logprobs`，可返回 token-level likelihood。部分任务中它可以用于不确定性分析，但不是所有模型都支持，也不能简单当成“真实置信度”。

Token usage 会保存在 `AIMessage` 的 metadata 中。LangChain 还提供 callback 或 context manager 汇总多个模型调用的 token usage。这对成本监控、模型对比和 production billing 很重要。

## 6.22 Invocation Config：给每次调用加运行时元数据

调用模型时可以传入 `config`，即 `RunnableConfig`。常见字段包括：

| 字段 | 作用 |
| --- | --- |
| `run_name` | 当前调用在日志和 trace 中的名称。 |
| `tags` | 用于过滤和组织 trace。 |
| `metadata` | 附加业务上下文，如 user id、tenant id。 |
| `callbacks` | 执行中的监控和事件处理器。 |
| `max_concurrency` | batch 或 as_completed 的并发上限。 |
| `recursion_limit` | 防止复杂 pipeline 无限递归。 |

示例：

```python
response = model.invoke(
    "Tell me a joke",
    config={
        "run_name": "joke_generation",
        "tags": ["humor", "demo"],
        "metadata": {"user_id": "123"},
        "callbacks": [my_callback_handler],
    },
)
```

这些配置尤其适合 LangSmith tracing、custom logging、production monitoring 和复杂 pipeline 调试。不要把它们和模型输入混在一起；config 是运行时控制和观测信息，不是 prompt 内容。

## 6.23 Configurable Models：运行时切换模型参数

LangChain 可以创建 runtime-configurable model。若不指定模型值，`model` 和 `model_provider` 默认可配置。

```python
configurable_model = init_chat_model(temperature=0)

configurable_model.invoke(
    "what's your name",
    config={"configurable": {"model": "gpt-5-nano"}},
)

configurable_model.invoke(
    "what's your name",
    config={"configurable": {"model": "claude-sonnet-4-6"}},
)
```

也可以限定哪些字段可配置，并给字段加 prefix，适合一个 chain 中有多个模型。

Configurable model 的价值在于：

- 不改代码即可切换模型。
- 同一 pipeline 可用于 A/B 测试。
- 不同环境或用户可以使用不同模型。
- 多模型系统中可以用 config 精细控制每个模型。

但 runtime 可配置也要防止滥用。生产环境应限制可选模型范围，避免用户或上游配置随意切到不支持工具、不支持结构化输出或成本过高的模型。

## 6.24 Dynamic Model Selection：按状态和上下文路由模型

Dynamic model selection 在运行时根据当前 state 和 context 选择模型。文档示例使用 `@wrap_model_call` middleware：短对话用基础模型，长对话用高级模型。

```python
from langchain.agents.middleware import wrap_model_call

@wrap_model_call
def dynamic_model_selection(request, handler):
    message_count = len(request.state["messages"])
    model = advanced_model if message_count > 10 else basic_model
    return handler(request.override(model=model))
```

这类策略适合：

- 成本优化：简单问题用便宜模型。
- 可靠性优化：复杂状态切换到强模型。
- 多租户策略：不同客户使用不同模型。
- 合规策略：某些数据只能走特定 provider 或本地模型。
- A/B test：按实验组切换模型。

文档也提醒：使用 structured output 时，不支持 pre-bound models。动态模型选择如果要配合 structured output，传给 middleware 的模型不要提前 `bind_tools`。

## 6.25 本章在整组资料中的位置

前一章讲 Agent harness，本章讲 harness 中最重要的组件：model。接下来的 Messages、Tools、Structured output、Streaming 和 Middleware 章节，都建立在本章之上。

理解模型接口后，读者应能回答：

- 为什么同一个 agent 换模型后行为不同。
- 为什么 tool calling 失败可能是模型能力问题，不只是工具定义问题。
- 为什么 structured output 要看 provider 支持。
- 为什么 streaming 和 batch 是不同的性能手段。
- 为什么生产系统要关注 retries、rate limit、token usage 和 model routing。

模型不是可替换的黑盒。LangChain 让替换更容易，但选择、配置、观测和约束仍然是工程职责。

## 本章小结

LangChain Models 页面展示的是标准模型接口的完整表面：初始化、provider packages、参数配置、`invoke`、`stream`、`batch`、tool calling、structured output，以及多模态、reasoning、本地模型、prompt caching、server-side tool use、rate limiting、base URL、proxy、token usage、invocation config、configurable models 和 dynamic model selection。

对 Agent 工程来说，模型是推理引擎，但不是万能执行环境。模型负责判断、生成和请求工具；Agent harness 负责工具循环和状态管理；工具和 middleware 负责外部能力、策略和可靠性。选模型时要看具体能力：上下文窗口、tool calling、structured output、多模态、reasoning、成本、延迟和 provider 稳定性。标准接口降低切换成本，但不会替你消除这些差异。

## 参考资料

- LangChain Docs: [Models](https://docs.langchain.com/oss/python/langchain/models)
- LangChain Docs: [Agents](https://docs.langchain.com/oss/python/langchain/agents)
- LangChain Docs: [Messages](https://docs.langchain.com/oss/python/langchain/messages)
- LangChain Docs: [Tools](https://docs.langchain.com/oss/python/langchain/tools)
- LangChain Docs: [Structured output](https://docs.langchain.com/oss/python/langchain/structured-output)
- LangChain Docs: [Streaming](https://docs.langchain.com/oss/python/langchain/streaming)
- LangChain Docs: [Middleware overview](https://docs.langchain.com/oss/python/langchain/middleware)
- LangChain Integrations: [Providers](https://docs.langchain.com/oss/python/integrations/providers/overview)
- LangSmith Docs: [Tracing quickstart](https://docs.smith.langchain.com/observability/how_to_guides/trace_with_langchain)
