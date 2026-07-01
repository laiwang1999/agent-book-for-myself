# 第 35 章 Context Engineering：让 Agent 在正确位置看到正确上下文

## 导读

这一章对应 LangChain 官方文档中的 Context engineering in agents 页面。前一章讲 Runtime，说明工具和 middleware 如何在执行时拿到 context、store、stream writer、execution info 和 server info。本章进一步扩大视角：一个可靠 Agent 到底应该把哪些信息放进模型调用，哪些信息交给工具读取，哪些信息通过 middleware 在生命周期中持久更新？

Context Engineering 不是简单地“把更多资料塞进 prompt”。它的目标是在 Agent Loop 的每个位置提供刚好合适的信息、工具和输出格式，让模型有足够依据做正确动作，又不被无关上下文淹没。LangChain 文档明确指出，Agent 失败往往不是模型完全不够强，而是“正确上下文”没有以正确格式传给模型。

本章会把官方页面重组为三层模型：Model Context、Tool Context、Life-cycle Context。读者应重点理解 transient 与 persistent 的区别：模型调用前临时改写 messages、tools、model、response format，是 transient；工具写入 state、store，或 middleware 总结历史、更新记忆，是 persistent。

## 35.1 本章要解决的问题

Agent 的执行失败通常表现为：

- 模型没有调用应该调用的工具。
- 模型调用了错误工具，或参数填错。
- 模型忽略用户身份、权限、偏好或合规要求。
- 对话变长后，模型被历史噪声干扰。
- 工具结果写回后，后续步骤没有正确利用。
- 输出格式不适合下游系统或前端渲染。

这些问题表面上像“模型不聪明”，但工程上更常见的原因是上下文组织失败。模型没有看到该看的信息，或者看到了太多不该看的信息。

Context Engineering 要回答的问题是：

| 问题 | 工程决策 |
| --- | --- |
| 模型这一次调用需要看到什么 | Model Context |
| 工具执行时应该读写什么 | Tool Context |
| Agent Loop 中间应怎样更新状态 | Life-cycle Context |
| 哪些上下文只是临时注入 | Transient Context |
| 哪些上下文应持久保存 | Persistent Context |

## 35.2 Agent Loop：上下文进入系统的两个核心步骤

典型 Agent Loop 由两个主要步骤构成：

1. Model call：把 prompt、messages、tools 和配置传给 LLM，模型返回最终回答或 tool call 请求。
2. Tool execution：执行模型请求的工具，并把 tool result 返回给 Agent。

```mermaid
flowchart LR
    A["Messages / State / Store / Runtime"] --> B["Model Call"]
    B -->|final answer| E["End"]
    B -->|tool calls| C["Tool Execution"]
    C --> D["Tool Results"]
    D --> A
```

这个 loop 会持续运行，直到模型决定结束。Context Engineering 的工作，就是控制每一步输入、输出和中间更新：

- Model call 看到哪些 messages？
- 当前可用 tools 是哪些？
- 用哪个 model？
- 要求什么 response format？
- Tool 执行时可以读取 state、store、runtime context 吗？
- Tool 结果是否只返回给模型，还是也写入 state/store？
- 对话过长时，middleware 是否应总结历史？

## 35.3 三种上下文：Model、Tool、Life-cycle

官方页面将可控上下文分成三类：

| Context Type | 控制内容 | Transient / Persistent |
| --- | --- | --- |
| Model Context | 进入模型调用的内容：instructions、message history、tools、response format | 通常是 transient |
| Tool Context | 工具可以访问和产生的内容：state、store、runtime context 的读写 | 通常是 persistent |
| Life-cycle Context | 模型和工具调用之间发生的事情：summarization、guardrails、logging 等 | 通常是 persistent |

这三类上下文对应 Agent 工程里的三种职责：

- Model Context 决定模型“这一轮看见什么、能做什么、用什么格式回答”。
- Tool Context 决定外部动作“依据什么信息执行、把结果写到哪里”。
- Life-cycle Context 决定 Agent Loop “如何在轮次之间维护、压缩、审查和记录状态”。

## 35.4 三个数据来源：Runtime Context、State、Store

Context Engineering 不只关心上下文类型，也关心数据来源。官方页面列出三类数据源：

| Data Source | 也可以理解为 | Scope | 示例 |
| --- | --- | --- | --- |
| Runtime Context | 静态配置 | Conversation-scoped | user id、API keys、database connections、permissions、environment settings |
| State | Short-term memory | Conversation-scoped | current messages、uploaded files、auth status、tool results |
| Store | Long-term memory | Cross-conversation | user preferences、extracted insights、memories、historical data |

这三个来源的边界非常重要：

- Runtime Context 适合依赖注入，不适合保存 Agent 运行中不断变化的结果。
- State 适合 thread 内短期记忆和可 checkpoint 的执行状态。
- Store 适合跨 thread 的长期记忆和用户偏好。

如果把长期偏好塞进 messages，prompt 会越来越长；如果把每轮工具结果写进 Runtime Context，就失去了 checkpoint 和 time travel 能力；如果把 API key 写入 Store，可能带来长期敏感信息泄露风险。

## 35.5 Model Context：控制模型每次调用看见什么

Model Context 包括四类核心内容：

| 内容 | 作用 |
| --- | --- |
| System Prompt | 开发者给模型的基础行为和能力说明 |
| Messages | 发送给模型的对话历史和补充上下文 |
| Tools | 模型可选择调用的工具 |
| Response Format | 模型最终回答应遵循的 schema |

这些内容都可以从 State、Store 或 Runtime Context 中动态构造。关键点是：很多 Model Context 更新是 transient 的。也就是说，middleware 临时改写本次 model call 的 messages 或 tools，不一定会写回 Agent state。

### 35.5.1 System Prompt：根据状态、记忆和运行上下文动态生成

系统提示词决定模型行为。不同用户、对话阶段、权限和环境可能需要不同指令。

例如，根据消息数量调整 prompt：

```python
from langchain.agents.middleware import dynamic_prompt, ModelRequest


@dynamic_prompt
def state_aware_prompt(request: ModelRequest) -> str:
    message_count = len(request.messages)
    base = "You are a helpful assistant."

    if message_count > 10:
        base += "\n This is a long conversation - be extra concise."

    return base
```

也可以从 Store 读取长期偏好：

```python
@dynamic_prompt
def store_aware_prompt(request: ModelRequest) -> str:
    user_id = request.runtime.context.user_id
    store = request.runtime.store
    user_prefs = store.get(("preferences",), user_id)

    base = "You are a helpful assistant."
    if user_prefs:
        style = user_prefs.value.get("communication_style", "balanced")
        base += f"\n User prefers {style} responses."

    return base
```

Runtime Context 则适合注入角色、环境和权限：

```python
@dynamic_prompt
def context_aware_prompt(request: ModelRequest) -> str:
    user_role = request.runtime.context.user_role
    env = request.runtime.context.deployment_env

    base = "You are a helpful assistant."
    if user_role == "admin":
        base += "\n You have admin access. You can perform all operations."
    elif user_role == "viewer":
        base += "\n You have read-only access. Guide users to read operations only."

    if env == "production":
        base += "\n Be extra careful with any data modifications."

    return base
```

## 35.6 Messages：临时注入上下文，而不污染长期状态

Messages 是模型实际看到的 prompt 主体。Context Engineering 经常需要在模型调用前临时注入额外内容，例如上传文件摘要、用户写作风格、合规规则。

用 `wrap_model_call` 可以修改本次模型调用的 messages：

```python
from typing import Callable
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse


@wrap_model_call
def inject_file_context(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    uploaded_files = request.state.get("uploaded_files", [])
    if uploaded_files:
        file_descriptions = [
            f"- {file['name']} ({file['type']}): {file['summary']}"
            for file in uploaded_files
        ]

        file_context = f"""Files you have access to in this conversation:
{chr(10).join(file_descriptions)}

Reference these files when answering questions."""

        request = request.override(
            messages=[
                *request.messages,
                {"role": "user", "content": file_context},
            ]
        )

    return handler(request)
```

这里的关键是 transient update：本次模型调用会看到 file context，但它不一定写回 state。这样可以避免把每次动态拼接内容永久塞进对话历史。

如果需要持久更新 messages，可以返回带 `Command` 的 `ExtendedModelResponse`，或使用 `before_model`、`after_model`、`wrap_tool_call` 等 hook 更新 state。

## 35.7 Tools：定义清楚，也要动态选择

工具不仅是 Python 函数。对模型来说，工具的名称、描述、参数名和参数描述都是上下文。工具定义越含糊，模型越容易误用。

官方示例使用 `parse_docstring=True`：

```python
from langchain.tools import tool


@tool(parse_docstring=True)
def search_orders(user_id: str, status: str, limit: int = 10) -> str:
    """Search for user orders by status.

    Use this when the user asks about order history or wants to check
    order status. Always filter by the provided status.

    Args:
        user_id: Unique identifier for the user
        status: Order status: 'pending', 'shipped', or 'delivered'
        limit: Maximum number of results to return
    """
    ...
```

更进一步，工具集也可以动态选择。太多工具会挤占上下文并增加误选概率；太少工具又会限制能力。

根据 State 过滤工具：

```python
@wrap_model_call
def state_based_tools(request: ModelRequest, handler):
    is_authenticated = request.state.get("authenticated", False)
    message_count = len(request.state["messages"])

    if not is_authenticated:
        tools = [t for t in request.tools if t.name.startswith("public_")]
        request = request.override(tools=tools)
    elif message_count < 5:
        tools = [t for t in request.tools if t.name != "advanced_search"]
        request = request.override(tools=tools)

    return handler(request)
```

根据 Runtime Context 过滤权限：

```python
@wrap_model_call
def context_based_tools(request: ModelRequest, handler):
    user_role = request.runtime.context.user_role

    if user_role == "editor":
        tools = [t for t in request.tools if t.name != "delete_data"]
        request = request.override(tools=tools)
    elif user_role != "admin":
        tools = [t for t in request.tools if t.name.startswith("read_")]
        request = request.override(tools=tools)

    return handler(request)
```

工具选择本质上是把“当前用户此刻能做什么”变成模型上下文的一部分。

## 35.8 Model：根据任务、成本和上下文窗口动态选择模型

不同模型有不同能力、成本和 context window。Context Engineering 不只控制 prompt，也可以控制模型选择。

根据对话长度切换模型：

```python
@wrap_model_call
def state_based_model(request: ModelRequest, handler):
    message_count = len(request.messages)

    if message_count > 20:
        model = large_model
    elif message_count > 10:
        model = standard_model
    else:
        model = efficient_model

    request = request.override(model=model)
    return handler(request)
```

根据 Runtime Context 中的成本层级和环境切换模型：

```python
@wrap_model_call
def context_based_model(request: ModelRequest, handler):
    cost_tier = request.runtime.context.cost_tier
    environment = request.runtime.context.environment

    if environment == "production" and cost_tier == "premium":
        model = premium_model
    elif cost_tier == "budget":
        model = budget_model
    else:
        model = standard_model

    request = request.override(model=model)
    return handler(request)
```

这类控制能让 Agent 在可靠性、速度和成本之间动态平衡。

## 35.9 Response Format：根据阶段和用户选择输出 schema

Structured Output 也是 Model Context 的一部分。schema 会指导模型最终输出什么字段、类型和描述。

例如，早期对话使用简洁响应，后续对话使用详细响应：

```python
from pydantic import BaseModel, Field


class SimpleResponse(BaseModel):
    answer: str = Field(description="A brief answer")


class DetailedResponse(BaseModel):
    answer: str = Field(description="A detailed answer")
    reasoning: str = Field(description="Explanation of reasoning")
    confidence: float = Field(description="Confidence score 0-1")


@wrap_model_call
def state_based_output(request: ModelRequest, handler):
    if len(request.messages) < 3:
        request = request.override(response_format=SimpleResponse)
    else:
        request = request.override(response_format=DetailedResponse)

    return handler(request)
```

根据用户偏好或角色选择 response format，也属于 Context Engineering。关键是不要把所有输出都做成一个超大 schema。schema 越复杂，模型越难稳定满足，前端也越难渐进渲染。

## 35.10 Tool Context：工具既读取上下文，也写入上下文

工具执行时不仅接收模型传入的参数，还可以读取 State、Store 和 Runtime Context。

读取 State：

```python
from langchain.tools import tool, ToolRuntime


@tool
def check_authentication(runtime: ToolRuntime) -> str:
    is_authenticated = runtime.state.get("authenticated", False)
    return "User is authenticated" if is_authenticated else "User is not authenticated"
```

读取 Store：

```python
@tool
def get_preference(preference_key: str, runtime: ToolRuntime[Context]) -> str:
    user_id = runtime.context.user_id
    existing_prefs = runtime.store.get(("preferences",), user_id)
    if existing_prefs:
        value = existing_prefs.value.get(preference_key)
        return f"{preference_key}: {value}" if value else f"No preference set for {preference_key}"
    return "No preferences found"
```

读取 Runtime Context：

```python
@tool
def fetch_user_data(query: str, runtime: ToolRuntime[Context]) -> str:
    user_id = runtime.context.user_id
    api_key = runtime.context.api_key
    db_connection = runtime.context.db_connection

    results = perform_database_query(db_connection, query, api_key)
    return f"Found {len(results)} results for user {user_id}"
```

工具写入 State 时，可以返回 `Command`：

```python
from langgraph.types import Command


@tool
def authenticate_user(password: str, runtime: ToolRuntime) -> Command:
    if password == "correct":
        return Command(update={"authenticated": True})
    return Command(update={"authenticated": False})
```

写入 Store 则适合长期记忆：

```python
@tool
def save_preference(
    preference_key: str,
    preference_value: str,
    runtime: ToolRuntime[Context],
) -> str:
    user_id = runtime.context.user_id
    existing = runtime.store.get(("preferences",), user_id)
    prefs = existing.value if existing else {}
    prefs[preference_key] = preference_value
    runtime.store.put(("preferences",), user_id, prefs)
    return f"Saved preference: {preference_key} = {preference_value}"
```

## 35.11 Life-cycle Context：在模型与工具之间持久维护状态

Life-cycle Context 控制 Agent Loop 中间发生的事情，例如 summarization、guardrails、logging。它通常通过 middleware 实现，并且常常会持久更新 State 或 Store。

官方示例是 `SummarizationMiddleware`：

```python
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware


agent = create_agent(
    model="gpt-5.5",
    tools=[...],
    middleware=[
        SummarizationMiddleware(
            model="gpt-5.4-mini",
            trigger={"tokens": 4000},
            keep={"messages": 20},
        ),
    ],
)
```

当对话超过 token 限制时，它会：

1. 使用另一个 LLM call 总结旧消息。
2. 用 summary message 替换旧消息并写入 State。
3. 保留最近 messages，以维持局部上下文。

这与 transient message injection 不同。Summarization 是 persistent update：未来 turn 会看到 summary，而不是原始旧消息。

## 35.12 Transient 与 Persistent：最容易出错的边界

官方最佳实践特别强调要理解 transient vs persistent。

| 更新类型 | 示例 | 是否保存 |
| --- | --- | --- |
| Transient | `wrap_model_call` 临时追加合规规则、文件摘要、写作风格 | 通常不保存到 state |
| Persistent | tool 返回 `Command(update=...)`、SummarizationMiddleware 替换消息、保存偏好到 Store | 保存 |

判断原则：

- 只为了帮助本次 model call 的内容，倾向 transient。
- 代表事实状态变化、认证状态、长期偏好、对话压缩结果，倾向 persistent。
- 如果未来 turn、checkpoint、time travel、branching 需要看到它，应 persistent。
- 如果每次都能从 state/store/runtime 重新计算，不必持久写入 messages。

这个边界决定 Agent 是否能保持清晰记忆，而不是把所有临时提示都污染成永久历史。

## 35.13 Best Practices：从简单开始，逐层增加动态上下文

官方页面给出六条最佳实践：

| 实践 | 含义 |
| --- | --- |
| Start simple | 先用静态 prompt 和 tools，必要时再加动态逻辑 |
| Test incrementally | 每次只增加一个 context engineering feature |
| Monitor performance | 监控 model calls、token usage 和 latency |
| Use built-in middleware | 优先使用 SummarizationMiddleware、LLMToolSelectorMiddleware 等 |
| Document your context strategy | 说明哪些上下文从哪里来、为什么传给模型 |
| Understand transient vs persistent | 区分临时模型上下文和持久状态更新 |

可以补充一个工程原则：Context Engineering 要可观测。每次动态选择工具、切换模型、注入消息、选择 schema、总结历史，都应该能在日志或 trace 中解释。否则 Agent 出错时，很难判断模型看到的到底是什么。

## 35.14 实现检查表

设计 Agent 的 Context Engineering 时，可以按以下清单检查：

| 检查项 | 问题 |
| --- | --- |
| Model Context 是否最小充分 | 模型是否看到必要 instructions、messages、tools、response format |
| Tool 描述是否清晰 | 名称、description、参数说明是否足够指导模型 |
| 工具集是否动态过滤 | 未认证或低权限用户是否看不到高风险工具 |
| Runtime Context 是否只放静态配置 | user_id、role、env、API client 等是否边界清晰 |
| State 是否只保存 thread 内状态 | auth、uploaded files、messages、tool results 是否可 checkpoint |
| Store 是否只保存长期记忆 | preferences、insights、historical data 是否跨 thread |
| message injection 是否 transient | 临时提示是否避免污染历史 |
| state/store 写入是否 deliberate | 持久写入是否有明确用途 |
| life-cycle middleware 是否可观测 | summarization、guardrails、logging 是否能追踪 |
| 是否监控成本与延迟 | 动态上下文是否导致 token 和 latency 膨胀 |

这份清单能帮助你避免“上下文越多越好”的误区。真正的目标是让每个执行点获得恰当上下文。

## 本章小结

Context Engineering 是构建可靠 Agent 的核心工程工作。它控制模型每次调用看到的 prompt、messages、tools、model 和 response format；控制工具执行时如何读取和写入 State、Store、Runtime Context；也控制 Agent Loop 中间通过 middleware 进行 summarization、guardrails、logging 和状态更新。

本章最重要的工程结论是：上下文不是一个大 prompt，而是一套分层系统。Model Context 多数是 transient，服务于单次模型调用；Tool Context 和 Life-cycle Context 经常是 persistent，会影响未来 turn、checkpoint 和长期记忆。把 Runtime Context、State、Store 的来源边界划清楚，再用 middleware 在正确位置注入或更新上下文，Agent 才会更可靠、更可测试、更可解释。

## 参考资料

- LangChain Docs: Context engineering in agents, https://docs.langchain.com/oss/python/langchain/context-engineering
- LangChain Docs: Runtime, https://docs.langchain.com/oss/python/langchain/runtime
- LangChain Docs: Middleware overview, https://docs.langchain.com/oss/python/langchain/middleware/overview
- LangChain Docs: Custom middleware, https://docs.langchain.com/oss/python/langchain/middleware/custom
- LangChain Docs: Tools, https://docs.langchain.com/oss/python/langchain/tools
- LangChain Docs: Short-term memory, https://docs.langchain.com/oss/python/langchain/short-term-memory
- LangChain Docs: Long-term memory, https://docs.langchain.com/oss/python/langchain/long-term-memory
- LangChain Docs: Structured output, https://docs.langchain.com/oss/python/langchain/structured-output
