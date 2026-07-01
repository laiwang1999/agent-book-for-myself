# 第 8 章 LangChain Tools：Agent 采取行动的类型化接口

## 导读

这一章对应 LangChain 官方文档中的 Tools 页面。前面第 5 章讲 Agent loop，第 6 章讲模型，第 7 章讲 messages；本章进入 Agent 能力边界中最关键的一层：Tools。

Tools 扩展了 Agent 能做的事。没有工具，模型只能阅读上下文并生成文本；有了工具，Agent 才能查询实时数据、访问数据库、执行代码、读取文件、调用业务 API，并对现实系统采取行动。LangChain 的工具本质上是 callable function，但它们不是普通 helper：它们有清晰的名称、描述、参数 schema、返回值语义、运行时上下文和错误处理策略。模型会根据这些信息决定何时调用工具，以及传入什么参数。

本章会把 Tools 页面整理成工程化手册：如何定义工具，如何设计 schema，如何用 `ToolRuntime` 访问 state、context、store 和 stream writer，工具返回值有哪些形式，什么时候返回 `Command`，如何处理错误，如何做动态工具选择，什么是 headless tools，以及 server-side tool use 与普通工具有什么不同。

## 8.1 本章要解决的问题

Tools 页面主要回答这些问题：

| 问题 | 对应内容 |
| --- | --- |
| 工具是什么？ | Agent 调用外部能力的 typed interface。 |
| 如何创建工具？ | 使用 `@tool`，用 type hints 和 docstring 定义 schema 与说明。 |
| 工具如何访问运行时上下文？ | 使用 `ToolRuntime` 访问 state、context、store、stream writer、execution info、server info。 |
| 工具如何更新 Agent state？ | 返回 `Command`，并在需要时附带 `ToolMessage`。 |
| 工具返回值有哪些类型？ | string、object、multimodal content、`Command`、`return_direct`。 |
| 如何处理工具错误？ | 使用 middleware，例如 `wrap_tool_call`。 |
| 如何动态选择工具？ | 根据 state、store、context 过滤工具，或运行时注册工具。 |
| Headless tools 解决什么问题？ | 让工具 schema 在 server 注册，但实际执行发生在客户端或外部环境。 |
| Server-side tool use 与 LangChain tools 有何不同？ | 前者由模型 provider 执行，后者由你的应用执行。 |

这章的核心思想是：工具设计决定 Agent 能力，也决定 Agent 风险边界。

## 8.2 工具不是普通函数，而是模型可见的外部能力

一个工具至少包含两层：

| 层次 | 作用 |
| --- | --- |
| Schema | 工具名、描述、参数名、参数类型、参数描述。模型根据它决定是否调用以及如何填参。 |
| Implementation | 实际执行逻辑，可能查询数据库、调用 API、读写文件或返回计算结果。 |

模型看不到你的 Python 实现细节。它主要依赖 schema 和描述来理解工具。因此，工具名和 docstring 是 prompt 的一部分。

错误示例：

```python
def do_stuff(x: str) -> str:
    ...
```

更好的工具：

```python
def search_customer_database(query: str, limit: int = 10) -> str:
    """Search customer records by name, email, or account id."""
    ...
```

好的工具应做到：

- 名称明确。
- 参数少而清晰。
- 类型提示完整。
- 描述告诉模型何时使用。
- 返回值对模型可读。
- 错误信息可恢复。
- 副作用边界明确。

## 8.3 基础工具定义：`@tool`

最简单的工具定义方式是使用 `@tool` 装饰器：

```python
from langchain.tools import tool

@tool
def search_database(query: str, limit: int = 10) -> str:
    """Search the customer database for records matching the query.

    Args:
        query: Search terms to look for
        limit: Maximum number of results to return
    """
    return f"Found {limit} results for '{query}'"
```

这里有两个关键点。

第一，type hints 是必需的，因为它们定义工具输入 schema。没有明确类型，模型就难以知道参数应该如何填写。

第二，docstring 会成为工具描述，帮助模型判断什么时候使用该工具。Docstring 应该准确、简洁、行动导向，而不是泛泛解释内部实现。

工具命名建议使用 `snake_case`，例如 `web_search`。有些 provider 对空格、特殊字符或不规范工具名兼容性不好。使用字母、数字、下划线和短横线能提高跨 provider 兼容性。

## 8.4 自定义工具名与描述

默认工具名来自函数名。需要更清晰的名称时，可以显式指定：

```python
@tool("web_search")
def search(query: str) -> str:
    """Search the web for information."""
    return f"Results for: {query}"
```

也可以覆盖自动生成的描述：

```python
@tool(
    "calculator",
    description="Performs arithmetic calculations. Use this for any math problems.",
)
def calc(expression: str) -> str:
    """Evaluate mathematical expressions."""
    return str(eval(expression))
```

描述应告诉模型：

- 工具做什么。
- 什么时候用。
- 输入参数是什么。
- 有什么限制。
- 不应该什么时候用。

例如，搜索工具可以说明“用于获取最新信息”；数据库工具可以说明“只查询当前用户授权范围内数据”；写操作工具可以说明“会修改系统状态，调用前必须确认参数完整”。

## 8.5 高级 Schema：Pydantic 与 JSON Schema

复杂输入可以用 Pydantic model 或 JSON Schema 定义。Pydantic 适合需要字段描述、默认值、枚举和校验的场景。

```python
from typing import Literal
from pydantic import BaseModel, Field
from langchain.tools import tool

class WeatherInput(BaseModel):
    """Input for weather queries."""

    location: str = Field(description="City name or coordinates")
    units: Literal["celsius", "fahrenheit"] = Field(
        default="celsius",
        description="Temperature unit preference",
    )
    include_forecast: bool = Field(
        default=False,
        description="Include 5-day forecast",
    )

@tool(args_schema=WeatherInput)
def get_weather(
    location: str,
    units: str = "celsius",
    include_forecast: bool = False,
) -> str:
    """Get current weather and optional forecast."""
    ...
```

这种 schema 对模型很有帮助。它能减少参数误填，明确可选值，并让工具调用更稳定。

适合使用高级 schema 的场景：

- 参数超过两个。
- 参数有枚举值。
- 参数有复杂嵌套结构。
- 需要字段级描述。
- 参数默认值有业务意义。
- 下游系统对参数格式严格。

## 8.6 保留参数名：不要把 `config` 和 `runtime` 当工具参数

文档明确指出，`config` 和 `runtime` 是保留参数名，不能作为模型可见的工具参数。

| 参数名 | 保留用途 |
| --- | --- |
| `config` | LangChain 内部用于传递 `RunnableConfig`。 |
| `runtime` | 用于注入 `ToolRuntime`，访问 state、context、store 等运行时信息。 |

如果工具需要访问运行时信息，应使用：

```python
from langchain.tools import ToolRuntime

def my_tool(runtime: ToolRuntime) -> str:
    ...
```

`runtime` 会由框架自动注入，并且对模型隐藏。模型不会在工具 schema 中看到 `runtime`，因此也不会尝试填写它。

这条规则很重要。模型可见参数应该只包含它需要决定的业务输入；运行时信息应由系统注入，而不是让模型自己提供。

## 8.7 `ToolRuntime`：工具访问运行时信息的统一入口

Tools 页面推荐使用 `ToolRuntime` 作为统一接口，替代旧的 `InjectedState`、`InjectedStore`、`get_runtime()`、`InjectedToolCallId` 等模式。

`ToolRuntime` 可以访问：

| 组件 | 用途 |
| --- | --- |
| `state` | 当前 conversation 的 short-term memory，例如 messages、自定义 state 字段。 |
| `context` | 每次 invoke 传入的不可变运行时配置，例如 user id、tenant、权限。 |
| `store` | 跨 conversation 的 long-term memory。 |
| `stream_writer` | 工具执行过程中发出实时进度。 |
| `execution_info` | thread id、run id、retry attempt 等执行身份信息。 |
| `server_info` | LangGraph Server 上的 assistant id、graph id、authenticated user。 |
| `config` | 当前执行的 `RunnableConfig`。 |
| `tool_call_id` | 当前工具调用 ID，用于构造 `ToolMessage`。 |

这种统一接口的好处是：工具签名更清楚，运行时信息来源更集中，也更容易迁移和测试。

## 8.8 访问 State：读取短期记忆

State 表示当前 conversation 的短期记忆，包含 messages 和你定义的自定义字段。工具可以通过 `runtime.state` 读取。

```python
from langchain.tools import tool, ToolRuntime
from langchain.messages import HumanMessage

@tool
def get_last_user_message(runtime: ToolRuntime) -> str:
    """Get the most recent message from the user."""
    messages = runtime.state["messages"]
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message.content
    return "No user messages found"
```

模型不会看到 `runtime` 参数。它只知道这个工具可以获取最后一条用户消息。

也可以读取自定义 state 字段：

```python
@tool
def get_user_preference(pref_name: str, runtime: ToolRuntime) -> str:
    """Get a user preference value."""
    preferences = runtime.state.get("user_preferences", {})
    return preferences.get(pref_name, "Not set")
```

工具读取 state 时要注意：state 是当前对话范围内的数据，不等于长期用户画像。长期信息应放在 store 中。

## 8.9 更新 State：返回 `Command`

当工具需要更新 Agent state 时，应返回 `Command`。如果模型需要看到工具成功执行的结果，还应在 update 中包含 `ToolMessage`。

```python
from langchain.agents import AgentState
from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command

class CustomState(AgentState):
    user_name: str

@tool
def set_user_name(
    new_name: str,
    runtime: ToolRuntime[None, CustomState],
) -> Command:
    """Set the user's name in the conversation state."""
    return Command(
        update={
            "user_name": new_name,
            "messages": [
                ToolMessage(
                    content=f"User name set to {new_name}.",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )
```

这里有三个重点：

1. `Command(update=...)` 修改 state。
2. `ToolMessage` 让模型知道工具结果。
3. `runtime.tool_call_id` 把工具结果绑定回当前 tool call。

如果多个工具可能并行更新同一个 state field，应为该字段定义 reducer。否则并发写入冲突时，合并语义不清晰。

## 8.10 Context：每次调用传入的不可变配置

`context` 是每次 invocation 传入的不可变运行时配置。它适合放：

- user id。
- tenant id。
- session info。
- 当前权限。
- locale。
- feature flag。
- 本次请求相关业务配置。

文档强调：`thread_id` 用于划定 conversation、message history 和 checkpoints；`context` 则承载 tools 和 middleware 每次运行需要读取的数据。生产中通常两者都传。

示意：

```python
from dataclasses import dataclass

@dataclass
class UserContext:
    user_id: str

@tool
def get_account_info(runtime: ToolRuntime[UserContext]) -> str:
    """Get the current user's account information."""
    user_id = runtime.context.user_id
    ...
```

调用时：

```python
agent.invoke(
    {"messages": [{"role": "user", "content": "What's my current balance?"}]},
    config={"configurable": {"thread_id": "thread-1"}},
    context=UserContext(user_id="user123"),
)
```

不要让模型自己提供 user id 来决定权限。user id 应来自认证系统或服务端上下文，再通过 `context` 注入。

## 8.11 Store：跨会话的长期记忆

`runtime.store` 访问 long-term memory。与 state 不同，store 中的数据可以跨 conversation 保存。

常见用途：

- 用户偏好。
- 长期事实。
- 账户级设置。
- 可复用知识。
- 多会话共享信息。

Store 使用 namespace/key 模式组织数据：

```python
@tool
def get_user_info(user_id: str, runtime: ToolRuntime) -> str:
    """Look up user info."""
    user_info = runtime.store.get(("users",), user_id)
    return str(user_info.value) if user_info else "Unknown user"

@tool
def save_user_info(
    user_id: str,
    user_info: dict,
    runtime: ToolRuntime,
) -> str:
    """Save user info."""
    runtime.store.put(("users",), user_id, user_info)
    return "Successfully saved user info."
```

生产环境不应使用 `InMemoryStore` 作为长期存储。应使用持久化实现，例如 Postgres-backed store。否则服务重启或多实例部署会丢失数据或出现不一致。

## 8.12 Stream Writer、Execution Info 与 Server Info

长时间运行的工具可以使用 `runtime.stream_writer` 发出进度更新：

```python
@tool
def get_weather(city: str, runtime: ToolRuntime) -> str:
    """Get weather for a given city."""
    writer = runtime.stream_writer
    writer(f"Looking up data for city: {city}")
    writer(f"Acquired data for city: {city}")
    return f"It's always sunny in {city}!"
```

这适合：

- 文件处理进度。
- 多步骤检索。
- 长时间计算。
- 用户可见的后台任务状态。

`runtime.execution_info` 可以读取 thread id、run id、retry state 和 attempt number。工具可以据此记录日志、识别重试、生成幂等 key 或关联外部审计记录。

`runtime.server_info` 只在 LangGraph Server 上有值，可读取 assistant id、graph id 和 authenticated user。本地开发或测试时通常为 `None`，因此工具代码应做好空值处理。

## 8.13 工具返回值：String、Object、Multimodal、Command

工具返回值决定模型下一步能看到什么。

| 返回值 | 适合场景 | 行为 |
| --- | --- | --- |
| string | 人类可读文本结果。 | 转成 `ToolMessage`，模型继续阅读并推理。 |
| object | 结构化结果，例如 dict。 | 序列化后给模型读取字段。 |
| multimodal content | 图片、音频、文件等内容块。 | 转成 multimodal `ToolMessage`。 |
| `Command` | 工具需要更新 Agent state。 | 更新 state，可附带 `ToolMessage`。 |

返回 string 示例：

```python
@tool
def get_weather(city: str) -> str:
    """Get weather for a city."""
    return f"It is currently sunny in {city}."
```

返回 object 示例：

```python
@tool
def get_weather_data(city: str) -> dict:
    """Get structured weather data for a city."""
    return {
        "city": city,
        "temperature_c": 22,
        "conditions": "sunny",
    }
```

如果下游 reasoning 需要明确字段，object 比自由文本更稳。如果模型只需要读一段解释，string 更直接。

## 8.14 Multimodal Tool Result：工具也可以返回内容块

当模型支持多模态工具结果时，工具可以返回标准 content blocks。

```python
@tool
def capture_screenshot() -> list[dict]:
    """Capture a screenshot of the current page."""
    return [
        {"type": "text", "text": "Screenshot of the current page:"},
        {"type": "image", "url": "https://example.com/page.png"},
    ]
```

这类返回值会转成带 multimodal `content` 的 `ToolMessage`。后续可以用 `message.content_blocks` 读取标准化后的内容块。

注意：模型必须支持你返回的 modality。不要给只支持文本的模型返回图片或音频，并期待它理解。工具设计要和模型能力匹配。

## 8.15 `return_direct=True`：绕过下一次模型调用

默认情况下，工具结果会返回给模型，模型再生成最终回答。某些工具结果已经是完整、用户可见的答案，此时可以设置 `return_direct=True`。

```python
@tool(return_direct=True)
def fetch_order_status(order_id: str) -> str:
    """Fetch the current status of a customer order."""
    return f"Order {order_id} is shipped and will arrive in 2 days."
```

`return_direct=True` 的效果：

- 工具正常执行。
- 结果仍会包装为 `ToolMessage`。
- Agent 停止循环。
- 工具输出直接作为最终结果返回，不再经过模型改写。

适合场景：

- 查询结果已是完整答案。
- 希望避免额外模型调用。
- 需要 deterministic、unmodified output。

不适合场景：

- 工具结果需要总结。
- 工具结果需要和其他工具结果合并。
- 工具结果需要进一步推理。
- 输出需要由模型调整语气或格式。

## 8.16 工具错误处理：用 Middleware 而不是到处 try/catch

工具调用可能失败：参数错误、网络错误、权限错误、第三方服务不可用、业务状态异常。文档建议用 agent middleware 处理工具错误。

示意：

```python
from collections.abc import Callable
from langchain.agents.middleware import wrap_tool_call
from langchain.messages import ToolMessage
from langchain.tools.tool_node import ToolCallRequest

@wrap_tool_call
def handle_tool_errors(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage],
) -> ToolMessage:
    """Convert tool exceptions into ToolMessages the model can handle."""
    try:
        return handler(request)
    except Exception as e:
        return ToolMessage(
            content=f"Tool error: Please check your input and try again. ({e})",
            tool_call_id=request.tool_call["id"],
        )
```

这样做的好处是：

- 工具实现保持业务逻辑清晰。
- 错误处理策略集中。
- 模型可以看到可恢复错误信息。
- 可以按工具、异常类型或上下文定制处理。

不要无差别吞掉所有错误。权限错误、数据破坏风险、支付失败等高风险错误应明确中断或上报，而不是让模型继续猜。

## 8.17 Dynamic Tool Selection：不是所有工具都应一直暴露

工具越多，模型越容易困惑，context 也越重。Dynamic tool selection 允许在运行时根据 state、store 或 context 调整可用工具集合。

适合场景：

- 用户未登录时只暴露 public tools。
- 管理员、编辑、访客拥有不同工具权限。
- 某些工具只在对话进入特定阶段后开放。
- feature flag 控制工具能力。
- 不同用户购买了不同功能。

基于 state 的过滤示例思想：

```python
@wrap_model_call
def state_based_tools(request, handler):
    is_authenticated = request.state.get("authenticated", False)
    if not is_authenticated:
        tools = [t for t in request.tools if t.name.startswith("public_")]
        request = request.override(tools=tools)
    return handler(request)
```

基于 context 的过滤适合权限控制：

```python
@wrap_model_call
def context_based_tools(request, handler):
    user_role = request.runtime.context.user_role
    if user_role == "viewer":
        tools = [t for t in request.tools if t.name.startswith("read_")]
        request = request.override(tools=tools)
    return handler(request)
```

动态工具选择是安全和可用性的结合：既减少模型选择负担，也避免把不该调用的能力暴露给模型。

## 8.18 Runtime Tool Registration：运行时发现和注册工具

有些工具不是启动时就知道的，例如：

- 从 MCP server 动态加载。
- 根据用户配置生成。
- 从远程 registry 获取。
- 根据数据源动态创建。

这时需要两个 middleware hook：

| Hook | 作用 |
| --- | --- |
| `wrap_model_call` | 把动态工具加入本次模型请求。 |
| `wrap_tool_call` | 处理这些动态工具的实际执行。 |

如果只在 `wrap_model_call` 暴露工具，但没有在 `wrap_tool_call` 中告诉 agent 如何执行，模型即使选择了工具，运行时也无法调用。

这类机制能力很强，但也需要严格治理：

- 工具来源是否可信。
- schema 是否经过验证。
- 执行权限如何控制。
- 是否会产生副作用。
- 是否需要 sandbox。
- 是否需要 human approval。

动态工具注册尤其适合 MCP 场景，但生产中不要把外部 registry 的工具无审查地暴露给模型。

## 8.19 Headless Tools：Schema 在服务端，执行在客户端

Headless tools 是 schema-only tools。服务端注册工具名称、描述和参数 schema，让模型可以像调用普通工具一样请求它；但实际执行不在服务端进程，而是在客户端、浏览器、外部服务或人工步骤中完成。

适合场景：

| 场景 | 原因 |
| --- | --- |
| 浏览器 API | Geolocation、Clipboard、Canvas、File picker 等只存在于用户端。 |
| 隐私和本地性 | 数据留在设备上，例如 IndexedDB 中的本地 memory。 |
| 低延迟本地操作 | 纯本地动作不必回到服务器执行。 |
| 结构化安全效果 | 用许多小而 typed 的工具替代任意 `eval`。 |

Headless tool 的运行过程：

1. 用 `tool(name=..., description=..., args_schema=...)` 定义 schema-only tool。
2. 把工具注册到 `create_agent` 或 LangGraph graph。
3. 模型请求该工具时，graph 暂停并产生 interrupt payload。
4. 客户端或外部系统执行动作。
5. 使用工具结果 resume graph。

这与普通工具不同：普通工具的 Python 函数在服务端执行；headless tool 的 Python 侧没有 `.implement()`，实际实现由客户端或外部环境提供。

## 8.20 Prebuilt Tools 与 Server-side Tool Use

LangChain 提供大量 prebuilt tools 和 toolkits，例如 web search、code interpretation、database access 等。对于常见能力，优先使用成熟工具或 integration，通常比自己临时封装更稳。

但还要区分 server-side tool use。某些 chat models 内置工具，例如 provider 侧 web search 或 code interpreter。这些工具由模型 provider 在服务器侧执行，不需要你定义或托管工具逻辑。

对比：

| 模式 | 执行位置 | 控制力 | 适合场景 |
| --- | --- | --- | --- |
| LangChain custom tool | 你的应用服务。 | 高。 | 私有业务系统、权限控制、审计、状态更新。 |
| Prebuilt tool | 你的应用服务或集成服务。 | 中到高。 | 通用能力，例如搜索、数据库、代码执行。 |
| Server-side tool use | Provider 服务器侧。 | 较低。 | Provider 内置搜索、代码解释器、快速原型。 |
| Headless tool | 客户端或外部环境。 | 取决于实现。 | 浏览器、本地设备、隐私敏感操作。 |

业务关键工具通常应由你自己的应用控制，而不是完全交给 provider server-side tool use。

## 8.21 工具设计清单

设计工具时，可以用下面清单审查：

| 检查项 | 应达到的状态 |
| --- | --- |
| 名称 | 使用 `snake_case`，语义明确。 |
| 描述 | 说明何时使用、输入含义、限制和失败策略。 |
| Schema | type hints 完整，复杂参数用 Pydantic 或 JSON Schema。 |
| 参数 | 只暴露模型需要决定的业务参数，不暴露 user id、权限等系统参数。 |
| Runtime | 通过 `ToolRuntime` 读取 state、context、store 和 tool_call_id。 |
| 返回值 | 根据语义选择 string、object、multimodal、Command 或 return_direct。 |
| 状态更新 | 用 `Command`，需要模型知道结果时附带 `ToolMessage`。 |
| 并发 | 多工具并行写同一字段时定义 reducer。 |
| 错误 | 用 middleware 统一处理可恢复错误，高风险错误明确中断。 |
| 安全 | 对写操作、支付、消息发送、权限变更加入审批或 guardrails。 |
| 可观测性 | 使用 execution_info、tool_call_id 和 LangSmith trace 关联日志。 |

工具设计得越清楚，模型越容易正确调用；工具边界越清楚，Agent 越容易进入生产。

## 8.22 本章在整组资料中的位置

第 5 章讲 Agent loop，第 6 章讲模型，第 7 章讲 messages。本章讲工具。四者关系可以这样理解：

```text
messages 提供上下文
model 读取上下文并请求行动
tools 执行外部动作
agent harness 管理循环、状态和控制策略
```

后续章节中的 short-term memory、streaming、structured output、middleware、guardrails、runtime、context engineering、MCP 和 human-in-the-loop，都会继续围绕工具能力展开。

## 本章小结

LangChain tools 是 Agent 采取行动的类型化接口。`@tool` 用函数名、type hints 和 docstring 生成模型可见 schema；`ToolRuntime` 让工具访问 state、context、store、stream writer、execution info、server info 和 tool call id；返回值可以是 string、object、multimodal content、`Command`，也可以用 `return_direct=True` 直接结束 agent loop。

生产工具设计的重点不只是“能被模型调用”，而是安全、清晰、可恢复、可观测。不要把 user id、权限、运行时配置交给模型填写；用 `context` 和 `ToolRuntime` 注入。需要修改 state 时返回 `Command`，需要跨会话记忆时使用 store，长任务用 stream writer，错误处理用 middleware，高风险工具用 guardrails 或 human-in-the-loop。工具设计决定 Agent 能做什么，也决定 Agent 可能造成什么风险。

## 参考资料

- LangChain Docs: [Tools](https://docs.langchain.com/oss/python/langchain/tools)
- LangChain Docs: [Agents](https://docs.langchain.com/oss/python/langchain/agents)
- LangChain Docs: [Models](https://docs.langchain.com/oss/python/langchain/models)
- LangChain Docs: [Messages](https://docs.langchain.com/oss/python/langchain/messages)
- LangChain Docs: [Short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)
- LangChain Docs: [Streaming](https://docs.langchain.com/oss/python/langchain/streaming)
- LangChain Docs: [Middleware overview](https://docs.langchain.com/oss/python/langchain/middleware)
- LangChain Docs: [Human-in-the-loop](https://docs.langchain.com/oss/python/langchain/human-in-the-loop)
- LangChain Docs: [Model Context Protocol](https://docs.langchain.com/oss/python/langchain/mcp)
- LangChain Integrations: [Tools and toolkits](https://docs.langchain.com/oss/python/integrations/tools)
