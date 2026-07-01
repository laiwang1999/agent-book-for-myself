# 第 34 章 Runtime：把调用上下文、长期记忆和执行身份注入 Agent

## 导读

这一章对应 LangChain 官方文档中的 Runtime 页面。前一章讲 Guardrails，强调安全控制应放在 Agent 执行流的关键位置。本章进一步解释：这些工具、middleware 和 guardrails 在执行时如何拿到“当前是谁、属于哪个 thread、有哪些依赖、可以写到哪里、是否运行在 LangGraph Server 上”这些运行时信息。

LangChain 的 `create_agent` 底层运行在 LangGraph runtime 之上。LangGraph 会暴露一个 `Runtime` 对象，里面包含 context、store、stream writer、execution info 和 server info。它的价值不是“让你知道框架内部状态”，而是提供一条正式的依赖注入通道，避免工具和 middleware 依赖全局变量、硬编码用户 ID 或隐式连接。

本章重点讲清楚：`Runtime` 是 Agent invocation 的运行时容器；`context_schema` 定义本次调用可注入的静态上下文；工具通过 `ToolRuntime` 访问 runtime；middleware 通过 `Runtime` 或 `ModelRequest.runtime` 访问 runtime；而 `execution_info` 与 `server_info` 用来识别 thread、run、assistant 和认证用户。

## 34.1 本章要解决的问题

在真实 Agent 应用中，工具通常需要知道这些信息：

- 当前用户是谁？
- 当前租户或组织是什么？
- 应该连接哪个数据库、向量库或外部服务？
- 本次调用属于哪个 thread 和 run？
- 是否运行在 LangGraph Server 上？
- 当前 authenticated user 是谁？
- 是否可以写长期记忆？
- 是否需要向前端 stream 自定义进度？

如果这些信息通过全局变量、环境变量或闭包硬编码，系统会很难测试，也很容易在多用户、多租户、多线程运行时出错。Runtime 提供的就是一种显式依赖注入机制：每次调用 agent 时传入 context，工具和 middleware 在执行时读取。

## 34.2 Runtime 包含哪些信息

官方页面列出 LangGraph `Runtime` 对象中的五类信息：

| 信息 | 含义 | 典型用途 |
| --- | --- | --- |
| `context` | 本次 invocation 的静态上下文 | user id、租户、配置、数据库连接、feature flags |
| `store` | `BaseStore` 实例 | 长期记忆读写 |
| `stream_writer` | 自定义 stream writer | 通过 `"custom"` stream mode 发送进度或中间事件 |
| `execution_info` | 当前执行身份与重试信息 | thread ID、run ID、attempt number |
| `server_info` | LangGraph Server 特有元数据 | assistant ID、graph ID、authenticated user |

可以把 Runtime 理解成一次 Agent 执行的上下文容器：

```mermaid
flowchart LR
    A["agent.invoke(..., context=Context(...))"] --> R["Runtime"]
    R --> T["Tools via ToolRuntime"]
    R --> M["Middleware via Runtime / ModelRequest.runtime"]
    R --> S["Store / Long-term memory"]
    R --> W["Custom stream writer"]
    R --> I["execution_info / server_info"]
```

这个对象不会替代 Agent state。Agent state 记录对话、messages、自定义状态字段；Runtime 提供依赖、身份和外部环境信息。

## 34.3 Runtime 与 State 的区别

Runtime 和 State 很容易混淆。可以这样区分：

| 维度 | Runtime | Agent State |
| --- | --- | --- |
| 生命周期 | 本次 invocation / run 的运行上下文 | graph 执行中可被 reducer 更新的状态 |
| 主要内容 | 依赖、配置、身份、store、writer | messages、自定义 state 字段、工具结果 |
| 是否由 reducer 更新 | 否 | 是 |
| 典型访问者 | tools、middleware | graph nodes、middleware、agent loop |
| 适合放什么 | user_id、db connection、server metadata | 对话历史、todo、structured result、临时计数 |

工程原则是：不随执行变化、用于依赖注入的信息放 Runtime；会随 Agent loop 更新、需要 checkpoint 或 reducer 管理的信息放 State。

## 34.4 定义 context_schema：为 Runtime Context 建类型

创建 Agent 时，可以通过 `context_schema` 定义 runtime context 的结构。官方示例使用 dataclass：

```python
from dataclasses import dataclass

from langchain.agents import create_agent


@dataclass
class Context:
    user_name: str


agent = create_agent(
    model="gpt-5-nano",
    tools=[...],
    context_schema=Context,
)

agent.invoke(
    {"messages": [{"role": "user", "content": "What's my name?"}]},
    context=Context(user_name="John Smith"),
)
```

这里有两个关键点：

| 步骤 | 含义 |
| --- | --- |
| `context_schema=Context` | 告诉 Agent runtime context 的类型结构 |
| `context=Context(...)` | 每次 invocation 注入具体上下文 |

这比在工具里读取全局 `CURRENT_USER` 更可靠。测试时可以直接传入不同 context；多用户并发时，每个 run 都拿到自己的 runtime context。

## 34.5 在工具中访问 Runtime：ToolRuntime

工具内部通过 `ToolRuntime` 参数访问 runtime。官方示例中，工具读取 `runtime.context.user_id`，并从 `runtime.store` 中查长期记忆：

```python
from dataclasses import dataclass

from langchain.tools import tool, ToolRuntime


@dataclass
class Context:
    user_id: str


@tool
def fetch_user_email_preferences(runtime: ToolRuntime[Context]) -> str:
    """Fetch the user's email preferences from the store."""
    user_id = runtime.context.user_id

    preferences = "The user prefers you to write a brief and polite email."
    if runtime.store:
        if memory := runtime.store.get(("users",), user_id):
            preferences = memory.value["preferences"]

    return preferences
```

这个工具没有硬编码用户 ID，也没有直接从全局 store 读取。它依赖 runtime 注入：

| 访问 | 作用 |
| --- | --- |
| `runtime.context.user_id` | 确定当前用户 |
| `runtime.store` | 读取长期记忆 |
| `runtime.stream_writer` | 可发送工具进度或自定义事件 |

这让工具更可复用。同一个工具可以服务不同用户、不同租户、不同测试上下文。

## 34.6 工具中的 execution_info 与 server_info

工具还可以读取执行身份和 server metadata：

```python
from langchain.tools import tool, ToolRuntime


@tool
def context_aware_tool(runtime: ToolRuntime) -> str:
    """A tool that uses execution and server info."""
    info = runtime.execution_info
    print(f"Thread: {info.thread_id}, Run: {info.run_id}")

    server = runtime.server_info
    if server is not None:
        print(f"Assistant: {server.assistant_id}")
        if server.user is not None:
            print(f"User: {server.user.identity}")

    return "done"
```

`execution_info` 通常包含 thread ID、run ID 和 attempt number。它适合日志、审计、幂等 key、trace 关联。

`server_info` 只有在 LangGraph Server 上运行时才有值；本地开发或非 server 环境中可能是 `None`。因此代码必须做空值判断。

官方页面说明：`runtime.execution_info` 和 `runtime.server_info` 需要 `deepagents>=0.5.0` 或 `langgraph>=1.1.5`。

## 34.7 在 Middleware 中访问 Runtime：Node-style Hooks

Node-style middleware hooks 可以直接接收 `runtime: Runtime[Context]` 参数。官方示例：

```python
from dataclasses import dataclass

from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import before_model, after_model
from langgraph.runtime import Runtime


@dataclass
class Context:
    user_name: str


@before_model
def log_before_model(
    state: AgentState,
    runtime: Runtime[Context],
) -> dict | None:
    print(f"Processing request for user: {runtime.context.user_name}")
    return None


@after_model
def log_after_model(
    state: AgentState,
    runtime: Runtime[Context],
) -> dict | None:
    print(f"Completed request for user: {runtime.context.user_name}")
    return None
```

这类 middleware 适合：

- 根据用户身份记录日志。
- 根据租户配置修改 state。
- 根据运行环境启用或关闭某些控制。
- 在模型调用前后采集指标。

与工具一样，middleware 不应直接从全局状态读取当前用户。Runtime 是更清晰的来源。

## 34.8 在 Wrap-style Middleware 中访问 Runtime

Wrap-style hooks 不直接把 `runtime` 作为第二个参数传入，而是通过 request 对象访问。官方页面说明，`Runtime` 在 `ModelRequest` 参数里：

```python
from langchain.agents.middleware import dynamic_prompt, ModelRequest


@dynamic_prompt
def dynamic_system_prompt(request: ModelRequest) -> str:
    user_name = request.runtime.context.user_name
    return f"You are a helpful assistant. Address the user as {user_name}."
```

这一点和第 15 章 Custom Middleware 对应。Node-style hook 形如：

```python
def before_model(state, runtime): ...
```

Wrap-style 或 request-based hook 则通过：

```python
request.runtime.context
```

访问相同信息。

## 34.9 动态 Prompt：Runtime Context 的典型用法

Runtime context 最常见的用途之一是动态 prompt。官方示例根据用户姓名生成 system prompt：

```python
@dynamic_prompt
def dynamic_system_prompt(request: ModelRequest) -> str:
    user_name = request.runtime.context.user_name
    system_prompt = (
        f"You are a helpful assistant. Address the user as {user_name}."
    )
    return system_prompt
```

更实际的场景包括：

| Context 字段 | Prompt 用法 |
| --- | --- |
| `user_name` | 个性化称呼 |
| `locale` | 选择语言和格式 |
| `tenant_policy` | 注入租户规则 |
| `subscription_plan` | 限制可用能力 |
| `domain` | 调整专业术语和语气 |

需要注意：Runtime context 不等于可以把所有用户数据都塞进 prompt。敏感信息仍应通过最小必要原则处理。能通过工具按需查询的，就不要全部放进 system prompt。

## 34.10 Server Info：认证与部署环境感知

在 LangGraph Server 上运行时，`runtime.server_info` 可以提供 assistant ID、graph ID 和 authenticated user 等信息。官方示例用它做认证检查：

```python
from langchain.agents import AgentState
from langchain.agents.middleware import before_model
from langgraph.runtime import Runtime


@before_model
def auth_gate(state: AgentState, runtime: Runtime) -> dict | None:
    """Block unauthenticated users when running on LangGraph Server."""
    server = runtime.server_info
    if server is not None and server.user is None:
        raise ValueError("Authentication required")

    print(f"Thread: {runtime.execution_info.thread_id}")
    return None
```

这里的逻辑有一个重要边界：`server_info` 为 `None` 时，说明不在 LangGraph Server 环境中。开发环境、测试环境或本地直接 invoke 时可能没有 server user。因此认证逻辑应明确区分：

| 环境 | 处理 |
| --- | --- |
| LangGraph Server 且 user 缺失 | 阻断或报错 |
| 非 server 环境 | 根据测试/开发策略处理 |
| Server user 存在 | 使用 user identity 做鉴权或日志 |

不要在本地测试中假设 `server_info.user` 总是存在。

## 34.11 Runtime 与长期记忆 Store

Runtime 中的 `store` 是长期记忆访问入口。工具可以通过 `runtime.store.get(...)`、`runtime.store.put(...)` 等方式读写用户记忆。

这和第 9 章 Short-term memory 的区别是：

| 记忆类型 | 位置 | 用途 |
| --- | --- | --- |
| Short-term memory | thread state / messages / checkpointer | 单个对话或 thread 内上下文 |
| Long-term memory | `runtime.store` / BaseStore | 跨 thread、跨会话的持久记忆 |

Runtime store 让工具在不依赖全局 store 的情况下访问长期记忆。它也让测试更容易：测试中可以传入内存 store，生产中使用持久 store。

## 34.12 Runtime 与自定义 Streaming

Runtime 还包含 `stream_writer`，用于通过 `"custom"` stream mode 发送信息。官方页面只简要提到它，但它与第 10-11 章 Event streaming / Streaming 关系很直接。

典型用途：

- 工具执行进度，例如 “已搜索 20 个文件”。
- 后台任务阶段，例如 “正在生成报告图表”。
- 自定义状态事件，例如 “已完成第 3 步”。
- 前端不应该进入 messages 的辅助事件。

这类数据不一定适合作为 AI message 返回，但适合通过 custom stream 传给前端状态栏、进度条或日志面板。

## 34.13 Runtime 的工程边界

Runtime 是依赖注入通道，但也容易被滥用。可以按以下原则使用：

| 适合放 Runtime Context | 不适合放 Runtime Context |
| --- | --- |
| user_id、tenant_id、locale | 大段用户资料 |
| db connection、service client | 会随 Agent loop 改变的中间结果 |
| feature flags、config | messages 或 tool outputs |
| request-scoped auth metadata | 需要 checkpoint 的状态 |
| tracing correlation id | 模型应长期记住的信息 |

如果某个值需要被 checkpoint、time travel、branching 或 reducer 管理，它更像 Agent state。如果它只是执行依赖或请求上下文，它更像 Runtime context。

## 34.14 实现检查表

使用 Runtime 时，可以按以下清单检查：

| 检查项 | 要求 |
| --- | --- |
| 定义 `context_schema` | context 类型明确 |
| invoke 时传入 `context` | 每次调用注入当前用户/配置 |
| 工具使用 `ToolRuntime` | 不从全局变量读取用户或 store |
| middleware 使用 `Runtime` 或 `request.runtime` | 动态 prompt、日志、鉴权从 runtime 读取 |
| `server_info` 做空值判断 | 非 LangGraph Server 环境可能为 `None` |
| `execution_info` 用于日志和审计 | thread/run/attempt 可关联 trace |
| 长期记忆走 `runtime.store` | 不硬编码 store 实例 |
| 自定义进度走 `stream_writer` | 不把进度塞进最终回复 |
| 不把可变 state 放进 context | 需要 checkpoint 的内容放 Agent state |
| 测试中注入假 context/store | 工具和 middleware 可独立测试 |

这份清单能帮助避免 Runtime 变成隐式全局状态。它应该让依赖更显式，而不是更混乱。

## 本章小结

Runtime 是 LangChain Agent 在 LangGraph runtime 上运行时的依赖注入容器。它提供 context、store、stream writer、execution info 和 server info。工具通过 `ToolRuntime` 访问它，middleware 通过 `Runtime` 或 `ModelRequest.runtime` 访问它。`context_schema` 定义调用上下文结构，`context` 在每次 invocation 时注入具体值。

本章最重要的工程结论是：Runtime 用来传递请求级依赖和执行身份，不用来保存 Agent 的可变状态。用户、租户、配置、store、thread/run ID、server authenticated user 这些都适合放 Runtime；messages、工具结果、结构化输出、需要 checkpoint 的中间状态则应放 Agent state。把这条边界划清楚，Agent 工具和 middleware 才会可测试、可复用、可审计。

## 参考资料

- LangChain Docs: Runtime, https://docs.langchain.com/oss/python/langchain/runtime
- LangChain Docs: Agents, https://docs.langchain.com/oss/python/langchain/agents
- LangChain Docs: Tools, https://docs.langchain.com/oss/python/langchain/tools
- LangChain Docs: Middleware overview, https://docs.langchain.com/oss/python/langchain/middleware/overview
- LangChain Docs: Custom middleware, https://docs.langchain.com/oss/python/langchain/middleware/custom
- LangChain Docs: Long-term memory, https://docs.langchain.com/oss/python/langchain/long-term-memory
- LangChain Docs: Event streaming, https://docs.langchain.com/oss/python/langchain/event-streaming
- LangGraph Docs: Checkpointers, https://docs.langchain.com/oss/python/langgraph/checkpointers
