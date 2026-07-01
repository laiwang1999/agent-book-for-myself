# 第 9 章 Short-term Memory：让 Agent 在单个 Thread 中保持上下文

## 导读

这一章对应 LangChain 官方文档中的 Short-term memory 页面。前面几章已经讲了 Agent、Models、Messages 和 Tools；本章解释这些组件如何在一条对话或一次任务链中持续工作：Agent 如何记住前几轮交互、如何把消息历史保存到 checkpoint、如何在上下文窗口有限时裁剪或总结历史，以及工具和 middleware 如何读取或修改短期记忆。

Short-term memory 不是“让模型永久记住用户”。它的范围是单个 thread 或 conversation。Thread 类似邮件中的一条会话线：同一个 thread 内的多次交互属于同一段上下文；不同 thread 之间应隔离。需要跨会话保存用户偏好、长期事实或应用级知识时，应使用 long-term memory。

本章的关键问题是：如何在保持上下文连续性的同时，避免 message history 无限增长导致成本、延迟和上下文污染。

## 9.1 本章要解决的问题

Short-term memory 页面主要回答这些问题：

| 问题 | 对应机制 |
| --- | --- |
| Agent 如何记住同一对话中的前文？ | 通过 checkpointer 持久化 thread-level state。 |
| Thread 是什么？ | 一组属于同一会话的多次交互，用 `thread_id` 标识。 |
| 默认 memory 保存什么？ | `AgentState` 中的 `messages`。 |
| 如何扩展短期记忆？ | 自定义 `AgentState`，通过 `state_schema` 添加字段。 |
| 长对话为什么有问题？ | 上下文窗口有限，旧内容会增加成本、延迟和注意力干扰。 |
| 如何管理过长历史？ | Trim、delete、summarize 或自定义过滤策略。 |
| 工具如何访问 memory？ | 通过 `ToolRuntime.state` 读取和写入。 |
| Middleware 如何影响 memory？ | `dynamic_prompt`、`before_model`、`after_model` 可以读取或修改 state。 |

这章把 memory 当作工程状态管理问题，而不是神秘的“模型记忆”能力。

## 9.2 Short-term Memory 的边界

Memory 是系统记住历史交互的能力。对 Agent 来说，memory 很重要，因为它让 Agent 能：

- 记住用户刚刚说过的信息。
- 延续多轮任务。
- 根据反馈调整回答。
- 避免反复询问同一信息。
- 在工具调用之间共享中间结果。

Short-term memory 的范围是单个 thread。它通常保存：

- 当前 conversation 的 messages。
- 当前任务状态。
- 本 thread 内的用户偏好或临时信息。
- 工具产生的中间结果。

Long-term memory 则跨 thread 保存信息，例如用户长期偏好、账户级配置、长期事实和可复用知识。不要把所有长期信息都塞进 short-term memory，否则每个对话都会携带过多历史，增加成本和错误概率。

## 9.3 Thread：短期记忆的隔离单位

Thread 是短期记忆的组织单位。调用 agent 时，通过 config 传入 `thread_id`：

```python
thread_config = {"configurable": {"thread_id": "1"}}
```

同一个 `thread_id` 下，Agent 会读取之前保存的 state；不同 `thread_id` 则代表不同对话或任务链。

示意：

```text
thread_id = "1"
  -> user: Hi, my name is Bob.
  -> agent: Hi Bob.
  -> user: What's my name?
  -> agent: You are Bob.

thread_id = "2"
  -> user: What's my name?
  -> agent: I do not know yet.
```

这说明 memory 不是全局共享的。隔离 thread 可以避免一个用户、一个任务或一个会话污染另一个上下文。

## 9.4 Checkpointer：把 Thread State 保存下来

要启用 short-term memory，创建 agent 时需要指定 `checkpointer`。

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

def get_user_info() -> str:
    """Look up information about the current user."""
    return "No user profile on file."

agent = create_agent(
    model="google_genai:gemini-3.5-flash",
    tools=[get_user_info],
    checkpointer=InMemorySaver(),
)

thread_config = {"configurable": {"thread_id": "1"}}
```

第一次调用：

```python
agent.invoke(
    {"messages": [{"role": "user", "content": "Hi! My name is Bob."}]},
    thread_config,
)
```

第二次调用同一个 thread：

```python
agent.invoke(
    {"messages": [{"role": "user", "content": "What's my name?"}]},
    thread_config,
)
```

因为 state 被保存到 checkpointer，第二次调用可以读取第一次的消息历史。LangChain agent 把 short-term memory 作为 agent state 的一部分管理；state 在每次 agent invocation 或某个 step 完成后更新，并在每个 step 开始时读取。

## 9.5 生产环境不能只用 `InMemorySaver`

`InMemorySaver` 适合本地实验，但生产环境应使用数据库-backed checkpointer。官方页面给出 Postgres 示例：

```bash
pip install langgraph-checkpoint-postgres
```

```python
from langchain.agents import create_agent
from langgraph.checkpoint.postgres import PostgresSaver

DB_URI = "postgresql://postgres:postgres@localhost:5432/postgres?sslmode=disable"

with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    checkpointer.setup()
    agent = create_agent(
        "gpt-5.5",
        tools=[get_user_info],
        checkpointer=checkpointer,
    )
```

生产环境需要持久化 checkpointer 的原因：

| 问题 | `InMemorySaver` 的风险 |
| --- | --- |
| 服务重启 | 内存状态丢失。 |
| 多实例部署 | 不同实例无法共享 thread state。 |
| 审计与排查 | 无法稳定回看历史 checkpoint。 |
| 长任务恢复 | 进程崩溃后无法恢复。 |
| 数据迁移 | 缺少数据库级管理能力。 |

文档还提到 SQLite、Postgres、Azure Cosmos DB 等 checkpointer 选项。选型应根据部署环境、并发量、保留周期和合规要求决定。

## 9.6 默认 AgentState：Messages 是最常见短期记忆

默认情况下，Agent 使用 `AgentState` 管理短期记忆，其中最重要的字段是 `messages`。

这与第 7 章的 Messages 章节对应：聊天模型是 stateless 的，每次调用都需要把上下文作为 message list 传入。Agent 的 short-term memory 本质上就是把这些 message history 保存到 thread state 中。

默认 state 可以理解为：

```text
AgentState
  messages: list[Message]
```

其中 messages 可能包含：

- SystemMessage。
- HumanMessage。
- AIMessage。
- ToolMessage。
- Streaming 合并后的 AIMessage。
- Tool call 和 tool result。

这也是为什么 tool call 之后必须有对应的 ToolMessage。如果 message history 被裁剪或删除得不合法，后续模型调用可能失败。

## 9.7 自定义 AgentState：给短期记忆增加字段

有些应用不只需要 messages，还需要保存本 thread 内的结构化状态。可以继承 `AgentState` 并通过 `state_schema` 传给 `create_agent`。

```python
from langchain.agents import create_agent, AgentState
from langgraph.checkpoint.memory import InMemorySaver

class CustomAgentState(AgentState):
    user_id: str
    preferences: dict

agent = create_agent(
    "gpt-5.5",
    tools=[get_user_info],
    state_schema=CustomAgentState,
    checkpointer=InMemorySaver(),
)

result = agent.invoke(
    {
        "messages": [{"role": "user", "content": "Hello"}],
        "user_id": "user_123",
        "preferences": {"theme": "dark"},
    },
    {"configurable": {"thread_id": "1"}},
)
```

自定义 state 适合保存：

- 当前任务阶段。
- 本 thread 内临时偏好。
- 工具中间结果。
- 表单填写进度。
- 当前已确认的信息。

但要注意：如果信息需要跨 thread 使用，应放入 long-term memory store，而不是只放入短期 state。

## 9.8 长对话为什么会退化

有了 short-term memory 后，message history 会越来越长。长对话带来四类问题：

| 问题 | 说明 |
| --- | --- |
| Context window 溢出 | 完整历史可能放不进模型上下文。 |
| 成本升高 | 每次调用都要重新发送更多 tokens。 |
| 延迟增加 | 长上下文会拖慢模型调用。 |
| 注意力干扰 | 旧的、无关的、过期的信息会分散模型注意力。 |

即使模型支持很长 context window，也不代表长历史一定表现好。LLM 仍可能被 stale 或 off-topic 内容干扰。因此，memory 管理不只是防止报错，也是提升质量、降低成本和保持任务聚焦。

## 9.9 三种常见策略：Trim、Delete、Summarize

官方页面列出几种常见策略：

| 策略 | 做法 | 适合场景 |
| --- | --- | --- |
| Trim messages | 在调用模型前保留最近 N 条或最近 N tokens。 | 简单聊天、只关心近上下文。 |
| Delete messages | 从 LangGraph state 中永久删除部分或全部 messages。 | 需要清理历史、删除敏感信息、控制 state 大小。 |
| Summarize messages | 用模型总结早期历史，并用摘要替代原始消息。 | 长任务、多轮对话，需要保留早期关键信息。 |
| Custom strategies | 过滤、分层记忆、按主题保留等。 | 业务规则复杂，需要精细控制。 |

没有一种策略适合所有场景。Trim 成本低但容易丢信息；delete 更彻底但风险更高；summarize 保留信息但会引入摘要偏差和额外模型成本。

## 9.10 Trim Messages：在模型调用前裁剪上下文

Trim 的目标是在调用 LLM 前，把 messages 控制在上下文预算内。官方示例使用 `@before_model` middleware：

```python
from typing import Any
from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import before_model
from langchain.messages import RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime

@before_model
def trim_messages(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    """Keep only the latest messages before calling the model."""
    messages = state["messages"]

    if len(messages) <= 3:
        return None

    first_msg = messages[0]
    recent_messages = messages[-3:] if len(messages) % 2 == 0 else messages[-4:]
    new_messages = [first_msg] + recent_messages

    return {
        "messages": [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            *new_messages,
        ]
    }

agent = create_agent(
    "gpt-5.5",
    tools=[],
    middleware=[trim_messages],
    checkpointer=InMemorySaver(),
)
```

这个策略保留第一条消息和最近几条消息。工程上，第一条通常是 system instruction 或初始上下文；最近几条则保留当前对话连贯性。

更精细的 trim 可以基于 token 计数，而不是消息条数。因为一条长工具结果可能比多条短消息更占 token。

## 9.11 Delete Messages：永久删除状态中的消息

Delete 与 trim 不同。Trim 通常发生在调用模型前，可能只是重组本次模型看到的上下文；delete 是从 graph state 中移除消息。

删除特定消息：

```python
from langchain.messages import RemoveMessage

def delete_messages(state):
    messages = state["messages"]
    if len(messages) > 2:
        return {"messages": [RemoveMessage(id=m.id) for m in messages[:2]]}
```

删除全部消息：

```python
from langchain.messages import RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

def delete_messages(state):
    return {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)]}
```

使用 `RemoveMessage` 的前提是 state key 使用 `add_messages` reducer；默认 `AgentState` 已经满足这一点。

删除消息必须保证剩余历史仍然合法。很多 provider 有顺序要求：

- 某些 provider 期望 message history 以 user message 开始。
- Assistant message 如果包含 tool calls，后面通常必须有对应 tool result messages。
- 删除 ToolMessage 但保留请求它的 AIMessage，可能让模型或 provider 报错。

因此，delete 更适合明确清理，而不是随意裁剪。

## 9.12 Summarize Messages：用摘要替换早期历史

Trim 和 delete 的问题是可能丢失信息。Summarize 通过把早期消息总结成摘要，保留关键事实，同时减少上下文长度。

官方页面推荐使用内置 `SummarizationMiddleware`：

```python
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model="gpt-5.5",
    tools=[],
    middleware=[
        SummarizationMiddleware(
            model="gpt-5.4-mini",
            trigger=("tokens", 4000),
            keep=("messages", 20),
        )
    ],
    checkpointer=InMemorySaver(),
)
```

这里：

| 配置 | 含义 |
| --- | --- |
| `model` | 用哪个模型生成摘要。通常可用较小模型降低成本。 |
| `trigger` | 何时触发总结，例如 token 数达到阈值。 |
| `keep` | 保留哪些近期消息不总结。 |

Summarization 适合长对话，但也有风险：

- 摘要可能遗漏细节。
- 摘要可能引入解释偏差。
- 摘要本身会产生额外成本。
- 如果摘要错误，后续对话会被持续污染。

因此，关键任务可考虑保留原始记录在外部存储中，只把摘要放进模型上下文。

## 9.13 Tools 读取短期记忆

工具可以通过 `ToolRuntime` 读取当前 state。`runtime` 参数对模型隐藏，模型不需要也不能填写它。

```python
from langchain.agents import create_agent, AgentState
from langchain.tools import tool, ToolRuntime

class CustomState(AgentState):
    user_id: str

@tool
def get_user_info(runtime: ToolRuntime) -> str:
    """Look up user info."""
    user_id = runtime.state["user_id"]
    return "User is John Smith" if user_id == "user_123" else "Unknown user"

agent = create_agent(
    model="gpt-5-nano",
    tools=[get_user_info],
    state_schema=CustomState,
)
```

这适合工具需要读取本 thread 内状态的场景。例如：

- 当前用户 ID。
- 当前任务阶段。
- 已收集表单字段。
- 上一步工具写入的中间结果。
- 当前消息历史。

不要让模型自己提供这些系统信息。应由 state、context 或 store 注入。

## 9.14 Tools 写入短期记忆

工具也可以通过返回 `Command` 更新 state。官方示例中，一个工具先查询用户信息并写入 `user_name`，另一个工具再读取它来问候用户。

```python
from pydantic import BaseModel
from langchain.agents import create_agent, AgentState
from langchain.messages import ToolMessage
from langchain.tools import tool, ToolRuntime
from langgraph.types import Command

class CustomState(AgentState):
    user_name: str

class CustomContext(BaseModel):
    user_id: str

@tool
def update_user_info(
    runtime: ToolRuntime[CustomContext, CustomState],
) -> Command:
    """Look up and update user info."""
    user_id = runtime.context.user_id
    name = "John Smith" if user_id == "user_123" else "Unknown user"
    return Command(update={
        "user_name": name,
        "messages": [
            ToolMessage(
                "Successfully looked up user information",
                tool_call_id=runtime.tool_call_id,
            )
        ],
    })
```

这里 `ToolMessage` 很重要。它让模型知道工具已经成功执行。如果只更新 state，不回写工具消息，模型可能无法正确继续当前 tool call 链。

短期 state 适合保存中间结果；长期用户资料仍应写入 store 或数据库。

## 9.15 Dynamic Prompt：根据 Memory 改写系统提示

可以用 `dynamic_prompt` middleware 根据 context 或 state 动态创建 system prompt。

```python
from typing import TypedDict
from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt, ModelRequest

class CustomContext(TypedDict):
    user_name: str

@dynamic_prompt
def dynamic_system_prompt(request: ModelRequest) -> str:
    user_name = request.runtime.context["user_name"]
    return f"You are a helpful assistant. Address the user as {user_name}."

agent = create_agent(
    model="gpt-5-nano",
    tools=[],
    middleware=[dynamic_system_prompt],
    context_schema=CustomContext,
)
```

这种方式适合把运行时信息注入 prompt，例如：

- 用户称呼。
- 语言偏好。
- 当前角色。
- 权限范围。
- 任务模式。

需要注意：prompt 是给模型看的自然语言约束，不是安全边界。权限控制仍应通过 tools、middleware 和后端校验执行。

## 9.16 Before Model：在模型调用前整理 Memory

`@before_model` middleware 可以在每次模型调用前读取或修改 state。典型用途：

- Trim messages。
- 插入额外 system context。
- 移除无关工具结果。
- 过滤敏感内容。
- 把自定义 state 转换成模型可读消息。

官方 trim 示例就是 before-model 模式。它在模型真正看到 messages 前先重写 state 中的 messages。

这个阶段的特点是：你还能控制模型看到什么。因此，before model 很适合做 context engineering。

工程建议：

- 保持最终 message history 合法。
- 不要删除未配对的 tool messages。
- 尽量基于 token 而非消息条数控制上下文。
- 记录裁剪策略，方便 LangSmith trace 中解释行为。

## 9.17 After Model：在模型输出后清理或验证

`@after_model` middleware 可以在模型返回后处理 state。官方示例展示了移除包含敏感词的最后一条消息。

```python
from langchain.agents.middleware import after_model
from langchain.messages import RemoveMessage
from langchain.agents import AgentState
from langgraph.runtime import Runtime

@after_model
def validate_response(state: AgentState, runtime: Runtime) -> dict | None:
    """Remove messages containing sensitive words."""
    stop_words = ["password", "secret"]
    last_message = state["messages"][-1]
    if any(word in last_message.content for word in stop_words):
        return {"messages": [RemoveMessage(id=last_message.id)]}
    return None
```

After model 适合：

- 输出安全检查。
- 删除或替换不合规响应。
- 添加审计记录。
- 根据输出更新自定义 state。
- 触发后续补救流程。

但它发生在模型已经生成之后。如果需要防止模型看到某些敏感输入，应在 before model 或更早的数据入口处理。

## 9.18 Memory 管理策略对比

可以用下面表格选择策略：

| 策略 | 优点 | 风险 | 适合场景 |
| --- | --- | --- | --- |
| 保留完整历史 | 信息最完整。 | 成本高、延迟高、context 溢出、注意力干扰。 | 短对话、调试、小上下文任务。 |
| Trim | 简单、便宜、可预测。 | 可能丢掉早期重要信息。 | 当前上下文最重要的聊天。 |
| Delete | 能彻底清理状态。 | 容易破坏 message 合法性。 | 删除敏感信息、缩小 state。 |
| Summarize | 保留关键历史并减少 token。 | 摘要偏差、额外成本。 | 长对话、长任务。 |
| Custom | 最贴合业务。 | 实现复杂，需测试。 | 权限、主题、阶段、复杂记忆策略。 |

实际系统常常组合多种策略。例如：最近 20 条消息原样保留，早期对话总结成摘要，敏感消息被 after-model 或 guardrail 删除，长期偏好写入 long-term store。

## 9.19 本章在整组资料中的位置

第 7 章讲 messages，第 8 章讲 tools。本章解释 messages 和 tools 如何在同一个 thread 中形成连续状态。

后续章节会继续使用本章概念：

- Event streaming / Streaming：如何观察每个 step 的 state 和 message 更新。
- Structured output：结构化响应如何进入 agent result。
- Middleware：如何在 before/after model 中管理上下文。
- Runtime：如何理解 state、context、store 的边界。
- Context engineering：如何控制模型真正看到的信息。
- Long-term memory：如何跨 thread 保存用户级或应用级信息。

Short-term memory 是 Agent 从单轮调用走向多轮任务的基础。

## 本章小结

Short-term memory 让 LangChain Agent 在单个 thread 中保持上下文。启用方式是在创建 agent 时传入 checkpointer，并在调用时传入 `thread_id`。默认 `AgentState` 通过 `messages` 保存对话历史，也可以通过自定义 `state_schema` 增加 thread 级字段。生产环境应使用数据库-backed checkpointer，而不是只用 `InMemorySaver`。

短期记忆的核心挑战是 message history 会不断增长。长上下文会带来成本、延迟、窗口溢出和注意力干扰，因此需要 trim、delete、summarize 或自定义策略。工具可以通过 `ToolRuntime.state` 读取 state，也可以返回 `Command` 写入 state；middleware 可以在 before model、after model 或 dynamic prompt 中读取和修改 memory。正确管理 short-term memory，才能让 Agent 既保持上下文连续，又不会被历史拖垮。

## 参考资料

- LangChain Docs: [Short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)
- LangChain Docs: [Messages](https://docs.langchain.com/oss/python/langchain/messages)
- LangChain Docs: [Tools](https://docs.langchain.com/oss/python/langchain/tools)
- LangChain Docs: [Agents](https://docs.langchain.com/oss/python/langchain/agents)
- LangChain Docs: [Middleware overview](https://docs.langchain.com/oss/python/langchain/middleware)
- LangChain Docs: [Context engineering](https://docs.langchain.com/oss/python/langchain/context-engineering)
- LangChain Docs: [Long-term memory](https://docs.langchain.com/oss/python/langchain/long-term-memory)
- LangGraph Docs: [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
