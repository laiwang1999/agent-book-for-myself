# 第 5 章 LangChain Agents：模型、工具与 Harness 的运行闭环

## 导读

这一章对应 LangChain 官方文档中的 Agents 页面。前面几章已经解释了 LangChain 的定位、安装、Quickstart 和 Philosophy；本章进入 LangChain 的核心组件：Agent。

LangChain 对 Agent 的定义很直接：Agent 是一个模型在循环中调用工具，直到任务完成。这个定义看似简单，但它把 Agent 工程的关键边界讲清楚了：模型不是单独工作，它需要一个 harness；工具不是附属品，而是 Agent 能采取行动的方式；middleware 不是额外装饰，而是把复杂生产能力插入 agent loop 的机制。

本章会把 Agents 页面整理成一套可执行的工程地图：`create_agent` 如何配置 model、tools、system prompt、structured output 和 name；如何用 `invoke`、`thread_id`、`context` 和 streaming 运行 agent；如何通过 middleware 增加 execution environment、context management、planning、fault tolerance、guardrails 和 human-in-the-loop steering。

## 5.1 本章要解决的问题

Agents 页面主要回答这些问题：

| 问题 | 对应能力 |
| --- | --- |
| Agent 的最小结构是什么？ | Model + Harness，模型在循环中调用工具。 |
| `create_agent` 配置哪些核心组件？ | `model`、`tools`、`system_prompt`、`response_format`、`name`。 |
| Agent 如何被调用？ | 向 agent state 传入 `messages`，用 `thread_id` 管理对话历史。 |
| 如何传递运行时数据？ | 用 `context_schema` 定义上下文，用 `context` 传入每次运行的数据。 |
| 如何观察中间过程？ | 使用 streaming 和 LangSmith tracing。 |
| 如何扩展 agent harness？ | 使用 middleware，把每个 concern 插入 agent loop。 |
| 生产 Agent 需要哪些额外能力？ | 文件系统、代码执行、上下文管理、规划、重试、guardrails、HITL。 |

如果说 Quickstart 让读者跑通第一个 agent，本章则解释这个 agent 的每个可配置面。

## 5.2 Agent Loop：模型调用工具直到任务完成

LangChain 文档把 Agent 定义为：

```text
model calls tools in a loop until a task is complete
```

这条循环可以拆成几个步骤：

```mermaid
flowchart TD
    A["User message"] --> B["Harness prepares context"]
    B --> C["Model call"]
    C --> D{"Need tool?"}
    D -- "Yes" --> E["Execute tool"]
    E --> F["Append tool result"]
    F --> B
    D -- "No" --> G["Final response"]
```

这个循环说明：Agent 不是一次模型调用，而是一段由 harness 管理的运行过程。模型负责判断下一步，工具负责执行外部动作，harness 负责把上下文、消息、工具、middleware 和运行状态组织起来。

如果没有 harness，开发者需要自己处理：

- prompt 和 message history。
- tool schema。
- tool call 执行。
- tool result 回写。
- 多轮模型调用。
- streaming。
- memory。
- retry。
- human-in-the-loop。
- tracing。

`create_agent` 的价值就是把这些机制组织成一个可配置入口。

## 5.3 Agent = Model + Harness

Agents 页面延续了 Philosophy 页面中的核心公式：

```text
Agent = Model + Harness
```

可以这样理解：

| 部分 | 职责 |
| --- | --- |
| Model | 根据上下文生成回复或 tool call。 |
| Harness | 在正确时间给模型正确上下文，并管理工具、prompt、middleware、state 和运行时行为。 |

文档中特别强调：harness 的工作是让模型在给定任务中，于正确时间拿到正确上下文。这个表述很重要，因为很多 Agent 失败并不是模型完全不行，而是上下文、工具、状态或约束没有被正确提供。

`create_agent` 是一个 highly configurable harness。最小使用方式类似：

```python
from langchain.agents import create_agent

agent = create_agent("openai:gpt-5.5", tools=tools)
```

基础能力可以直接通过参数配置；更复杂的能力通过 middleware 扩展。

## 5.4 核心组件一：Model

`model` 参数可以传入模型标识字符串，也可以传入已经初始化好的 model instance。

最简单写法：

```python
from langchain.agents import create_agent

agent = create_agent("openai:gpt-5.5", tools=tools)
```

模型标识通常采用 `"provider:model"` 形式。这样做的好处是快速、简洁；但在真实项目中，你往往需要更显式地配置模型参数，例如 temperature、timeout、max tokens、streaming、provider-specific options。

工程上，应该根据任务选择模型配置：

| 任务类型 | 模型配置倾向 |
| --- | --- |
| 精确问答、分类、抽取 | 较低 temperature，强调稳定性。 |
| 创意生成、头脑风暴 | 可以提高 temperature。 |
| 长任务、研究任务 | 关注 context window、timeout、streaming 和成本。 |
| 工具密集任务 | 确认模型支持可靠 tool calling。 |
| 结构化输出 | 确认 provider 对 schema 或 JSON mode 的支持。 |

LangChain 提供标准模型接口，但 provider 差异仍然存在。`model=` 是 Agent 的起点，不是全部。

## 5.5 核心组件二：Tools

`tools` 参数可以接收普通 Python callable、LangChain tool，或 tool dict。示例：

```python
from langchain.tools import tool

@tool
def search(query: str) -> str:
    """Search for information."""
    return f"Results for: {query}"

agent = create_agent("openai:gpt-5.5", tools=[search])
```

工具是 Agent 采取行动的接口。模型根据工具名、参数 schema 和描述决定是否调用工具。对工具设计来说，下面这些细节会直接影响 Agent 表现：

- 工具名是否准确。
- docstring 是否说明用途。
- 参数名是否贴近业务语义。
- 参数类型是否明确。
- 返回值是否易于模型继续使用。
- 错误信息是否可解释。
- 工具是否有副作用。

不要把工具当成随便暴露给模型的 helper function。一个工具一旦进入 `tools`，它就成为模型可以请求执行的外部能力。对于写数据库、发消息、付款、退款、删除文件这类高影响操作，应结合 guardrails、human-in-the-loop 和幂等设计。

## 5.6 核心组件三：System Prompt

`system_prompt` 用来塑造 agent 处理任务的方式。它可以是字符串，也可以是 `SystemMessage`。

示例：

```python
agent = create_agent(
    "openai:gpt-5.5",
    tools=tools,
    system_prompt="You are a helpful assistant. Be concise and accurate.",
)
```

System prompt 适合放稳定、全局的行为约束，例如：

| Prompt 内容 | 作用 |
| --- | --- |
| 角色定义 | 让模型知道自己扮演什么任务角色。 |
| 工具使用原则 | 说明何时应该调用工具，何时不要猜测。 |
| 输出风格 | 控制简洁、专业、格式等。 |
| 安全边界 | 禁止越权、编造、泄露敏感信息。 |
| 失败策略 | 无法确认时如何回应。 |

如果 prompt 需要根据用户、租户、权限、语言、业务场景动态变化，不应把所有逻辑都塞进静态 system prompt。文档建议用 middleware 实现动态 prompt。

## 5.7 核心组件四：Structured Output

`response_format=` 可以让 agent 返回经过校验的结构化响应。例如：

```python
from pydantic import BaseModel
from langchain.agents import create_agent

class Answer(BaseModel):
    summary: str
    confidence: float

agent = create_agent(
    "openai:gpt-5.5",
    tools=tools,
    response_format=Answer,
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "Summarize AI trends"}]}
)

result["structured_response"]
```

结构化输出适合这些场景：

- API 返回需要稳定 schema。
- 下游系统要消费字段。
- UI 需要固定数据结构。
- 需要 confidence、status、category、explanation 等可解析字段。
- 需要把 LLM 输出纳入校验流程。

结构化输出不应被看成“让模型更聪明”。它的价值是让输出边界更稳定。模型仍可能失败，schema validation 仍可能报错，因此生产系统还要处理重试、fallback 和错误提示。

## 5.8 核心组件五：Name 与 Subgraph

`name` 是可选标识符。当一个 agent 被嵌入到 multi-agent 系统或作为 subgraph 使用时，这个名字会作为节点名称使用。

示例：

```python
agent = create_agent(
    "openai:gpt-5.5",
    tools=tools,
    name="research_assistant",
)
```

命名在单 agent demo 中看起来不重要，但在复杂系统中很有价值：

- Trace 中更容易识别哪个 agent 在运行。
- Multi-agent 系统中节点名称更清晰。
- Subgraph 组合时减少歧义。
- 调试状态和 checkpoint 时更容易定位。

如果 agent 未来可能进入 multi-agent workflow，最好从一开始就使用稳定、语义清楚的 name。

## 5.9 State、Messages 与 Thread ID

LangChain agents 有 state。所有 agents 的 state 都包含一组 messages。调用 agent 时，本质上是向 state 传入一个 update。

典型调用：

```python
result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]},
    config={"configurable": {"thread_id": "some-thread-id"}},
)
```

这里有两个关键点。

第一，`messages` 是 agent 输入的核心字段。Agent 运行后，结果中也会包含更新后的消息序列。

第二，`thread_id` 用于确定对话范围。复用同一个 `thread_id`，agent 就可以在同一条 conversation 中持久化和恢复消息历史；换一个 `thread_id`，则相当于另一条对话或任务链。

但是，仅仅传 `thread_id` 不够。要持久化 conversation history，agent 还必须配置 checkpointer。文档指出，本地运行时可以传入 `InMemorySaver()`；部署在 LangSmith 上时，checkpointer 会自动配置。

## 5.10 Checkpointer：本地 Memory 与生产持久化

本地示例常用：

```python
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model="google_genai:gemini-3.5-flash",
    tools=[],
    checkpointer=InMemorySaver(),
)
```

`InMemorySaver` 适合学习和本地实验，但不适合生产环境。原因很直接：

- 进程重启后内存丢失。
- 多实例服务之间无法共享状态。
- 无法支持长期对话或可靠恢复。
- 难以做审计、迁移和备份。

生产环境应使用持久化 checkpointer，或使用部署平台提供的 checkpointer 能力。Agent memory 是运行时状态，不应只依赖应用进程内存。

## 5.11 Context：每次运行传入的外部配置

Agents 页面区分了 `thread_id` 和 `context`。

| 概念 | 作用 |
| --- | --- |
| `thread_id` | 划分 conversation/checkpoint 范围，用于持久化和恢复历史。 |
| `context` | 每次运行时传入的配置数据，供 tools 和 middleware 读取。 |

示例中使用 dataclass 定义 context schema：

```python
from dataclasses import dataclass

@dataclass
class Context:
    user_id: str

agent = create_agent(
    model="google_genai:gemini-3.5-flash",
    tools=[],
    context_schema=Context,
    checkpointer=InMemorySaver(),
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]},
    config={"configurable": {"thread_id": "thread-1"}},
    context=Context(user_id="user-123"),
)
```

`context` 适合放：

- 当前 user id。
- tenant id。
- feature flags。
- 权限信息。
- 本次请求的 API key 或 routing 信息。
- 运行时 locale、region、实验分组。

不要把这类信息混进 messages。Messages 是模型对话上下文；context 是运行时环境。两者分开，系统更容易审计、测试和控制。

## 5.12 Streaming：让多步骤 Agent 可见

如果 agent 需要执行多个步骤，用户等待最终回答可能会很久。Streaming 可以把中间消息、工具调用和状态变化逐步返回。

示例模式：

```python
from langchain.messages import AIMessage, HumanMessage

for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "Search for AI news and summarize the findings"}]},
    stream_mode="values",
):
    latest_message = chunk["messages"][-1]
    if latest_message.content:
        if isinstance(latest_message, HumanMessage):
            print(f"User: {latest_message.content}")
        elif isinstance(latest_message, AIMessage):
            print(f"Agent: {latest_message.content}")
    elif latest_message.tool_calls:
        print(f"Calling tools: {[tc['name'] for tc in latest_message.tool_calls]}")
```

Streaming 的价值包括：

- 用户能看到 agent 正在工作。
- 调试时能观察中间状态。
- 工具调用不再隐藏在最终结果之后。
- 长任务可以展示进度。
- 前端可以逐步渲染输出。

对复杂 Agent 来说，streaming 不只是体验优化，也是可观测性的一部分。

## 5.13 Middleware：扩展 Harness 的基本机制

`create_agent` 是 highly extensible。文档强调：middleware 是定制 agent harness 的基本 primitive。每个 middleware 处理一个 concern，在 agent loop 的合适位置 hook 进去，并且可以自由组合。

这比把所有逻辑塞进一个巨大 agent 类更可维护。常见 middleware 类型覆盖：

| 类别 | 解决的问题 |
| --- | --- |
| Execution environment | tools、filesystem、sandboxes、code execution。 |
| Context management | summarization、memory、skills、prompt caching。 |
| Planning and delegation | todo lists、subagents、parallel isolated work。 |
| Fault tolerance | retries、fallbacks、call limits。 |
| Guardrails | PII detection、content controls。 |
| Steering | human-in-the-loop approval before high-impact actions。 |

可以把 middleware 理解为 Agent loop 的横切能力。它不改变 `create_agent` 的基本模型，而是在模型调用、工具调用、上下文处理、输出处理等关键节点插入控制逻辑。

## 5.14 Execution Environment：让 Agent 拥有工作空间

Agent 有用，是因为它不只是生成文本，还能采取行动。Execution environment 给 agent 提供工作空间，包括：

- 可以调用的 tools。
- 可以读写的 filesystem。
- 可以执行脚本或 shell 命令的 code execution。
- 可隔离的 sandbox。

示例中使用 Deep Agents 的 filesystem middleware：

```python
from langchain.agents import create_agent
from deepagents.backends import StateBackend
from deepagents.middleware import FilesystemMiddleware

agent = create_agent(
    model="anthropic:claude-sonnet-4-6",
    tools=[search],
    middleware=[FilesystemMiddleware(backend=StateBackend())],
)
```

这类能力适合 research、coding、文档处理、数据分析等长任务。没有 filesystem 或代码执行工具时，Agent 很难可靠处理“读取多个文件、修改内容、运行验证、汇总结果”这类工作。

同时，execution environment 也引入安全风险。给 Agent 文件系统或 shell 能力之前，必须考虑权限、隔离、审计和 destructive action 保护。

## 5.15 Context Management：避免上下文窗口失控

每次模型调用都有固定 context window。Agent 运行越久，message history、tool results、intermediate steps 越多，context window 就越容易被填满。

文档列出几种 context management 能力：

| 能力 | 作用 |
| --- | --- |
| Summarization | 在上下文溢出前压缩历史。 |
| Memory | 启动时加载持久化指令或知识，让跨会话信息可用。 |
| Skills | 按需暴露领域知识，而不是一次性全部塞进 prompt。 |
| Prompt caching | 降低重复上下文带来的成本和延迟。 |

示例组合包括 `FilesystemMiddleware`、`SummarizationMiddleware`、`MemoryMiddleware` 和 `SkillsMiddleware`。

工程上，context management 的目标不是“让模型看到更多”，而是“让模型在当前步骤看到最相关、最可靠、最少冗余的上下文”。上下文越大不一定越好；无关信息会增加成本、延迟和错误概率。

## 5.16 Planning and Delegation：让主 Agent 专注协调

复杂任务往往超过单个 context window，也超过单个 agent 的顺序处理能力。Delegation 允许主 agent 把任务拆给 subagents，每个 subagent 在隔离上下文中完成子任务，主 agent 保持协调角色。

Agents 页面展示了 `TodoListMiddleware` 和 `SubAgentMiddleware` 的组合。其思想是：

- Todo list 帮助 agent 显式规划。
- Subagents 处理独立子任务。
- 子任务可以并行运行。
- 主 agent 的上下文保持更干净。

适合场景包括：

- 多主题研究。
- 多文件代码分析。
- 并行资料收集。
- 多角色审查。
- 大型文档处理。

不要把 delegation 当成默认万能方案。Subagents 会增加成本、延迟、调试难度和协调复杂度。只有任务真的能拆分，并且拆分后的上下文隔离能带来收益时，才值得使用。

## 5.17 Fault Tolerance：不要在业务逻辑里到处写重试

生产 Agent 会遇到开发环境中少见的问题：

- Rate limit。
- Model timeout。
- 网络抖动。
- 瞬时 API 错误。
- 工具服务不稳定。

文档建议用 middleware 处理这些基础设施层面的失败，而不是在每个工具和业务函数里写重复的 try/catch。

示例：

```python
from langchain.agents.middleware import ModelRetryMiddleware, ToolRetryMiddleware

agent = create_agent(
    model="google_genai:gemini-3.5-flash",
    tools=[search],
    middleware=[
        ModelRetryMiddleware(max_retries=3),
        ToolRetryMiddleware(max_retries=2),
    ],
)
```

重试要谨慎。适合重试的是临时错误，不适合重试的是权限错误、参数错误、业务校验失败。对于会产生副作用的工具，重试前还要确认工具是否幂等，否则可能重复创建订单、重复发消息或重复写数据。

## 5.18 Guardrails：不能只靠 Prompt 执行策略

文档强调，有些 policy 不能只放在 prompt 里，它们需要被确定性执行。Guardrails 在数据流经 agent loop 时拦截和处理，确保合规规则或内容策略不会完全依赖模型“自觉遵守”。

示例使用 PII middleware：

```python
from langchain.agents.middleware import PIIMiddleware

agent = create_agent(
    model="google_genai:gemini-3.5-flash",
    tools=[search],
    middleware=[PIIMiddleware("email")],
)
```

Guardrails 适合：

- PII detection。
- 内容安全策略。
- 工具参数过滤。
- 输出脱敏。
- 合规前置检查。
- 禁止某些高风险路径。

Prompt 可以表达意图，guardrails 才能执行策略。生产 Agent 不能把安全、隐私和合规完全交给模型自然语言理解。

## 5.19 Steering：在高影响动作前插入人

Full autonomy 并不总是合适。Steering 让开发者在特定决策点插入 human-in-the-loop，例如：

- destructive writes。
- expensive API calls。
- 付款或退款。
- 发邮件或消息。
- 权限变更。
- 需要业务判断的动作。

示例：

```python
from langchain.agents.middleware import HumanInTheLoopMiddleware

agent = create_agent(
    model="google_genai:gemini-3.5-flash",
    tools=[search],
    middleware=[
        HumanInTheLoopMiddleware(interrupt_on={"write_file": True})
    ],
)
```

这种机制允许 Agent 暂停等待人工审批。人工可以批准、修改或拒绝；随后执行继续。它的价值在于，不需要重写整个 agent 架构，就能在关键动作前增加控制点。

对真实业务来说，这常常是 Agent 从 demo 走向生产的必要条件。

## 5.20 `create_deep_agent` 与预组装 Harness

Agents 页面最后指出，`create_deep_agent` 会为长时间运行的 coding 和 research 任务预组装一套能力，包括：

- filesystem。
- summarization。
- subagents。
- prompt caching。

这与前面 Philosophy 和 Quickstart 的结论一致：LangChain 的 `create_agent` 给你最大控制权；Deep Agents 给你更完整的默认 harness。

选择时可以这样判断：

| 需求 | 推荐 |
| --- | --- |
| 自己精确控制工具、prompt、middleware | `create_agent`。 |
| 快速构建研究或编码型长任务 Agent | `create_deep_agent`。 |
| 需要自定义状态图或复杂 workflow | LangGraph。 |

两者不是互斥路线。可以先用 Deep Agents 获得完整能力，再在需要时回到 LangChain 或 LangGraph 自定义关键部分。

## 5.21 本章在整组资料中的位置

第 1 到第 4 章建立了 LangChain 的总体认知：它的定位、安装方式、quickstart 路径和历史哲学。本章开始进入核心组件。

Agents 这一章之后，后续章节会自然展开：

- Models：更深入理解 `model=`。
- Messages：理解 agent state 中的 messages。
- Tools：深入设计工具 schema、runtime context 和动态工具选择。
- Short-term memory：理解 checkpointer 和 thread history。
- Streaming：理解中间状态如何返回。
- Structured output：理解 `response_format=` 的策略。
- Middleware：理解 harness 的扩展机制。

换句话说，本章是后续 LangChain 核心组件的入口地图。

## 本章小结

LangChain Agent 是模型调用工具直到任务完成的循环。`create_agent` 是这个循环的可配置 harness，基础参数包括 `model`、`tools`、`system_prompt`、`response_format` 和 `name`。调用 agent 时，开发者向 state 传入 `messages`，用 `thread_id` 管理对话历史，用 checkpointer 持久化状态，用 `context` 传递每次运行的外部配置，用 streaming 观察中间进展。

当 Agent 进入复杂任务和生产环境，middleware 成为关键扩展机制。Execution environment 让 agent 有文件系统、工具和代码执行空间；context management 控制上下文窗口；planning and delegation 支持 todo 和 subagents；fault tolerance 处理重试和 fallback；guardrails 执行确定性策略；steering 在高风险动作前插入人工审批。掌握这些能力，才能从“能聊天的 demo”走向“可控制、可观察、可恢复的 Agent 应用”。

## 参考资料

- LangChain Docs: [Agents](https://docs.langchain.com/oss/python/langchain/agents)
- LangChain Docs: [Models](https://docs.langchain.com/oss/python/langchain/models)
- LangChain Docs: [Messages](https://docs.langchain.com/oss/python/langchain/messages)
- LangChain Docs: [Tools](https://docs.langchain.com/oss/python/langchain/tools)
- LangChain Docs: [Short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)
- LangChain Docs: [Streaming](https://docs.langchain.com/oss/python/langchain/streaming)
- LangChain Docs: [Structured output](https://docs.langchain.com/oss/python/langchain/structured-output)
- LangChain Docs: [Middleware overview](https://docs.langchain.com/oss/python/langchain/middleware)
- LangChain Docs: [Human-in-the-loop](https://docs.langchain.com/oss/python/langchain/human-in-the-loop)
- LangChain Docs: [Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview)
