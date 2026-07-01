# 第 14 章 Prebuilt Middleware：把常见 Agent 能力沉到可复用控制层

## 导读

这一章对应 LangChain 官方文档中的 Prebuilt middleware 页面。上一章讲的是 Middleware 的位置：它不是 Agent 外面的普通 wrapper，而是插入 Agent Loop 内部的控制层。本章进一步回答一个更工程化的问题：如果很多 Agent 都需要上下文压缩、人工审批、调用次数限制、重试、PII 处理、文件系统、Shell、Subagent，是否每次都应该手写？

LangChain 和 Deep Agents 的答案是：这些常见能力可以作为 Prebuilt Middleware 直接挂到 `create_agent` 上。这样做的价值不只是少写代码，而是把横切能力从业务工具和主 prompt 中拆出来，让 Agent 的主体逻辑更清晰。

本章不会把每个参数逐项翻译成 API 手册，而是把这些 Middleware 按工程职责重新组织。读者应重点理解：每类 Middleware 控制什么风险、适合放在哪种 Agent 中、与前面章节的 Messages、Tools、Memory、Streaming、Structured Output 有什么关系。

## 14.1 本章要解决的问题

当一个 Agent 从实验走向生产时，问题通常不再只是“模型会不会调用工具”。更棘手的是：

- 对话越来越长，模型上下文会被历史消息和工具结果挤满。
- Agent 可能进入循环，反复调用模型或工具，带来成本和延迟失控。
- 外部 API、模型服务、网络请求会失败，需要 retry、fallback 和降级策略。
- 工具可能执行高风险动作，例如发邮件、改数据库、执行命令。
- 用户输入和工具返回中可能包含 PII 或敏感信息。
- 大型工具集会让 tool schema 占满上下文，也会降低工具选择准确性。
- 复杂任务需要上下文隔离，主 Agent 不应携带所有中间探索过程。

Prebuilt Middleware 的作用，是把这些问题变成可组合的标准部件。它们不替代业务工具，也不替代应用层权限系统，但它们能让 Agent 的执行过程更可控。

## 14.2 一张表理解内置 Middleware 的分层

官方文档把 Middleware 分为 provider-agnostic 和 provider-specific 两大类。为了便于工程使用，本章按职责重新分组：

| 职责层 | Middleware | 主要解决的问题 |
| --- | --- | --- |
| 上下文管理 | `SummarizationMiddleware`、`ContextEditingMiddleware` | 压缩长对话，清理旧工具结果，控制 context window |
| 人类监督 | `HumanInTheLoopMiddleware` | 在高风险工具执行前暂停，让人 approve、edit 或 reject |
| 预算与边界 | `ModelCallLimitMiddleware`、`ToolCallLimitMiddleware` | 限制模型和工具调用次数，防止循环与成本失控 |
| 可靠性 | `ModelFallbackMiddleware`、`ToolRetryMiddleware`、`ModelRetryMiddleware` | 处理模型或工具的暂时失败 |
| 安全与合规 | `PIIMiddleware` | 检测、屏蔽、阻断或哈希敏感信息 |
| 工具选择 | `LLMToolSelectorMiddleware`、`ProviderToolSearchMiddleware` | 在工具很多时减少上下文负担，提高选择精度 |
| 开发与测试 | `LLMToolEmulator` | 不执行真实工具，用 LLM 模拟工具返回 |
| 执行环境 | `ShellToolMiddleware`、`FilesystemFileSearchMiddleware`、`FilesystemMiddleware` | 让 Agent 搜索文件、操作文件系统、执行 Shell |
| 任务拆分 | `TodoListMiddleware`、`SubAgentMiddleware` | 让 Agent 规划任务，或把子任务交给隔离上下文的 Subagent |

这个分组比官方列表更适合作为选型地图。构建生产 Agent 时，通常不是“要不要 Middleware”，而是先识别风险，再选择对应控制层。

## 14.3 上下文管理：Summarization 与 Context Editing

Agent 的上下文压力主要来自两类内容：对话历史和工具结果。`SummarizationMiddleware` 处理前者，`ContextEditingMiddleware` 更偏向处理后者。

`SummarizationMiddleware` 会在消息数、token 数或 context 占比达到阈值时，用指定模型总结较早的对话，只保留最近一部分原始消息。它适合长对话、多轮协作，以及必须保留上下文连续性的应用。

```python
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware

agent = create_agent(
    model="gpt-5.5",
    tools=[weather_tool, calculator_tool],
    middleware=[
        SummarizationMiddleware(
            model="gpt-5.4-mini",
            trigger=("tokens", 4000),
            keep=("messages", 20),
        )
    ],
)
```

这里有三个关键点：

| 参数 | 含义 | 工程含义 |
| --- | --- | --- |
| `model` | 用来生成摘要的模型 | 可以用更便宜或更快的模型做压缩 |
| `trigger` | 触发摘要的条件 | 可按 token、message 数、context 比例触发 |
| `keep` | 摘要后保留多少近期上下文 | 最近消息通常比很早的消息更影响下一步决策 |

需要注意的是，Summarization 是文本导向的上下文压缩。官方文档特别说明，它不会压缩图片、音频、视频本身。多模态应用更稳妥的方式，是把媒体放到文件系统或对象存储中，再把 URL 或文件引用放进消息。

`ContextEditingMiddleware` 则用于清理旧的工具调用输出。典型策略是 `ClearToolUsesEdit`：当上下文超过阈值时，清除较早的工具结果，只保留最近若干条。

```python
from langchain.agents.middleware import ContextEditingMiddleware, ClearToolUsesEdit

middleware = [
    ContextEditingMiddleware(
        edits=[
            ClearToolUsesEdit(
                trigger=2000,
                keep=3,
                placeholder="[cleared]",
            )
        ]
    )
]
```

两者的区别可以这样理解：Summarization 把历史“改写为摘要”，Context Editing 把过期工具结果“替换为空位”。前者保留语义连续性，后者减少无意义的上下文占用。

## 14.4 人类监督：Human-in-the-loop

`HumanInTheLoopMiddleware` 让 Agent 在执行特定工具前暂停，等待人类做出决定。它适合数据库写入、金融交易、发送邮件、生产环境变更等高风险动作。

```python
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model="gpt-5.5",
    tools=[read_email, send_email],
    checkpointer=InMemorySaver(),
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "send_email": {
                    "allowed_decisions": ["approve", "edit", "reject"],
                },
                "read_email": False,
            }
        )
    ],
)
```

这里最重要的不是 `interrupt_on` 的语法，而是状态要求：Human-in-the-loop 需要 `checkpointer`。原因很直接：Agent 暂停后，运行状态必须保存下来；人类稍后做出决定时，系统需要从同一个状态继续执行。

在设计上，低风险读取类工具可以直接执行，高风险写入类工具才需要审批。不要把所有工具都设为人工确认，否则 Agent 会失去自动化价值；也不要只依赖 prompt 要求模型“谨慎”，因为真正的控制点应在工具执行前。

## 14.5 预算与边界：限制模型调用和工具调用

Agent 可能因为工具结果不完整、模型推理错误或 prompt 设计不清而反复运行。`ModelCallLimitMiddleware` 和 `ToolCallLimitMiddleware` 用来给运行过程设置硬边界。

`ModelCallLimitMiddleware` 限制模型调用次数：

```python
from langchain.agents.middleware import ModelCallLimitMiddleware

middleware = [
    ModelCallLimitMiddleware(
        thread_limit=10,
        run_limit=5,
        exit_behavior="end",
    )
]
```

其中 `run_limit` 是单次调用的限制，`thread_limit` 是同一 conversation thread 中跨多次调用累计的限制。线程级限制需要 checkpointer 才能持久记录。

`ToolCallLimitMiddleware` 可以限制所有工具，也可以限制某个工具：

```python
from langchain.agents.middleware import ToolCallLimitMiddleware

middleware = [
    ToolCallLimitMiddleware(thread_limit=20, run_limit=10),
    ToolCallLimitMiddleware(tool_name="search", thread_limit=5, run_limit=3),
]
```

工具调用限制的 `exit_behavior` 更细：默认 `continue` 会把超限变成工具错误消息，让模型决定如何结束；`error` 会直接抛异常；`end` 会立即停止，但只适合单工具限制场景。

工程上可以采用一个简单原则：外部成本高、速率限制严格、结果容易膨胀的工具，应有更低的工具调用上限；模型调用上限则用于兜住整体执行成本。

## 14.6 可靠性：Fallback 与 Retry

生产环境中的失败通常分两类：模型失败和工具失败。模型可能超时、限流、服务不可用；工具可能因为网络、第三方 API 或临时状态失败。

`ModelFallbackMiddleware` 在主模型失败时切换到备用模型：

```python
from langchain.agents.middleware import ModelFallbackMiddleware

middleware = [
    ModelFallbackMiddleware(
        "gpt-5.4-mini",
        "claude-3-5-sonnet-20241022",
    )
]
```

它适合提高可用性，也可以用于成本优化，例如先用主模型，失败后降级到更便宜或另一个 provider 的模型。但 fallback 不是无成本的：不同模型的工具调用格式、结构化输出稳定性和安全策略可能不同，因此需要在测试中覆盖。

`ToolRetryMiddleware` 针对工具失败做指数退避重试：

```python
from langchain.agents.middleware import ToolRetryMiddleware

middleware = [
    ToolRetryMiddleware(
        max_retries=3,
        backoff_factor=2.0,
        initial_delay=1.0,
        tools=["api_tool"],
        retry_on=(ConnectionError, TimeoutError),
    )
]
```

`ModelRetryMiddleware` 则对模型调用做类似处理。两者都支持 `retry_on` 过滤异常、`max_delay` 限制最大等待、`jitter` 避免并发系统在同一时间重试。

设计 retry 时要克制。对幂等读取、临时网络错误、429/503 这类瞬时错误，retry 通常合理；对支付、发邮件、写数据库这类有副作用的工具，必须先确认工具本身具备幂等机制，否则自动 retry 可能放大事故。

## 14.7 安全与合规：PII Detection

`PIIMiddleware` 用于检测 Personally Identifiable Information。它支持内置类型，例如 `email`、`credit_card`、`ip`、`mac_address`、`url`，也支持自定义 detector。

```python
from langchain.agents.middleware import PIIMiddleware

middleware = [
    PIIMiddleware("email", strategy="redact", apply_to_input=True),
    PIIMiddleware("credit_card", strategy="mask", apply_to_input=True),
]
```

`strategy` 决定发现 PII 后怎么处理：

| 策略 | 行为 | 适合场景 |
| --- | --- | --- |
| `block` | 检测到就阻断并抛错 | 严格禁止敏感数据进入模型 |
| `redact` | 替换为 `[REDACTED_TYPE]` | 日志或对话中不需要保留原值 |
| `mask` | 部分遮盖 | 需要用户识别尾号等局部信息 |
| `hash` | 替换为确定性哈希 | 需要关联同一实体但不暴露原文 |

官方文档还提到，在 `apply_to_output=True` 且版本满足要求时，PII Middleware 可以处理 streamed wire output，包括文本增量、tool-call args、tool outputs 和 state snapshots。换句话说，PII 控制不只发生在最终回复，也可以覆盖 streaming 过程。

自定义 PII 类型可以通过正则字符串、compiled regex 或函数实现。函数 detector 适合需要校验逻辑的场景，例如匹配 SSN 后再检查号段是否合法。

## 14.8 工具选择：LLM Tool Selector 与 Provider Tool Search

当 Agent 的工具很多时，问题不只是“模型能不能选对工具”，还包括 tool schema 会占用大量上下文。LangChain 提供两条路线。

`LLMToolSelectorMiddleware` 使用一个 LLM 先选择与当前 query 相关的工具，再把筛选后的工具交给主模型：

```python
from langchain.agents.middleware import LLMToolSelectorMiddleware

middleware = [
    LLMToolSelectorMiddleware(
        model="gpt-5.4-mini",
        max_tools=3,
        always_include=["search"],
    )
]
```

它适合工具数量较多、每次任务只需要少量工具的 Agent。`always_include` 可以确保基础工具始终可见，例如搜索、文件读取或任务状态工具。

`ProviderToolSearchMiddleware` 则依赖 provider 的 server-side tool search 能力，把一部分工具延迟加载。模型不是一开始看到所有工具，而是在需要时通过 provider 的工具搜索发现它们。

这两个 Middleware 的差异在于：LLM Tool Selector 是框架层筛选，Provider Tool Search 是 provider 层延迟暴露。前者更通用，后者依赖模型提供方能力，但可以更深地减少工具 schema 对上下文的占用。

## 14.9 开发与测试：LLM Tool Emulator

`LLMToolEmulator` 用 LLM 模拟工具执行结果，而不调用真实工具。它适合三类场景：

- 外部 API 还没接好，但需要先验证 Agent loop。
- 工具调用成本高，不希望每次测试都访问真实服务。
- 某些危险工具不能在开发环境里真实执行。

```python
from langchain.agents.middleware import LLMToolEmulator

middleware = [
    LLMToolEmulator(),  # 默认模拟所有工具
]
```

也可以只模拟部分工具，或指定用于模拟的模型。它的价值是提高开发速度，但不能替代端到端测试。模拟结果可能让 Agent 看起来更顺利，因为模拟模型往往返回“合理答案”，而真实系统会出现权限、网络、格式、幂等、并发等问题。

## 14.10 执行环境：Shell、File Search 与 Filesystem

一类 Agent 需要直接处理代码库、文件和命令执行。LangChain 与 Deep Agents 提供了几个相关 Middleware。

`ShellToolMiddleware` 暴露一个持久 Shell session，让 Agent 可以执行系统命令。它支持 `workspace_root`、启动命令、关闭命令、环境变量，以及不同 execution policy。

官方文档中特别强调了安全边界：

| Execution policy | 含义 | 适合场景 |
| --- | --- | --- |
| `HostExecutionPolicy` | 直接访问宿主环境 | 可信容器或 VM 内部 |
| `DockerExecutionPolicy` | 每次运行使用独立 Docker 容器 | 需要更强隔离 |
| `CodexSandboxExecutionPolicy` | 复用 Codex CLI sandbox | 需要额外 syscall 或文件系统限制 |

需要牢记：输出 redaction 是事后处理，不能阻止使用 `HostExecutionPolicy` 时的敏感信息泄漏。因此 Shell 工具应被视为高风险工具，而不是普通查询工具。

`FilesystemFileSearchMiddleware` 添加 `glob_search` 和 `grep_search`，用于在指定根目录下搜索文件名和文件内容。它适合代码探索、批量定位文件、正则搜索。默认优先使用 ripgrep，缺失时回退到 Python regex。

`FilesystemMiddleware` 来自 Deep Agents，提供 `ls`、`read_file`、`write_file`、`edit_file` 四个文件系统工具。它不只是“让 Agent 读写本地文件”，更重要的是提供一种 context engineering 方式：把长工具结果、计划、草稿、记忆放进文件系统，而不是全部塞进 messages。

默认情况下，这些文件存在 graph state 中；如果配置 `CompositeBackend`，可以把 `/memories/` 这类路径路由到 `StoreBackend`，实现跨 thread 的持久记忆。没有该前缀的文件仍然留在临时 state 中。

## 14.11 任务拆分：Todo List 与 Subagent

`TodoListMiddleware` 给 Agent 自动提供 `write_todos` 工具和相关 system prompt，让 Agent 能把复杂任务拆成可跟踪步骤。它适合多工具、多阶段、长时间运行的任务。

这类能力看起来简单，但对 Agent 稳定性很重要。没有任务列表时，模型容易在长任务中丢失目标、重复操作或提前结束；有了显式 todo，Agent 可以把“当前做到哪一步”放到可见状态里。

`SubAgentMiddleware` 来自 Deep Agents，用于通过 `task` 工具把子任务交给 subagent。它的核心价值是上下文隔离：主 Agent 不需要把子任务探索过程中的所有工具结果都带回主上下文，只需要拿到子 Agent 的结论。

Subagent 可以定义自己的 name、description、system prompt、tools、model 和 middleware。更复杂时，也可以把一个自定义 LangGraph graph 包装成 `CompiledSubAgent`。此外，主 Agent 默认可以使用一个 `general-purpose` subagent，它拥有与主 Agent 相同的指令和工具，主要用于处理复杂但可隔离的任务。

工程上，Subagent 不是为了“显得多智能体”，而是为了隔离上下文和责任边界。只有当子任务需要深入探索、工具调用很多、但最终只需要简洁结论时，它才真正有价值。

## 14.12 Provider-specific Middleware

官方页面最后列出 provider-specific Middleware。它们针对特定模型提供方优化，例如：

| Provider | 示例能力 |
| --- | --- |
| Anthropic | Prompt caching、bash tool、text editor、memory、file search middleware |
| AWS | Amazon Bedrock 的 prompt caching middleware |
| OpenAI | Content moderation middleware |

这类 Middleware 的特点是能力更贴近 provider 的原生特性，但可迁移性较弱。如果系统明确绑定某个 provider，可以使用它们获得更好的能力或成本表现；如果系统强调多 provider 可切换，则应优先使用 provider-agnostic Middleware，把 provider-specific 能力作为可选优化层。

## 14.13 如何选择 Middleware

面对这么多内置 Middleware，可以按风险倒推，而不是按功能清单逐个添加：

| 如果你的问题是 | 优先考虑 |
| --- | --- |
| 对话和工具结果太长 | `SummarizationMiddleware`、`ContextEditingMiddleware`、`FilesystemMiddleware` |
| 高风险工具需要审批 | `HumanInTheLoopMiddleware` |
| 成本或循环不可控 | `ModelCallLimitMiddleware`、`ToolCallLimitMiddleware` |
| 外部服务偶发失败 | `ToolRetryMiddleware`、`ModelRetryMiddleware`、`ModelFallbackMiddleware` |
| 处理敏感信息 | `PIIMiddleware` |
| 工具太多，schema 太重 | `LLMToolSelectorMiddleware`、`ProviderToolSearchMiddleware` |
| 需要开发期模拟 | `LLMToolEmulator` |
| 需要操作代码和文件 | `FilesystemFileSearchMiddleware`、`FilesystemMiddleware`、谨慎使用 `ShellToolMiddleware` |
| 子任务太复杂，污染主上下文 | `SubAgentMiddleware` |

不要一次性把所有 Middleware 都挂上去。每增加一个 Middleware，就增加一层行为来源，也增加调试复杂度。更稳妥的做法是：从明确风险开始，逐个加入，并用 LangSmith 或日志观察执行路径。

## 本章小结

Prebuilt Middleware 是 LangChain Agent 工程化的重要入口。它把常见横切需求做成可配置部件：上下文压缩、人工审批、调用限制、重试、fallback、PII 处理、工具筛选、工具模拟、文件系统、Shell 和 Subagent。

本章最重要的理解是：Middleware 不应该被看成“功能插件列表”，而应被看成 Agent 执行控制层。业务工具回答“Agent 能做什么”，Middleware 回答“Agent 什么时候能做、做多少次、失败后怎么办、哪些内容不能泄露、哪些动作必须有人确认”。

下一章进入 Custom middleware。理解了本章的内置能力后，再写自定义 Middleware 时就更容易判断：哪些需求已有标准件，哪些需求确实需要自己扩展。

## 参考资料

- LangChain Docs: Prebuilt middleware, https://docs.langchain.com/oss/python/langchain/middleware/built-in
- LangChain Docs: Middleware overview, https://docs.langchain.com/oss/python/langchain/middleware/overview
- LangChain Docs: Human-in-the-loop, https://docs.langchain.com/oss/python/langchain/human-in-the-loop
- LangChain Docs: Event streaming, https://docs.langchain.com/oss/python/langchain/event-streaming
- LangChain Docs: Short-term memory, https://docs.langchain.com/oss/python/langchain/short-term-memory
- LangChain Docs: Tools, https://docs.langchain.com/oss/python/langchain/tools
- LangGraph Docs: Checkpointers, https://docs.langchain.com/oss/python/langgraph/checkpointers
- Deep Agents, https://docs.langchain.com/oss/python/deepagents/overview
