# 第 8 章 Context Engineering：Deep Agent 的上下文治理

## 导读

这一章对应 Deep Agents 官方文档中的 Context engineering in Deep Agents 页面。Context engineering 可以理解为：把正确的信息和工具，以正确的格式，在正确的时机交给 Agent。对 Deep Agent 来说，这不是提示词技巧，而是系统设计问题。

Deep Agent 会执行长任务、调用工具、读写文件、启动 subagent、保存 memory，并在多轮会话中持续推进目标。如果上下文管理不好，Agent 要么看不到必要信息，要么被无关信息淹没，要么因为上下文窗口溢出而失败。因此，Deep Agents 内置了 input context、runtime context、state schema、context compression、subagent isolation 和 long-term memory 等机制。

本章会把官方页面重组为一套上下文治理框架：先区分不同上下文类型，再解释系统提示词、memory、skills 和 tool prompts 如何组成完整 system prompt；然后说明运行时 context 与 mutable state 的区别；最后讨论 offloading、summarization、subagents 和 long-term memory 如何支撑长任务。

## 8.1 本章要解决的问题

很多 Agent 失败并不是因为模型不够强，而是因为上下文错了：

- 必要的业务规则没有进入 prompt；
- 用户身份、权限或 API key 被错误地放进模型上下文；
- 工具说明太模糊，模型不知道何时调用；
- 长任务积累了过多工具结果，挤爆上下文窗口；
- subagent 返回大量原始数据，污染主 Agent 的工作记忆；
- memory 写入过多细节，导致每次调用都携带冗余信息；
- thread 内临时文件与跨 conversation 的长期 memory 混在一起。

Context engineering 的目标就是避免这些问题。它要求我们区分信息的性质：哪些是启动时就应该给模型看的，哪些是运行时给工具用的，哪些应该进入可 checkpoint 的 graph state，哪些应该被压缩或存入文件，哪些应该跨会话长期保留。

## 8.2 Deep Agent 的五类上下文

官方文档把 Deep Agent 的上下文分成几类，可以整理为下表：

| 类型 | 你控制什么 | Scope | 典型内容 |
| --- | --- | --- | --- |
| Input context | 启动时进入 Agent prompt 的内容 | 每次 run 静态应用 | system prompt、memory、skills、tool prompts |
| Runtime context | invocation 时传入的静态配置 | 每次 run，传播到 subagents | user metadata、API keys、connections、feature flags |
| Custom state schema | Agent 可变 graph state | thread/checkpoint 范围 | 页面 URL、文件列表、任务状态、可恢复中间数据 |
| Context compression | 压缩工作记忆以保持在窗口限制内 | 自动触发 | offloading、summarization |
| Context isolation | 用 subagent 隔离重型工作 | 每个 subagent 独立 | 研究、检索、数据库查询、文件分析 |
| Long-term memory | 跨 thread 的持久化信息 | 跨 conversation | 用户偏好、长期知识、研究进度 |

这些类型不是互相替代关系，而是分工关系。生产系统最重要的判断是：某条信息应该放在哪一层。

## 8.3 Input context：进入 system prompt 的启动信息

Input context 是 Agent 启动时进入 system prompt 的信息。它包括四类来源：

1. System prompt：你提供的自定义角色、行为和规则。
2. Memory：始终加载的 `AGENTS.md` 等持久化文件。
3. Skills：按需加载的能力包。
4. Tool prompts：工具 schema、description，以及 built-in tools 的使用说明。

这些内容最终会组合成模型在 run 开始时看到的 system message。它们直接影响模型如何理解自己是谁、能做什么、应该怎么行动。

Input context 的设计原则是：只放对当前 Agent 始终重要的信息。越是每次都进入 prompt 的内容，越要克制。把大量细节塞进 input context，会让模型更难关注当前任务，也会消耗上下文预算。

## 8.4 System prompt：静态角色与行为边界

`system_prompt` 参数会被添加到 built-in system prompt 前面。它适合定义 Agent 的角色、行为约束、领域知识和高层工作方式：

```python
from deepagents import create_deep_agent

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    system_prompt=(
        "You are a research assistant specializing in scientific literature. "
        "Always cite sources. Use subagents for parallel research on different topics."
    ),
)
```

需要注意，`system_prompt` 是静态的，不会随每次 invocation 自动变化。如果你需要根据用户角色、权限、偏好或 long-term memory 动态生成提示词，就应该使用 `@dynamic_prompt` 或 middleware，而不是把运行时信息硬编码到静态 prompt 中。

例如，“当前用户是管理员”或“当前用户只读权限”这类信息，取决于本次请求的身份和授权结果，应来自 runtime context 或 store，再由 middleware 决定是否加入 prompt。

在特定 provider 或模型上，如果要调整组装后的 system prompt，可以使用 harness profile。`base_system_prompt` 可以替换 base prompt，`system_prompt_suffix` 可以追加内容。

## 8.5 Memory：始终加载的长期规则

Memory files，例如 `AGENTS.md`，会作为持久化上下文始终加载进 system prompt。它适合存放每次 conversation 都应该遵守的信息：

- 项目约定；
- 用户长期偏好；
- 编码或写作规范；
- 合规规则；
- 不应依赖临时对话记忆的关键指南。

示例：

```python
from deepagents import create_deep_agent

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    memory=["/project/AGENTS.md", "~/.deepagents/preferences.md"],
)
```

Memory 与 skills 的关键区别是：memory 总是注入，没有 progressive disclosure。也就是说，只要配置了 memory，每次 run 都会带上它。因此，memory 必须保持精简。详细流程、长参考资料、领域手册，更适合放进 skills，让 Agent 只在需要时加载。

## 8.6 Skills：按需加载的能力包

Skills 提供 on-demand capabilities。Agent 启动时会读取每个 `SKILL.md` 的 frontmatter，用来判断技能适用性；只有当它认为某个 skill 与当前任务相关时，才加载完整 skill 内容。

这种 progressive disclosure 机制减少了 token 使用，同时保留了专业工作流能力。比如一个 Agent 可以同时拥有 research、web-search、code-review、data-analysis 等 skills，但当前任务只会加载相关部分。

配置示例：

```python
from deepagents import create_deep_agent

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    skills=["/skills/research/", "/skills/web-search/"],
)
```

Skills 的设计要点是聚焦。一个 skill 应该围绕单一 workflow 或 domain 编写。过于宽泛或相互重叠的 skills，会让 Agent 难以判断加载哪个，也会在加载后膨胀上下文。详细参考资料可以放在 skill 目录下的独立文件中，由 `SKILL.md` 按需引用。

## 8.7 Tool prompts：让模型理解工具边界

Tool prompts 是模型看到的工具说明。所有工具都会向模型暴露 metadata，通常包括 schema 和 description。你通过 `tools` 参数传入的工具，会把 schema 和 description 发送给模型；Deep Agent 的 built-in tools 还会通过默认 middleware stack 添加额外使用说明。

Built-in tools 对应的提示包括：

- planning prompt：指导 `write_todos` 维护结构化任务列表；
- filesystem prompt：说明 `ls`、`read_file`、`write_file`、`edit_file`、`glob`、`grep` 的使用方式；
- sandbox backend 下的 `execute` 说明；
- subagent prompt：指导如何使用 `task` 委派工作；
- human-in-the-loop prompt：说明在指定工具调用前如何暂停；
- local context prompt：在 CLI 场景中提供当前目录和项目上下文。

自定义工具的说明质量同样重要。工具名、description、参数名和参数说明都会影响模型何时调用工具、如何填参。对于 provider 或模型特定需求，可以用 harness profile 的 `tool_description_overrides` 覆盖工具描述，也可以用 `excluded_tools` 从可见工具集中移除某个工具。

## 8.8 完整 system prompt 的组装顺序

Deep Agent 最终发送给模型的 system message，不只是你手写的一段 prompt。它由多部分组装而成：

1. 自定义 `system_prompt`，如果提供；
2. base agent prompt；
3. to-do list prompt；
4. memory prompt，包含 `AGENTS.md` 和 memory 使用说明；
5. skills prompt，包含 skill 路径、frontmatter 信息和使用规则；
6. virtual filesystem prompt，包含文件系统与 `execute` 说明；
7. subagent prompt；
8. 用户自定义 middleware 追加的 prompts；
9. human-in-the-loop prompt，如果设置了 `interrupt_on`。

理解这个顺序很重要。很多看似“模型没有听 system prompt”的问题，实际是不同 prompt 层之间的指令冲突、工具说明不充分，或过多上下文稀释了关键约束。

## 8.9 Runtime context：给工具和 middleware 的运行时配置

Runtime context 是每次 invoke 时传入的配置。它不会自动出现在模型 prompt 中，只有当工具、middleware 或其他逻辑读取它并加入消息或 system prompt 时，模型才会看到。

它适合存放：

- user ID；
- user role；
- API key；
- database connection；
- feature flags；
- session metadata；
- 本次请求的静态配置。

示例：

```python
from dataclasses import dataclass

from deepagents import create_deep_agent
from langchain.tools import ToolRuntime, tool

@dataclass
class Context:
    user_id: str
    api_key: str

@tool
def fetch_user_data(query: str, runtime: ToolRuntime[Context]) -> str:
    """Fetch data for the current user."""
    user_id = runtime.context.user_id
    return f"Data for user {user_id}: {query}"

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    tools=[fetch_user_data],
    context_schema=Context,
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "Get my recent activity"}]},
    context=Context(user_id="user-123", api_key="sk-..."),
)
```

Runtime context 会传播到所有 subagents。也就是说，subagent 执行时会收到与父 Agent 相同的 context。对于需要 per-subagent context 的场景，应使用明确的命名空间或独立配置方式，避免不同 subagent 误用同一组上下文。

## 8.10 Runtime context 与 state schema 的区别

官方文档强调：不可变的 per-run 输入应优先使用 runtime context；需要作为 Agent mutable graph state、随 thread checkpoint 或通过 `runtime.state` 访问的数据，才应放进 `state_schema`。

`state_schema` 需要继承 `DeepAgentState`，并要求 `deepagents>=0.6.6`：

```python
from deepagents import DeepAgentState, create_deep_agent
from langchain.tools import ToolRuntime, tool

class ResearchState(DeepAgentState):
    page_url: str
    file_urls: list[str]

@tool
def cite_page(runtime: ToolRuntime) -> str:
    """Return the current page URL."""
    return runtime.state["page_url"]

agent = create_deep_agent(
    model="anthropic:claude-sonnet-4-6",
    tools=[cite_page],
    state_schema=ResearchState,
)
```

这里的判断边界可以整理为：

| 信息类型 | 应放位置 | 原因 |
| --- | --- | --- |
| 用户 ID、角色、API key | Runtime context | 每次 run 静态传入，不应成为 graph state |
| 当前任务页面 URL | State schema | 工具需要读取，且可能随 checkpoint 恢复 |
| 文件 URL 列表 | State schema | 属于任务状态，可能被多个步骤使用 |
| 用户长期偏好 | Long-term memory 或 store | 跨 thread 保留 |
| 项目编码规范 | Memory | 每次都应加载 |

Declarative `SubAgent` specs 会在 Deep Agents 为 `task` tool 编译时继承父 Agent 的 `state_schema`。但已经编译好的 subagent runnable 或 remote async subagent 不会自动继承，因为它们的 graph 已经单独编译或托管。

## 8.11 Context compression：长任务必须压缩工作记忆

每次 `create_deep_agent` 调用都包含内置 context compression。你不需要额外添加 middleware，offloading 和 summarization 就会生效。

长任务会不断产生工具输出、文件内容和对话历史。如果这些内容全部留在模型上下文中，很快就会达到 context window 限制。Context compression 的目标是减少 Agent 工作记忆中的信息量，同时保留完成任务需要的细节。

Deep Agents 的内置机制主要有两类：

- Offloading：把大的工具输入或结果存到文件系统，并在上下文中替换为引用；
- Summarization：当上下文接近限制时，把旧消息压缩成 LLM 生成的摘要。

这两者互补。Offloading 保留原始资料，summary 保留任务意识和进度。

## 8.12 Offloading：把大内容移出活动上下文

Offloading 发生在工具调用输入或结果超过 token threshold 时，默认阈值约为 20,000 tokens。

第一种情况是工具调用输入很大。例如文件写入或编辑操作可能把完整文件内容留在对话历史里，而这些内容已经持久化到文件系统中。随着 session context 接近模型窗口的 85%，Deep Agents 会截断较旧的 tool calls，用磁盘文件路径指针替代完整内容。

第二种情况是工具调用结果很大。Deep Agent 会把结果写入配置的 backend，再在活动上下文中只保留文件路径引用和前 10 行 preview。之后 Agent 可以通过 `read_file` 或 `grep` 按需重新读取或搜索。

这套机制把“活动上下文”和“可恢复资料”分开。模型当前不必携带全部原文，但仍然能在需要时通过文件工具找回细节。

需要注意，内置 context compression 不会压缩图片分辨率、生成视觉 embedding，或自动处理多媒体内容大小。多模态输入和输出需要结合 multimodal 章节单独设计。

## 8.13 Summarization：压缩历史而保留任务意识

Deep Agents 默认包含 `SummarizationMiddleware`。当上下文大小达到模型窗口限制附近，例如 `max_input_tokens` 的 85%，并且没有更多内容适合 offloading 时，系统会自动总结消息历史。

Summarization 有两个组成部分：

- In-context summary：由 LLM 生成结构化摘要，包含 session intent、已创建 artifacts 和下一步；
- Filesystem preservation：把原始对话消息的文本渲染写入文件系统，作为 canonical record。

这种双层设计很实用。摘要帮助 Agent 继续理解目标和进度，文件系统记录则让它在需要时通过搜索恢复原始细节。

默认配置包括：

- 根据 model profile 中的 `max_input_tokens`，在约 85% 阈值触发；
- 保留约 10% tokens 作为 recent context；
- 如果模型 profile 不可用，使用 fallback 阈值和保留消息数；
- 如果模型调用抛出标准 `ContextOverflowError`，立即触发 summarization 并用 summary + recent messages 重试。

Streaming 时，summarization 步骤生成的 tokens 也可能出现在 stream 中。前端或调用方可以根据 metadata 过滤 `lc_source == "summarization"` 的 token，避免把内部压缩过程直接展示给用户。

## 8.14 On-demand compaction：让 Agent 主动整理上下文

自动 summarization 会在阈值达到时触发。但有些任务更适合在阶段切换时主动压缩，例如完成资料收集后、开始写报告前，或一个 subtask 结束后。

Deep Agents 可以通过 `create_summarization_tool_middleware` 给 Agent 增加 `compact_conversation` 工具，让 Agent 主动触发 compaction：

```python
from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from deepagents.middleware.summarization import create_summarization_tool_middleware

backend = StateBackend
model = "google_genai:gemini-3.5-flash"

agent = create_deep_agent(
    model=model,
    middleware=[
        create_summarization_tool_middleware(model, backend),
    ],
)
```

添加这个工具不会关闭 85% 阈值的自动 summarization。两者共享同一套 summarization engine 和状态。它的意义是让 Agent 不必等到窗口快满才整理上下文，而可以在任务边界主动压缩。

## 8.15 Subagents：用隔离上下文处理重型工作

Subagents 解决的是 context bloat 问题。当主 Agent 直接执行大量 web search、file reads、database queries 或文档分析时，它的上下文会迅速膨胀。Subagent 可以把这些工作隔离出去：

1. 主 Agent 使用 `task` 工具委派任务；
2. Subagent 使用自己的 fresh context 执行；
3. Subagent 自主调用工具直到完成；
4. Subagent 只把最终报告返回给主 Agent；
5. 主 Agent 的上下文保持干净。

这是一种非常重要的上下文工程手段。它不是为了“多 Agent 更高级”，而是为了把大量中间工具调用隔离在子上下文中，避免污染主任务。

设计 subagent 时，应要求其返回 concise summary，而不是原始搜索结果或完整工具输出。大型资料可以写入文件，由主 Agent 在需要时读取关键片段。

## 8.16 Long-term memory：跨 thread 的持久化上下文

默认文件系统中的工作文件只存在于单个 thread 的 agent state 中。Long-term memory 则用于跨 thread、跨 conversation 持久化信息，例如用户偏好、积累知识、研究进度或长期项目状态。

要使用 long-term memory，需要通过 `CompositeBackend` 把特定路径，例如 `/memories/`，路由到 LangGraph Store。这样 scratch files 仍然保持 thread-scoped，而 `/memories/` 下的文件可以跨 conversation 持久化：

```python
from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend
from langgraph.store.memory import InMemoryStore

def make_backend(runtime):
    return CompositeBackend(
        default=StateBackend(runtime),
        routes={"/memories/": StoreBackend(runtime)},
    )

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    store=InMemoryStore(),
    backend=make_backend,
    system_prompt=(
        "When users tell you their preferences, save them to "
        "/memories/user_preferences.txt so you remember them in future conversations."
    ),
)
```

不需要预先创建 `/memories/` 文件。你只需要配置 backend、store，并在 system prompt 中告诉 Agent 什么应该保存到哪里。Agent 可以在用户提供值得记住的信息时，用 `write_file` 或 `edit_file` 创建或更新 memory 文件。

生产环境中，long-term memory 的关键是 scope。用户偏好、组织规则、项目资料不应混在同一个 namespace 下。否则 memory 会变成跨用户污染或 prompt injection 的入口。

## 8.17 最佳实践：上下文不是越多越好

官方页面给出的 best practices 可以整理为以下原则：

| 原则 | 说明 |
| --- | --- |
| 从正确的 input context 开始 | 只把始终相关的规则放入 memory，任务特定能力放进 focused skills |
| 用 subagents 处理重型工作 | 多步骤、大输出任务应委派给 subagent，避免污染主上下文 |
| 配置 subagent 输出 | 如果 subagent 输出过长，就在其 `system_prompt` 中要求摘要和综合结论 |
| 使用文件系统 | 大输出写入文件，活动上下文只保留引用，模型需要时再 `read_file` 或 `grep` |
| 记录 long-term memory 结构 | 明确 `/memories/` 中存什么、如何使用、谁可以写 |
| 用 runtime context 传工具配置 | user metadata、API key、feature flags 等不应默认进入 prompt |

这几条背后的共同思想是：让模型看到完成当前任务所需的最小充分上下文，同时保留按需恢复细节的路径。

## 8.18 常见误区

第一个误区是把所有信息都塞进 system prompt。System prompt 越长，越容易稀释真正重要的规则。始终相关的短规则放 memory，任务专用流程放 skills，运行时配置放 context，大资料放文件系统。

第二个误区是把 runtime context 当成模型可见内容。Runtime context 默认不会进入 prompt。如果模型需要知道其中某些信息，必须由工具、middleware 或 dynamic prompt 显式加入。

第三个误区是把 state schema 当成任意数据容器。State schema 适合可变、可 checkpoint、需要随 graph 恢复的数据；用户 ID、API key、feature flags 这类静态 per-run 信息不应放进去。

第四个误区是认为大上下文窗口可以替代上下文工程。即使模型窗口很大，长任务也会不断积累工具结果、文件内容和对话历史。Offloading、summarization 和 subagent isolation 仍然必要。

第五个误区是让 long-term memory 自由写入共享空间。Memory 是持久化 prompt injection 的高风险入口。跨用户、跨组织、跨 assistant 的 memory scope 必须明确。

## 8.19 推荐落地流程

设计一个 Deep Agent 的上下文体系时，可以按下面顺序推进：

1. 列出 Agent 必须长期遵守的规则，放入精简 memory。
2. 把任务专用流程拆成 focused skills，而不是写进主 prompt。
3. 为工具设计清晰 schema 和 description，让 tool prompts 可理解。
4. 定义 `context_schema`，把 user metadata、API keys 和 feature flags 放入 runtime context。
5. 只有当数据需要可变、checkpoint 和 `runtime.state` 访问时，才扩展 `state_schema`。
6. 使用文件系统承载大资料和中间产物。
7. 对检索、研究、数据库查询等重型工作配置 subagents。
8. 依赖内置 offloading 和 summarization，并在需要时加入 on-demand compaction tool。
9. 对 `/memories/` 等长期路径使用 `CompositeBackend` 和明确 namespace。
10. 用 traces 和 run history 观察哪些上下文真正被使用，定期删减冗余内容。

## 本章小结

Context engineering 是 Deep Agent 可靠性的核心。它要求开发者区分 input context、runtime context、state schema、context compression、context isolation 和 long-term memory，让不同性质的信息进入不同层。

本章最重要的结论是：上下文不是越多越好，而是要可见性正确、scope 正确、生命周期正确。系统规则应进入 memory，专业流程应进入 skills，用户和凭据应进入 runtime context，任务状态应进入 state schema，大资料应进入文件系统，重型工作应交给 subagents，跨会话信息则需要明确的 long-term memory 结构。

## 参考资料

- [Context engineering in Deep Agents](https://docs.langchain.com/oss/python/deepagents/context-engineering)
- [LangChain context engineering](https://docs.langchain.com/oss/python/langchain/context-engineering)
- [Deep Agents Customization](https://docs.langchain.com/oss/python/deepagents/customization)
- [Deep Agents Tools](https://docs.langchain.com/oss/python/deepagents/tools)
- [Deep Agents Subagents](https://docs.langchain.com/oss/python/deepagents/subagents)
- [Deep Agents Memory](https://docs.langchain.com/oss/python/deepagents/memory)
- [Deep Agents Skills](https://docs.langchain.com/oss/python/deepagents/skills)
- [Deep Agents Backends](https://docs.langchain.com/oss/python/deepagents/backends)
- [Deep Agents Multimodality](https://docs.langchain.com/oss/python/deepagents/multimodality)
