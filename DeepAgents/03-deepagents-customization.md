# 第 3 章 Customization：定制 Deep Agent 的配置面

## 导读

这一章对应 Deep Agents 官方文档中的 Customize Deep Agents 页面。前两章已经说明了 Deep Agents 的整体定位和 quickstart 路径：`create_deep_agent` 可以快速创建一个具备规划、文件系统、子 Agent、上下文管理和工具调用能力的复杂 Agent。本章进一步回答一个工程问题：当默认 harness 不够贴合业务时，应该从哪些配置面定制它？

Deep Agents 的定制入口很集中，核心都在 `create_deep_agent(...)` 的参数中：模型、tools、system prompt、middleware、interpreters、subagents、backend、sandbox、human-in-the-loop、skills、memory、profiles 和 structured output。官方页面很长，因为它不是讲一个功能，而是在展示 Deep Agents 的完整配置边界。

本章会按工程决策顺序重组这些内容：先定模型和工具，再定 prompt 与 middleware，再选择执行环境和状态后端，最后加入权限、skills、memory、profiles 和结构化输出。

## 3.1 本章要解决的问题

Quickstart 能让 Deep Agent 跑起来，但真实项目通常很快会提出更多要求。

例如：

- 想从 Google 模型换成 Anthropic 或 OpenAI；
- 想给 Agent 增加公司内部 API 工具；
- 想让 Agent 使用业务专属 prompt；
- 想在每次 tool call 前后记录日志；
- 想给 Agent 一个真实文件系统或 sandbox；
- 想配置 subagent 处理深度研究；
- 想让文件修改前必须人工批准；
- 想按需加载 skills；
- 想让 Agent 总是读取 `AGENTS.md` 作为项目 memory；
- 想返回 Pydantic schema，而不是自然语言文本。

Customization 的作用，就是把这些需求映射到 Deep Agents 的配置参数。理解这些参数，才能把 Deep Agents 从 demo 变成可控的工程组件。

## 3.2 create_deep_agent 的配置地图

官方文档给出了 `create_deep_agent` 的核心参数。可以按功能分组：

| 配置面 | 参数 | 解决的问题 |
| --- | --- | --- |
| 模型 | `model` | 使用哪个 provider 和模型 |
| 工具 | `tools` | Agent 能调用哪些业务动作 |
| 提示词 | `system_prompt` | Agent 的角色、任务和约束 |
| 中间件 | `middleware` | 扩展或拦截 Agent 行为 |
| 子 Agent | `subagents` | 把复杂任务委托给专门 Agent |
| 文件系统 | `backend` | 文件读写、长期存储、sandbox 执行环境 |
| 人工控制 | `interrupt_on`、`checkpointer` | 高风险工具调用前暂停审批 |
| 上下文能力 | `skills`、`memory` | 按需加载能力、始终加载长期说明 |
| 权限 | `permissions` | 限制文件系统读写范围 |
| 输出 | `response_format` | 返回结构化结果 |
| 状态与存储 | `context_schema`、`checkpointer`、`store` | 运行时上下文、持久状态和长期存储 |
| 其他 | `debug`、`name`、`cache` | 调试、命名和缓存 |

一个重要原则是：Deep Agents 的定制不是只改 prompt。复杂 Agent 的行为由模型、工具、middleware、backend、skills、memory 和权限共同决定。

## 3.3 Model：用 provider:model 快速切换模型

`model` 可以传字符串，也可以传已经初始化好的 chat model 实例。字符串采用 `provider:model` 格式，例如：

```python
agent = create_deep_agent(model="openai:gpt-5.4")
agent = create_deep_agent(model="anthropic:claude-sonnet-4-6")
agent = create_deep_agent(model="google_genai:gemini-3.1-pro-preview")
```

这种格式的好处是快速切换 provider。Deep Agents 会调用 LangChain 的 model initialization 能力，根据 provider 和 model name 创建对应 chat model。

如果需要更细的模型参数，例如 temperature、timeout、max tokens、retry 策略，应直接初始化模型实例或使用 `init_chat_model`。生产系统中，不建议只在代码里散落字符串；更好的做法是把 model 配置集中到环境变量或配置文件，并在 LangSmith trace 中记录模型版本。

## 3.4 Tools：自定义业务动作

除了 Deep Agents 内置的 planning、file management 和 subagent spawning 工具，你还可以通过 `tools=` 传入自定义工具。

官方示例仍然使用 Tavily：

```python
def internet_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = False,
):
    """Run a web search"""
    return tavily_client.search(...)

agent = create_deep_agent(
    model="google_genai:gemini-3.1-pro-preview",
    tools=[internet_search],
)
```

工具设计决定模型能否稳定调用。建议：

- 工具名表达动作；
- docstring 说明何时使用；
- 参数类型尽量明确；
- 高风险参数用枚举或结构化 schema；
- 默认值体现安全与成本控制；
- 用户 ID、API key、tenant ID 等可信上下文不要交给模型填写。

Deep Agents 会给模型提供更多内置工具，因此自定义工具描述更要清晰，避免模型在业务工具和内置工具之间选错。

## 3.5 System Prompt：业务角色与 harness 指令的叠加

Deep Agents 自带 built-in system prompt。这个默认提示词会教模型如何使用 harness：规划、虚拟文件系统、subagents 等。官方文档提醒，不建议直接复制默认 prompt，而是通过 `system_prompt=` 或 profile 调整。

例如：

```python
research_instructions = """
You are an expert researcher. Your job is to conduct thorough research,
and then write a polished report.
"""

agent = create_deep_agent(
    model="google_genai:gemini-3.1-pro-preview",
    system_prompt=research_instructions,
)
```

这里的 `system_prompt` 是你的业务说明，而 Deep Agents 的基础 harness prompt 仍然存在。也就是说，定制 prompt 不是替代全部系统行为，而是与 SDK 内置指导组合。

## 3.6 Prompt Assembly：四段式提示词组合

Deep Agents 将 system prompt 组装成最多四个命名部分：

| 名称 | 来源 | 含义 |
| --- | --- | --- |
| `USER` | 你传入的 `system_prompt=` | 业务角色和任务说明 |
| `BASE` | SDK 默认 `BASE_AGENT_PROMPT` | Deep Agents harness 指导 |
| `CUSTOM` | profile 的 `base_system_prompt` | 替换 `BASE` |
| `SUFFIX` | profile 的 `system_prompt_suffix` | 追加在最后 |

组装顺序固定：

```text
USER -> (BASE 或 CUSTOM) -> SUFFIX
```

这个顺序有两个工程含义。

第一，`USER` 总是在最前面。你的业务说明不会因为选了某个 model profile 而被放到后面。第二，`SUFFIX` 总是在最后，靠近对话历史，适合放 provider 或 model 调优提示。

如果传入的是 `SystemMessage` 而不是字符串，Deep Agents 会把 SDK 和 profile 的内容追加为额外 content block，并保留已有 block 上的 cache control。这个细节对 Anthropic prompt caching 很有价值。

## 3.7 Subagent Prompt：子 Agent 也会应用 profile

Declarative subagents 的 prompt 也遵循类似 overlay 规则。不同点是，subagent 没有 `USER` 段；它自己写的 `system_prompt` 更接近 `BASE`。

如果 subagent 使用的 model 与主 Agent 不同，它会按自己的 model 重新解析 profile。这意味着主 Agent 和 subagent 可以使用不同 provider，也能得到不同的 prompt suffix 或 base override。

工程上要注意：profile 的 `base_system_prompt` 会替换 authored subagent prompt。只有在确实想全局替换时才使用；如果只是想补充模型特定建议，优先使用 `system_prompt_suffix`。

## 3.8 Middleware：扩展和拦截 Agent 行为

Deep Agents 支持 LangChain middleware。默认就包含多种内置 middleware：

| Middleware | 作用 |
| --- | --- |
| `TodoListMiddleware` | 管理任务清单 |
| `FilesystemMiddleware` | 提供文件系统工具 |
| `SubAgentMiddleware` | 创建和协调 subagents |
| `SummarizationMiddleware` | 压缩长对话历史 |
| `AnthropicPromptCachingMiddleware` | Anthropic 模型的 prompt caching |
| `PatchToolCallsMiddleware` | 修复 interrupted/cancelled tool calls 的消息历史 |
| `MemoryMiddleware` | 使用 `memory` 参数时启用 |
| `SkillsMiddleware` | 使用 `skills` 参数时启用 |
| `HumanInTheLoopMiddleware` | 使用 `interrupt_on` 时启用 |

你也可以传入自定义 middleware，例如用 `wrap_tool_call` 记录每次工具调用的名称、参数和结果。

关键注意事项：不要在 middleware 实例属性上保存会被并发修改的状态。官方文档明确提醒，类似 `self.x += 1` 的写法在 subagents、parallel tools 或多个 thread 并发时可能产生 race condition。需要跨 hook 记录的数据，应写入 graph state。

## 3.9 Interpreters：用轻量 JavaScript 运行局部程序逻辑

Interpreters 可以通过 `CodeInterpreterMiddleware` 给 Agent 增加 `eval` 工具，在 QuickJS runtime 中运行 JavaScript。

```python
from langchain_quickjs import CodeInterpreterMiddleware

agent = create_deep_agent(
    model="openai:gpt-5.4",
    middleware=[CodeInterpreterMiddleware()],
)
```

Interpreter 适合：

- 批量处理结构化数据；
- 编写小循环或转换逻辑；
- 程序化组合工具调用；
- 在不需要 shell 的情况下执行轻量代码。

它不同于 sandbox shell。Interpreter 没有完整操作系统环境，不适合安装依赖或运行测试，但更轻、更受控。

## 3.10 Subagents：隔离深度工作

Deep Agents 可以通过 `subagents=` 显式配置专门子 Agent。

示例结构：

```python
research_subagent = {
    "name": "research-agent",
    "description": "Used to research more in depth questions",
    "system_prompt": "You are a great researcher",
    "tools": [internet_search],
    "model": "openai:gpt-5.4",
}

agent = create_deep_agent(
    model="claude-sonnet-4-6",
    subagents=[research_subagent],
)
```

Subagent 的价值是隔离上下文。主 Agent 可以把大块研究任务交给 research subagent，子 Agent 在自己的上下文中调用工具和处理资料，最后只把总结返回主 Agent。

设计 subagent 时，要让 `name` 和 `description` 可路由。主 Agent 主要依据这些说明判断何时委托任务。

## 3.11 Backends：虚拟文件系统的存储层

Deep Agents 的工具可以使用虚拟文件系统。`backend` 参数决定文件系统背后的存储方式。

| Backend | 特点 | 适合场景 |
| --- | --- | --- |
| `StateBackend` | 默认，文件存在 LangGraph state 中，thread-scoped | 本地开发、单 thread 中间文件 |
| `FilesystemBackend` | 访问本机文件系统 | 本地项目文件读写，需谨慎 |
| `LocalShellBackend` | 文件系统 + host shell `execute` | 本机命令执行，高风险 |
| `StoreBackend` | 跨 thread 长期存储 | 长期 memory、用户文件 |
| `ContextHubBackend` | LangSmith Hub repo 持久存储 | 共享上下文资产 |
| `CompositeBackend` | 不同路径路由到不同 backend | 混合短期文件和长期记忆 |

默认 `StateBackend` 最安全，因为文件只在 thread state 中存在。`FilesystemBackend` 和 `LocalShellBackend` 能力更强，但也更危险。尤其 `LocalShellBackend` 允许在 host 上执行 shell 命令，必须只在合适环境使用。

对于多用户部署，`StoreBackend` 要设置 namespace factory，按 user 或 tenant 隔离数据。

## 3.12 Sandboxes：隔离 shell 执行环境

Sandboxes 是特殊 backends，提供独立文件系统和 `execute` 工具，让 Agent 可以写文件、安装依赖、运行命令，而不修改本机环境。

官方页面列出 Modal、Runloop、Daytona 和 LangSmith sandbox。它们的共同模式是：

1. 创建 sandbox 或 devbox；
2. 将它包装成 backend；
3. 传给 `create_deep_agent(backend=...)`；
4. 执行任务；
5. finally 中清理 sandbox。

Sandbox 适合 coding agent、测试运行、依赖安装和实验性 shell 操作。生产使用时仍要考虑：

- sandbox 生命周期；
- 网络访问；
- 文件持久化；
- 资源限制；
- 成本；
- 清理失败；
- 用户代码安全。

不要把 sandbox 当成“没有风险”。它只是把风险从主机转移到隔离环境，仍需要权限和审计。

## 3.13 Human-in-the-loop：高风险工具调用前暂停

Deep Agents 可以通过 `interrupt_on` 为指定工具配置人工审批。

```python
agent = create_deep_agent(
    model="google_genai:gemini-3.1-pro-preview",
    tools=[delete_file, read_file, send_email],
    interrupt_on={
        "delete_file": True,
        "read_file": False,
        "send_email": {"allowed_decisions": ["approve", "reject"]},
    },
    checkpointer=checkpointer,
)
```

这里有两个关键点。

第一，HITL 需要 checkpointer。没有持久状态，Agent 暂停后无法可靠恢复。第二，不同工具应有不同审批策略：读取文件可能不需要中断，删除文件需要审批，发送邮件可能允许批准或拒绝但不允许编辑。

这与 LangChain Human-in-the-loop 章节一致：HITL 不是泛泛的人机对话，而是对高风险动作进行执行前控制。

## 3.14 Skills：按需加载能力包

Skills 为 Deep Agent 提供新的能力和专业知识。与 tools 不同，tools 更偏低层动作；skills 可以包含详细任务说明、参考信息、模板和其他资产。

Deep Agents 采用 progressive disclosure：Agent 启动时不把所有 skill 内容塞进上下文，只有当 Agent 判断当前任务需要某个 skill 时，才加载对应文件。

添加 skills 时，需要确保 skill 文件存在于 backend 中，并通过 `skills=["/skills/"]` 指定路径。不同 backend 的写入方式不同：

- `StateBackend`：在 invoke input 的 `files` 中 seed skill 文件；
- `StoreBackend`：先把 skill 文件写入 store；
- `FilesystemBackend`：直接从本地路径读取。

如果 skill 需要 interpreter 支持，还要配置 `CodeInterpreterMiddleware(skills_backend=backend)`。

## 3.15 Memory：始终加载的 AGENTS.md

Memory 使用 `AGENTS.md` 文件，为 Deep Agent 提供额外上下文。与 skills 不同，memory 通过 `memory=[...]` 传入后会始终加载。

适合放入 memory 的内容：

- 项目约定；
- coding style；
- 业务背景；
- 常用偏好；
- 长期规则；
- 团队协作规范。

本项目中的 [Agent.md](D:/yaowu/agent-book/Agent.md:1) 和 [claude.md](D:/yaowu/agent-book/claude.md:1) 就属于类似 memory 的信息：它们不是按需能力，而是任何修改前都应该遵守的全局约定。

根据 backend 不同，AGENTS.md 可以通过 state files、store 或 filesystem 提供。使用本地 filesystem 时，高风险文件修改仍应配合 `interrupt_on`。

## 3.16 Profiles：按模型或 provider 打包调优

Harness profile 用于打包 provider 或 model 相关的调整，例如：

- system prompt suffix；
- tool description override；
- excluded tools 或 middleware；
- extra middleware；
- general-purpose subagent 调整。

示例：

```python
from deepagents import HarnessProfile, register_harness_profile

register_harness_profile(
    "openai:gpt-5.4",
    HarnessProfile(system_prompt_suffix="Respond in under 100 words."),
)
```

Profiles 适合把模型特定的经验集中管理。比如某个模型需要更短回答、某个 provider 更适合特定 tool 描述、某个模型不适合某类 middleware，都可以放进 profile，而不是在业务代码中到处写条件分支。

## 3.17 Structured Output：让最终结果可验证

Deep Agents 支持通过 `response_format` 返回结构化输出。可以传入 Pydantic model 或其他 schema。模型生成结构化数据后，Deep Agents 会校验并把结果放到 state 的 `structured_response` key 中。

示例：

```python
class WeatherReport(BaseModel):
    location: str
    temperature: float
    condition: str
    humidity: int
    wind_speed: float
    forecast: str

agent = create_deep_agent(
    model="google_genai:gemini-3.1-pro-preview",
    response_format=WeatherReport,
    tools=[internet_search],
)

result = agent.invoke(...)
print(result["structured_response"])
```

结构化输出适合：

- 报告摘要；
- 风险评分；
- 数据抽取；
- 前端 UI 渲染；
- 自动化下游流程；
- 测试和 evals。

如果下游程序要消费结果，不要只依赖自然语言文本。用 schema 约束最终输出会让系统更可测、更稳定。

## 3.18 定制顺序建议

面对这么多配置项，不建议一次全部使用。可以按下面顺序演进：

1. 选择模型和 provider。
2. 加入必要业务 tools。
3. 写清 system prompt。
4. 开启 LangSmith tracing 观察行为。
5. 如需上下文隔离，再加 subagents。
6. 如需文件或长期上下文，再选 backend。
7. 如需执行代码，再加 interpreter 或 sandbox。
8. 如有高风险动作，配置 HITL 和 permissions。
9. 如有可复用能力，加入 skills。
10. 如有全局约定，加入 memory。
11. 如需程序消费结果，加入 structured output。
12. 如需按模型调优，再抽象 profiles。

这个顺序能减少复杂性。Deep Agents 的能力很多，但每个能力都应该对应一个明确问题。

## 3.19 实现检查表

定制 Deep Agent 时，可以按下面检查：

| 检查项 | 推荐判断 |
| --- | --- |
| 模型是否支持工具调用 | Deep Agents 必需 |
| 工具描述是否清楚 | 影响模型选择和参数生成 |
| prompt 是否只写业务指令 | 不要复制 SDK base prompt |
| prompt assembly 是否理解 | `USER -> BASE/CUSTOM -> SUFFIX` |
| middleware 是否无共享可变状态 | 并发下避免 race condition |
| subagent 是否有清晰 name/description | 主 Agent 依赖它们做委托 |
| backend 是否匹配风险 | 本机文件和 shell 需谨慎 |
| 多用户 store 是否隔离 | 使用 namespace factory |
| sandbox 是否有生命周期管理 | 创建后必须清理 |
| HITL 是否有 checkpointer | interrupt 需要持久状态 |
| skills 是否已写入 backend | 路径必须可读 |
| memory 是否适合始终加载 | 不要把大量按需资料放入 memory |
| structured output 是否有 schema | 让下游可验证 |

## 本章小结

Customization 章节展示了 Deep Agents 的完整配置边界。`create_deep_agent` 不只是接收 model、tools 和 prompt，还可以配置 middleware、interpreters、subagents、backends、sandboxes、HITL、skills、memory、profiles 和 structured output。

本章最重要的判断有三点。第一，Deep Agents 的默认 harness 已经包含很多能力，定制时应尽量增量添加，而不是从一开始打开所有选项。第二，prompt、middleware、backend 和 profiles 会共同影响 Agent 行为，不能只把定制理解为改 system prompt。第三，能力越强，治理越重要：本机文件访问、shell 执行、长期存储和高风险工具都需要权限、隔离、HITL、trace 和测试配合。

读完这一章后，读者应该能把一个 Deep Agent 从 quickstart demo 扩展成更贴近业务的系统，并知道每个配置项应该解决哪类工程问题。

## 参考资料

- Deep Agents Docs: Customize Deep Agents  
  https://docs.langchain.com/oss/python/deepagents/customization
- Deep Agents Docs: Quickstart  
  https://docs.langchain.com/oss/python/deepagents/quickstart
- Deep Agents Docs: Models  
  https://docs.langchain.com/oss/python/deepagents/models
- Deep Agents Docs: Backends  
  https://docs.langchain.com/oss/python/deepagents/backends
- Deep Agents Docs: Subagents  
  https://docs.langchain.com/oss/python/deepagents/subagents
- Deep Agents Docs: Human-in-the-loop  
  https://docs.langchain.com/oss/python/deepagents/human-in-the-loop
- Deep Agents Docs: Skills  
  https://docs.langchain.com/oss/python/deepagents/skills
- Deep Agents Docs: Memory  
  https://docs.langchain.com/oss/python/deepagents/memory
- Deep Agents Docs: Profiles  
  https://docs.langchain.com/oss/python/deepagents/profiles
