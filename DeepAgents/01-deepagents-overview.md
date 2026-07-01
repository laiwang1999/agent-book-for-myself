# 第 1 章 Deep Agents：面向复杂任务的 Agent Harness

## 导读

这一章对应 LangChain 官方文档中的 Deep Agents overview 页面。前面已经整理了 LangChain 与 LangGraph 的大量章节：LangChain 提供 Agent、tools、middleware、runtime、memory、retrieval、testing、deployment 等基础构件；LangGraph 提供可持久化、可中断、可流式、可恢复的执行运行时。Deep Agents 则站在这两者之上，提供一个更高层的 agent harness。

所谓 harness，可以理解为一套把复杂 Agent 常用能力预先组合好的工作台。Deep Agents 不是重新发明 tool calling loop，而是在已有 Agent 循环之上内置任务规划、虚拟文件系统、context management、subagents、long-term memory、human-in-the-loop、filesystem permissions、code execution 和 streaming 等能力，让开发者更快构建能处理长任务、多步骤任务和真实环境动作的 Agent。

本章的目标是建立整体地图：Deep Agents 解决什么问题，它与 LangChain、LangGraph 的关系是什么，`create_deep_agent` 的最小使用路径是什么，以及它内置的四大能力组如何协作。

## 1.1 本章要解决的问题

普通 Agent 通常从一个模型、若干 tools 和一段 system prompt 开始。这适合简单任务，但面对真实复杂任务时很快会遇到瓶颈。

例如，一个研究型或编码型 Agent 可能需要：

- 读取和写入多个文件；
- 搜索大量文档；
- 维护任务清单；
- 把长运行过程中的上下文压缩和卸载；
- 让子 Agent 并行处理独立子任务；
- 在关键文件修改前暂停等待人工批准；
- 跨会话保留项目偏好和长期记忆；
- 在安全边界内执行代码或 shell 命令；
- 用 streaming 向前端持续汇报状态。

如果从 LangChain 和 LangGraph 原始构件开始手动搭建，这些能力都能实现，但需要大量工程胶水。Deep Agents 的定位就是把这些常见能力做成默认 harness，让开发者从一个更完整的起点开始。

## 1.2 Deep Agents 的定位：不是框架底座，而是 Harness

Deep Agents 是一个独立库，构建在 LangChain 和 LangGraph 之上。官方文档强调，它使用的仍然是与其他 Agent 框架相同的核心 tool calling loop，只是内置了让 Agent 更适合真实任务的能力。

可以把三者关系理解为：

| 层级 | 角色 | 主要提供什么 |
| --- | --- | --- |
| LangChain | Agent 基础构件 | 模型、tools、messages、middleware、runtime、structured output |
| LangGraph | 执行运行时 | 持久化、streaming、interrupts、subgraphs、durable execution |
| Deep Agents | Agent harness | 文件系统、skills、memory、subagents、planning、permissions、context management |

因此，如果你要从零设计一个非常特殊的流程，可以直接用 LangGraph；如果你要构建普通 tool-calling Agent，可以用 LangChain 的 `create_agent`；如果你要快速得到一个带文件系统、子任务委托、长期上下文和人工控制的复杂 Agent 起点，Deep Agents 更合适。

## 1.3 最小可用路径：create_deep_agent

Deep Agents 的入口是 `create_deep_agent`。官方 quickstart 展示了多个模型提供商，包括 Google、OpenAI、Anthropic、OpenRouter、Fireworks、Baseten 和 Ollama。无论选择哪个 provider，结构都相似：安装 `deepagents` 和对应 provider 包，定义 tools，然后创建 agent。

简化后的结构如下：

```python
from deepagents import create_deep_agent

def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

agent = create_deep_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
    system_prompt="You are a helpful assistant",
)

agent.invoke({
    "messages": [{"role": "user", "content": "what is the weather in sf"}]
})
```

这段代码看起来和普通 LangChain agent 很像。差别在于，Deep Agents 的默认 harness 会额外提供文件系统、任务规划、subagent、context management 等能力。换句话说，`tools=[get_weather]` 只是你额外传入的业务工具；Deep Agents 自身还带有一组为了复杂任务准备的基础能力。

## 1.4 Core capabilities：四类内置能力

官方文档把 Deep Agents 的核心能力分成四类：

| 能力组 | 解决的问题 |
| --- | --- |
| Execution environment | Agent 在哪里行动，能调用什么工具，如何读写文件和执行代码 |
| Context management | Agent 如何加载知识、管理长上下文、跨会话保留信息 |
| Delegation | Agent 如何规划任务、创建子 Agent 并行处理复杂工作 |
| Steering | 人类如何在关键点控制 Agent，如何设置权限边界 |

这四类能力对应复杂 Agent 的四个基本问题：

1. 能不能行动；
2. 知不知道该用什么信息；
3. 能不能把大任务拆开；
4. 能不能被安全控制。

Deep Agents 的价值就在于，它把这些能力默认组合进 harness，而不是让开发者每次从 middleware、state、store、subgraph 和 tool wrapping 开始拼装。

## 1.5 Execution Environment：Agent 的行动空间

Execution environment 是 Agent 真正采取行动的地方。官方文档把它拆成四层：

| 层级 | 作用 |
| --- | --- |
| Tools | 自定义函数、API、数据库、LangChain tools 或 MCP tools |
| Virtual filesystem | 可插拔后端支持的文件读写工具 |
| Filesystem permissions | 声明式控制哪些路径可以读写 |
| Code execution | 沙箱 shell 执行或轻量 JavaScript interpreter |

这说明 Deep Agents 不是只会聊天。它默认假设复杂 Agent 需要在某个环境中工作：读文件、写文件、搜索文件、执行命令、调用工具、与外部系统交互。

### 1.5.1 Tools 与 MCP

Deep Agents 可以通过 `tools=` 参数接收自定义函数、LangChain tools，也可以接入 MCP server 提供的 tools。MCP 的意义在于把数据库、API、文件系统等能力通过统一协议暴露给 Agent。

这让 Deep Agents 的工具体系具有两种入口：

- 直接在 Python 中传入业务函数；
- 通过 MCP 接入独立工具服务。

对于简单工具，直接函数足够；对于需要跨客户端复用、独立部署、权限控制或多语言服务的能力，MCP 更适合。

### 1.5.2 Virtual filesystem：文件作为上下文管理层

Deep Agents 提供可配置的虚拟文件系统，后端可以是 in-memory state、本地磁盘、LangGraph store、composite routing，或自定义 backend。

内置文件工具包括：

| 工具 | 作用 |
| --- | --- |
| `ls` | 列出目录和文件 metadata |
| `read_file` | 读取文件内容，支持 line numbers、offset/limit 和多模态内容块 |
| `write_file` | 创建新文件 |
| `edit_file` | 执行精确字符串替换 |
| `glob` | 按 pattern 查找文件 |
| `grep` | 搜索文件内容 |
| `execute` | 在 sandbox backend 中执行 shell 命令 |

文件系统不只是给 Agent “存文件”。在 Deep Agents 中，它还支撑 skills、memory、code execution 和 context management。对于长任务，文件系统可以承载中间结果、计划、草稿、报告、缓存和长期上下文。

### 1.5.3 Filesystem permissions：声明式访问控制

Deep Agents 支持通过 `permissions=` 设置文件读写权限。规则包含三个核心字段：

| 字段 | 含义 |
| --- | --- |
| `operations` | `"read"`、`"write"` 或两者 |
| `paths` | 文件或目录 glob patterns |
| `mode` | `"allow"` 或 `"deny"` |

规则按顺序执行，first-match-wins。如果没有规则匹配，默认允许。这种模式适合限制 Agent 只能访问工作区目录、保护 `.env` 和 credentials，也能给 subagents 设置比父 Agent 更窄的权限。

需要注意，文档明确说明这些 permissions 不适用于 sandbox backends 中通过 `execute` 进行的任意命令执行。也就是说，文件工具权限和 shell 执行权限不是同一个安全层。需要更严格控制时，应使用 sandbox 的策略和隔离机制。

### 1.5.4 Code execution：沙箱与 interpreter

Deep Agents 支持两种代码执行方式。

| 方式 | 能力 | 适合场景 |
| --- | --- | --- |
| Sandbox backend | 通过 `execute` 运行 shell 命令 | 安装依赖、运行测试、调用 CLI、操作 OS 文件系统 |
| Interpreter | 通过 `eval` 在 QuickJS runtime 中运行 JavaScript | 循环、批处理、确定性数据转换、程序化工具调用 |

Sandbox 更强，但风险也更高，需要隔离和权限控制。Interpreter 更轻量，不提供 shell、包安装、文件系统或网络访问，适合执行局部计算和可控逻辑。

### 1.5.5 Streaming：持续观察运行过程

Deep Agents 使用 typed event streams 暴露 agent runs，包括 messages、tool calls、values、output，以及 delegated tasks。它还增加了 `stream.subagents`，让每个被委托的子任务都有独立的 message、tool-call 和 nested subagent stream。

这对复杂任务非常重要。长任务不能只等最后结果，用户和开发者都需要知道当前执行到哪一步、哪个子 Agent 在工作、是否调用了工具、是否卡住。

## 1.6 Context Management：让 Agent 在长任务中保持清醒

复杂 Agent 的核心难题之一是上下文管理。Deep Agents 把 context management 分成四层：

| 层级 | 作用 |
| --- | --- |
| Skills | 按需加载领域知识和工作流说明 |
| Memory | 从 `AGENTS.md` 加载长期偏好和项目约定 |
| Summarization and context offloading | 压缩对话历史和大型中间结果 |
| Prompt caching | 缓存重复的静态 prompt sections，降低延迟和成本 |

### 1.6.1 Skills：按需加载能力

Skills 遵循 Agent Skills 标准，每个 skill 目录包含 `SKILL.md`，也可以带 scripts、templates、reference docs 和其他资源。

Deep Agents 使用 progressive disclosure：启动时只读取 `SKILL.md` frontmatter，在任务需要时才读取完整 skill 内容。这与前面 LangChain Skills 章节的思想一致：先让 Agent 知道有哪些能力，再按需加载细节，避免启动上下文过大。

### 1.6.2 Memory：总是加载的长期上下文

Memory 使用 `AGENTS.md` 文件，并通过 `memory` 参数传给 agent。与 skills 不同，memory 总是加载。它适合保存 coding style、preferences、conventions、project guidelines 等长期上下文。

这与本项目刚新增的 `Agent.md` / `Ccaude.md` 约定有相似思想：对于必须始终遵守的协作规范，应作为 memory 或固定项目说明加载；对于按需能力，则更适合作为 skill。

### 1.6.3 Summarization 与 context offloading

Deep Agents 内置上下文压缩和卸载机制，帮助 Agent 处理超过单个上下文窗口的长任务。

官方文档把这个 flow 拆成四部分：

| 部分 | 含义 |
| --- | --- |
| Input context | system prompt、memory、skills、tool prompts |
| Compression | 压缩对话历史和大型中间结果 |
| Isolation | 用 subagents 隔离重型子任务，只返回最终结果 |
| Long-term memory | 通过虚拟文件系统跨 threads 持久保存信息 |

这里的关键是：Deep Agents 不只是“扩大上下文”，而是通过压缩、隔离、卸载和持久化，让 Agent 长时间工作时仍然保留关键知识。

### 1.6.4 Prompt caching

对于 Anthropic 和 Amazon Bedrock 模型，`create_deep_agent` 会自动对静态 system prompt sections 使用 prompt caching，包括基础 agent instructions、memory 和 skill content。这样可以减少重复处理相同 tokens，降低长任务的延迟和成本。

这是一种 harness 层优化。开发者不需要为 Anthropic 或 Bedrock 模型额外配置即可受益；其他 provider 则需要查看相应的缓存 middleware。

## 1.7 Delegation：任务规划与子 Agent

Deep Agents 的 delegation 能力包含两层：task planning 和 subagents。

### 1.7.1 Task planning：write_todos

Deep Agents 内置 `write_todos` 工具，让 Agent 在执行过程中维护结构化任务列表。任务支持 `'pending'`、`'in_progress'`、`'completed'` 等状态，并持久保存在 agent state 中。

这看似简单，但对长任务很有价值。复杂任务如果没有显式计划，模型容易遗忘目标、重复工作或跳过步骤。`write_todos` 给 Agent 一个轻量规划层，让执行过程更可见、更可控。

### 1.7.2 Subagents：隔离上下文中的子任务执行者

Deep Agents 内置 `task` 工具，主 Agent 可以用它创建 ephemeral subagents。Subagent 适合处理隔离的、长运行的、多步骤的、可并行的子任务。

官方文档列出 subagent 执行的几个特征：

| 特征 | 含义 |
| --- | --- |
| Fresh context | 每次调用创建一个拥有独立上下文的新 Agent 实例 |
| Autonomous execution | 子 Agent 独立运行直到完成 |
| Single handoff | 子 Agent 只把一个最终报告返回给主 Agent |
| Configurable strategy | 可使用默认 general-purpose subagent，也可定义自定义 subagents |
| Stateless messaging | 子 Agent stateless，不能多次向主 Agent 发送消息 |
| Context efficiency | 重型子任务留在隔离上下文中，只压缩返回结果 |

这与 LangChain Subagents 章节的思想一致，但 Deep Agents 把这套能力做成内置 harness 工具。主 Agent 不需要自己手写每个 subagent wrapper 才能获得任务委托能力。

如果不想暴露 `task` 工具，文档建议通过 harness profile 禁用自动添加的 subagent，而不是直接移除 `SubAgentMiddleware`。这说明 Deep Agents 的默认 middleware stack 有固定结构，不能随意拆除底层 scaffold。

## 1.8 Steering：人类控制与运行时安全

Steering 负责让人类在运行时控制 Agent 行为，并设置文件系统权限边界。总览页重点讲 human-in-the-loop。

Deep Agents 集成 LangGraph interrupts，可以在敏感工具调用前暂停等待审批。通过 `create_deep_agent` 的 `interrupt_on` 参数启用。例如：

```python
agent = create_deep_agent(
    model="anthropic:claude-sonnet-4-6",
    tools=[...],
    interrupt_on={"edit_file": True},
)
```

这个配置表示每次 `edit_file` 执行前都暂停，允许人类批准、添加指导或修改工具输入。

这对 destructive operations、昂贵 API 调用和交互式调试都很重要。Deep Agents 的文件系统、代码执行和外部工具能力越强，human-in-the-loop 和 permissions 越不能省略。

## 1.9 Deep Agents 适合什么场景

Deep Agents 适合从一开始就需要复杂 harness 的任务。

| 场景 | 为什么适合 |
| --- | --- |
| 编码 Agent | 需要读写文件、执行测试、维护任务计划、使用 sandboxes |
| 研究 Agent | 需要长上下文、检索资料、并行子任务、汇总报告 |
| 企业知识工作流 | 需要 memory、skills、MCP tools、权限和审计 |
| 多步骤自动化 | 需要 planning、文件中间产物、human approval |
| 长运行任务 | 需要 summarization、context offloading、streaming 和 durable execution |

如果只是一个简单的聊天助手或少量工具调用，LangChain `create_agent` 可能更轻。如果流程需要完全自定义控制，LangGraph workflow 可能更直接。Deep Agents 的优势在于，它提供了一组默认组合好的复杂 Agent 能力。

## 1.10 常见误解

第一个误解是把 Deep Agents 当成另一个完全独立框架。它实际上构建在 LangChain 和 LangGraph 之上，继承了它们的模型、工具、runtime 和 durable execution 能力。

第二个误解是认为 Deep Agents 自动让 Agent 变“聪明”。它提供的是 harness：文件系统、memory、skills、subagents、permissions、HITL 等。最终质量仍然依赖工具设计、prompt、权限、测试、evals 和观测。

第三个误解是认为默认文件系统和执行工具一定都应该暴露。对于高风险场景，应通过 harness profile、permissions、sandbox 和 interrupts 控制工具面。

第四个误解是把 skills 和 memory 混为一谈。Skills 是按需加载；memory 总是加载。前者适合任务能力，后者适合长期约定。

## 1.11 实现检查表

使用 Deep Agents 前，可以按下面顺序检查。

| 检查项 | 推荐判断 |
| --- | --- |
| 是否真的需要 harness | 简单 Agent 用 LangChain，复杂长任务再考虑 Deep Agents |
| 模型 provider 是否明确 | 安装对应 `langchain-*` provider 包 |
| 自定义 tools 是否清晰 | 工具签名、docstring 和权限边界要明确 |
| 是否需要 MCP | 跨服务、跨客户端复用工具时优先考虑 MCP |
| 文件系统后端是什么 | in-memory、local disk、store、sandbox 或自定义 backend |
| 权限是否配置 | 保护 `.env`、credentials 和非工作区路径 |
| 是否允许代码执行 | shell 执行需要 sandbox 和审计 |
| skills 与 memory 如何分工 | 按需能力放 skills，长期约定放 memory |
| 是否需要 subagents | 大任务、并行任务、隔离上下文时启用 |
| 是否需要 HITL | 文件修改、外部写操作、昂贵 API 调用前应中断 |
| 是否开启 observability | 用 LangSmith trace 调试和评估复杂行为 |

Deep Agents 的能力多，意味着默认设计也更需要治理。真正的工程质量来自能力边界清楚，而不是把所有内置工具无差别交给模型。

## 本章小结

Deep Agents 是构建在 LangChain 与 LangGraph 之上的 agent harness。它保留普通 tool calling loop，同时内置执行环境、上下文管理、任务委托和人类控制等能力，让开发者更快构建能处理复杂、多步骤、长运行任务的 Agent。

本章最重要的判断有三点。第一，Deep Agents 适合需要文件系统、skills、memory、subagents、context offloading、permissions、code execution 和 HITL 的复杂任务；简单 Agent 不一定需要它。第二，Deep Agents 与 LangChain/LangGraph 是上下层关系：LangChain 提供构件，LangGraph 提供运行时，Deep Agents 提供默认 harness。第三，强能力必须配合强治理：文件权限、sandbox、interrupts、skills/memory 分工、observability 和测试都应在设计阶段考虑。

读完这一章后，读者应该能理解 Deep Agents 的整体定位，并知道后续学习应围绕四条主线展开：Execution environment、Context management、Delegation 和 Steering。

## 参考资料

- Deep Agents Docs: Overview  
  https://docs.langchain.com/oss/python/deepagents/overview
- Deep Agents Docs: Quickstart  
  https://docs.langchain.com/oss/python/deepagents/quickstart
- Deep Agents Docs: Customization  
  https://docs.langchain.com/oss/python/deepagents/customization
- Deep Agents Docs: Going to production  
  https://docs.langchain.com/oss/python/deepagents/production
- LangChain Docs: Agents  
  https://docs.langchain.com/oss/python/langchain/agents
- LangGraph Docs: Overview  
  https://docs.langchain.com/oss/python/langgraph/overview
