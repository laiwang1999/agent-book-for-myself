# 第 7 章 Tools：Deep Agent 的行动接口

## 导读

这一章对应 Deep Agents 官方文档中的 Tools 页面。模型负责理解、规划和生成决策，但 Agent 真正影响外部世界，靠的是 tools。没有 tools，Agent 只是一个会说话的模型；有了 tools，它才能搜索网页、访问数据库、调用业务 API、读写文件、运行命令，或把任务委派给 subagent。

Deep Agents 的工具体系由三层组成：用户传入的 custom tools、从 MCP server 加载的 MCP tools，以及 harness 自带的 built-in tools。三者共同决定了 Agent 能做什么、怎么做、在哪里做，以及哪些动作需要受权限和执行环境约束。

本章会把官方页面重组为一个工具层设计章节：先解释 tools 在 Deep Agent 中的位置，再说明自定义工具、MCP 工具、内置 harness 工具和 multimodal tool outputs，最后给出工程设计建议。

## 7.1 本章要解决的问题

在普通 LLM 应用中，工具调用可能只是“让模型查一下天气”这样的附加能力。在 Deep Agent 中，tools 是系统边界的一部分。每一个 tool 都代表 Agent 可以触达的外部能力：

- 一个搜索工具意味着 Agent 可以获取实时信息；
- 一个数据库工具意味着 Agent 可以读取或修改业务数据；
- 一个文件工具意味着 Agent 可以持久化中间结果；
- 一个 shell 工具意味着 Agent 可以执行代码和命令；
- 一个 subagent 工具意味着 Agent 可以把任务分派给另一个执行单元；
- 一个 MCP 工具意味着 Agent 可以接入外部服务生态。

因此，工具设计不是简单地“把函数传进去”。它需要同时考虑 schema、权限、错误处理、返回值格式、上下文压缩、安全边界和可观测性。

## 7.2 `tools=`：Deep Agent 接收外部能力的入口

Deep Agents 通过 `create_deep_agent(..., tools=...)` 接收工具。你可以把自定义函数、LangChain tools、MCP server 暴露的工具都放进这个参数中：

```python
from deepagents import create_deep_agent

agent = create_deep_agent(
    model="anthropic:claude-sonnet-4-6",
    tools=[search, fetch_url, run_query],
)
```

这段代码看起来简单，但它表达了一个重要架构事实：Deep Agent 的基础 harness 已经内置了规划、文件管理和 subagent spawning 等能力；`tools=` 传入的是业务或外部系统能力。

可以把 Deep Agent 的工具层理解为两部分：

| 工具来源 | 作用 |
| --- | --- |
| 用户传入的 tools | 接入业务函数、API、数据库、搜索、内部服务 |
| harness 内置 tools | 支撑 Deep Agent 自身的文件、任务、命令和 todo 管理能力 |

这样的拆分很关键。应用开发者不需要自己实现所有 agent 基础能力，但需要负责把业务系统以可控、可描述、可审计的方式暴露给 Agent。

## 7.3 Custom tools：普通函数也可以成为工具

Deep Agents 可以直接接收任意 callable，包括普通 Python 函数、LangChain `@tool` 装饰过的函数，以及 tool dict。多数情况下，Deep Agents 会从函数签名和 docstring 推断 tool schema，因此不需要单独手写 schema。

官方示例中的搜索工具可以简化理解为：

```python
import os
from typing import Literal

from deepagents import create_deep_agent
from tavily import TavilyClient

tavily_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

def internet_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = False,
):
    """Run a web search"""
    return tavily_client.search(
        query,
        max_results=max_results,
        include_raw_content=include_raw_content,
        topic=topic,
    )

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    tools=[internet_search],
)
```

这段代码展示了 custom tool 的三个核心信息来源：

| 来源 | Agent 如何使用 |
| --- | --- |
| 函数名 `internet_search` | 判断工具的大致用途 |
| 参数类型和默认值 | 生成 tool schema，让模型知道如何填参 |
| docstring | 告诉模型何时应该使用这个工具 |

在工程上，函数签名和 docstring 不只是给人看的注释。它们会变成模型理解工具的主要依据。一个模糊的工具名或 docstring，会直接降低 tool calling 的可靠性。

## 7.4 Tool schema：把能力描述成模型能调用的形状

Tool schema 的目标是让模型清楚知道：这个工具叫什么、何时使用、需要哪些输入、每个输入有什么约束、返回值大概是什么。

写 custom tool 时，应尽量做到：

- 工具名具体，避免 `run`、`call_api`、`process` 这类泛名；
- 参数名表达业务含义，而不是 `x`、`data`、`payload`；
- 使用类型标注限制输入形状；
- 对枚举值使用 `Literal` 或明确 schema；
- docstring 说明工具用途，而不是重复函数名；
- 返回值结构稳定，避免同一工具有时返回字符串、有时返回复杂对象。

例如，`topic: Literal["general", "news", "finance"]` 会告诉模型 topic 只能在这三个值中选择。相比自由字符串，这种设计能显著降低错误参数。

需要记住，模型不是 Python 调用者。它不会通过 IDE 读完整源码，也不会理解隐藏约定。它主要依赖 schema 和上下文来决定如何调用工具。

## 7.5 MCP tools：用标准协议接入外部服务生态

Deep Agents 支持 Model Context Protocol，也就是 MCP。MCP 是一个开放协议，用标准接口把 Agent 连接到外部服务，例如数据库、API、文件系统、浏览器或内部工具平台。

使用 MCP 的好处是，应用不必为每个外部服务写一套专用 integration。只要外部系统以 MCP server 的形式暴露工具，Deep Agent 就可以加载这些工具并传给 `create_deep_agent`。

官方示例使用 `langchain-mcp-adapters`：

```bash
pip install langchain-mcp-adapters
```

然后通过 `MultiServerMCPClient` 连接 MCP server：

```python
import asyncio

from deepagents import create_deep_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

async def main():
    client = MultiServerMCPClient(
        {
            "my_server": {
                "transport": "http",
                "url": "http://localhost:8000/mcp",
            }
        }
    )
    tools = await client.get_tools()

    agent = create_deep_agent(
        model="openai:gpt-5.5",
        tools=tools,
    )

    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "Use the MCP server to help me."}]},
        config={"configurable": {"thread_id": "1"}},
    )

asyncio.run(main())
```

这个例子体现了 MCP 的基本路径：连接 server，获取 tools，把 tools 交给 Agent。对于 Deep Agent 来说，MCP tool 与普通 tool 的使用方式接近；区别在于工具实现运行在外部 MCP server 中。

## 7.6 MCP 的工程价值：少写集成，多管边界

MCP 的价值不只是“可以接更多工具”。它更重要的作用是把工具生态标准化。

| 传统集成方式 | MCP 集成方式 |
| --- | --- |
| 每个服务都写一套 SDK 包装 | 服务通过 MCP 暴露标准工具 |
| Agent 应用直接持有大量 integration 代码 | Agent 应用连接 MCP server |
| 工具权限、会话、认证各自实现 | 可以在 MCP 层统一处理部分连接逻辑 |
| 更难复用 | 同一个 MCP server 可被多个 Agent 使用 |

但 MCP 也不会自动解决所有问题。生产系统仍然要考虑：

- MCP server 的认证方式；
- 是否允许加载全部工具，还是需要 tool filtering；
- MCP 会话是否需要 stateful session；
- 工具返回值是否过大，是否需要压缩；
- 工具错误是否对模型可恢复；
- 外部服务权限是否与用户身份绑定。

因此，MCP 更像一个工具接入标准，而不是安全和治理的完整替代品。

## 7.7 Built-in harness tools：Deep Agent 自带的基础工具箱

除了开发者传入的工具，每个 Deep Agent 还会带有一组 built-in harness tools。这些工具支撑 Deep Agent 自身的工作方式。

| Tool | 作用 |
| --- | --- |
| `ls` | 列出目录中的文件 |
| `read_file` | 读取文件内容，支持分页和 multimodal 内容 |
| `write_file` | 创建新文件 |
| `edit_file` | 对文件执行精确字符串替换 |
| `glob` | 按 glob pattern 查找文件 |
| `grep` | 搜索文件内容 |
| `execute` | 在 sandbox backend 中运行 shell 命令 |
| `task` | 启动 subagent 处理委派任务 |
| `write_todos` | 管理结构化 todo list |

这些工具说明 Deep Agent 不只是一个 tool-calling wrapper。它默认具有文件工作区、任务拆解和执行循环。因此，它更适合长任务、研究任务、代码任务和多步骤工作流。

不过，内置工具也带来安全边界。`read_file`、`write_file`、`edit_file` 和 `execute` 都可能改变或暴露执行环境中的内容。生产系统必须结合 permissions、sandbox 和 backend 配置，限制这些工具能访问什么。

## 7.8 文件工具：让 Agent 拥有工作记忆

文件工具在 Deep Agent 中非常重要。普通聊天模型只能依赖上下文窗口，而 Deep Agent 可以把中间计划、检索结果、草稿、数据文件和最终产物写入文件系统。

这带来几个好处：

- 长任务可以把中间状态落盘，不必全部塞进 prompt；
- Agent 可以逐步修改草稿，而不是一次性生成完整结果；
- subagent 可以通过文件交换结果；
- 前端或调用方可以下载最终产物；
- memory 和 skills 可以以文件形式被加载和更新。

但文件工具的风险也同样明显。Agent 可能写错路径、覆盖文件、读取不该读取的内容，或者把敏感数据写进长期存储。因此，文件工具应与 backend scope、permissions 和文件命名规则一起设计。

## 7.9 `execute`：命令执行必须绑定 sandbox

`execute` 是内置 harness tool 中风险最高的一类。它让 Agent 能运行 shell 命令，因此可以安装依赖、运行脚本、执行测试、处理文件，甚至访问网络。

官方文档明确标注 `execute` 适用于 sandbox backends。这个限制很重要：生产环境中不应让 Agent 直接在 host 上执行命令。命令执行应该发生在隔离 sandbox 中，并通过权限、资源限制、TTL 和网络策略控制风险。

设计 `execute` 能力时，应重点考虑：

- 是否允许网络访问；
- 是否限制执行时长；
- 是否限制 CPU、内存和磁盘；
- 是否允许安装包；
- 是否允许访问用户上传文件；
- 命令输出是否可能包含 secret；
- 失败后是否允许 Agent 自动重试。

换句话说，`execute` 不是普通工具，而是执行环境能力。它应该跟 sandbox lifecycle 和 secrets 管理一起设计。

## 7.10 `task` 与 `write_todos`：从工具调用到任务管理

Deep Agent 的 built-in tools 中有两个容易被忽略：`task` 和 `write_todos`。

`task` 用于启动 subagent，让主 Agent 把某个子任务委派出去。它适合处理相对独立的调查、检索、代码分析或文件修改。主 Agent 通过 task tool 获得 subagent 的结果，再把结果整合回主任务。

`write_todos` 用于管理结构化 todo list。长任务中，Agent 需要显式记录当前计划、已完成项、待处理项和阻塞项。todo list 不只是展示给用户看的进度，也能帮助 Agent 保持任务控制，减少在复杂流程中迷路。

这两个工具说明 Deep Agent 的“工具”不全是外部 API。工具也可以是 harness 内部的认知支撑：帮助 Agent 分解任务、保持状态、协调子任务。

## 7.11 Multimodal tool outputs：工具返回值不只可以是文本

Custom tools 可以返回纯文本，也可以返回 standard content blocks。标准内容块可以包含 text、image、audio、video 和 files，前提是所选模型支持 multimodal tool results。

内置 `read_file` 也可以在读取非文本文件时返回 multimodal blocks。对于需要处理图片、音频、视频或文件产物的 Agent，这很重要。

工具返回值有两种常见形式：

| 返回形式 | 适合场景 |
| --- | --- |
| 字符串 | 文本搜索结果、数据库摘要、简单 API 响应 |
| content blocks 列表 | 图文混合结果、文件对象、多媒体分析、交错内容 |

Multimodal output 的工程重点是上下文压缩。图片、视频、音频和文件可能很大，不应不加控制地塞进模型上下文。工具应返回必要信息，必要时配合文件引用、摘要、分页或 selective loading。

## 7.12 工具设计的安全边界

工具越多，Agent 能力越强，风险也越大。生产系统应为工具设计明确边界：

| 风险 | 设计措施 |
| --- | --- |
| 模型调用错误工具 | 工具名和 docstring 明确，schema 约束输入 |
| 参数错误 | 使用类型标注、枚举和验证逻辑 |
| 访问越权数据 | 在工具内部检查 user context 和授权 |
| 输出过大 | 分页、摘要、限制返回字段 |
| 工具失败不可恢复 | 返回可解释错误，让模型能调整下一步 |
| 破坏性操作 | 使用 human-in-the-loop 或显式 confirmation |
| 命令执行风险 | 只在 sandbox 中执行，并限制资源和网络 |
| secret 泄漏 | 不把密钥作为工具返回值或命令输出暴露 |

工具本身不能完全信任模型。模型会尝试调用工具，但工具实现必须是最后一道边界。尤其是数据库、支付、删除、发布、发消息等工具，都应在服务端做权限校验和幂等控制。

## 7.13 工具层的可观测性

Deep Agent 的问题排查通常离不开工具调用日志。一个失败的 Agent run，可能不是模型本身差，而是工具 schema 误导、参数验证失败、外部服务超时、返回值太长，或者模型拿不到足够上下文。

因此，工具层应尽量记录：

- 工具名称；
- 调用参数的安全摘要；
- 调用耗时；
- 返回结果大小；
- 成功或失败状态；
- 错误类型；
- 与 `thread_id`、`run_id`、`user_id` 的关联。

这些数据既服务于 debugging，也服务于后续 eval。只有知道 Agent 实际用了哪些工具、在哪一步失败，团队才能改进 schema、prompt、middleware 或外部服务。

## 7.14 推荐落地流程

为 Deep Agent 设计工具层时，可以按下面顺序推进：

1. 先列出 Agent 必须完成的业务动作，而不是先写函数。
2. 将每个动作拆成单一职责工具，避免一个工具做太多事。
3. 用清晰函数名、类型标注和 docstring 让模型理解工具。
4. 对高风险参数使用枚举、结构化 schema 或服务端校验。
5. 为外部系统优先评估是否已有 MCP server 可复用。
6. 对文件、命令和 sandbox 类工具设置权限边界。
7. 对破坏性工具加入 human-in-the-loop。
8. 控制工具返回值大小，必要时返回摘要和文件引用。
9. 记录工具调用日志，并与 trace、run history 关联。
10. 用真实任务 eval 检查模型是否能正确选择工具。

这套流程的目标不是让 Agent 拥有尽可能多的工具，而是让它拥有足够清晰、可控、可评估的行动接口。

## 本章小结

Tools 是 Deep Agent 从语言模型走向行动系统的关键层。Deep Agents 既支持普通 Python callable 和 LangChain tools，也支持从 MCP server 加载工具，同时还内置了文件、命令、subagent 和 todo 管理工具。

本章最重要的结论是：工具不是函数列表，而是 Agent 的能力边界。工具名、schema、docstring、返回值、权限、sandbox、错误处理和日志，都会直接影响 Agent 的可靠性和安全性。一个生产级 Deep Agent 的工具层，必须既让模型容易调用，也让系统能够约束、审计和恢复。

## 参考资料

- [Tools](https://docs.langchain.com/oss/python/deepagents/tools)
- [LangChain Tools](https://docs.langchain.com/oss/python/langchain/tools)
- [MCP with LangChain](https://docs.langchain.com/oss/python/langchain/mcp)
- [Context engineering in Deep Agents](https://docs.langchain.com/oss/python/deepagents/context-engineering)
- [Deep Agents Sandboxes](https://docs.langchain.com/oss/python/deepagents/sandboxes)
- [Deep Agents Permissions](https://docs.langchain.com/oss/python/deepagents/permissions)
- [Multimodality](https://docs.langchain.com/oss/python/deepagents/multimodality)
