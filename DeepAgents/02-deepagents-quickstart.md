# 第 2 章 Quickstart：构建第一个 Deep Agent

## 导读

这一章对应 Deep Agents 官方文档中的 Quickstart 页面。上一章已经建立了 Deep Agents 的整体地图：它是构建在 LangChain 和 LangGraph 之上的 agent harness，内置 planning、virtual filesystem、subagents、context management、streaming、HITL 和权限控制等能力。本章把这些概念落到一个最小可运行示例：构建一个 research agent。

官方 quickstart 的任务很明确：用 Tavily 作为搜索 provider，给 Deep Agent 一个 `internet_search` 工具，再通过 `create_deep_agent` 创建一个擅长研究和写报告的 Agent。这个 Agent 会自动使用内置 `write_todos` 做任务规划，用搜索工具收集信息，用文件系统工具卸载大块上下文，在需要时创建 subagents，并最终合成报告。

本章不会只罗列命令，而是解释每一步为什么存在：依赖安装解决什么问题，API key 属于哪一层，工具签名如何影响模型调用，system prompt 如何约束研究行为，LangSmith tracing 为什么应该从第一天就开启。

## 2.1 本章要解决的问题

Deep Agents 的 overview 讲的是能力地图，但真正上手时，开发者最先遇到的是五个具体问题：

1. 需要安装哪些包？
2. 模型 provider 和搜索 provider 的 API key 怎么配置？
3. 自定义工具应该怎样写，才能让模型正确调用？
4. `create_deep_agent` 的最小参数是什么？
5. 如何观察 Agent 是否真的在规划、搜索、写文件和委托子任务？

Quickstart 的价值就在于把这些问题串成一条可运行路径。完成本章后，读者应该能创建一个最小 research agent，并理解它背后的运行机制，而不是只复制一段代码。

## 2.2 前置条件：模型必须支持 Tool Calling

Deep Agents 需要一个支持 tool calling 的 chat model。原因很直接：Deep Agent 的很多能力都通过工具暴露给模型，包括你自定义的 `internet_search`，以及内置的 `write_todos`、文件系统工具和 `task` 子 Agent 委托工具。

如果模型不支持 tool calling，Deep Agent 就无法可靠地把“搜索网页”“写入文件”“创建子任务”这些动作表达成结构化工具调用。

官方文档列出多个 provider：Google、OpenAI、Anthropic、OpenRouter、Fireworks、Baseten、Ollama，以及其他 LangChain chat model。选择模型时，应确认三点：

| 检查项 | 说明 |
| --- | --- |
| 是否支持 tool calling | Deep Agents 的基本前提 |
| 是否有对应 LangChain provider 包 | 例如 `langchain-openai`、`langchain-google-genai` |
| 是否适合长任务 | 研究和写报告通常需要较好的推理、上下文和工具使用能力 |

本章示例使用 `google_genai:gemini-3.5-flash`，但这不是唯一选择。`create_deep_agent` 接收 `provider:model` 格式的字符串，也可以接收已经初始化好的 model instance。

## 2.3 第一步：安装依赖

官方示例安装两个核心包：

```bash
pip install deepagents tavily-python
```

其中：

| 依赖 | 作用 |
| --- | --- |
| `deepagents` | 提供 `create_deep_agent` 和 Deep Agents harness |
| `tavily-python` | 提供 Tavily 搜索 API 客户端 |

Tavily 只是示例搜索 provider。你也可以替换为 DuckDuckGo、SerpAPI、Brave Search 或公司内部搜索 API。Deep Agents 不绑定 Tavily；它只需要你把搜索能力封装成 tool。

工程上建议在虚拟环境中安装依赖，避免污染全局 Python。生产项目应把依赖写入 `pyproject.toml` 或 `requirements.txt`，不要只依赖手动安装命令。

## 2.4 第二步：配置 API Keys

Quickstart 需要两类 API key：

| Key | 用途 |
| --- | --- |
| 模型 provider API key | 调用 LLM |
| `TAVILY_API_KEY` | 调用 Tavily 搜索 |

官方示例按 provider 展示了不同环境变量。例如：

```bash
export GOOGLE_API_KEY="your-api-key"
export TAVILY_API_KEY="your-tavily-api-key"
```

或：

```bash
export OPENAI_API_KEY="your-api-key"
export TAVILY_API_KEY="your-tavily-api-key"
```

如果使用 Anthropic、OpenRouter、Fireworks、Baseten 或 Ollama，也要设置对应 provider 的 API key。Ollama 如果本地运行，通常需要本地服务已经启动；如果使用云端 hosted inference，则需要配置 Ollama API key。

这些 key 不应该写进源代码。开发环境可以放在 `.env`，生产环境应使用 secrets 管理或部署平台的环境变量配置。

## 2.5 第三步：创建搜索工具

官方示例定义了一个 `internet_search` 工具：

```python
import os
from typing import Literal

from tavily import TavilyClient
from deepagents import create_deep_agent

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
```

这个工具的设计有几个值得注意的地方。

首先，参数是类型化的。`query` 是必填字符串，`max_results` 有默认值，`topic` 用 `Literal` 限制为 `"general"`、`"news"`、`"finance"`，`include_raw_content` 是布尔开关。类型信息会帮助模型生成更可靠的 tool call。

其次，docstring 很短，但表达了工具用途：`Run a web search`。在真实项目中，工具描述应更具体，例如说明何时使用、查询内容边界、是否支持新闻和金融主题、raw content 成本是否更高。

最后，工具内部从环境变量读取 Tavily key。模型不应该知道 API key，key 由运行时环境和工具代码管理。

## 2.6 第四步：创建 Deep Agent

创建 Deep Agent 的核心代码如下：

```python
research_instructions = """You are an expert researcher. Your job is to conduct thorough research and then write a polished report.
You have access to an internet search tool as your primary means of gathering information.

## `internet_search`

Use this to run an internet search for a given query. You can specify the max number of results to return, the topic, and whether raw content should be included.
"""

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    tools=[internet_search],
    system_prompt=research_instructions,
)
```

这段代码包含 Deep Agents 最小结构：

| 参数 | 作用 |
| --- | --- |
| `model` | 指定使用哪个 chat model |
| `tools` | 传入业务工具，示例中是 `internet_search` |
| `system_prompt` | 给 Agent 设定角色、任务和工具使用说明 |

`system_prompt` 在这里非常重要。它把 Agent 定位为 expert researcher，并明确告诉它：主要信息来源是 `internet_search`，最终目标是 polished report。没有这个提示，Agent 可能只做普通问答，而不是认真规划、搜索和写报告。

## 2.7 第五步：开启 LangSmith Tracing

官方 quickstart 建议设置 LangSmith tracing：

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY="your-langsmith-api-key"
```

这一步不是可有可无的装饰。Deep Agents 的执行过程可能包含：

- `write_todos` 规划；
- 多次 `internet_search`；
- 文件系统工具读写；
- subagent 委托；
- LLM 多轮响应；
- 最终报告合成。

如果没有 tracing，你只能看到最终回答，很难知道 Agent 是否真的按预期工作。LangSmith 可以让你查看 planning steps、tool calls、subagent delegation 和 LLM responses。

因此，建议从第一个 demo 就开启 tracing。等系统变复杂后再补 observability，往往会错过最重要的调试线索。

## 2.8 第六步：运行 Agent

运行方式很简单：

```python
result = agent.invoke({
    "messages": [{"role": "user", "content": "What is langgraph?"}]
})

print(result["messages"][-1].content)
```

这里的输入仍然是标准 messages 结构。Deep Agent 会在内部决定是否规划、是否搜索、是否写入文件、是否创建子 Agent，最后把回答放在最后一条 message 中。

这与普通 LangChain agent 的调用方式保持一致。Deep Agents 的复杂性主要隐藏在 harness 内部，而不是要求用户学习一套完全不同的调用 API。

## 2.9 它是如何工作的

官方文档用五步解释了 deep agent 自动执行的过程。

| 步骤 | 内置能力 | 作用 |
| --- | --- | --- |
| 规划 | `write_todos` | 把研究任务拆成可执行步骤 |
| 研究 | `internet_search` | 调用自定义搜索工具收集信息 |
| 上下文管理 | `write_file`、`read_file` | 把大块搜索结果卸载到文件系统 |
| 委托 | subagents | 将复杂子任务交给专门子 Agent |
| 合成 | LLM + 上下文 | 把发现整理成连贯报告 |

这正好体现了上一章 overview 中的四类能力。Quickstart 看似只有一个搜索工具，但 Deep Agent 还会自动使用内置 planning、filesystem、context management 和 subagent capability。

这也是 Deep Agents 与普通 `create_agent` 的重要区别：普通 Agent 通常只拥有你传入的 tools；Deep Agent harness 会额外提供一组为复杂任务准备的默认能力。

## 2.10 工程理解：工具签名决定模型可控性

Quickstart 的 `internet_search` 是一个很好的示例，因为它用参数类型约束了搜索行为。

例如：

```python
topic: Literal["general", "news", "finance"] = "general"
```

这比自由字符串更可控。模型不能随意生成 `"sports"` 或 `"academic"`，只能在允许值中选择。类似地，`max_results` 有默认值，避免模型每次都必须指定。

真实项目中的工具设计建议：

- 参数尽量结构化；
- 高风险参数使用枚举或 schema 限制；
- docstring 说明用途和边界；
- 默认值体现安全和成本控制；
- 不把 API key、用户 ID 等可信上下文交给模型填写。

Deep Agents 提供 harness，但工具质量仍然决定 Agent 行为上限。

## 2.11 工程理解：搜索工具只是例子，不是唯一数据源

Tavily 是 quickstart 的搜索 provider，但 Deep Agent 只依赖工具接口，不依赖 Tavily 本身。

你可以替换为：

- 公司内部文档搜索；
- 数据库查询；
- 搜索引擎 API；
- 向量检索 retriever；
- GitHub / Notion / Slack / Jira API；
- MCP server 暴露的工具。

换句话说，quickstart 的真正模式是：把一个外部知识获取能力封装成 tool，然后让 Deep Agent 在研究任务中使用它。

如果你的项目不允许访问公网搜索，完全可以把 `internet_search` 换成 `search_internal_docs`。Deep Agent 的规划、文件系统和子任务委托仍然可以发挥作用。

## 2.12 Streaming：长任务应该渐进展示

官方 quickstart 最后提到 Deep Agents 内置 streaming。它基于 LangGraph，可以实时观察 agent execution。

对于 research agent，这很重要。研究和写报告不是瞬时任务。用户希望看到：

- Agent 正在规划；
- 正在调用搜索工具；
- 找到了哪些结果；
- 是否创建了 subagent；
- 是否写入或读取了文件；
- 最终报告何时完成。

Streaming 不只是调试功能，也是用户体验功能。尤其当 Agent 会运行几十秒甚至几分钟时，如果前端没有流式反馈，用户会以为系统卡住。

## 2.13 下一步学习路径

官方文档在 Quickstart 结尾给出四个方向：

| 下一步 | 目标 |
| --- | --- |
| Customize your agent | 学习自定义 system prompt、tools 和 subagents |
| Add long-term memory | 让 Agent 跨 conversations 保留记忆 |
| Deploy to production | 使用 Managed Deep Agents 创建和运行生产 Agent |
| Test and evaluate | 使用 LangSmith evaluation 测量 Agent 表现 |

这四个方向也可以理解为 Deep Agents 的工程成熟路线：

1. 先跑通最小 research agent；
2. 再根据业务定制工具、prompt 和 subagents；
3. 加入 memory 和 context management；
4. 用 tracing、evals 和 deployment 把它变成可运营系统。

## 2.14 实现检查表

按 quickstart 构建第一个 Deep Agent 时，可以逐项检查：

| 检查项 | 推荐判断 |
| --- | --- |
| 模型是否支持 tool calling | Deep Agents 必需 |
| 是否安装依赖 | `deepagents` 和搜索 provider 包 |
| API keys 是否配置 | 模型 provider key 和 `TAVILY_API_KEY` |
| 工具签名是否清晰 | 参数类型、默认值、枚举、docstring |
| system prompt 是否具体 | 明确角色、任务目标和工具使用方式 |
| 是否开启 tracing | `LANGSMITH_TRACING=true` |
| 是否能运行 invoke | 输入 messages 后能返回最终消息 |
| 是否观察 trace | 查看是否有 planning、tool call 和 subagent 事件 |
| 是否理解默认能力 | Deep Agent 不只使用自定义工具，也会用内置文件系统和规划工具 |
| 是否规划下一步 | customization、memory、deployment、evals |

Quickstart 的目标不是构建生产系统，而是让你在最短路径内跑通 Deep Agents 的核心工作方式。

## 本章小结

Deep Agents Quickstart 通过一个 research agent 示例展示了最小可用路径：安装 `deepagents` 和搜索 provider，配置模型与 Tavily API key，定义 `internet_search` 工具，用 `create_deep_agent` 创建 Agent，开启 LangSmith tracing，然后调用 `agent.invoke(...)` 运行任务。

本章最重要的判断有三点。第一，Deep Agents 依赖支持 tool calling 的模型，因为内置 planning、filesystem、subagents 和自定义工具都通过工具调用工作。第二，quickstart 中的 Tavily 只是外部知识工具示例，真实项目可以替换为任何搜索、检索、数据库或 MCP 工具。第三，LangSmith tracing 应尽早开启，因为 Deep Agent 的价值体现在执行过程：规划、搜索、文件系统、子任务委托和最终合成。

读完这一章后，读者应该能独立创建一个最小 Deep Agent，并理解它为什么比普通聊天 Agent 更适合研究、报告、编码和长任务自动化。

## 参考资料

- Deep Agents Docs: Quickstart  
  https://docs.langchain.com/oss/python/deepagents/quickstart
- Deep Agents Docs: Overview  
  https://docs.langchain.com/oss/python/deepagents/overview
- Deep Agents Docs: Customization  
  https://docs.langchain.com/oss/python/deepagents/customization
- Deep Agents Docs: Managed Deep Agents  
  https://docs.langchain.com/oss/python/deepagents/deployment
- LangSmith Evaluation  
  https://docs.smith.langchain.com/evaluation
- Tavily  
  https://tavily.com/
