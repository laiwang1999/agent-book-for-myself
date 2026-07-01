# 第 3 章 LangChain Quickstart：从第一个 Agent 到 Research Agent

## 导读

这一章对应 LangChain 官方文档中的 Quickstart 页面。它的目标不是系统讲完 LangChain，而是在几分钟内跑通一个真正能工作的 Agent，并进一步展示一个更接近真实任务的 research agent。

Quickstart 的结构很清晰：先安装依赖和配置 API key，然后用 `create_agent` 创建一个最小 weather agent；接着构建一个能读取文本文件、回答研究问题的 agent；最后通过 LangSmith tracing 观察运行过程。页面还刻意对比了 LangChain agents 和 Deep Agents：前者给你更细粒度控制，后者内置 planning、文件系统工具和 subagents 等能力。

本章会把这个 quickstart 改写成工程化的学习路径：先跑通，再理解组件边界，最后知道什么时候应该从 LangChain agent 升级到 Deep Agents 或下探到 LangGraph。

## 3.1 本章要解决的问题

Quickstart 主要回答六个问题：

| 问题 | 对应步骤 |
| --- | --- |
| 如何准备依赖？ | 安装 `langchain` 和 `deepagents`。 |
| 如何配置模型 provider？ | 设置 OpenAI、Gemini、Anthropic 等 API key。 |
| 如何创建最小 Agent？ | 用 `create_agent` 组合 model、tools、system prompt。 |
| 如何创建更真实的 Research Agent？ | 添加 system prompt、外部数据工具、模型配置、memory。 |
| LangChain agents 和 Deep Agents 有什么不同？ | Deep Agents 内置 planning、filesystem tools、subagents；LangChain agents 更可定制。 |
| 如何调试 Agent？ | 接入 LangSmith tracing，查看模型调用和工具调用。 |

这章不是 API 全量参考，而是一条“从零到第一个可运行 Agent”的路径。

## 3.2 准备依赖：Quickstart 为什么安装 `deepagents`

官方 quickstart 的依赖安装示例是：

```bash
uv init
uv add langchain deepagents
uv sync
```

如果使用 pip，也可以按项目需要安装：

```bash
pip install -U langchain deepagents
```

这里除了 `langchain`，还安装了 `deepagents`。原因是 quickstart 后半部分会同时演示 LangChain agent 和 Deep Agent。两者不是重复工具，而是两种不同层级的 agent 构建方式：

| 包 | 作用 |
| --- | --- |
| `langchain` | 提供 `create_agent`、tools、model interfaces、middleware 等可配置 agent harness。 |
| `deepagents` | 提供更开箱即用的高级 agent，内置常见能力，例如 planning、文件系统工具和 subagents。 |

如果你只想完成最小 LangChain agent，`langchain` 加对应模型 provider package 就够了；如果要复现 quickstart 后半段的对比实验，需要安装 `deepagents`。

## 3.3 配置 API Key：模型 Provider 是可替换的

Quickstart 支持多种模型 provider，例如 OpenAI、Google Gemini、Anthropic、OpenRouter、Fireworks、Baseten、Ollama、Azure、AWS Bedrock 和 HuggingFace。

OpenAI 的环境变量示例：

```bash
export OPENAI_API_KEY="your-api-key"
```

Google Gemini：

```bash
export GOOGLE_API_KEY="your-api-key"
```

Anthropic：

```bash
export ANTHROPIC_API_KEY="your-api-key"
```

Windows PowerShell 中对应写法是：

```powershell
$env:OPENAI_API_KEY="your-api-key"
```

模型 provider 可以替换，但不是完全无成本替换。不同 provider 的模型名、tool calling 支持、structured output、token limit、timeout、rate limit 和错误类型可能不同。Quickstart 的代码示例用统一接口降低切换成本，但工程上仍要确认 provider-specific 文档。

## 3.4 最小 Agent：`create_agent` 的三个核心输入

Quickstart 的第一个例子是一个 weather agent。它包含一个工具函数、一个模型配置和一个 system prompt。

```python
from langchain.agents import create_agent

def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
    system_prompt="You are a helpful assistant",
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]}
)

print(result["messages"][-1].content_blocks)
```

这个例子展示了 `create_agent` 的三个核心输入：

| 输入 | 作用 |
| --- | --- |
| `model` | 决定使用哪个模型。 |
| `tools` | 决定模型可以调用哪些外部能力。 |
| `system_prompt` | 决定 agent 的角色、边界和行为风格。 |

运行时，模型会看到用户问题和可用工具。因为问题询问 San Francisco 的天气，模型应判断需要调用 `get_weather(city="San Francisco")`，再基于工具结果生成最终回答。

## 3.5 工具函数不是普通 Helper

在最小例子中，`get_weather` 看起来只是普通 Python 函数。但一旦把它传入 `tools`，它就成为模型可以调用的外部动作。

这意味着工具函数的这些信息都会变得重要：

- 函数名。
- 参数名。
- 参数类型。
- docstring。
- 返回值结构。
- 错误处理方式。
- 是否有副作用。

模型并不会阅读你的业务代码实现，它主要依靠工具名称、描述和参数 schema 判断什么时候调用工具。因此，工具命名和 docstring 不是装饰，而是 Agent prompt 的一部分。

工程上应避免模糊工具，例如：

```python
def do_stuff(x: str) -> str:
    ...
```

更好的工具应该让模型清楚知道用途：

```python
def get_weather(city: str) -> str:
    """Get current weather for a given city name."""
    ...
```

对于会产生外部副作用的工具，例如发邮件、下单、修改数据库，还应进一步考虑权限、审计、幂等和 human-in-the-loop。

## 3.6 从 Basic Agent 到 Real-world Agent

Quickstart 的第二部分构建一个 research agent，用来回答关于文本文件的问题。这个例子比 weather agent 更真实，因为它引入了六个概念：

1. Detailed system prompts。
2. External data tools。
3. Model configuration。
4. Conversational memory。
5. Deep Agents。
6. Testing your agent。

这一步的关键变化是：Agent 不再只调用一个玩具工具，而是要从外部 URL 读取完整文本，再回答具体问题。任务包含精确计数、定位行号和摘要，这会暴露普通 LLM 和工具能力之间的差异。

这个例子也说明了一个重要原则：Agent 的能力不是模型单独决定的。模型如果没有可靠的文件读取、搜索、计数或代码执行工具，就不应被要求给出精确统计结果。

## 3.7 System Prompt：把角色和约束写清楚

Research agent 的 system prompt 示例：

```python
SYSTEM_PROMPT = """You are a literary data assistant.

## Capabilities

- `fetch_text_from_url`: loads document text from a URL into the conversation.
Do not guess line counts or positions—ground them in tool results from the saved file."""
```

这个 prompt 有两个作用。

第一，它定义角色：literary data assistant。模型知道自己不是随意聊天，而是在做文本数据分析。

第二，它定义约束：不要猜测行数或位置，必须基于工具结果。这对 Agent 很关键。因为 LLM 很容易在看似合理的地方填补答案；而精确计数、行号、索引这类任务需要可验证工具。

好的 system prompt 通常包含：

| 内容 | 作用 |
| --- | --- |
| 角色 | 告诉模型它在什么任务场景中行动。 |
| 可用能力 | 告诉模型可以使用哪些工具。 |
| 禁止行为 | 告诉模型不要猜测、不要越权、不要编造。 |
| 输出要求 | 告诉模型如何组织最终回答。 |
| 失败策略 | 告诉模型无法验证时如何表达限制。 |

## 3.8 用 `@tool` 创建外部数据工具

Quickstart 用 `@tool` 装饰器创建一个 URL 文本读取工具：

```python
import urllib.error
import urllib.request

from langchain.tools import tool

@tool
def fetch_text_from_url(url: str) -> str:
    """Fetch the document from a URL."""
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; quickstart-research/1.0)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
    except urllib.error.URLError as e:
        return f"Fetch failed: {e}"
    text = raw.decode("utf-8", errors="replace")
    return text
```

这个工具展示了几个好习惯：

- 使用明确的函数名。
- 用 docstring 描述工具用途。
- 设置 `User-Agent`。
- 设置 timeout。
- 捕获网络错误并返回可解释信息。
- 用 `errors="replace"` 处理解码问题。

但它也有明显限制：它只能把文本取回来，不能可靠地做行号统计、grep、分片检索或文件系统管理。后面 LangChain agent 与 Deep Agent 的结果差异，正是由这些工具能力差异造成的。

## 3.9 配置模型：不要把模型参数留给默认值

Quickstart 用 `init_chat_model` 显式配置模型：

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "openai:gpt-5.5",
    temperature=0.5,
    timeout=300,
    max_tokens=25000,
)
```

在完整示例中，模型可能换成 Gemini，并开启 streaming：

```python
model = init_chat_model(
    "gemini-3.1-pro-preview",
    model_provider="google-genai",
    temperature=0.5,
    timeout=600,
    max_tokens=25000,
    streaming=True,
)
```

这些参数不是随便设置的：

| 参数 | 工程含义 |
| --- | --- |
| `temperature` | 控制输出随机性。越低越稳定，越高越发散。 |
| `timeout` | 控制模型调用最长等待时间。 |
| `max_tokens` | 控制最大输出长度，受 provider 和模型限制。 |
| `streaming` | 是否逐步返回输出，适合长任务体验和进度感。 |

真实项目中，模型配置应按任务类型调整。精确问答、数据抽取、分类任务通常需要较低随机性；创意写作或 brainstorming 可以提高随机性。长文档任务要特别关注 context window、输出 token、成本和延迟。

## 3.10 Memory：用 Checkpointer 保持对话状态

Quickstart 用 `InMemorySaver` 给 agent 添加 memory：

```python
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()
```

然后在创建 agent 时传入：

```python
agent = create_agent(
    model=model,
    tools=[fetch_text_from_url],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer,
)
```

调用时还要提供 `thread_id`：

```python
agent_result = agent.invoke(
    {"messages": [{"role": "user", "content": content}]},
    config={"configurable": {"thread_id": "great-gatsby-lc"}},
)
```

这说明 LangChain agent 的 memory 来自 LangGraph checkpointer。`thread_id` 用于区分不同对话或任务链。同一个 `thread_id` 下，agent 可以保持上下文；不同 `thread_id` 之间的状态应隔离。

生产环境不应使用只保存在内存中的 checkpointer。服务重启后内存会丢失，多个实例之间也无法共享状态。真实部署应使用持久化 checkpointer，例如数据库-backed checkpointer。

## 3.11 创建并运行 Research Agent

Quickstart 同时创建 LangChain agent 和 Deep Agent：

```python
from langchain.agents import create_agent
from deepagents import create_deep_agent

agent = create_agent(
    model=model,
    tools=[fetch_text_from_url],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer,
)

deep_agent = create_deep_agent(
    model=model,
    tools=[fetch_text_from_url],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer,
)
```

然后让它们回答关于 Project Gutenberg 版 The Great Gatsby 的问题，包括：

- 有多少行包含 `Gatsby`。
- 第一行包含 `Daisy` 的 1-based line number。
- 两句中立摘要。
- 如果无法验证，不要编造数字。

这个任务设计得很好，因为它同时包含生成式任务和精确计算任务。摘要适合 LLM；精确行数和行号更适合文件搜索或代码执行工具。

这正是 Agent 工程中的关键判断：不是所有任务都应该交给模型直接“想”。当任务需要确定性计算时，应提供确定性工具。

## 3.12 LangChain Agent 与 Deep Agent 的结果差异

Quickstart 展示的结果说明：普通 LangChain agent 可能承认自己无法确定精确行数，并返回 `null`；Deep Agent 则能使用内置文件系统工具、grep、read_file 和 subagents，更可靠地完成计数与定位。

差异可以整理如下：

| 能力 | LangChain agent | Deep Agent |
| --- | --- | --- |
| 工具集合 | 只有你传入的工具。 | 除自定义工具外，还内置常用工具能力。 |
| 文件处理 | 需要自己实现读取、保存、搜索。 | 内置 filesystem tools，例如 `grep` 和 `read_file`。 |
| Planning | 需要自己设计 prompt、middleware 或 workflow。 | 内置 planning 能力，例如 `write_todos`。 |
| Subagents | 需要自己实现多 Agent 协作。 | 可按需 spawn subagents。 |
| 可控性 | 更细，能力边界完全由你定义。 | 更开箱即用，但默认行为更多。 |

因此，Quickstart 并不是说 LangChain agent 比 Deep Agent 差，而是在说明两者定位不同：

- 如果你需要最大可控性，选择 LangChain agent。
- 如果你希望最少配置获得更完整的研究能力，选择 Deep Agent。
- 如果你要自己实现 Deep Agent 级别能力，需要给 LangChain agent 增加更多工具、memory、planning 和 context management。

## 3.13 为什么普通 LLM 不适合精确行号统计

The Great Gatsby 示例背后有一个重要 lesson：LLM 不可靠地执行大文本精确计数。

原因包括：

- 上下文窗口有限，完整文本可能无法稳定放入 prompt。
- 模型生成 token 时不是逐行执行确定性程序。
- 长文本中的索引、行号和精确计数容易发生错位。
- 即使模型“看过”文本，也不等于能可靠数行。
- 没有外部工具时，模型无法验证结果。

因此，system prompt 中要求“无法验证就返回 null”是正确的工程约束。一个可信 Agent 不应该用流畅语言掩盖自己没有工具能力。

更好的设计是给 Agent 提供：

- 文件下载工具。
- 文件保存工具。
- `grep` 或搜索工具。
- 行号统计工具。
- Python/code execution 工具。
- 可复查的计算日志。

这也是 Deep Agent 在该任务中表现更好的原因：它有更完整的工具环境。

## 3.14 LangSmith Tracing：Quickstart 不应跳过的步骤

Quickstart 最后强调使用 LangSmith tracing：

```bash
export LANGSMITH_TRACING="true"
export LANGSMITH_API_KEY="..."
```

设置后，重新运行脚本，就可以在 LangSmith 中查看 agent 调用过程。

对 Agent 来说，tracing 的价值不只是看错误栈，而是看完整执行链：

| Trace 中应关注什么 | 为什么重要 |
| --- | --- |
| 模型输入 | 检查 system prompt、messages、tools schema 是否符合预期。 |
| 模型输出 | 检查是否提出正确 tool call。 |
| Tool call 参数 | 检查模型是否正确填参。 |
| Tool result | 检查工具是否返回足够信息。 |
| 多轮循环 | 检查模型如何根据工具结果继续推理。 |
| 延迟和成本 | 找出慢调用和高成本调用。 |
| 错误与重试 | 检查失败是否被正确处理。 |

Agent 的很多问题无法只靠代码阅读发现。LangSmith trace 是从“代码看起来对”走向“运行行为可解释”的关键工具。

## 3.15 Next Steps：Quickstart 之后应该学什么

Quickstart 结尾指出，完成后你已经拥有能够：

- 理解上下文并记住对话。
- 智能使用工具。
- 提供一致格式的结构化响应。
- 通过 context 处理用户特定信息。
- 跨交互维护对话状态。
- 使用 Deep Agents 进行规划、研究和综合。

后续学习路径可以分成两条。

如果继续 LangChain agents，应学习：

| 主题 | 为什么重要 |
| --- | --- |
| Agents | 理解 `create_agent` 的完整配置能力。 |
| Models | 理解模型初始化、provider 差异和参数配置。 |
| Tools | 设计可靠工具，处理参数、错误和副作用。 |
| Short-term memory | 管理 thread 内对话状态。 |
| Middleware | 在模型调用和工具调用前后插入控制逻辑。 |
| Structured output | 让 Agent 返回稳定结构化结果。 |
| Deployment / Observability | 把 Agent 放进生产环境并持续观察。 |

如果继续 Deep Agents，应学习：

- Customization options。
- Persistent memory。
- Production deployment。
- Built-in tools 和 subagents 的使用边界。

## 3.16 本章在整组资料中的位置

第 1 章解释了 LangChain 的定位：`create_agent` 是 minimal、highly configurable 的 agent harness。第 2 章处理安装和 provider integration。本章开始真正运行 agent。

它在整组资料中的作用是建立第一条完整闭环：

```text
安装依赖
  -> 配置 API key
  -> 定义 tools
  -> 配置 model
  -> 创建 agent
  -> invoke
  -> 加入 memory
  -> 对比 Deep Agent
  -> 用 LangSmith tracing 调试
```

掌握这条闭环后，后续 LangChain 的 agents、tools、models、messages、memory、streaming、middleware 和 production 章节才有具体落点。

## 本章小结

LangChain Quickstart 用两个层次帮助读者入门。第一层是最小 weather agent：用 `create_agent` 组合 model、tools 和 system prompt，运行一次 `invoke`，看到模型如何调用工具。第二层是 research agent：加入外部数据工具、模型配置、checkpointer memory，并对比 LangChain agent 与 Deep Agent 的能力差异。

这章最重要的工程启示是：Agent 的能力来自模型与工具环境的组合。LLM 适合理解、生成和选择工具，但精确计数、行号定位、文件搜索这类任务需要确定性工具。LangChain agent 给你细粒度控制；Deep Agent 提供更完整的默认能力；LangSmith tracing 则让你看到 Agent 到底如何运行。跑通 Quickstart 后，下一步应深入学习 agents、tools、models、memory 和 observability，而不是停留在一个示例脚本上。

## 参考资料

- LangChain Docs: [Quickstart](https://docs.langchain.com/oss/python/langchain/quickstart)
- LangChain Docs: [Install LangChain](https://docs.langchain.com/oss/python/langchain/install)
- LangChain Docs: [LangChain overview](https://docs.langchain.com/oss/python/langchain/overview)
- LangChain Docs: [Agents](https://docs.langchain.com/oss/python/langchain/agents)
- LangChain Docs: [Tools](https://docs.langchain.com/oss/python/langchain/tools)
- LangChain Docs: [Models](https://docs.langchain.com/oss/python/langchain/models)
- LangChain Docs: [Short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)
- LangSmith Docs: [Tracing quickstart](https://docs.smith.langchain.com/observability/how_to_guides/trace_with_langchain)
- LangChain Docs: [Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview)
