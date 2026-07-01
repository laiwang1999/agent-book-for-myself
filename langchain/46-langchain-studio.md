# 第 46 章 LangSmith Studio：本地可视化调试 Agent

## 导读

这一章对应 LangChain 官方文档中的 LangSmith Studio 页面。前面几章已经讨论了长期记忆、Retrieval、Custom workflow 和多 Agent 模式。这些能力一旦组合起来，Agent 的运行过程就不再是“一次模型调用加一次回答”那么简单。模型收到什么 prompt、选择了哪个 tool、tool 参数是什么、返回结果如何进入下一步、状态在哪里更新，这些都需要可视化和可追踪的调试工具。

LangSmith Studio 就是面向本地 LangChain Agent 开发的可视化界面。它连接到本地运行的 Agent Server，展示 Agent 执行的每一步：发给模型的 prompt、tool calls、tool 返回值、最终输出、异常信息、token 和 latency 指标。开发者可以在不部署应用、不额外写调试代码的情况下，直接测试输入、观察中间状态，并快速迭代 Agent 行为。

本章会把 Studio 放进整个 Agent 开发流程里理解：它不是生产部署工具，也不是替代 LangSmith observability 的全部能力，而是本地开发阶段用于观察、测试和调试 Agent 行为的工作台。

## 46.1 本章要解决的问题

随着 Agent 变复杂，单靠打印日志很难回答下面这些问题：

- 模型到底看到了什么 system prompt 和 messages？
- 它为什么选择了这个 tool，而不是另一个 tool？
- tool 参数是不是模型生成错了？
- tool 返回值有没有进入后续上下文？
- 某个 LangGraph 节点的 state 是什么？
- 多步骤执行在哪里失败？
- 修改 prompt 或 tool schema 后，行为是否改善？

Studio 的价值在于把这些不可见的执行细节呈现出来。它让开发者能像调试普通程序一样调试 Agent：输入测试问题，观察执行轨迹，定位错误步骤，修改代码或 prompt，再重新运行。

对于前面章节中的复杂能力，Studio 尤其有用：

| 能力 | Studio 可以帮助观察什么 |
| --- | --- |
| Tools | tool call 参数、返回值和错误 |
| Middleware | prompt、tools、state 是否被动态修改 |
| HITL | interrupt 发生在哪一步，恢复后如何继续 |
| Multi-agent | 哪个 Agent 或节点被调用，结果如何合成 |
| Retrieval | 检索结果是否进入上下文 |
| Long-term memory | 工具是否正确读写 store |
| Custom workflow | 每个 graph node 的执行路径和状态 |

## 46.2 Studio 的基本定位

LangSmith Studio 是一个免费的 visual interface，用于本地开发和测试 LangChain agents。它不直接运行你的 Agent 代码，而是连接到本地 Agent Server。Agent Server 由 LangGraph CLI 提供。

可以把本地开发链路理解为：

```mermaid
flowchart LR
    A["本地 Agent 代码"] --> B["LangGraph CLI / Agent Server"]
    B --> C["API: http://127.0.0.1:2024"]
    B --> D["Studio UI"]
    D --> E["测试输入、查看 trace、重跑线程"]
```

这条链路中，各组件的职责如下：

| 组件 | 作用 |
| --- | --- |
| Agent 代码 | 定义 LangChain agent 或 LangGraph graph |
| `langgraph.json` | 告诉 CLI graph 在哪里、依赖是什么、环境变量文件在哪里 |
| LangGraph CLI | 启动本地 Agent Server |
| Agent Server | 暴露本地 API，并让 Studio 连接 |
| Studio UI | 交互测试、查看执行步骤和调试 |

Studio 面向的是“本地快速迭代”。你修改 prompt、工具签名或 graph 代码后，本地开发服务器支持 hot-reloading，Studio 能立即反映变化。

## 46.3 前置条件：账号、API key 与 tracing 边界

使用 Studio 前，需要准备三件事。

| 前置条件 | 作用 |
| --- | --- |
| LangSmith account | 登录 Studio 和使用 LangSmith 服务 |
| LangSmith API key | 让本地 Agent Server 与 Studio 建立连接 |
| Python >= 3.11 | 安装并运行 LangGraph CLI |

文档还提到一个重要隐私选项：如果不希望数据 trace 到 LangSmith，可以在应用 `.env` 文件里设置：

```text
LANGSMITH_TRACING=false
```

这样禁用 tracing 后，数据不会离开本地 server。这个选项在处理敏感数据、内部客户数据或未脱敏生产样本时尤其重要。

需要区分两个概念：

- Studio 连接需要 LangSmith API key。
- 是否把 trace 数据发送到 LangSmith，可以通过 `LANGSMITH_TRACING` 控制。

在团队项目中，应把 `.env` 加入 `.gitignore`，避免 API key 被提交到版本控制。

## 46.4 安装 LangGraph CLI

Studio 依赖 LangGraph CLI 提供本地开发服务器。官方安装命令是：

```bash
pip install --upgrade "langgraph-cli[inmem]"
```

这里的 `[inmem]` 表示使用 in-memory runtime，适合本地开发和快速调试。对于本地 Agent 调试，它足够简单。

安装前需要确认 Python 版本不低于 3.11。Windows 环境下，如果系统有多个 Python 版本，建议明确使用项目虚拟环境，避免 CLI 安装到错误解释器里。

## 46.5 准备 Agent 代码

如果已经有 LangChain agent，可以直接用于 Studio。文档示例是一个简单 email agent：

```python
from langchain.agents import create_agent

def send_email(to: str, subject: str, body: str):
    """Send an email"""
    email = {
        "to": to,
        "subject": subject,
        "body": body,
    }
    # ... email sending logic
    return f"Email sent to {to}"

agent = create_agent(
    "gpt-5.5",
    tools=[send_email],
    system_prompt="You are an email assistant. Always use the send_email tool.",
)
```

这个示例说明了 Studio 最小可视化对象：一个由 `create_agent` 创建的 agent。文档特别指出，`create_agent` 会自动返回一个 compiled LangGraph graph，这正是 `langgraph.json` 中 `graphs` key 期望的对象。

这意味着你不需要手写 LangGraph 才能接入 Studio。普通 LangChain agent 也可以作为 graph 暴露给本地 Agent Server。

## 46.6 配置环境变量

Studio 需要 LangSmith API key。项目根目录中创建 `.env`：

```text
LANGSMITH_API_KEY=lsv2...
```

如果不希望 trace 上传到 LangSmith，再加：

```text
LANGSMITH_TRACING=false
```

实际项目中，`.env` 通常还会包含模型 provider key，例如 `OPENAI_API_KEY`、`ANTHROPIC_API_KEY` 或其他供应商配置。`langgraph.json` 会通过 `env` 字段告诉本地服务器读取哪个环境变量文件。

注意不要把 `.env` 提交到 Git。API key 泄漏会直接影响账户和数据安全。

## 46.7 创建 langgraph.json

LangGraph CLI 通过配置文件定位 agent 或 graph。官方示例如下：

```json
{
  "dependencies": ["."],
  "graphs": {
    "agent": "./src/agent.py:agent"
  },
  "env": ".env"
}
```

三个字段含义如下：

| 字段 | 含义 |
| --- | --- |
| `dependencies` | 本地服务器启动时需要安装或加载的项目依赖 |
| `graphs` | graph 名称到 Python 对象路径的映射 |
| `env` | 环境变量文件路径 |

`"./src/agent.py:agent"` 表示从 `src/agent.py` 中加载名为 `agent` 的对象。这个对象可以是 `create_agent` 返回的 compiled graph，也可以是你自己编译好的 LangGraph graph。

配置完成后，项目结构通常类似：

```text
my-app/
├── src
│   └── agent.py
├── .env
└── langgraph.json
```

这个配置文件是 Studio 接入本地 Agent 的核心。如果路径写错、对象名写错、依赖没有安装，`langgraph dev` 启动时就会失败。

## 46.8 安装项目依赖

在项目根目录安装依赖：

```bash
pip install langchain langchain-openai
```

实际项目应根据使用的模型和工具安装对应包。例如：

- 使用 OpenAI：`langchain-openai`
- 使用 Anthropic：`langchain-anthropic`
- 使用 Google GenAI：对应 provider package
- 使用 Postgres store 或 checkpointer：相关 `langgraph-checkpoint-postgres` 包

Studio 只是可视化和调试界面，不会替你安装 Agent 所需的全部业务依赖。你的本地 Agent Server 能否启动，取决于当前环境是否能 import 你的代码和依赖。

## 46.9 启动本地开发服务器

配置完成后，在项目根目录运行：

```bash
langgraph dev
```

启动成功后，本地 Agent 会同时通过两种方式访问：

| 入口 | 地址 |
| --- | --- |
| API | `http://127.0.0.1:2024` |
| Studio UI | `https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024` |

如果使用 Safari，浏览器可能阻止 Studio 连接 `localhost`。文档建议使用 secure tunnel：

```bash
langgraph dev --tunnel
```

这个细节在本地调试时很常见。Chrome、Edge 与 Safari 对本地连接策略可能不同；如果 Studio 页面连不上本地 server，不要先怀疑 Agent 代码，先确认浏览器和网络连接方式。

## 46.10 在 Studio 中调试什么

Studio 连接成功后，可以运行测试输入并检查完整 execution trace。文档列出的可观察内容包括：

- prompts sent to the model；
- tool arguments；
- tool return values；
- final output；
- token metrics；
- latency metrics；
- exceptions and surrounding state。

这些信息对应 Agent 调试中的不同问题：

| 观察项 | 能定位的问题 |
| --- | --- |
| Prompt | system prompt 是否过长、缺规则或冲突 |
| Messages | 对话历史是否包含错误上下文 |
| Tool arguments | 模型是否正确生成参数 |
| Tool return values | 工具是否返回模型可用的信息 |
| State | LangGraph 节点是否更新了正确字段 |
| Token metrics | 上下文是否膨胀 |
| Latency metrics | 哪一步最慢 |
| Exceptions | 错误发生前后的状态是什么 |

这比只看最终回答更有效。很多 Agent 问题不是“模型不聪明”，而是 prompt 不完整、工具描述不清、状态没有更新、检索结果错误或中间异常被吞掉。

## 46.11 Hot-reloading 与快速迭代

本地开发服务器支持 hot-reloading。修改 prompt、tool signature 或代码后，Studio 可以立即反映变化。你不需要每次重新部署应用。

这对调试 Agent 行为很重要。常见迭代方式是：

1. 在 Studio 中输入一个测试问题。
2. 查看模型是否调用了正确工具。
3. 如果工具选择错误，修改工具名称、description 或 system prompt。
4. 如果参数错误，修改 type hints、docstring 或 schema。
5. 如果回答不完整，修改返回值格式或 prompt。
6. 在 Studio 中重新运行同一 thread 或从某一步重跑。

这种循环能让 Agent 开发从“猜测”变成“基于执行轨迹调整”。

## 46.12 Re-run threads：从中间步骤验证修改

文档提到 Studio 支持从任意步骤重新运行 conversation threads。这个能力对复杂 workflow 很有价值。

例如，一个 Agent 在第三个工具调用后出错。如果每次都从用户最初输入重新跑，调试会很慢，也容易受到模型随机性的影响。通过 re-run，你可以从某个中间步骤开始，验证 prompt 或 tool 修改是否解决问题。

适合使用 re-run 的场景：

- 修复某个工具参数生成问题；
- 验证 retrieval 结果注入方式；
- 检查某个 graph node 的 state 更新；
- 对比 prompt 修改前后的行为；
- 复现异常并确认修复。

对复杂多节点 graph 来说，这种“从失败点附近重跑”的能力比全流程重试更高效。

## 46.13 Studio 与 LangSmith Observability 的关系

Studio 和 LangSmith observability 有重叠，但定位不同。

| 工具 | 主要场景 |
| --- | --- |
| LangSmith Studio | 本地开发、交互测试、可视化调试 |
| LangSmith Tracing/Observability | 线上或测试环境 trace、评估、监控、调试 |

Studio 更像开发工作台，重点是连接本地 Agent Server 快速迭代。LangSmith observability 更关注运行时可观测性、trace 分析、数据集、评估和生产问题排查。

实际项目中，两者可以配合：本地用 Studio 找到 prompt、tool 和 graph 问题；上线后用 LangSmith tracing 观察真实流量、失败样本和性能指标。

## 46.14 常见问题与排查路径

Studio 接入失败时，可以按下面顺序排查。

| 问题 | 检查点 |
| --- | --- |
| `langgraph dev` 启动失败 | Python 版本、依赖安装、import 路径、`langgraph.json` 中 graph 对象路径 |
| Studio 连不上本地 server | 本地端口是否为 `2024`、浏览器是否阻止 localhost、是否需要 `--tunnel` |
| 提示缺 API key | `.env` 是否存在，`LANGSMITH_API_KEY` 是否正确，`env` 字段是否指向 `.env` |
| 模型调用失败 | 模型 provider key 是否配置，provider package 是否安装 |
| Studio 中看不到预期工具 | `create_agent` 是否传入 tools，工具 docstring/type hints 是否正确 |
| trace 数据不符合预期 | 是否设置了 `LANGSMITH_TRACING=false`，是否在本地或云端查看 |

排查时先保证本地 Agent Server 能启动，再排 Studio 连接问题，最后看 Agent 行为本身。不要把配置问题误判成模型或 Agent 逻辑问题。

## 46.15 实现检查表

接入 Studio 时，可以按下面顺序检查。

| 检查项 | 推荐判断 |
| --- | --- |
| Python 版本 | >= 3.11 |
| CLI 是否安装 | `pip install --upgrade "langgraph-cli[inmem]"` |
| Agent 是否可导入 | `src/agent.py` 中暴露 `agent` 对象 |
| `langgraph.json` 是否正确 | `graphs` 路径和对象名准确 |
| `.env` 是否配置 | 包含 `LANGSMITH_API_KEY` 和模型 provider key |
| `.env` 是否被忽略 | 不提交到 Git |
| 是否需要禁用 tracing | 敏感数据本地调试可设 `LANGSMITH_TRACING=false` |
| 依赖是否安装 | LangChain、provider 包和业务依赖都要在环境里 |
| 本地 server 是否启动 | `langgraph dev` |
| 浏览器是否可连接 | 必要时使用 `--tunnel` |
| 是否检查 trace | 不只看最终回答，要看 prompt、tool、state、latency |

Studio 的核心价值在于缩短 Agent 行为调试循环。它让开发者直接看到系统内部发生了什么，从而更快判断应该改 prompt、tool schema、workflow state，还是底层业务代码。

## 本章小结

LangSmith Studio 是用于本地开发和测试 LangChain Agent 的可视化界面。它通过 LangGraph CLI 启动的本地 Agent Server 连接到你的 Agent，展示 prompts、tool calls、tool results、state、exceptions、token 和 latency 等执行细节。

本章最重要的判断有三点。第一，Studio 解决的是本地开发调试问题，适合在部署前快速观察和迭代 Agent 行为。第二，接入 Studio 的关键配置是 `langgraph.json`、`.env`、LangGraph CLI 和本地 `langgraph dev` server。第三，调试 Agent 时应检查中间执行轨迹，而不是只看最终回答；真正的问题常常出在 prompt、工具参数、状态更新或依赖配置上。

读完这一章后，读者应该能把一个本地 LangChain Agent 接入 Studio，知道如何启动本地 Agent Server，并能利用 Studio 的 trace、hot-reloading 和 thread re-run 能力高效调试复杂 Agent。

## 参考资料

- LangChain Docs: LangSmith Studio  
  https://docs.langchain.com/oss/python/langchain/studio
- LangGraph CLI  
  https://docs.langchain.com/oss/python/langgraph/cli
- LangGraph configuration file reference  
  https://docs.langchain.com/oss/python/langgraph/langgraph-cli#configuration-file
- LangSmith Docs: Run application  
  https://docs.smith.langchain.com/langgraph-cloud/how-tos/studio/quick_start
- LangSmith Docs: Debug LangSmith traces  
  https://docs.smith.langchain.com/observability/how_to_guides/trace-with-langsmith
- LangChain Docs: Deployment  
  https://docs.langchain.com/oss/python/langchain/deploy
