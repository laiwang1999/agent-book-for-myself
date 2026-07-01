# 第 20 章 LangSmith Studio：用可视化界面调试本地 LangGraph Agent

## 导读

这一章对应 LangGraph 官方文档中的 LangSmith Studio 页面。前面章节已经讲过 graph 如何运行、如何持久化、如何测试、如何保持 backward compatibility。Studio 关注的是开发体验：当 Agent 在本地运行时，如何用一个可视化界面观察它每一步做了什么。

LangSmith Studio 是一个用于开发和测试 LangChain / LangGraph Agent 的可视化界面。它连接到本地运行的 Agent Server，展示 prompt、tool call、tool result、最终输出、异常和中间状态。对复杂 Agent 来说，Studio 的价值不是“好看”，而是把原本隐藏在运行时里的状态、步骤和错误暴露出来，让开发者能快速迭代。

## 20.1 本章要解决的问题

调试 Agent 和调试普通 HTTP 接口不一样。普通接口通常只关心请求、响应和日志；Agent 还要关心模型输入、工具参数、工具返回、节点状态、token、latency、异常位置和多轮 thread。

Studio 解决的核心问题是：

| 问题 | Studio 的作用 |
| --- | --- |
| 不知道 Agent 为什么调用某个 tool | 查看模型 prompt、tool arguments 和 tool result。 |
| 不知道 graph 在哪个节点出错 | 查看执行步骤、异常和周围 state。 |
| 修改 prompt 后想快速验证 | 本地 dev server 支持 hot reload，Studio 重新运行即可。 |
| 想从某一步重新测试 | 可以从 conversation thread 的某个步骤 rerun。 |
| 想观察 token、latency 等指标 | 在 LangSmith trace 中查看执行细节。 |
| 不想先部署到云端 | Studio 可连接本地 Agent Server。 |

因此，Studio 属于“开发与调试层”，不是替代 graph code、testing 或 observability 的运行时核心。

## 20.2 Studio 的整体架构

Studio 的本地工作流可以理解为三层：

```mermaid
flowchart LR
  A["本地 Agent 代码"] --> B["LangGraph CLI / Agent Server"]
  B --> C["Studio UI"]
  B --> D["本地 API: 127.0.0.1:2024"]
  C --> E["LangSmith Traces"]
```

开发者在本地写 Agent 代码，通过 LangGraph CLI 启动 Agent Server。Studio 连接这个本地 server，并把测试输入发送给 Agent。执行过程中，Studio 展示 run 的每一步；如果开启 tracing，详细 trace 会进入 LangSmith。

这套架构的重点是：Studio 不直接执行你的 Python 文件。它通过本地 Agent Server 调用你在 `langgraph.json` 中声明的 graph。

## 20.3 使用前提

官方文档列出几个前提：

| 前提 | 说明 |
| --- | --- |
| LangSmith account | 需要登录 LangSmith。 |
| LangSmith API key | Studio 连接本地 agent 需要 API key。 |
| Python >= 3.11 | LangGraph CLI 要求 Python 版本。 |
| 本地 Agent 项目 | 需要有可导出的 LangChain agent 或 LangGraph graph。 |

如果不希望数据 traced 到 LangSmith，可以在应用的 `.env` 中设置：

```env
LANGSMITH_TRACING=false
```

官方文档说明，在关闭 tracing 时，数据不会离开本地 server。这个开关在企业或隐私敏感项目中特别重要，因为调试数据可能包含 prompt、用户输入、工具参数和业务返回值。

## 20.4 安装 LangGraph CLI

Studio 需要本地 Agent Server。官方推荐通过 LangGraph CLI 启动本地开发服务器：

```bash
pip install --upgrade "langgraph-cli[inmem]"
```

这里的 `inmem` extras 适合本地开发，因为它提供内存型运行依赖。生产部署通常不会只依赖内存后端，而会使用真实数据库、checkpointer 和 store。

安装完成后，核心命令是：

```bash
langgraph dev
```

这个命令会读取 `langgraph.json`，启动本地 Agent Server，并把 declared graphs 暴露给 Studio 和 API。

## 20.5 准备 Agent

Studio 可以连接已经存在的 LangChain agent，也可以连接手写 LangGraph graph。官方示例使用 `create_agent` 创建一个简单邮件助手：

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

文档强调，`create_agent` 返回的是 compiled LangGraph graph，因此可以直接放进 `langgraph.json` 的 `graphs` 配置中。

在真实项目中，更推荐把外部副作用隔离出来。比如 `send_email` 在 Studio 调试阶段不应该真的发送邮件，除非你明确使用 sandbox 邮箱或 fake implementation。Studio 能让你反复 rerun，如果工具有真实副作用，就可能重复触发。

## 20.6 配置环境变量

项目根目录需要 `.env` 文件，至少包含 LangSmith API key：

```env
LANGSMITH_API_KEY=lsv2...
```

官方文档提醒不要把 `.env` 提交到版本控制。除了 API key，实际项目还可能包含：

- 模型 provider key。
- 数据库连接串。
- 外部 API token。
- tracing 开关。
- 本地调试开关。

工程上建议把 `.env.example` 提交到仓库，列出需要哪些变量，但不包含真实值。真实 `.env` 应加入 `.gitignore`。

## 20.7 创建 `langgraph.json`

LangGraph CLI 通过 `langgraph.json` 找到 Agent 入口和依赖。官方示例：

```json
{
  "dependencies": ["."],
  "graphs": {
    "agent": "./src/agent.py:agent"
  },
  "env": ".env"
}
```

字段含义：

| 字段 | 作用 |
| --- | --- |
| `dependencies` | 告诉 CLI 安装或加载哪些本地依赖。 |
| `graphs` | 声明 graph 名称到 Python 对象路径的映射。 |
| `env` | 指向环境变量文件。 |

`"./src/agent.py:agent"` 的含义是：从 `src/agent.py` 文件中导入名为 `agent` 的对象。这个对象必须是 compiled graph 或可被 Agent Server 使用的 graph。

配置完成后，项目结构大致是：

```text
my-app/
├── src/
│   └── agent.py
├── .env
└── langgraph.json
```

## 20.8 安装项目依赖

官方文档示例使用 pip：

```bash
pip install langchain langchain-openai
```

也可以使用 uv。关键是：`langgraph dev` 启动时，运行环境必须能 import `langgraph.json` 中声明的 Python 模块和对象。

如果本地启动失败，优先检查：

- 当前 shell 是否在项目根目录。
- 虚拟环境是否激活。
- `dependencies` 是否包含当前包。
- `src/agent.py:agent` 路径是否真实存在。
- `.env` 是否包含所需 API key。
- Python 版本是否满足要求。

很多 Studio 连接问题并不是 Studio UI 本身的问题，而是本地 Agent Server 没有成功加载 graph。

## 20.9 启动本地 Agent Server

从项目根目录运行：

```bash
langgraph dev
```

启动成功后，本地 Agent 通常会暴露在：

```text
http://127.0.0.1:2024
```

Studio UI 可以通过带 `baseUrl` 的链接访问：

```text
https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
```

这里的 `baseUrl` 是 Studio 连接本地 Agent Server 的地址。换句话说，Studio UI 在浏览器中打开，但它要能访问你的本地 server。

## 20.10 Safari 与 Tunnel

官方文档提醒：Safari 会阻止 Studio 连接 `localhost`。遇到这种情况，可以用 tunnel：

```bash
langgraph dev --tunnel
```

使用 tunnel 后，需要在 Studio UI 中通过 Connect to a local server 手动添加 tunnel URL 到 allowed origins。

这说明 Studio 的连接问题可能来自浏览器安全策略，而不一定是 Agent Server 失败。如果 Chrome 能连、Safari 不能连，优先考虑 localhost 限制和 allowed origins。

## 20.11 Studio 中能看到什么

Studio 连接本地 Agent 后，可以观察：

| 内容 | 调试价值 |
| --- | --- |
| Prompts sent to model | 检查 system prompt、memory 注入、用户消息是否正确。 |
| Tool calls | 检查模型选择了哪个工具。 |
| Tool arguments | 检查工具参数是否被模型正确构造。 |
| Tool results | 检查工具返回是否符合后续节点预期。 |
| Intermediate states | 检查 graph state 如何变化。 |
| Final output | 验证用户可见结果。 |
| Exceptions | 定位出错节点和周围 state。 |
| Token / latency metrics | 分析成本和性能瓶颈。 |

这些信息对应前面章节中的核心机制：state、tool calling、streaming、interrupt、memory 和 persistence。Studio 把它们放到一个可交互界面里。

## 20.12 Hot Reload：快速迭代 Prompt 和 Tool

本地 development server 支持 hot reload。修改 prompt 或 tool signature 后，Studio 可以反映这些变化。

这让调试循环变成：

```mermaid
flowchart LR
  A["修改 prompt / tool / graph"] --> B["dev server hot reload"]
  B --> C["Studio 输入测试样例"]
  C --> D["检查 trace / state / tool calls"]
  D --> A
```

它适合快速调 prompt、工具描述、节点连接和输入输出 shape。

但 hot reload 不应该替代测试。Studio 擅长交互式探索；pytest 擅长可重复验证。一个可上线的 Agent 应该同时有 Studio 调试记录和自动化测试覆盖。

## 20.13 从任意步骤重新运行

官方文档提到，Studio 可以从 conversation thread 的任意步骤重新运行，测试代码修改后的效果，而不必每次从头开始。

这和前面 Time Travel 章节的概念一致：

- Thread 保存执行历史。
- 某一步可以作为重新运行的起点。
- 修改代码后，可以观察后续路径是否变化。

这种能力特别适合调试长流程 Agent。比如一个流程前面要收集十轮信息，真正出问题的是最后一个工具调用。如果每次都从第一轮开始，会非常低效；从关键步骤 rerun 可以大幅缩短迭代周期。

但也要记住副作用风险。如果 rerun 的后续步骤会发送邮件、写数据库、调用支付等，必须使用 sandbox、mock 或 idempotency key。

## 20.14 Studio 与 LangSmith Trace 的关系

Studio 是交互界面，LangSmith trace 是更底层的执行记录。官方页面说明，Studio 可以在 LangSmith 中查看完整 trace，包括 prompt、tool arguments、return values、token 和 latency。

可以把两者分工理解为：

| 工具 | 用途 |
| --- | --- |
| Studio | 本地交互式调试和快速迭代。 |
| LangSmith traces | 结构化观察、性能分析、错误排查、历史记录。 |

如果 `LANGSMITH_TRACING=false`，数据不会 traced 到 LangSmith。此时本地调试仍可进行，但云端 trace 能力会受限。

因此，团队需要根据数据敏感度选择调试模式：

- 非敏感开发样例：可以开启 tracing，方便分析。
- 真实用户数据或企业内网数据：谨慎开启，或关闭 tracing。
- 需要共享调试证据：使用脱敏样例或受控环境。

## 20.15 Studio 适合调什么，不适合替代什么

Studio 很适合：

- 调 prompt。
- 检查 tool schema 和参数。
- 观察 graph state。
- 复现异常。
- 比较不同输入。
- 从中间步骤 rerun。
- 教团队理解 graph 运行过程。

Studio 不适合替代：

- 自动化测试。
- 生产监控。
- 数据权限控制。
- 真实业务审计日志。
- Checkpoint / store 的 schema 迁移。
- Backward compatibility 发布流程。

这一区分很重要。Studio 是开发者放大镜，不是生产治理系统。

## 20.16 常见问题与排查路径

使用 Studio 时常见问题包括：

| 现象 | 排查方向 |
| --- | --- |
| Studio 连不上本地 agent | 确认 `langgraph dev` 是否启动，`baseUrl` 是否正确。 |
| Python import 失败 | 检查 `langgraph.json` 的路径、虚拟环境和依赖。 |
| API key 错误 | 检查 `.env` 中的 `LANGSMITH_API_KEY`。 |
| Safari 无法连接 localhost | 使用 `langgraph dev --tunnel` 并配置 allowed origins。 |
| 修改代码后 UI 没变化 | 确认 dev server 是否 hot reloaded，必要时重启。 |
| Trace 中出现敏感数据 | 检查 `LANGSMITH_TRACING` 和输入脱敏策略。 |
| Tool 被重复调用 | 检查 rerun、interrupt resume、time travel 和副作用幂等性。 |

排查顺序建议从本地 server 开始，而不是先怀疑 Studio。只要 `http://127.0.0.1:2024` 没有正常暴露，Studio 就没有可连接的目标。

## 20.17 本章在整组资料中的位置

LangSmith Studio 是 LangGraph 生产开发链路中的调试工作台。

- 它和 Local Server 章节直接相关，因为它连接本地 Agent Server。
- 它和 Event Streaming / Streaming 相关，因为它观察运行过程。
- 它和 Interrupts 相关，因为 Studio 可帮助调试暂停与恢复。
- 它和 Time Travel 相关，因为可以从某一步重新运行。
- 它和 Testing 互补：Studio 用于探索，pytest 用于回归验证。
- 它和 Backward Compatibility 互补：Studio 能做局部检查，但不能替代升级策略。

学完本章后，读者应该知道如何把本地 Agent 接入 Studio，并理解 Studio 在工程流程中的位置：它帮助看清 Agent 运行过程，但不能替代测试、观测和生产发布纪律。

## 本章小结

LangSmith Studio 通过本地 LangGraph CLI / Agent Server 连接你的 Agent，让开发者在浏览器中观察 prompt、tool calls、tool results、intermediate state、final output、异常、token 和 latency。基本流程是安装 `langgraph-cli[inmem]`，准备 agent，配置 `.env` 和 `langgraph.json`，安装依赖，然后运行 `langgraph dev`，再通过 Studio URL 连接 `http://127.0.0.1:2024`。

使用 Studio 时要注意两条工程边界。第一，tracing 可能把调试数据送到 LangSmith；如果不希望数据离开本地 server，应设置 `LANGSMITH_TRACING=false`。第二，Studio 支持 rerun 和 hot reload，这会提高迭代速度，也会放大副作用风险；发送邮件、写数据库、支付等工具在调试环境中必须使用 sandbox、mock 或幂等保护。

## 参考资料

- LangChain Docs: [LangSmith Studio](https://docs.langchain.com/oss/python/langgraph/studio)
- LangChain Docs: [Local server](https://docs.langchain.com/oss/python/langgraph/local-server)
- LangChain Docs: [Event streaming](https://docs.langchain.com/oss/python/langgraph/event-streaming)
- LangChain Docs: [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- LangChain Docs: [Use time-travel](https://docs.langchain.com/oss/python/langgraph/use-time-travel)
- LangChain Docs: [Test](https://docs.langchain.com/oss/python/langgraph/test)
