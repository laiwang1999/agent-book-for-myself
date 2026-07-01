# 第 5 章 本地运行 LangGraph Server：从项目结构到可调试服务

## 导读

这一章对应 LangGraph 官方文档中的 Local server 页面。前一章讲的是应用结构：graph 代码、`langgraph.json`、依赖文件和环境变量如何组成一个可部署应用。本章则继续向前一步：如何在本地把这个应用启动成一个 Agent Server，并通过 Studio、SDK 或 REST API 进行调试和调用。

这一步很关键，因为它把 LangGraph 从“Python 代码”推进到“本地服务”。当 Agent 以服务形式运行时，开发者不再只是调用一个本地函数，而是开始面对 API 地址、assistant 名称、streaming 响应、Studio 调试界面和部署前验证流程。

## 5.1 本章要解决的问题

本地运行 LangGraph Server 主要解决三个工程问题：

| 问题 | 为什么重要 |
| --- | --- |
| 如何把 LangGraph 应用启动为服务 | 真实应用通常需要通过 API 被前端、后端或测试脚本调用。 |
| 如何在本地观察和调试 graph | 多步 Agent 只看最终输出不够，需要 Studio 查看状态和执行过程。 |
| 如何在部署前验证 API 行为 | 生产部署前应先用 SDK 或 REST API 验证输入、输出和 streaming。 |

因此，本章不是重复 Quickstart 的 graph 代码，而是讲 LangGraph 应用的本地运行形态：安装 CLI、创建应用、安装依赖、配置 `.env`、启动 `langgraph dev`，然后测试 Studio 和 API。

## 5.2 前置条件：LangSmith API Key

官方文档要求在开始前准备一个 LangSmith API key。LangSmith 可以免费注册，用于连接 Studio、追踪和调试 LangGraph 应用。

这说明本地开发并不是完全孤立的。即使 Agent Server 在 `localhost` 上运行，Studio 和调试体验仍然与 LangSmith 生态相关。开发者需要提前准备好：

- LangSmith 账号。
- `LANGSMITH_API_KEY`。
- 能访问 LangSmith Studio 的网络环境。

在工程项目中，建议把需要的环境变量写进 `.env.example`，但不要提交真实 API key。

## 5.3 第一步：安装 LangGraph CLI

要在本地启动 Agent Server，需要先安装 LangGraph CLI。官方文档给出的 pip 安装命令是：

```bash
# Python >= 3.11 is required.
pip install -U "langgraph-cli[inmem]"
```

这里有两个重点。

首先，文档明确要求 Python 3.11 或更高版本。这与前面安装 LangChain 时的 Python 3.10+ 要求不同。使用本地 server 能力时，应以这里的 Python 3.11+ 为准。

其次，`[inmem]` 表示安装 in-memory server 相关能力。这个模式适合开发和测试，不适合生产。它让开发者快速在本地启动 Agent Server，但状态存储不是生产级持久化后端。

## 5.4 第二步：创建 LangGraph 应用

安装 CLI 后，可以使用官方模板创建一个新应用：

```bash
langgraph new path/to/your/app --template new-langgraph-project-python
```

这个模板展示的是一个可以扩展的 single-node application。它的意义不是提供最终业务逻辑，而是提供一个可运行的 LangGraph 项目骨架。

如果运行 `langgraph new` 时不指定 template，CLI 会打开交互式菜单，让开发者从可用模板中选择。对于学习者来说，明确指定模板更可复现；对于熟悉 LangGraph 的开发者，交互式模板选择则更灵活。

这一步与上一章的 Application structure 对应：模板会生成一个包含 graph 代码、配置文件、依赖文件和 `.env.example` 的项目，让本地 server 有明确的加载入口。

## 5.5 第三步：安装应用依赖

进入新应用根目录后，官方文档建议以 editable mode 安装依赖：

```bash
cd path/to/your/app
pip install -e .
```

editable mode 的关键价值是：本地修改代码后，server 可以使用这些本地变更，而不是使用一个固定安装快照。对开发调试来说，这很重要。

可以这样理解：

| 安装方式 | 适合场景 |
| --- | --- |
| `pip install .` | 安装一个当前代码快照，适合打包或较稳定版本。 |
| `pip install -e .` | 以开发模式安装，适合本地迭代和 server 调试。 |

在 LangGraph 本地开发中，`pip install -e .` 更符合“边改 graph、边启动服务调试”的工作方式。

## 5.6 第四步：创建 `.env` 文件

模板项目根目录会包含 `.env.example`。开发者需要复制它的内容，创建实际的 `.env` 文件，并填入必要的 API key。

官方示例中至少包含：

```text
LANGSMITH_API_KEY=lsv2...
```

这里要延续上一章的环境变量原则：`.env` 是本地开发配置，不应该提交真实密钥。更好的项目习惯是：

- 提交 `.env.example`，说明需要哪些变量。
- 在 `.gitignore` 中忽略 `.env`。
- 生产环境通过部署平台配置 secret。

对 Agent 应用来说，`.env` 还可能包含模型 provider key、数据库连接、向量库地址、LangSmith tracing 配置等。越早把这些配置从代码中分离，后续部署越顺畅。

## 5.7 第五步：启动 Agent Server

准备好依赖和环境变量后，可以在应用根目录启动本地 server：

```bash
langgraph dev
```

启动成功后，输出通常会包含三个重要地址：

```text
API: http://127.0.0.1:2024
Studio UI: https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
API Docs: http://127.0.0.1:2024/docs
```

这三个地址分别对应三种使用方式：

| 地址 | 用途 |
| --- | --- |
| API | 本地 Agent Server 的调用入口。 |
| Studio UI | 连接本地 server 的可视化调试界面。 |
| API Docs | 本地 API 文档，便于查看可用接口。 |

官方文档特别说明：`langgraph dev` 启动的是 in-memory mode。它适合开发和测试，不适合生产。生产环境应使用带持久化存储后端的 Agent Server 或 LangSmith Deployment。

这一点非常重要。in-memory server 的价值是快速反馈，而不是可靠存储。如果你在本地测试 persistence、thread、checkpoint 等能力，要记住它和生产持久化后端不是同一类运行环境。

## 5.8 第六步：用 Studio 测试应用

LangGraph Studio 是一个专门用于连接 LangGraph API server 的 UI。它可以可视化、交互和调试本地应用。

启动 `langgraph dev` 后，可以打开输出中的 Studio URL，例如：

```text
https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
```

这里的关键参数是 `baseUrl`。它告诉 Studio 要连接哪个 Agent Server。如果本地 server 使用自定义 host 或 port，就需要更新这个参数。例如：

```text
https://smith.langchain.com/studio/?baseUrl=http://myhost:3000
```

官方文档还提示 Safari 对连接 localhost server 有限制。如果使用 Safari，可以通过 `--tunnel` 创建安全 tunnel：

```bash
langgraph dev --tunnel
```

从工程角度看，Studio 适合解决这些问题：

- graph 是否能被正确加载。
- assistant 名称是否与 `langgraph.json` 中一致。
- 输入是否触发预期路径。
- streaming 事件是否正常返回。
- 节点执行和状态变化是否符合预期。

## 5.9 第七步：用 SDK 或 REST API 测试

Studio 适合人工调试，但真实系统还需要程序化调用。官方文档给出了三种测试方式：

- Python SDK async。
- Python SDK sync。
- REST API。

使用 Python SDK 前需要安装：

```bash
pip install langgraph-sdk
```

SDK 客户端连接的是本地 server：

```python
from langgraph_sdk import get_client

client = get_client(url="http://localhost:2024")
```

然后可以通过 `client.runs.stream(...)` 发起一次 threadless run。示例中 `assistant_id` 使用 `"agent"`，并注明这个名称来自 `langgraph.json`。

这一点非常关键：API 调用中的 assistant 名称不是随便写的，它必须和 `langgraph.json` 中声明的 graph 名称对应。前一章讲的 application structure 在这里真正发挥作用。

REST API 示例则调用：

```text
POST http://localhost:2024/runs/stream
```

请求体中包含：

```json
{
  "assistant_id": "agent",
  "input": {
    "messages": [
      {
        "role": "human",
        "content": "What is LangGraph?"
      }
    ]
  },
  "stream_mode": "messages-tuple"
}
```

这说明 LangGraph 本地 server 暴露的是可被外部系统调用的 HTTP API。前端、后端服务、自动化测试和调试脚本都可以基于这个接口进行集成。

## 5.10 本地 Server 的开发边界

`langgraph dev` 很适合本地开发，但不能把它误解成生产部署。

本地 in-memory server 的特点是：

| 特点 | 含义 |
| --- | --- |
| 启动快 | 适合开发和测试循环。 |
| 使用本地代码 | 便于配合 editable install 调试。 |
| 提供 API、Studio、API Docs | 能模拟服务化调用与调试体验。 |
| in-memory mode | 不适合作为生产持久化方案。 |

生产环境需要考虑持久化存储、认证、扩缩容、日志、观测、网络安全和部署平台。官方文档也明确建议生产使用 LangSmith Deployment 或带持久化存储后端的 Agent Server。

因此，本地 server 的定位应是“部署前工作台”：它帮助你在本地验证 graph 是否能作为服务运行，但它不是生产运行方案本身。

## 5.11 本章在整组资料中的位置

到这一章为止，学习路径已经从概念、安装、quickstart、应用结构，推进到了本地服务运行。

这一步把前面几章串了起来：

- Overview 说明为什么需要 LangGraph。
- Install 准备 Python 包和集成基础。
- Quickstart 让读者写出第一个 Agent。
- Application structure 让 Agent 成为可部署项目。
- Local server 让项目在本地以 Agent Server 形式运行并被调试。

后续的 Deployment、LangSmith Observability、Test 和 Production 相关章节，都应该建立在这一章之上。因为只有当本地 server 能稳定运行，部署和观测才有可靠基础。

## 本章小结

Local server 页面展示了如何在本地启动一个 LangGraph 应用：安装 `langgraph-cli[inmem]`，使用模板创建应用，以 editable mode 安装依赖，配置 `.env`，运行 `langgraph dev`，再通过 Studio、SDK 或 REST API 测试。

这一章的核心不是命令本身，而是服务化思维。LangGraph Agent 不只是一个 Python 对象，它可以被本地 Agent Server 加载，并通过 API、Studio 和 SDK 进行交互。理解这个运行形态，是从本地开发走向部署和生产化的关键一步。

## 参考资料

- LangChain Docs: [Run a local server](https://docs.langchain.com/oss/python/langgraph/local-server)
- LangChain Docs: [Application structure](https://docs.langchain.com/oss/python/langgraph/application-structure)
- LangChain Docs: [Deployment quickstart](https://docs.langchain.com/langsmith/deployment-quickstart)
- LangSmith Docs: [LangSmith](https://docs.smith.langchain.com/)
- LangGraph SDK Reference: [SDK Reference](https://reference.langchain.com/python/langgraph_sdk/)
