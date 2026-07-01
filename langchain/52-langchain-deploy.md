# 第 52 章 Deployment：把 LangChain Agent 发布到生产环境

## 导读

这一章对应 LangChain 官方文档中的 Deployment 页面。上一章讲 Agent Chat UI，说明如何把本地或远程 Agent Server 连接到可交互界面。本章进入生产部署：当 Agent 已经能在本地运行、能被 UI 调用、经过测试和评估后，如何把它发布到稳定的生产环境。

LangChain 文档给出的主要路径是 LangSmith Cloud。它为 stateful、long-running agents 提供托管基础设施，包括持久状态、后台执行、伸缩和运维能力。除了 Cloud，LangSmith 还提供 hybrid、standalone servers 和 self-hosted with control plane 等部署模式，但这页重点展示的是从 GitHub repository 部署到 LangSmith Cloud 的流程。

本章会把官方步骤整理成工程视角：部署前要准备什么，为什么代码必须 LangGraph-compatible，GitHub repository 如何进入 LangSmith Cloud，部署后如何用 Studio 验证，如何获取 API URL，以及如何用 SDK 或 REST API 调用部署后的 Agent。

## 52.1 本章要解决的问题

本地 Agent 能跑，并不代表它已经可以生产使用。生产部署至少要解决这些问题：

- Agent 服务如何长期运行；
- 多用户请求如何隔离；
- state、checkpoints 和 background execution 如何持久化；
- 部署后如何伸缩和运维；
- 前端或其他服务如何拿到稳定 API URL；
- 如何验证部署后的 graph 是否正常；
- API key、模型 key 和外部服务凭证如何配置；
- 出现错误时如何观测和排查。

LangSmith Cloud 的价值是把其中很多基础设施工作托管起来。开发者主要需要把 Agent 代码组织成可部署的 LangGraph-compatible 项目，并把代码推到 GitHub repository。

## 52.2 部署选项总览

LangChain 文档提到，LangSmith 提供多种部署选项。

| 部署模式 | 适合场景 |
| --- | --- |
| LangSmith Cloud | 希望使用托管基础设施，快速部署 stateful agents |
| Hybrid | 需要在自有网络或数据环境中保留部分控制 |
| Standalone servers | 想自己运行服务但仍使用 LangSmith 生态能力 |
| Self-hosted with control plane | 对安全、合规、网络和基础设施控制要求更高 |

这页文档重点讲 LangSmith Cloud。它适合大多数希望快速上线的团队，尤其是需要持久状态和后台执行的 LangGraph/LangChain Agent。

如果企业有严格数据驻留、私有网络或合规要求，Cloud 可能不是唯一选择，需要进一步阅读 LangSmith Deployment overview 和平台部署文档。

## 52.3 为什么生产 Agent 需要托管基础设施

普通 stateless Web API 可以把请求发给模型，返回响应后结束。但 Agent 往往不是这样。

一个生产 Agent 可能需要：

- 多轮 thread state；
- checkpointer 保存执行状态；
- human-in-the-loop interrupt 后等待恢复；
- long-running background task；
- tool execution 失败后的重试；
- streaming updates；
- trace 和 observability；
- 与前端 UI 的 stateful 会话协作。

这也是文档强调 LangSmith Cloud 适合 stateful、long-running agents 的原因。部署 Agent 不是简单把一个 Python 函数放到 serverless endpoint；它需要管理状态、线程、后台任务和执行轨迹。

## 52.4 前置条件

使用 LangSmith Cloud 部署前，需要两个账号：

| 前置条件 | 用途 |
| --- | --- |
| GitHub account | 托管 Agent 应用代码，供 LangSmith 拉取和部署 |
| LangSmith account | 创建部署、管理 deployment、打开 Studio、获取 API URL |

此外，虽然页面只列出账号要求，但从前面 Studio 和本地 server 章节可以推导，生产部署前还应准备：

- 可运行的 Agent 代码；
- `langgraph.json`；
- 项目依赖声明；
- 模型 provider keys；
- 外部服务凭证；
- 本地通过 `langgraph dev` 验证过；
- 基本 unit/integration/eval 覆盖。

官方流程中明确要求先让 app LangGraph-compatible，并参考 local server setup guide。这意味着部署前不应跳过本地 Agent Server 验证。

## 52.5 第一步：创建 GitHub Repository

LangSmith Cloud 从 GitHub repository 部署应用。因此，Agent 代码必须位于 GitHub 仓库中。公有仓库和私有仓库都支持。

部署前，应确保仓库中包含：

| 文件或目录 | 作用 |
| --- | --- |
| Agent 源码 | 定义 LangChain agent 或 LangGraph graph |
| `langgraph.json` | 声明 graph ID、Python 对象路径、依赖和环境配置 |
| 依赖文件 | `pyproject.toml`、`requirements.txt` 或等效配置 |
| README 或运行说明 | 方便团队理解部署入口 |
| 测试文件 | 验证关键行为 |

不要提交 `.env` 或任何 API keys。部署环境变量应通过 LangSmith deployment 配置或 secrets 管理方式注入。

## 52.6 LangGraph-compatible：部署前的关键要求

文档提醒，部署前要确保应用 LangGraph-compatible。这里的核心是：LangSmith Cloud 需要知道要运行哪个 graph，以及它在代码中的路径。

前面 Studio 章节已经介绍过 `langgraph.json`：

```json
{
  "dependencies": ["."],
  "graphs": {
    "agent": "./src/agent.py:agent"
  },
  "env": ".env"
}
```

其中 `graphs.agent` 对应后续 API 调用中的 assistant ID：

```text
agent
```

这也是部署后调用 API 时需要传的 graph 名称。换句话说，`langgraph.json` 不只是本地开发配置，也是部署和调用之间的契约。

## 52.7 第二步：在 LangSmith 中创建 Deployment

代码推到 GitHub 后，进入 LangSmith 创建部署。官方步骤是：

1. 登录 LangSmith。
2. 在左侧选择 Deployments。
3. 点击 `+ New Deployment`。
4. 在打开的面板中填写必要字段。
5. 连接 GitHub account。
6. 选择应用 repository。
7. 点击 Submit 部署。

如果是第一次使用，或者要添加尚未连接的私有仓库，需要点击 `Add new account` 并按提示连接 GitHub。

部署提交后，LangSmith 会拉取 repository 并构建应用。官方文档提示，部署可能需要约 15 分钟。可以在 Deployment details view 中查看状态。

## 52.8 部署时应关注哪些信息

官方页面没有展开每个表单字段，但从部署流程可以推导，创建 deployment 时至少要确认：

- 选择的是正确 repository；
- 分支或提交符合预期；
- `langgraph.json` 中 graph 路径有效；
- 依赖能够安装；
- 模型 provider keys 和外部服务 credentials 已配置；
- 部署环境与本地验证环境版本差异可控；
- 私有仓库权限已授权。

如果部署失败，通常应先检查 build logs、依赖安装、Python import path、graph 对象路径和环境变量配置。不要直接怀疑模型逻辑。

## 52.9 第三步：在 Studio 中测试部署

部署成功后，官方建议先用 Studio 测试应用。

步骤：

1. 在 LangSmith 中打开刚创建的 deployment details。
2. 点击右上角 Studio。
3. Studio 会打开并显示你的 graph。
4. 输入测试消息，检查 graph 是否能执行。

这一步非常重要。它比直接接前端或 API 更适合初次验证，因为 Studio 能展示执行细节：messages、tool calls、state、errors 和 trace。

部署后的 Studio 验证应至少覆盖：

- graph 能否启动；
- 模型 provider 是否可用；
- tool calls 是否能执行；
- store/checkpointer 是否可用；
- streaming 是否正常；
- 高风险路径是否按预期 interrupt；
- 多轮 thread 是否保留状态。

## 52.10 第四步：获取 API URL

验证成功后，需要获取 deployment API URL。官方步骤是：

1. 在 Deployment details view 中找到 API URL。
2. 点击 URL 复制到剪贴板。

这个 URL 是前端、后端服务或 SDK 调用部署 Agent 的入口。上一章 Agent Chat UI 中填写的 Deployment URL，就可以使用这里拿到的 API URL。

部署后的 API URL 不应硬编码到多个地方。建议放在前端环境变量、后端配置或 service discovery 中，便于切换 staging、production 等环境。

## 52.11 第五步：用 LangGraph SDK 测试 API

官方文档给出 Python SDK 调用方式。先安装：

```bash
pip install langgraph-sdk
```

然后创建 client 并 stream run：

```python
from langgraph_sdk import get_sync_client

client = get_sync_client(
    url="your-deployment-url",
    api_key="your-langsmith-api-key",
)

for chunk in client.runs.stream(
    None,
    "agent",
    input={
        "messages": [{
            "role": "human",
            "content": "What is LangGraph?",
        }],
    },
    stream_mode="updates",
):
    print(f"Receiving new event of type: {chunk.event}...")
    print(chunk.data)
```

这里有几个关键点：

| 参数 | 含义 |
| --- | --- |
| `url` | Deployment API URL |
| `api_key` | LangSmith API key |
| `None` | Threadless run；不绑定具体 thread |
| `"agent"` | graph 名称，来自 `langgraph.json` |
| `input.messages` | 给 Agent 的输入消息 |
| `stream_mode="updates"` | 以更新事件流方式接收结果 |

如果要做多轮会话，通常需要创建或指定 thread，而不是一直使用 threadless run。文档示例用 threadless run 是为了快速测试 API 是否通。

## 52.12 REST API 调用方式

除了 Python SDK，也可以用 REST API 调用部署。官方示例使用 `/runs/stream`：

```bash
curl -s --request POST \
  --url <DEPLOYMENT_URL>/runs/stream \
  --header 'Content-Type: application/json' \
  --header "X-Api-Key: <LANGSMITH_API_KEY>" \
  --data '{
    "assistant_id": "agent",
    "input": {
      "messages": [
        {
          "role": "human",
          "content": "What is LangGraph?"
        }
      ]
    },
    "stream_mode": "updates"
  }'
```

REST API 适合前端、非 Python 后端、自动化脚本和第三方集成。需要注意：

- `assistant_id` 必须对应 graph ID；
- header 中要带正确 API key；
- `stream_mode` 影响返回事件形态；
- 前端直接调用时要考虑密钥暴露问题，通常应通过后端代理或安全鉴权层。

不要把 LangSmith API key 直接暴露在不可信浏览器环境中。

## 52.13 Deployment URL 与 Agent Chat UI 的关系

上一章讲 Agent Chat UI 时，用户需要填写 Deployment URL 和 Graph ID。部署完成后，这两个值分别来自：

| Agent Chat UI 配置 | 来源 |
| --- | --- |
| Deployment URL | LangSmith Deployment details 中的 API URL |
| Graph ID | `langgraph.json` 中 `graphs` 的 key，例如 `agent` |

这形成了开发到生产的闭环：

1. 本地用 `langgraph dev` 启动 Agent Server。
2. Agent Chat UI 连接 `http://localhost:2024`。
3. 代码推到 GitHub。
4. LangSmith Cloud 部署。
5. Agent Chat UI 改连部署 API URL。

这样前端无需理解部署内部细节，只要换 endpoint 即可。

## 52.14 生产部署前的检查表

部署前建议检查：

| 检查项 | 推荐判断 |
| --- | --- |
| 本地是否能运行 | `langgraph dev` 成功 |
| Studio 是否验证过 | 本地和部署后都应能打开 graph |
| `langgraph.json` 是否正确 | graph ID、对象路径、依赖都准确 |
| 依赖是否完整 | 生产构建能安装所有包 |
| Secrets 是否安全 | API keys 不进 Git，通过部署环境配置 |
| 测试是否通过 | 至少 unit tests 和关键 integration tests |
| Evals 是否有基线 | 关键 Agent 行为有参考分数 |
| State 是否持久化 | 需要多轮、interrupt、background task 时重点确认 |
| 前端连接是否正确 | Agent Chat UI 或业务 UI 使用部署 API URL |
| Observability 是否开启 | 部署后能查看 traces、errors、latency |

部署 Agent 不能只看“构建成功”。真正上线前，应确认业务路径、状态、工具、密钥和观测都可用。

## 52.15 部署后的运维关注点

部署成功只是开始。生产 Agent 还需要持续运维。

重点包括：

- trace 是否能看到完整执行路径；
- 外部工具失败率；
- 模型调用延迟和成本；
- streaming 是否稳定；
- interrupted threads 是否被及时处理；
- memory/store 是否增长过快；
- 用户反馈和失败样本是否回流到 eval dataset；
- prompt、tool 和模型版本变更是否有发布流程。

LangSmith Cloud 托管了基础设施，但 Agent 的业务质量仍然需要团队维护。部署后应结合下一章 Observability，对真实运行数据做持续监控和回归分析。

## 本章小结

Deployment 章节说明了如何把 LangChain Agent 发布到生产环境。官方主线是 LangSmith Cloud：把 LangGraph-compatible Agent 代码推到 GitHub repository，在 LangSmith Deployments 中创建 deployment，部署完成后用 Studio 验证 graph，再获取 API URL，通过 LangGraph SDK 或 REST API 调用。

本章最重要的判断有三点。第一，生产 Agent 通常是 stateful 和 long-running 的，部署需要考虑持久状态、后台执行和运维能力。第二，`langgraph.json` 是本地开发、部署和 API 调用之间的关键契约，graph ID 会出现在 SDK、REST API 和 Agent Chat UI 配置中。第三，部署成功后必须通过 Studio、SDK/REST API、测试和观测确认真实可用，而不是只看构建完成。

读完这一章后，读者应该能理解 LangSmith Cloud 的部署流程，知道如何准备 GitHub repository、创建 deployment、验证部署、获取 API URL，并把部署后的 Agent 接入前端或后端服务。

## 参考资料

- LangChain Docs: Deployment  
  https://docs.langchain.com/oss/python/langchain/deploy
- LangSmith Deployment overview  
  https://docs.smith.langchain.com/deployment
- LangChain Docs: LangSmith Studio  
  https://docs.langchain.com/oss/python/langchain/studio
- LangChain Docs: Agent Chat UI  
  https://docs.langchain.com/oss/python/langchain/ui
- LangGraph SDK  
  https://github.com/langchain-ai/langgraph/tree/main/libs/sdk-py
- LangChain Docs: Observability  
  https://docs.langchain.com/oss/python/langchain/observability
