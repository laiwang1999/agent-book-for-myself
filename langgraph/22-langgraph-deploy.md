# 第 22 章 Deployment：把 LangGraph Agent 从本地推向生产

## 导读

这一章对应 LangGraph 官方文档中的 Deployment 页面。前面几章已经讲了本地开发、Studio、Agent Chat UI、测试和 backward compatibility；这些内容解决的是“如何开发、调试和验证”。Deployment 则回答另一个问题：当 Agent 准备上线时，如何把它部署到可被用户和系统调用的生产环境。

LangGraph Agent 和普通无状态 API 不同。它可能有 thread、checkpoint、interrupt、background execution、long-running run、store 和 streaming。因此，部署不是简单把 Python 函数放到服务器上。你需要选择一个能承载有状态、长运行 Agent 的运行模型。官方页面重点介绍 LangSmith Cloud，也提示还有 hybrid、standalone servers 和 self-hosted control plane 等部署选项。

## 22.1 本章要解决的问题

从本地 Agent 走向生产时，至少要解决这些问题：

| 问题 | 部署阶段的回答 |
| --- | --- |
| Agent 代码放在哪里 | 放在 GitHub repository，并让部署平台从仓库构建。 |
| 运行环境由谁管理 | LangSmith Cloud 可托管 infrastructure、scaling 和 operations。 |
| 如何验证部署后的 graph | 在 Deployment 详情页打开 Studio 测试。 |
| 前端或调用方如何访问 | 获取 deployment API URL。 |
| 如何通过代码调用 | 使用 `langgraph-sdk` 或 REST API。 |
| 如何确认 graph 名称 | 使用 `langgraph.json` 中定义的 graph key，例如 `agent`。 |

这些问题串起来，就是 LangGraph 的最小生产部署路径。

## 22.2 部署模型：Cloud、Hybrid、Standalone 与 Self-hosted

官方文档指出，LangSmith 提供多种部署模式。Deployment 页面主要讲 LangSmith Cloud，但也提到其他选项。

| 部署模型 | 适合场景 |
| --- | --- |
| LangSmith Cloud | 希望由 LangSmith 托管基础设施、扩缩容和运行管理。 |
| Hybrid | 需要在企业环境中保留部分控制，但仍使用 LangSmith 能力。 |
| Standalone servers | 更偏向自己管理 agent server 运行环境。 |
| Self-hosted with control plane | 对数据、网络、合规和控制面有更强要求的团队。 |

本章关注 Cloud quickstart，因为它是官方页面的主线。真实项目中，应根据数据敏感度、合规要求、团队运维能力和部署网络环境选择模型。

## 22.3 LangSmith Cloud 的定位

LangSmith Cloud 提供的是 fully managed infrastructure，适合 stateful、long-running agents。它解决的不是单次函数调用，而是 Agent 运行生命周期：

- 长时间运行。
- 后台执行。
- 持久化 state。
- 线程管理。
- Studio 调试。
- API 调用。
- 运维与扩展。

这和普通 serverless function 的默认假设不同。很多 Agent 需要等待工具、等待人工审批、恢复 checkpoint 或 streaming 输出。部署平台必须理解这些运行特征。

## 22.4 部署前提

官方文档列出的前提很少：

| 前提 | 说明 |
| --- | --- |
| GitHub account | 代码需要放在 GitHub repository 中。 |
| LangSmith account | 用于创建和管理 deployment。 |

但从工程角度，还应该额外确认：

- 本地项目已经能通过 `langgraph dev` 启动。
- `langgraph.json` 中声明了正确的 `graphs`。
- 依赖文件可被构建系统识别，例如 `pyproject.toml` 或 `requirements.txt`。
- 所需环境变量已经整理清楚。
- 不应提交 `.env` 中的真实密钥。
- 高风险工具在生产中有权限控制和幂等保护。
- 测试覆盖关键 graph path、interrupt path 和 tool path。

部署前如果本地 server 都不能稳定运行，Cloud 部署只会把本地问题搬到远端。

## 22.5 第一步：创建 GitHub Repository

官方部署流程第一步是把应用代码放入 GitHub repository。公有仓库和私有仓库都支持。

在推送前，应确保仓库包含：

```text
my-agent/
├── src/
│   └── agent.py
├── langgraph.json
├── pyproject.toml 或 requirements.txt
└── README.md
```

其中 `langgraph.json` 是部署平台识别 Agent 的关键文件。例如：

```json
{
  "dependencies": ["."],
  "graphs": {
    "agent": "./src/agent.py:agent"
  },
  "env": ".env"
}
```

注意：生产部署时，真实环境变量通常不应该依赖仓库里的 `.env`。仓库可以提供 `.env.example`，真实密钥应在部署平台的环境变量配置中管理。

## 22.6 部署前本地兼容性检查

官方页面建议先确保 app 与 LangGraph local server setup 兼容。最直接的检查是：

```bash
langgraph dev
```

本地检查目标包括：

- `langgraph.json` 能被读取。
- graph object 能被导入。
- 所有依赖都能安装或 import。
- 必要环境变量存在。
- 通过 Studio 或 API 能发起一次基本 run。
- Graph ID 与 `langgraph.json` 中 key 一致。

这一步能提前发现多数部署失败原因，例如路径写错、模块导入失败、依赖缺失、Python 版本不匹配、API key 缺失。

## 22.7 第二步：在 LangSmith 创建 Deployment

官方流程如下：

1. 登录 LangSmith。
2. 在左侧 sidebar 选择 Deployments。
3. 点击 `+ New Deployment`。
4. 连接 GitHub account。
5. 选择应用所在 repository。
6. 点击 Submit 开始部署。

如果是第一次使用 GitHub 或添加新的私有仓库，需要先点击 Add new account 并完成 GitHub 连接授权。

提交后，部署会进入构建与发布流程。官方页面提示，这个过程可能需要大约 15 分钟。你可以在 Deployment details view 中查看状态。

## 22.8 第三步：用 Studio 测试部署结果

部署完成后，官方推荐先在 Studio 中测试：

1. 打开刚创建的 deployment。
2. 进入 deployment details。
3. 点击右上角 Studio。
4. 在 Studio 中查看 graph 并发送测试输入。

这一步很重要，因为它比直接写 API 调用更直观。Studio 能展示 graph 是否加载成功、消息是否进入正确 graph、工具调用是否正常、异常在哪个节点发生。

如果 Studio 都无法跑通，先不要接前端或生产调用方。应该先修复部署、环境变量、graph 入口或运行时错误。

## 22.9 第四步：获取 Deployment API URL

部署测试通过后，需要获取 API URL。官方页面说明，可以在 Deployment details view 中点击 API URL 复制。

这个 URL 是后续调用方的入口：

- 后端服务可以用 SDK 调用。
- 前端 Agent Chat UI 可以填入 Deployment URL。
- 自动化任务可以用 REST API 发起 run。
- 集成测试可以指向该 deployment。

同时还要确认 graph 名称。API 调用中的 assistant ID 或 graph name 通常来自 `langgraph.json` 的 `graphs` key。例如：

```json
{
  "graphs": {
    "agent": "./src/agent.py:agent"
  }
}
```

那么调用时使用的名称就是 `agent`。

## 22.10 第五步：用 Python SDK 测试 API

官方页面给出 `langgraph-sdk` 示例。先安装 SDK：

```bash
pip install langgraph-sdk
```

然后发送消息：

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
        "messages": [
            {
                "role": "human",
                "content": "What is LangGraph?",
            }
        ],
    },
    stream_mode="updates",
):
    print(f"Receiving new event of type: {chunk.event}...")
    print(chunk.data)
```

这里几个参数要看清：

| 参数 | 含义 |
| --- | --- |
| `url` | deployment API URL。 |
| `api_key` | LangSmith API key。 |
| 第一个 `None` | Threadless run，不绑定已有 thread。 |
| `"agent"` | graph 名称，来自 `langgraph.json`。 |
| `input` | 发送给 Agent 的输入 state。 |
| `stream_mode="updates"` | 以 updates 形式流式返回。 |

如果要测试多轮对话、interrupt 或 thread 恢复，就不应该一直用 threadless run，而要创建或指定 thread。

## 22.11 用 REST API 测试

官方页面也给出 REST 调用形式，核心 endpoint 是：

```text
POST <DEPLOYMENT_URL>/runs/stream
```

请求体结构类似：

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
  "stream_mode": "updates"
}
```

请求头需要包含：

```text
Content-Type: application/json
X-Api-Key: <LANGSMITH_API_KEY>
```

REST API 适合非 Python 系统集成，例如 Node.js 后端、内部平台、CI smoke test 或 API 网关。

## 22.12 部署后的最小 Smoke Test

部署完成后，不应只看“状态显示成功”。建议做一组最小 smoke test：

| 测试 | 目的 |
| --- | --- |
| Studio run | 确认 graph 能打开并运行。 |
| SDK stream | 确认 Python 客户端能连接。 |
| REST stream | 确认通用 HTTP 调用可用。 |
| Tool path | 确认关键工具依赖和环境变量正常。 |
| Interrupt path | 确认暂停与恢复可用。 |
| Error path | 确认错误能返回和追踪。 |
| Threaded run | 确认 thread state 能持久化。 |

这组测试能覆盖本地能跑但部署失败的常见问题：密钥缺失、网络访问受限、工具环境不一致、Graph ID 写错、stream endpoint 行为不符合预期。

## 22.13 与 Agent Chat UI 的连接

上一章讲过 Agent Chat UI。部署完成后，Agent Chat UI 的关键输入就是：

- Deployment URL。
- Graph ID。
- 可选 API key 或认证信息。

如果本地使用：

```text
http://localhost:2024
```

部署后就替换成 LangSmith Deployment API URL。

工程上要注意，浏览器端直接持有 API key 可能不适合生产。实际产品通常需要自己的后端代理或认证层：

```mermaid
flowchart LR
  U["用户浏览器"] --> F["你的应用后端"]
  F --> A["LangGraph Deployment API"]
```

这样可以由应用后端控制用户身份、权限、速率限制和敏感密钥，而不是把所有访问能力暴露给浏览器。

## 22.14 环境变量与密钥管理

部署时最容易出问题的是环境变量。Agent 可能依赖：

- LLM provider API key。
- LangSmith API key。
- 数据库 URL。
- 外部工具 API key。
- Feature flags。
- 业务系统 endpoint。

建议：

- 仓库只提交 `.env.example`，不提交真实 `.env`。
- 在部署平台配置真实环境变量。
- 区分 dev、staging、production。
- 对高风险工具使用单独的生产密钥。
- 密钥轮换后做一次部署 smoke test。
- 日志和 trace 中不要输出完整密钥。

LangGraph 部署失败很多时候不是代码错，而是本地 `.env` 有值、远端环境没配。

## 22.15 Stateful Agent 的部署关注点

部署 LangGraph Agent 时，要特别关注 stateful 行为：

| 能力 | 部署关注点 |
| --- | --- |
| Checkpoints | 是否使用生产可持久化后端，是否能跨实例恢复。 |
| Threads | thread ID 如何生成、传递、鉴权。 |
| Interrupts | 暂停后谁来 resume，UI 或业务系统如何发现 pending interrupts。 |
| Background execution | 长运行任务是否有超时和重试策略。 |
| Stores | long-term memory 是否有命名空间隔离和删除策略。 |
| Streaming | 调用方是否能稳定消费 stream。 |
| Backward compatibility | 新部署是否兼容旧 checkpoint。 |

这些问题不是 Cloud quickstart 的每一步都会展开，但是真正上线时必须逐项确认。

## 22.16 发布与升级策略

LangGraph Agent 上线后会不断迭代。部署新版本前，应结合第 19 章 Backward Compatibility 做检查：

- 是否删除或重命名 node。
- 是否修改 state schema。
- 是否新增无默认值字段。
- 是否改变旧线程的业务路径。
- 是否修改 Functional API 中 task / interrupt 顺序。
- 是否仍有 interrupted 或 busy threads。

如果变更可能影响旧线程，可以采用：

- 增量新增而不是直接替换。
- flow version 分支。
- 新 graph name / new deployment。
- 等待旧线程 drain。
- staging 环境用旧 checkpoint 做恢复测试。

部署不是一次性动作，而是长期演进过程。Agent 越有状态，升级策略越重要。

## 22.17 本章在整组资料中的位置

Deployment 是 LangGraph 生产路径的落地点。

- Application Structure 决定部署项目是否清晰。
- Local Server 是部署前的本地兼容性验证。
- Studio 用于部署后快速测试 graph。
- Agent Chat UI 使用 Deployment URL 连接生产 Agent。
- Testing 提供部署前自动化回归。
- Backward Compatibility 约束部署新版本时对旧线程的影响。
- Observability 负责部署后的运行监控和问题排查。

学完本章后，读者应该能把 LangGraph 部署理解成一条链路：本地可运行、代码入仓、Cloud 部署、Studio 验证、API URL 调用、前端接入、生产 smoke test、持续升级。

## 本章小结

LangGraph Deployment 页面给出的主路径是 LangSmith Cloud：把 Agent 项目放入 GitHub repository，在 LangSmith Deployments 中创建新 deployment，连接仓库并提交部署；部署完成后在 Studio 中测试 graph，复制 API URL，再用 `langgraph-sdk` 或 REST API 调用 `/runs/stream`。

工程上，部署 LangGraph Agent 要比部署普通无状态 API 多考虑 stateful runtime：checkpoint、thread、interrupt、background run、streaming、store、环境变量和 backward compatibility。最稳妥的流程是先确保 `langgraph dev` 本地通过，再部署到 Cloud，随后用 Studio、SDK、REST 和关键业务路径做 smoke test，最后再接入前端或上游系统。

## 参考资料

- LangChain Docs: [Deployment](https://docs.langchain.com/oss/python/langgraph/deploy)
- LangChain Docs: [Local server](https://docs.langchain.com/oss/python/langgraph/local-server)
- LangChain Docs: [LangSmith Studio](https://docs.langchain.com/oss/python/langgraph/studio)
- LangChain Docs: [Agent Chat UI](https://docs.langchain.com/oss/python/langgraph/ui)
- LangChain Docs: [Backward compatibility](https://docs.langchain.com/oss/python/langgraph/backward-compatibility)
- LangChain Docs: [LangSmith Observability](https://docs.langchain.com/oss/python/langgraph/observability)
