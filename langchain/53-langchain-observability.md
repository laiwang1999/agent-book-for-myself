# 第 53 章 Observability：用 LangSmith 看清 Agent 的真实执行过程

## 导读

这一章对应 LangChain 官方文档中的 LangSmith Observability 页面。上一章讲 Deployment，说明如何把 Agent 发布到 LangSmith Cloud，并通过 SDK、REST API 或 Agent Chat UI 调用。部署之后，真正的问题变成：Agent 在生产环境里到底做了什么？它调用了哪些工具？生成了什么 prompt？哪个步骤慢？哪个请求失败？用户问题为什么得到这个回答？

Observability 解决的是这些运行时可见性问题。LangChain agents 通过 `create_agent` 创建后，天然支持 LangSmith tracing。只要设置环境变量，LangSmith 就可以记录 Agent 执行的每一步：初始用户输入、模型交互、tool calls、tool results、决策点和最终响应。

本章会把官方页面的内容整理成生产工程视角：如何启用 tracing，什么时候选择性追踪，如何把 trace 写到不同 project，如何用 tags 和 metadata 让 trace 可搜索、可分组、可分析，以及为什么 observability 是 Agent 上线后的基础能力。

## 53.1 本章要解决的问题

Agent 的生产问题通常很难只靠最终回答定位。例如用户反馈“它发错邮件了”，你需要知道：

- 模型是否生成了错误收件人；
- tool call 参数是否正确；
- send_email 工具是否修改了参数；
- 外部邮件服务是否返回异常；
- 用户输入是否存在歧义；
- system prompt 是否要求先确认；
- 这次运行使用的是哪个版本；
- 该问题是否只发生在某个用户、某个 session 或某个环境。

如果没有 trace，你只能猜。Observability 的目标是让每次 Agent 执行都有可回放、可搜索、可分析的运行记录。

对于 Agent 系统，observability 至少要覆盖四类信息：

| 信息类型 | 用途 |
| --- | --- |
| 模型交互 | 看清 prompt、messages、model output |
| 工具调用 | 看清 tool name、arguments、return value、error |
| 状态与流程 | 看清 graph node、decision point、interrupt、thread |
| 元数据 | 按用户、session、环境、版本、业务域分组分析 |

LangSmith tracing 提供了这些信息的基础记录能力。

## 53.2 Trace：Agent 执行的结构化记录

官方文档把 trace 描述为记录 Agent 执行每一步的数据。它从初始用户输入开始，到最终响应结束，中间包括所有 tool calls、model interactions 和 decision points。

这对 Agent 很关键，因为 Agent 的行为是过程性的。最终回答只是一条消息，但真正的质量取决于执行路径。

例如一个请求：

```text
Search for the latest AI news and email a summary to john@example.com
```

从外部看，用户只看到“邮件已发送”。但 trace 应该能回答：

1. Agent 是否先调用了 `search_web`；
2. 搜索 query 是什么；
3. search tool 返回了什么；
4. Agent 如何组织 summary；
5. Agent 是否调用了 `send_email`；
6. email 的 to、subject、body 是什么；
7. tool 是否成功；
8. 最终回复是什么。

这就是 trace 与普通日志的区别。普通日志往往是自由文本；trace 是围绕 Agent 执行结构组织的事件树。

## 53.3 启用 tracing：两个环境变量

LangChain agents 自动支持 LangSmith tracing。启用方式很简单，设置两个环境变量：

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=<your-api-key>
```

其中：

| 环境变量 | 作用 |
| --- | --- |
| `LANGSMITH_TRACING` | 控制是否启用 tracing |
| `LANGSMITH_API_KEY` | 让应用把 trace 写入 LangSmith |

启用后，不需要额外代码。按平时方式运行 agent，trace 会自动记录到 LangSmith。

这意味着 observability 应该从开发早期就接入，而不是等到生产出问题后再补。只要 trace 开启，Studio、测试、部署和线上运行都可以围绕同一套可观测数据协作。

## 53.4 Quickstart：无需额外代码记录 trace

官方 quickstart 使用一个带两个工具的 Agent：

```python
from langchain.agents import create_agent

def send_email(to: str, subject: str, body: str):
    """Send an email to a recipient."""
    return f"Email sent to {to}"

def search_web(query: str):
    """Search the web for information."""
    return f"Search results for: {query}"

agent = create_agent(
    model="gpt-5.5",
    tools=[send_email, search_web],
    system_prompt="You are a helpful assistant that can send emails and search the web.",
)

response = agent.invoke({
    "messages": [{
        "role": "user",
        "content": "Search for the latest AI news and email a summary to john@example.com",
    }]
})
```

只要环境变量已配置，这次执行就会被记录到 LangSmith。开发者可以查看模型怎样决定搜索、怎样调用邮件工具，以及每一步的输入输出。

默认情况下，trace 会写入名为 `default` 的 project。如果团队有多个应用或环境，应主动配置 project 名称，避免所有 trace 混在一起。

## 53.5 选择性追踪：不是所有调用都必须记录

有时你不想全局开启 tracing，而只想追踪某些调用。LangSmith 提供 `tracing_context` context manager。

```python
import langsmith as ls

with ls.tracing_context(enabled=True):
    agent.invoke({
        "messages": [{"role": "user", "content": "Send a test email to alice@example.com"}]
    })

agent.invoke({
    "messages": [{"role": "user", "content": "Send another email"}]
})
```

如果没有设置全局 `LANGSMITH_TRACING`，只有 `tracing_context(enabled=True)` 包裹的调用会被记录。

选择性追踪适合：

- 本地调试某个案例；
- 只追踪关键路径；
- 避免记录敏感或高频低价值调用；
- 控制 trace 量和存储成本；
- 在测试中只记录需要分析的样本。

不过生产环境通常建议对关键 Agent 执行开启 tracing，否则事后很难定位问题。是否全量追踪，需要结合数据敏感性、成本、流量和合规要求决定。

## 53.6 Project：把 trace 放进正确的归档空间

LangSmith project 用于组织 trace。官方文档给出两种设置方式：静态和动态。

静态方式使用环境变量：

```bash
export LANGSMITH_PROJECT=my-agent-project
```

动态方式使用 `tracing_context`：

```python
import langsmith as ls

with ls.tracing_context(project_name="email-agent-test", enabled=True):
    response = agent.invoke({
        "messages": [{"role": "user", "content": "Send a welcome email"}]
    })
```

Project 命名应该服务于分析。常见方式：

| Project 维度 | 示例 |
| --- | --- |
| 应用 | `customer-support-agent` |
| 环境 | `support-agent-prod`、`support-agent-staging` |
| 实验 | `email-agent-test` |
| 团队 | `growth-agent-prod` |
| 版本 | 结合 tags，而不是 project 名无限扩散 |

不要把所有应用都写到 `default`。当 trace 数量增长后，没有清晰 project 会严重影响排查效率。

## 53.7 Metadata 与 Tags：让 trace 可搜索、可分组

官方文档支持在 agent invocation 的 `config` 中添加 `tags` 和 `metadata`：

```python
response = agent.invoke(
    {"messages": [{"role": "user", "content": "Send a welcome email"}]},
    config={
        "tags": ["production", "email-assistant", "v1.0"],
        "metadata": {
            "user_id": "user_123",
            "session_id": "session_456",
            "environment": "production",
        },
    },
)
```

也可以在 `tracing_context` 中设置：

```python
with ls.tracing_context(
    project_name="email-agent-test",
    enabled=True,
    tags=["production", "email-assistant", "v1.0"],
    metadata={
        "user_id": "user_123",
        "session_id": "session_456",
        "environment": "production",
    },
):
    response = agent.invoke(...)
```

Tags 和 metadata 是生产可观测性的关键。没有它们，trace 只是单条运行记录；有了它们，你才能回答：

- 某个版本是否错误率上升；
- 某个用户是否反复失败；
- staging 和 production 行为是否不同；
- 哪些 session 触发了高风险工具；
- 新 prompt v1.1 是否比 v1.0 慢。

## 53.8 Tags 与 Metadata 的设计

Tags 更适合少量分类标签；metadata 更适合结构化字段。

| 类型 | 适合内容 |
| --- | --- |
| Tags | `production`、`email-assistant`、`v1.0`、`experiment-a` |
| Metadata | `user_id`、`session_id`、`tenant_id`、`environment`、`model_version` |

建议保持 metadata 字段稳定。不要今天叫 `user_id`，明天叫 `uid`，后天叫 `userId`。字段名漂移会影响搜索和聚合分析。

常见 metadata：

- `user_id`
- `tenant_id`
- `session_id`
- `thread_id`
- `environment`
- `app_version`
- `prompt_version`
- `model`
- `route`
- `feature_flag`

注意隐私和合规。Metadata 中不一定要直接放 PII，可以放内部匿名 ID 或 hash。尤其是生产 trace，如果可能包含敏感数据，必须结合团队的数据治理策略。

## 53.9 Observability 如何支撑 Debug

当 Agent 出问题时，trace 是第一诊断材料。

常见排查路径：

1. 找到用户反馈对应的 trace。
2. 查看用户输入和 session metadata。
3. 查看 system prompt 和 messages。
4. 查看模型是否选择了正确工具。
5. 查看 tool arguments 是否正确。
6. 查看 tool result 是否符合预期。
7. 查看最终回答是否忠实于工具结果。
8. 对比同类成功 trace，找差异。

这种排查比看日志更直接。因为 Agent 错误常常发生在“模型选择”与“工具执行”之间，普通日志很难还原完整上下文。

## 53.10 Observability 如何支撑 Evals

上一章讲 Agent Evals。Trace 可以成为 eval dataset 的来源。

当线上发现失败样本时，可以把对应 trace 转成评估样本：

- 用户输入作为 `input`；
- 真实轨迹作为失败案例；
- 期望工具调用作为 reference trajectory；
- 失败原因写入 rubric；
- 添加 tags，例如 `regression`、`tool-selection`、`safety`。

这样，下次修改 prompt 或工具描述时，就能在 eval suite 中复测该案例。Observability 和 Evals 的关系是闭环：trace 发现问题，eval 固化问题，后续版本防止回归。

## 53.11 Observability 如何支撑 Monitoring

生产监控不只看服务是否 200 OK。Agent 还需要看行为指标。

可以从 trace 中分析：

| 指标 | 含义 |
| --- | --- |
| tool call rate | 每类工具被调用频率 |
| error rate | 模型、工具、外部 API 失败率 |
| latency | 总耗时和各步骤耗时 |
| token usage | 输入输出 token 和成本 |
| interrupt rate | HITL 触发频率 |
| retry rate | 工具或模型重试频率 |
| route distribution | Router 或多 Agent 分发比例 |
| user/session failure pattern | 哪些用户或场景失败更多 |

这些指标帮助你判断系统是否稳定、成本是否异常、某个工具是否退化、某个新版本是否导致更多错误。

## 53.12 与 Studio、Deployment、Tests 的关系

Observability 不是孤立功能，它贯穿整个 Agent 生命周期。

| 阶段 | 相关章节 | Observability 的作用 |
| --- | --- | --- |
| 本地开发 | Studio | 查看 prompt、tool、state，快速调试 |
| 测试 | Test / Evals | 保存测试轨迹，比较实验结果 |
| 部署 | Deployment | 验证生产 graph 的真实运行 |
| 线上运行 | Observability | 监控错误、延迟、成本和行为模式 |

可以把 Studio 看成本地调试入口，把 LangSmith traces 看成贯穿开发、测试、部署和生产的统一记录层。

## 53.13 安全与隐私边界

Trace 可能包含用户输入、模型输出、工具参数和工具返回值，因此必须考虑敏感数据。

建议：

- 明确哪些环境允许 tracing；
- 对敏感应用使用选择性 tracing；
- 不在 metadata 中放明文敏感数据；
- 对工具返回做脱敏；
- 在日志和 trace 中避免记录 API key、token、密码；
- 为 trace 访问设置团队权限；
- 根据合规要求设置保留期限。

Observability 的价值很大，但不能以泄漏数据为代价。上线前应和安全、隐私或合规要求一起设计。

## 53.14 实现检查表

接入 LangSmith Observability 时，可以按下面顺序检查。

| 检查项 | 推荐判断 |
| --- | --- |
| LangSmith 账号是否准备 | 需要账号和 API key |
| tracing 是否开启 | `LANGSMITH_TRACING=true` |
| API key 是否安全 | 通过环境变量或 secrets 注入 |
| project 是否明确 | 不要长期使用 `default` 混合所有应用 |
| 是否需要选择性追踪 | 用 `tracing_context(enabled=True/False)` 控制 |
| tags 是否稳定 | 用于环境、版本、应用类型 |
| metadata 是否结构化 | user/session/tenant/thread/version 等字段稳定 |
| 是否避免敏感数据 | 不记录 key、token、密码和不必要 PII |
| trace 是否能定位问题 | 包含工具、模型、状态和决策点 |
| 是否与 evals 闭环 | 失败 trace 回流为评估样本 |
| 是否监控成本和延迟 | token、latency、tool error 都应可分析 |

Observability 的目标不是收集越多越好，而是让团队能在问题发生时快速回答“发生了什么、为什么发生、影响了谁、如何防止再次发生”。

## 本章小结

LangSmith Observability 为 LangChain Agent 提供 tracing 能力。只要设置 `LANGSMITH_TRACING=true` 和 `LANGSMITH_API_KEY`，通过 `create_agent` 构建的 Agent 就可以自动记录执行过程，包括用户输入、模型交互、tool calls、tool results、decision points 和最终响应。

本章最重要的判断有三点。第一，Agent 的可观测性必须围绕 execution trace，而不是只看最终回答或普通日志。第二，project、tags 和 metadata 决定 trace 能否在生产环境中被有效搜索、分组和分析。第三，observability 与 debug、evals、deployment 和 monitoring 形成闭环：线上 trace 发现问题，失败样本进入 evals，版本变化再通过 trace 和指标持续验证。

读完这一章后，读者应该能为 LangChain Agent 开启 LangSmith tracing，知道如何选择性追踪、按 project 归档、添加 tags 和 metadata，并理解 observability 在生产 Agent 运维中的核心价值。

## 参考资料

- LangChain Docs: LangSmith Observability  
  https://docs.langchain.com/oss/python/langchain/observability
- LangSmith Docs  
  https://docs.smith.langchain.com/
- LangSmith Traces  
  https://docs.smith.langchain.com/observability
- LangChain Docs: LangSmith Studio  
  https://docs.langchain.com/oss/python/langchain/studio
- LangChain Docs: Agent Evals  
  https://docs.langchain.com/oss/python/langchain/test/evals
- LangChain Docs: Deployment  
  https://docs.langchain.com/oss/python/langchain/deploy
