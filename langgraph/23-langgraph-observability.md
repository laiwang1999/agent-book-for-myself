# 第 23 章 LangSmith Observability：让 LangGraph Agent 的执行过程可追踪

## 导读

这一章对应 LangGraph 官方文档中的 LangSmith Observability 页面。前面几章已经讲了部署、UI、Studio、测试和 backward compatibility。部署之后，系统真正进入生产运行，新的问题会出现：Agent 出错时如何定位？响应变慢时如何分析？工具调用失败时如何知道上下文？用户投诉结果不对时如何复盘执行链路？

LangSmith Observability 解决的是运行可见性问题。它把一次 Agent 调用拆成一系列 traces 和 runs，让开发者能看到从输入到输出经历了哪些步骤。对 LangGraph 这种有状态、可中断、可恢复、可能包含多个 tool call 的系统来说，可观测性不是锦上添花，而是生产运维的基础。

## 23.1 本章要解决的问题

一个 Agent 在本地 demo 中看起来能跑，进入生产后却可能遇到：

- 用户输入触发了意外 tool call。
- Tool 参数被模型构造错。
- 某个节点延迟异常。
- 某次调用 token 成本过高。
- Interrupt 没有被正确恢复。
- 某个用户的 thread state 异常。
- 生产错误只在少量输入上出现，难以复现。
- Trace 中可能包含敏感数据，需要脱敏。

LangSmith Observability 的核心回答是：启用 tracing，把每次执行拆成可查看、可过滤、可标注的运行记录。

## 23.2 Trace 与 Run 的基本概念

官方文档给出一个关键定义：trace 是应用从 input 到 output 所经历的一系列步骤；每个单独步骤用 run 表示。

可以理解为：

```mermaid
flowchart TD
  A["Trace: 一次完整 Agent 调用"] --> B["Run: graph invocation"]
  B --> C["Run: model call"]
  B --> D["Run: tool call"]
  B --> E["Run: node execution"]
  B --> F["Run: parser / chain / custom step"]
```

Trace 让你看到全局路径，run 让你看到局部步骤。

在 LangGraph 中，这通常对应：

- graph run。
- node run。
- LLM run。
- tool run。
- subgraph run。
- retriever 或其他 chain run。

这比普通日志更有结构。日志通常是按时间散落的文本；trace 则保留父子关系、输入输出、tags、metadata、latency 和错误信息。

## 23.3 LangSmith Observability 能做什么

官方页面说明，启用 tracing 后，可以用 LangSmith 做三类事情：

| 能力 | 说明 |
| --- | --- |
| Debug locally running application | 调试本地运行的应用。 |
| Evaluate application performance | 评估应用性能。 |
| Monitor application | 监控生产应用。 |

对 Agent 项目来说，这三类能力对应不同阶段：

- 开发阶段：看 prompt、tool call、节点状态，快速定位行为问题。
- 测试阶段：比较不同输入或版本的表现。
- 生产阶段：监控错误、延迟、成本和异常执行路径。

这也是 Observability 与 Studio 的关系：Studio 更偏交互式调试，LangSmith traces 更偏长期记录、分析和监控。

## 23.4 使用前提

官方文档列出两个前提：

| 前提 | 说明 |
| --- | --- |
| LangSmith account | 需要注册或登录 LangSmith。 |
| LangSmith API key | 需要创建 API key，并配置到应用环境中。 |

这些前提看起来简单，但生产项目还要补充几个问题：

- API key 放在哪里。
- 不同环境是否使用不同 project。
- 哪些调用应该 traced。
- 哪些数据需要脱敏。
- 谁有权限查看 traces。
- trace 保留多久。

因为 trace 可能包含 prompt、用户输入、工具参数、业务返回值和模型输出。它既是调试资产，也是敏感数据载体。

## 23.5 启用 Tracing

官方推荐通过环境变量启用 tracing：

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=<your-api-key>
```

启用后，LangGraph / LangChain 调用会把 trace 发送到 LangSmith。默认情况下，trace 会记录到名为 `default` 的 project。

在本地开发中，这可以快速获得执行可见性；在生产环境中，则应明确 project、tags、metadata 和脱敏策略，避免 traces 混在一起或泄露敏感信息。

## 23.6 默认 Project 与自定义 Project

如果只设置 `LANGSMITH_TRACING=true` 和 `LANGSMITH_API_KEY`，trace 默认进入 `default` project。对于个人实验这足够，但团队项目中很快会混乱。

可以通过环境变量设置应用级 project：

```bash
export LANGSMITH_PROJECT=my-agent-project
```

建议按环境和应用拆分：

| Project 命名 | 用途 |
| --- | --- |
| `agent-dev` | 本地开发和实验。 |
| `agent-staging` | 预发布验证。 |
| `agent-prod` | 生产运行。 |
| `email-agent-prod` | 按业务 agent 拆分。 |

Project 是 trace 组织的第一层边界。命名清楚，后续排查和仪表盘才不会混乱。

## 23.7 Selective Tracing：只追踪需要的调用

官方文档说明，可以用 LangSmith 的 `tracing_context` context manager 选择性追踪某些调用：

```python
import langsmith as ls

with ls.tracing_context(enabled=True):
    agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": "Send a test email to alice@example.com",
            }
        ]
    })

agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "Send another email",
        }
    ]
})
```

如果全局没有设置 `LANGSMITH_TRACING`，只有 `tracing_context(enabled=True)` 包住的调用会被 traced。

Selective tracing 适合：

- 本地只追踪某个可疑样例。
- 生产只追踪少量抽样流量。
- 对高风险路径临时打开详细追踪。
- 在测试中只记录某个失败场景。

这比全局打开所有 traces 更可控，也更节省成本和隐私风险。

## 23.8 动态指定 Project

除了静态环境变量，还可以在代码中动态指定 project：

```python
import langsmith as ls

with ls.tracing_context(project_name="email-agent-test", enabled=True):
    response = agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": "Send a welcome email",
            }
        ]
    })
```

动态 project 适合：

- 不同测试套件写入不同 project。
- 不同客户或租户隔离 traces。
- 特定调试任务临时创建 project。
- 灰度版本和稳定版本分开观测。

但不要过度碎片化。Project 太多会让查询和长期趋势分析变困难。通常先按环境和 agent 拆分，再用 tags 和 metadata 做细粒度过滤。

## 23.9 Tags 与 Metadata：给 Trace 加上下文

官方文档展示了两种给 trace 添加 tags 和 metadata 的方式。

第一种是在 graph invocation 的 config 中传入：

```python
response = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Send a welcome email",
            }
        ]
    },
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

第二种是在 `tracing_context` 中传入：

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

Tags 和 metadata 是生产排查的关键。没有它们，trace 只能按时间和项目查；有了它们，才能按版本、用户、租户、环境、功能路径过滤。

## 23.10 Metadata 设计原则

Metadata 不是越多越好。它应该帮助排查、聚合和过滤。

推荐字段：

| 字段 | 用途 |
| --- | --- |
| `environment` | 区分 dev、staging、production。 |
| `app_version` | 排查某个版本引入的问题。 |
| `graph_id` | 区分不同 graph。 |
| `thread_id` | 关联 LangGraph thread。 |
| `session_id` | 关联前端会话。 |
| `tenant_id` | 多租户过滤。 |
| `user_id_hash` | 排查用户问题，同时避免暴露原始 ID。 |
| `feature_flag` | 观察灰度功能表现。 |

谨慎字段：

- 原始手机号。
- 邮箱。
- 身份证号。
- 访问 token。
- 完整订单地址。
- 未脱敏业务 payload。

如果需要关联用户，优先使用 hash、内部不可逆 ID 或受控访问 ID，而不是直接把 PII 放进 metadata。

## 23.11 Tags 的使用方式

Tags 更适合描述 trace 的类别，而不是保存结构化数据。

推荐 tags：

- `production`
- `staging`
- `email-agent`
- `checkout-agent`
- `v1.0`
- `experiment-memory-v2`
- `interrupt-flow`
- `tool-calling`

不要把高基数字段放进 tags，例如每个 user ID 都作为 tag。高基数字段更适合 metadata。

一个实用规则：

| 内容 | 放哪里 |
| --- | --- |
| 少量固定分类 | tags |
| 需要精确查询的键值 | metadata |
| 敏感原始值 | 尽量不放，必要时脱敏或 hash |

## 23.12 Anonymizers：避免敏感数据进入 Trace

官方文档明确提到，可以使用 anonymizers 对敏感数据脱敏，避免它们被记录到 LangSmith。

示例：把类似 SSN 的格式替换为 `<ssn>`：

```python
from langchain_core.tracers.langchain import LangChainTracer
from langgraph.graph import StateGraph, MessagesState
from langsmith import Client
from langsmith.anonymizer import create_anonymizer

anonymizer = create_anonymizer([
    {
        "pattern": r"\b\d{3}-?\d{2}-?\d{4}\b",
        "replace": "<ssn>",
    }
])

tracer_client = Client(anonymizer=anonymizer)
tracer = LangChainTracer(client=tracer_client)

graph = (
    StateGraph(MessagesState)
    ...
    .compile()
    .with_config({"callbacks": [tracer]})
)
```

这个模式说明：脱敏不是只在 UI 展示层做，而应该在 trace 写入之前做。否则敏感数据已经进入远端系统，即使后续界面隐藏，也不等于没有记录。

## 23.13 常见需要脱敏的数据

不同业务需要脱敏的数据不同。Agent 系统尤其容易把用户输入和工具返回原样送进 trace，因此要提前设计规则。

常见脱敏对象包括：

| 数据 | 建议处理 |
| --- | --- |
| 身份证 / SSN | 正则替换为占位符。 |
| 手机号 | 保留后四位或完全替换。 |
| 邮箱 | 保留域名或 hash。 |
| 地址 | 按需省略详细门牌。 |
| 支付卡号 | 永远不要进入 trace，必要时只保留后四位。 |
| API key / token | 完全替换。 |
| 医疗 / 法律敏感内容 | 根据合规要求限制 tracing 或脱敏。 |

脱敏规则要和业务场景绑定，不要只复制 SSN 示例。中国手机号、身份证、银行卡、企业客户编号等都需要单独规则。

## 23.14 Observability 与 Studio 的区别

Studio 和 Observability 经常一起使用，但层级不同。

| 能力 | Studio | LangSmith Observability |
| --- | --- | --- |
| 交互式本地调试 | 强 | 辅助 |
| 可视化 conversation | 强 | 不是主要目的 |
| 长期 trace 存储 | 不是核心 | 强 |
| 性能分析 | 有辅助 | 强 |
| 生产监控 | 不是核心 | 强 |
| metadata / tags 查询 | 有限 | 强 |
| 敏感数据治理 | 需结合配置 | 通过 tracing/anonymizer 控制 |

Studio 是调试工作台，Observability 是运行记录和监控体系。不要只靠 Studio 手动试几次就认为生产可观测性已经完成。

## 23.15 Observability 与 Testing 的关系

Testing 和 Observability 也不是互相替代。

| 维度 | Testing | Observability |
| --- | --- | --- |
| 发生时机 | 发布前或 CI 中 | 运行时 |
| 输入 | 人工构造样例 | 真实流量 |
| 目标 | 防止已知问题回归 | 发现未知问题和生产异常 |
| 输出 | pass / fail | traces、metrics、errors、latency |

对 Agent 系统来说，两者需要结合。测试覆盖关键路径，Observability 发现真实用户输入下的新问题。发现生产问题后，应把对应 trace 归纳成回归测试样例。

## 23.16 生产监控中应关注什么

启用 traces 后，团队应该关注的不只是“有没有 trace”，还包括：

| 指标 / 信号 | 意义 |
| --- | --- |
| Error rate | 哪些 graph、node 或 tool 经常失败。 |
| Latency | 哪些节点或模型调用拖慢整体响应。 |
| Token usage | 成本是否异常上涨。 |
| Tool call frequency | 模型是否过度调用工具。 |
| Interrupt rate | human-in-the-loop 是否过多或卡住。 |
| Long-running runs | 是否有运行长期不结束。 |
| Version comparison | 新版本是否引入性能或错误回归。 |
| User / tenant hotspot | 是否某些用户或租户集中出错。 |

这些信号要结合 metadata 和 tags 才有意义。例如没有 `app_version`，就很难判断某次错误是不是新版引入；没有 `tenant_id`，就很难排查某个客户环境问题。

## 23.17 最小生产可观测性配置

一个最小可用的生产配置可以是：

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=<prod-langsmith-api-key>
export LANGSMITH_PROJECT=my-agent-prod
```

并在每次调用时附加 config：

```python
config = {
    "tags": ["production", "my-agent", "v1.0"],
    "metadata": {
        "environment": "production",
        "app_version": "v1.0",
        "thread_id": thread_id,
        "tenant_id": tenant_id,
    },
}

agent.invoke(input, config=config)
```

如果处理敏感数据，应同时配置 anonymizer 或关闭某些路径的 tracing。不要等事故发生后才决定哪些数据不应该进入 trace。

## 23.18 常见误区

使用 LangSmith Observability 时，常见误区包括：

| 误区 | 风险 |
| --- | --- |
| 全局开启 tracing 但不分 project | dev、staging、prod traces 混在一起。 |
| 不加 metadata | 生产问题难以按用户、版本、租户过滤。 |
| 把 PII 放进 metadata | 调试方便但隐私风险高。 |
| 只在本地开 tracing | 生产问题仍然不可复盘。 |
| 不配置 anonymizer | 用户输入和工具返回可能原样进入 trace。 |
| 用 trace 替代业务审计 | Trace 是调试观测，不等同于合规审计日志。 |
| 只看最终输出 | 忽略 tool call、node latency 和中间异常。 |

Observability 的目标是让系统可解释、可排查、可改进；不是把所有数据无脑记录下来。

## 23.19 本章在整组资料中的位置

LangSmith Observability 是 LangGraph 生产闭环的最后一块基础设施。

- Deployment 让 Agent 上线。
- Agent Chat UI 让用户能交互。
- Studio 让开发者能本地调试。
- Testing 让已知路径可回归。
- Backward Compatibility 让升级不破坏旧线程。
- Observability 让生产运行可复盘、可分析、可监控。

学完本章后，读者应该把 tracing 看成 Agent 系统的运行记录层。它不直接改变 graph 行为，但决定了系统出问题后能不能解释、能不能定位、能不能持续改进。

## 本章小结

LangSmith Observability 通过 tracing 把 Agent 从输入到输出的执行过程记录为 trace，并把每个步骤表示为 run。启用方式是设置 `LANGSMITH_TRACING=true` 和 `LANGSMITH_API_KEY`，也可以用 `LANGSMITH_PROJECT` 指定 project，或用 `tracing_context` 做选择性 tracing。Tags 和 metadata 让 traces 可以按环境、版本、用户、session、tenant 等维度过滤。

生产中最重要的边界是数据治理。Trace 可能包含 prompt、用户输入、tool arguments、tool results 和模型输出，因此必须提前设计 project 分组、metadata 策略、脱敏规则和访问权限。对于敏感数据，应使用 anonymizer 在 trace 写入前脱敏，或对特定路径关闭 tracing。可观测性不是简单“打开日志”，而是让 Agent 的复杂运行过程可解释，同时不牺牲隐私和合规边界。

## 参考资料

- LangChain Docs: [LangSmith Observability](https://docs.langchain.com/oss/python/langgraph/observability)
- LangSmith: [LangSmith](https://smith.langchain.com)
- LangSmith Docs: [Trace with LangGraph](https://docs.smith.langchain.com/observability/how_to_guides/trace_with_langgraph)
- LangSmith Docs: [Create an API key](https://docs.smith.langchain.com/administration/how_to_guides/organization_management/create_account_api_key)
- LangSmith Docs: [Anonymizers](https://docs.smith.langchain.com/observability/how_to_guides/mask_inputs_outputs)
