# 第 5 章 Going to Production：把 Deep Agent 从原型带到生产

## 导读

这一章对应 Deep Agents 官方文档中的 Going to production 页面。前几章已经介绍了 Deep Agents 的定位、快速开始、定制方式以及与 Claude Agent SDK 的选型差异。本章进入更现实的一层：当一个 Deep Agent 不再只是本地 demo，而要服务真实用户时，需要补齐哪些生产化能力？

生产化不是把 `agent.invoke(...)` 包一层 HTTP 接口那么简单。Deep Agent 会读取 memory、写入文件、调用工具、运行代码、访问外部 API、等待人工审批，并可能持续执行很久。只要这些能力面向真实用户，就必须考虑身份、权限、租户隔离、持久化、执行环境、密钥、错误恢复、限流、隐私和前端体验。

本章会把官方页面重组为一份工程化上线手册：先建立 production primitives，再选择部署方式，然后处理调用、多租户、memory、sandbox、guardrails 和 frontend。读完本章，读者应该能把 Deep Agent 的“能跑”与“可上线”区分开，并形成上线前的检查框架。

## 5.1 本章要解决的问题

本地原型通常只验证一件事：模型和工具组合能否完成任务。生产系统要验证的是另一组问题：

- 每次调用是否带有稳定的 conversation identity？
- 用户身份从哪里来，如何映射到 thread、memory、文件和 sandbox？
- Agent 是否能在失败、暂停、重试、长任务和人工审批后继续执行？
- 文件系统和代码执行是否隔离？
- 用户级凭据和 workspace 级密钥是否会泄漏到模型、日志或 sandbox？
- 如果 Agent 陷入循环、连续调用工具或触发外部 API 错误，系统如何限制成本和风险？
- 前端如何展示长时间运行、subagent 进度和断线重连？

这些问题构成 Deep Agent 的生产化边界。官方文档的核心观点是：Deep Agents 依赖 memory 和 execution environment 完成任务；上线时必须明确这些信息如何共享、如何持久化、如何访问。

## 5.2 Production primitives：Thread、User、Assistant

Deep Agent 的生产架构可以先从三个基础对象理解：

| Primitive | 含义 | 生产化意义 |
| --- | --- | --- |
| Thread | 一次 conversation | 默认承载 message history、checkpoint 和 thread-scoped scratch files |
| User | 正在与 Agent 交互的人 | 决定身份、授权、用户级 memory、凭据和资源可见性 |
| Assistant | 一个已配置的 Agent 实例 | 决定某类 Agent 的配置、共享 memory、sandbox 或部署入口 |

Thread 是短期上下文的边界。一个 thread 内的消息历史和检查点会连续存在，因此 follow-up turn 可以接着上文执行。新的 thread 则代表新的 conversation。

User 是权限和长期个性化的边界。用户级 memory、用户授权、用户凭据都应该绑定到 user identity，而不是随意绑定到某一次 run。

Assistant 是 Agent 配置的边界。同一个系统中可能有多个 assistant：数据分析助手、代码助手、客服助手、审计助手。它们可以共享某些组织级规则，也可以维护各自的 assistant-scoped memory 或 sandbox。

这三个对象的组合决定了信息共享方式。生产系统的核心任务，就是让每一种信息都落到正确的 scope 上。

## 5.3 部署路径：Managed Deep Agents 与 LangSmith Deployments

官方推荐的生产路径是 Managed Deep Agents，这是 LangSmith 中面向 Deep Agents 的 API-first hosted runtime。它用于创建、运行和运营 deep agents。文档同时说明，Managed Deep Agents 当前处于 private preview。

如果团队需要自定义应用代码、自定义路由、复杂认证或完整 Agent Server APIs，也可以直接配置 LangSmith Deployment。两条路径都会为 Agent 准备核心基础设施，例如 threads、runs、store 和 checkpointer，团队不需要从零搭建这些组件。

传统 LangSmith Deployment 还提供：

- authentication；
- webhooks；
- cron jobs；
- observability；
- 通过 MCP 或 A2A 暴露 Agent 的能力。

部署配置通常通过 `langgraph.json` 描述：

```json
{
  "dependencies": ["."],
  "graphs": {
    "agent": "./agent.py:agent"
  },
  "env": ".env"
}
```

这个文件告诉 LangGraph 平台如何构建和运行应用。`dependencies` 指定依赖安装方式，`graphs` 把 graph ID 映射到代码位置，`env` 指向环境变量文件。它同时服务于本地开发和生产部署。

在工程上，可以这样理解部署选择：

| 路径 | 适合场景 | 团队承担的复杂度 |
| --- | --- | --- |
| Managed Deep Agents | 希望快速使用托管 deep agent runtime | 较少，平台承担更多运行时能力 |
| LangSmith Deployment | 需要自定义代码、路由、认证或完整 server API | 中等，团队配置更多应用逻辑 |
| Self-hosted | 需要部署在自有基础设施 | 较高，团队负责更多平台运维 |

## 5.4 调用 Agent：`thread_id` 与 `context` 必须分清

生产调用中，官方文档强调每次 invocation 通常要携带两个 run-level 参数：`thread_id` 和 `context`。

`thread_id` 是 conversation 的稳定标识。Checkpointer 使用它保存和恢复消息历史，因此后续对话必须复用同一个 `thread_id`。如果要开始全新 conversation，则生成新的 `thread_id`。

`context` 是每次 run 传入的运行时数据。它通常包含 `user_id`、API keys、feature flags、session metadata 等。工具和 middleware 可以通过 `runtime.context` 读取这些数据。为了让结构明确，可以使用 `context_schema` 定义 shape。

两者独立，但生产中通常一起传：

```python
from dataclasses import dataclass

from deepagents import create_deep_agent
from langchain_core.utils.uuid import uuid7

@dataclass
class Context:
    user_id: str

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    context_schema=Context,
)

config = {"configurable": {"thread_id": str(uuid7())}}

agent.invoke(
    {"messages": [{"role": "user", "content": "Plan a 3-day trip to Tokyo"}]},
    config=config,
    context=Context(user_id="user-123"),
)
```

当使用 LangGraph SDK 调用部署后的 Agent 时，SDK 会管理 thread 创建；应用侧拿到 `thread_id` 后在后续 run 中继续使用。

工程上最容易出错的地方，是把 `thread_id` 当成用户身份，或者把 `context` 当成 conversation 状态。它们不是一回事：`thread_id` 管会话延续，`context` 管本次运行的外部上下文。

## 5.5 多租户：身份、授权与凭据是三层问题

当 Agent 服务多个用户时，官方文档把问题拆成三类：

1. 验证用户是谁。
2. 控制用户能访问什么。
3. 管理 Agent 代表用户调用外部系统时使用的凭据。

这三层不应该混在一起。身份认证回答“你是谁”；资源授权回答“你能看哪些 thread、assistant、store namespace”；用户凭据回答“Agent 能不能代表你访问 GitHub、Slack、数据仓库等外部系统”。

LangSmith Deployments 支持 custom authentication 和 authorization handlers。认证成功后，authorization handler 可以：

- 给资源打上 ownership metadata，例如 `owner: user_id`；
- 返回过滤条件，让用户只能看到自己的资源；
- 对未授权操作返回 HTTP 403。

这意味着多租户不是只在业务数据库里加一个 `user_id` 字段。Agent 的 thread、memory、文件、sandbox、store namespace 和外部凭据都要遵守同一套身份边界。

团队成员的访问控制则由 LangSmith RBAC 处理。它和 end-user authorization 是两套不同问题：RBAC 管你的团队成员谁能部署、配置、查看和监控 Agent；end-user authorization 管最终用户能访问哪些 Agent 资源。

## 5.6 End-user credentials：不要把用户凭据硬编码进 Agent

当 Agent 需要代表用户访问外部 API，例如读取 GitHub 仓库、发送 Slack 消息或查询用户的数据仓库，就需要用户级凭据。生产系统不能把这些 token 写死在工具代码中，也不应该让一个用户的 token 被另一个用户复用。

官方文档给出两类路径。

第一类是 Agent Auth。它提供托管 OAuth 2.0 流程。Agent 第一次需要某个 provider 的 token 时，可以中断执行并给用户展示 OAuth consent URL。用户授权后，Agent 带着有效 token 恢复执行，token 的存储和刷新由系统处理。

第二类是 sandbox auth proxy。如果 Agent 在 sandbox 中运行代码，而这些代码需要访问外部 API，auth proxy 可以拦截 sandbox 的 outbound request，并自动注入认证 header。这样 sandbox 内的代码不需要直接拿到原始 API key。

此外，组织级 API key，例如 LLM provider key 或搜索 API key，可以放在 LangSmith workspace secrets 中，供 agent server 运行时使用。

这里的安全原则很明确：用户凭据属于用户，workspace secret 属于组织，sandbox 代码不应该直接接触不必要的秘密。

## 5.7 Async：生产 Agent 默认应按 I/O 密集型系统设计

LLM 应用天然 I/O 密集：模型调用、数据库访问、外部 API、MCP server、sandbox 创建和文件传输都可能等待网络。同步代码在本地 demo 中问题不明显，但在生产中会影响吞吐和响应速度。

LangChain 的约定是为 async 方法加 `a` 前缀，例如 `ainvoke`、`abefore_agent`、`astream`。同一个类或命名空间通常同时提供 sync 和 async 版本。

生产环境中应优先考虑：

- 使用 async tools，而不是让同步工具在线程池中运行；
- 自定义 middleware 实现 async hooks，例如 `abefore_agent`；
- 对 sandbox、MCP server 等外部资源生命周期使用 async graph factory。

这不是风格偏好，而是资源模型问题。长时间运行的 Deep Agent 往往会并发等待多个外部服务，async 能让这些等待不阻塞整个 worker。

## 5.8 Durability：长任务必须能恢复

Deep Agents 运行在 LangGraph 之上，因此可以利用 LangGraph 的 durable execution。Persistence 层会在每个步骤 checkpoint 状态。当 run 因失败、超时或 human-in-the-loop 暂停而中断时，可以从上一个记录状态恢复，而不需要重做已经完成的步骤。

这对 deep agents 尤其重要。一个长任务可能启动多个 subagents、调用多轮工具、生成多个中间文件。如果中途 worker 崩溃，没有 checkpoint 就意味着前面工作全部丢失。

Checkpointing 还支持：

- 长时间 interrupt：人工审批可以暂停几分钟、几小时甚至更久，然后恢复；
- Time travel：每个 checkpoint 都是可回放的状态快照；
- 敏感操作审计：涉及支付、删除、发布等不可逆操作时，可以追踪动作前的状态。

如果使用 LangSmith Deployments，persistent checkpointer 会自动配置。自托管时则需要按照 LangGraph persistence 的方式自行设置。

## 5.9 Memory：持久化不是越共享越好

没有 memory，每次 conversation 都从零开始。Memory 让 Agent 可以跨 conversation 保存用户偏好、经验、指令和长期知识。但生产环境中，memory 的核心问题不是“能不能存”，而是“谁能读、谁能写、跨哪些边界共享”。

官方文档给出几个常见 scope：

| Scope | Namespace | 适合内容 | 风险 |
| --- | --- | --- | --- |
| User | `(user_id)` | 用户偏好和个人上下文 | 需要保证只被该用户读取 |
| Assistant | `(assistant_id)` | 某个 assistant 的共享指令 | 任一用户写入都可能影响其他用户 |
| User + Assistant | `(assistant_id, user_id)` | 单个 assistant 下的用户个性化 memory | 推荐作为多数应用默认选择 |
| Organization | `(org_id)` | 组织级策略、合规规则、品牌规范 | 应尽量只读，避免 prompt injection |

Deep Agents 中，memory 以虚拟文件系统中的文件形式呈现。默认文件只在单个 thread 内存在，不跨 conversation 共享。如果要跨 thread 共享 memory，可以把 `/memories/` 这样的路径路由到 `StoreBackend`，让它写入 LangGraph Store。也可以用 `CompositeBackend` 同时获得 thread-scoped scratch space 和 cross-thread long-term memory。

共享 memory 是 prompt injection 的重要入口。只要一个用户能写入另一个用户会读取的 memory，恶意指令就可能被持久化并影响后续对话。因此，组织级规则、共享策略和跨用户内容应尽量通过应用代码写入，并对 Agent 施加只读权限。

## 5.10 Execution environment：文件系统与 sandbox 要分层看

在本地开发中，Agent 可以直接读写磁盘并执行 shell 命令。生产环境不能这样处理。执行环境需要同时满足隔离、持久化、可控和可回收。

如果 Agent 只需要读写文件，可以选择合适的 filesystem backend：

| Backend | 作用 | 适合场景 |
| --- | --- | --- |
| `StateBackend` | 默认 thread-scoped scratch space，通过 checkpointer 在 thread 内持久化 | 临时文件、中间产物、单次 conversation |
| `StoreBackend` | 跨 thread 持久化存储，可用 namespace 控制范围 | long-term memory、用户资料、共享配置 |
| `CompositeBackend` | 默认 scratch space，加上特定路径的跨 thread 路由 | 同时需要临时工作区和长期 memory |
| `ContextHubBackend` | 使用 LangSmith Hub repo 作为 durable files | 希望使用 LangSmith-native 文件持久化 |

官方文档特别提醒：`FilesystemBackend` 和 `LocalShellBackend` 会直接访问 host，不应在 deployed agents 中使用。

如果 Agent 需要运行代码、安装包或执行 shell 命令，就应该使用 sandbox。Sandbox 提供隔离容器、文件系统和 `execute` 工具。这样即使 Agent 运行的代码耗尽内存或崩溃，也只影响 sandbox，不会拖垮 agent server。

## 5.11 Sandbox lifecycle：按 thread 还是按 assistant 复用

Sandbox 的生命周期决定任务之间是否共享环境。官方文档给出两种常见 scope：

| Scope | Sandbox ID 存放位置 | 生命周期 | 适合场景 |
| --- | --- | --- | --- |
| Thread-scoped | Thread metadata | 每个 conversation 一个新 sandbox，TTL 后清理 | 数据分析、临时文件处理、用户隔离强的任务 |
| Assistant-scoped | Assistant config | 同一个 assistant 的所有 conversation 共享 sandbox | 代码助手、需要保留 repo、依赖和构建产物的任务 |

Thread-scoped 是更常见的默认选择。每个 conversation 都获得隔离环境，follow-up turn 复用同一个 sandbox，但新的 thread 会从干净环境开始。

Assistant-scoped 则适合维护成本高的环境。例如 coding assistant 已经 clone 了仓库、安装了依赖、生成了构建缓存，那么后续 conversation 可以继续使用这些状态。但这种模式也带来风险：文件、依赖和运行状态会累积，需要 TTL、snapshot 或清理逻辑防止磁盘和内存无界增长。

官方示例使用 async graph factory 来创建或查找 sandbox。原因是 sandbox 选择依赖 `thread_id` 或 `assistant_id`，这些信息只有 invocation 时才可用。Graph factory 接收 `RunnableConfig`，读取 `config["configurable"]` 中的 id，然后返回绑定到目标 sandbox 的 agent graph。

## 5.12 File transfers：sandbox 边界需要显式同步

Sandbox 是隔离容器，因此应用代码不能直接访问 sandbox 内部文件。需要使用 `upload_files()` 和 `download_files()` 在边界两侧移动数据。

常见同步方向有两类：

- Agent 运行前：上传用户文件、skill scripts、配置文件或 persistent memories；
- Agent 运行后：下载生成报告、图表、导出文件，并把更新后的 memories 同步回持久化存储。

官方文档给出一个 middleware 模式：在 `before_agent` 中把 skills 和 memories 从 store 上传到 sandbox；在 `after_agent` 中把 sandbox 中更新后的 memories 下载并写回 store。

这个模式的工程价值在于，它把同步逻辑放在 Agent 生命周期钩子里，而不是散落在业务代码各处。但实现时必须注意文件名安全，例如拒绝 path traversal、glob 字符和不可信路径，避免用户输入变成任意文件读写。

## 5.13 Managing secrets：密钥不应进入 sandbox

Sandbox 与 host 隔离，因此 host 的环境变量不会自然进入 sandbox。给 sandbox 中的代码提供 API keys 有两种方式：

第一种是 auth proxy，也是官方推荐方式。Sandbox 代码正常向外部 API 发请求，代理根据目标 host 自动注入认证 header。这样 API key 不出现在 sandbox 代码、环境变量或日志中。

例如，proxy rule 可以匹配 `api.openai.com` 或 `api.anthropic.com`，再从 LangSmith workspace secrets 中解析 `${OPENAI_API_KEY}` 或 `${ANTHROPIC_API_KEY}` 注入请求头。

第二种是 workspace secrets。对于 agent server 自己使用、而不是 sandbox 代码使用的 API key，可以存放在 LangSmith workspace settings 中，运行时作为环境变量提供。

生产环境应避免通过环境变量或文件上传把 secret 交给 sandbox。Agent 可以读取 sandbox 内可访问的文件和环境变量，包括凭据。只要凭据进入 sandbox，它就可能被模型、工具、日志或错误输出间接暴露。

## 5.14 Guardrails：权限、限流、错误处理和隐私

生产 Agent 会自主循环、调用模型、运行工具并处理用户数据，因此必须有 guardrails。Deep Agents 提供两层保护：

- Permissions：声明式 allow/deny 规则，控制 Agent 可以读写哪些文件和目录；
- Middleware：围绕模型调用和工具调用执行策略，例如 rate limiting、retry、fallback、PII 处理。

Rate limiting 这里指限制 Agent 自身在一次 run 中的 LLM 和工具使用量，而不是 API gateway 的入站限流。没有限制时，困惑的 Agent 可能反复调用同一个工具，在几分钟内耗尽 LLM 预算。

可以用 `ModelCallLimitMiddleware` 和 `ToolCallLimitMiddleware` 设置模型调用数和工具调用数上限：

```python
from deepagents import create_deep_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    middleware=[
        ModelCallLimitMiddleware(run_limit=50),
        ToolCallLimitMiddleware(run_limit=200),
    ],
)
```

错误处理也要分类。网络超时、限流和 5xx 适合自动 retry；坏工具输出或解析失败可以反馈给模型，让模型尝试恢复；需要人工判断的问题应当 interrupt；主模型不可用时可以 fallback 到备用模型。

数据隐私则应在输入进入模型或日志之前处理。`PIIMiddleware` 可以对 email、credit card 等 PII 使用 `redact`、`mask`、`hash` 或 `block` 策略。对于行业特定敏感字段，还需要自定义 detector。

## 5.15 Frontend：长任务界面要支持 streaming 与断线恢复

Deep Agents 推荐使用 `useStream` 将前端连接到 agent backend。`useStream` 可用于 React、Vue、Svelte 和 Angular，用于实时 stream 消息、subagent progress 和 custom state。

本地开发时，`useStream` 可以指向 `http://localhost:2024`。生产环境中，应将 `apiUrl` 指向 LangSmith Deployment，并配置 reconnection，避免用户网络中断后丢失任务进度。

Deep agent workflow 经常会启动多个 subagents，运行时间也可能较长。提交任务时可以设置较高的 `recursionLimit`，并启用 `streamSubgraphs`，让前端能看到子图或子 Agent 的进度。

前端设计上，Deep Agent 不应只显示一个最终回答。更合理的 UI 通常包括：

- 当前主任务状态；
- subagent 卡片或进度；
- todo list；
- 工具调用和文件产物；
- interrupt 或 OAuth 授权提示；
- 断线重连后的恢复状态。

这也是 Deep Agent 与普通聊天机器人的重要区别：用户需要看到系统正在做什么，否则长任务会显得不可控。

## 5.16 上线前检查表

可以用下面的清单检查一个 Deep Agent 是否已经从 demo 走向生产：

| 领域 | 检查项 |
| --- | --- |
| 调用 | 每次 run 是否明确传入 `thread_id` 和 `context` |
| 身份 | end-user auth 是否建立，用户身份是否能传入 runtime |
| 授权 | thread、assistant、store namespace 是否按用户过滤 |
| RBAC | 团队成员部署、配置和查看权限是否分离 |
| 凭据 | 用户级 OAuth token 与 workspace secrets 是否分开管理 |
| Async | 工具、middleware、外部资源生命周期是否优先使用 async |
| Durability | 是否配置 persistent checkpointer，长任务是否能恢复 |
| Memory | memory scope 是否明确，跨用户共享 memory 是否只读或受控 |
| Filesystem | 是否避免 deployed agent 使用 host filesystem backend |
| Sandbox | 代码执行是否在隔离 sandbox 中，lifecycle 是否明确 |
| File transfer | sandbox 与 store 之间的文件同步是否有安全校验 |
| Secrets | secret 是否避免进入 sandbox 文件、环境变量和日志 |
| Guardrails | 是否限制模型调用、工具调用、重试和 fallback |
| Privacy | PII 是否在模型调用或日志前处理 |
| Frontend | 是否支持 streaming、subagent progress、interrupt 和断线恢复 |

这个清单不是一次性文档，而应成为每次上线、扩展新工具或新增租户范围时的评审入口。

## 本章小结

把 Deep Agent 带到生产，本质上是把一个会读写状态、执行工具、运行代码并代表用户行动的系统，放进真实的安全和运维边界中。`thread_id`、`context`、memory scope、backend、sandbox、permissions、middleware 和 frontend streaming，都是这个边界的组成部分。

本章最重要的工程结论是：Deep Agent 的生产化要从信息边界开始设计。哪些信息属于 thread，哪些属于 user，哪些属于 assistant，哪些属于 organization；哪些文件只是 scratch，哪些 memory 可以跨 conversation；哪些 secret 可以进入 server，哪些绝不能进入 sandbox。只有这些边界清楚，Agent 的强能力才不会变成不可控风险。

## 参考资料

- [Going to production](https://docs.langchain.com/oss/python/deepagents/going-to-production)
- [Managed Deep Agents](https://docs.langchain.com/oss/python/deepagents/managed)
- [Deep Agents Backends](https://docs.langchain.com/oss/python/deepagents/backends)
- [Deep Agents Sandboxes](https://docs.langchain.com/oss/python/deepagents/sandboxes)
- [Deep Agents Memory](https://docs.langchain.com/oss/python/deepagents/memory)
- [Deep Agents Permissions](https://docs.langchain.com/oss/python/deepagents/permissions)
- [Deep Agents Frontend Overview](https://docs.langchain.com/oss/python/deepagents/frontend/overview)
