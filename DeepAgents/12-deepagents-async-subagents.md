# 第 12 章 Async Subagents：后台子任务与非阻塞编排

## 导读

这一章对应 Deep Agents 官方文档中的 Async subagents 页面。上一章介绍的 subagents 是同步委派：主 Agent 调用 `task`，等待子 Agent 完成，再继续后续推理。本章讨论的是另一种模式：主 Agent 启动后台子任务后立即返回，继续与用户交互，并在需要时检查进度、追加指令或取消任务。

Async subagents 适合长时间运行、可并发、需要中途 steering 或 cancellation 的任务。它们不是简单的“并行执行”，而是把子 Agent 作为独立 thread 和 run 放到 Agent Protocol server 上运行。主 Agent 通过一组工具启动、查询、更新、取消和列出这些任务。

需要注意，官方文档明确说明 async subagents 是 `deepagents` 0.5.0 中的 preview feature，API 仍在发展中。生产使用时应把它作为高级能力处理，配合部署拓扑、worker pool、trace、状态持久化和故障恢复设计。

## 12.1 本章要解决的问题

同步 subagent 已经能解决上下文隔离问题，但它还有一个限制：主 Agent 会等待子 Agent 完成。如果子任务需要几分钟、几十分钟，或者用户可能在任务运行中追加要求，同步模式就不够自然。

Async subagents 要解决的是这类问题：

- 研究任务需要长时间搜索和综合，用户不想一直等待；
- 代码任务需要运行测试、修复、再测试，耗时不可预测；
- 多个后台任务可以同时进行，主 Agent 应继续响应用户；
- 用户可能中途补充新要求，希望子任务调整方向；
- 用户可能取消某个任务，避免继续消耗资源；
- 前端需要展示任务 ID、状态、进度和结果。

因此，async subagents 的核心不是“更快”，而是“非阻塞、可管理、可追踪、可中途控制”。

## 12.2 同步 subagents 与 async subagents 的差异

可以先用一张表理解两者区别：

| 维度 | Sync subagents | Async subagents |
| --- | --- | --- |
| 执行模型 | 主 Agent 阻塞等待子 Agent 完成 | 启动后立即返回 task ID，主 Agent 继续 |
| 并发形态 | 可并行，但主流程仍等待结果 | 可并行且非阻塞 |
| 中途更新 | 不支持 | 可通过 `update_async_task` 追加指令 |
| 取消任务 | 不支持 | 可通过 `cancel_async_task` 取消 |
| 状态 | 一次调用内相对无状态 | 子 Agent 在自己的 thread 上保持状态 |
| 最适合 | 主 Agent 必须先拿到子结果才能继续 | 长任务、交互式管理、后台执行 |

同步 subagent 更像一次函数调用；async subagent 更像创建一个后台 job。前者强调上下文隔离，后者进一步引入生命周期管理。

## 12.3 基础架构：Agent Protocol server

Async subagents 可以和任何实现 Agent Protocol 的 server 通信。你可以使用 LangSmith Deployments，也可以自托管 Agent Protocol-compatible server。

每个 async subagent 独立运行在 server 上。主 Agent 不直接调用子 Agent 的 Python 函数，而是通过 SDK 向 server 发起操作：

- 创建 thread；
- 启动 run；
- 查询 run 状态；
- 发送更新；
- 取消 run；
- 读取最终 thread state。

这意味着 async subagents 天然更接近分布式系统。它们可以和 supervisor 部署在同一服务中，也可以部署在远程服务中；可以共享一个 worker pool，也可以独立扩缩容。

```mermaid
flowchart LR
    User["用户"] --> Supervisor["Supervisor Agent"]
    Supervisor --> Start["start_async_task"]
    Start --> Server["Agent Protocol Server"]
    Server --> Thread["Subagent Thread"]
    Thread --> Run["Subagent Run"]
    Supervisor --> Check["check / update / cancel / list"]
    Check --> Server
    Server --> Result["状态或结果"]
    Result --> Supervisor
```

## 12.4 配置 AsyncSubAgent

Async subagents 通过 `AsyncSubAgent` spec 定义。每个 spec 指向一个 Agent Protocol server 上的 graph 或 assistant：

```python
from deepagents import AsyncSubAgent, create_deep_agent

async_subagents = [
    AsyncSubAgent(
        name="researcher",
        description="Research agent for information gathering and synthesis",
        graph_id="researcher",
    ),
    AsyncSubAgent(
        name="coder",
        description="Coding agent for code generation and review",
        graph_id="coder",
        # url="https://coder-deployment.langsmith.dev",
    ),
]

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    subagents=async_subagents,
)
```

字段含义如下：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `name` | `str` | 必需。唯一标识，supervisor 启动任务时使用 |
| `description` | `str` | 必需。说明该 subagent 做什么，supervisor 用它判断何时委派 |
| `graph_id` | `str` | 必需。Agent Protocol server 上的 graph ID 或 assistant ID |
| `url` | `str` | 可选。省略时使用 ASGI transport；设置后使用 HTTP transport |
| `headers` | `dict[str, str]` | 可选。远程 server 的额外请求头，常用于自定义认证 |

在 LangGraph 部署中，`graph_id` 必须匹配 `langgraph.json` 中注册的 graph：

```json
{
  "graphs": {
    "supervisor": "./src/supervisor.py:graph",
    "researcher": "./src/researcher.py:graph",
    "coder": "./src/coder.py:graph"
  }
}
```

如果省略 `url`，supervisor 会用同部署内的 ASGI transport 调用对应 graph。设置 `url` 后，则通过 HTTP 调用远程部署。

## 12.5 Supervisor 获得的五个工具

配置 async subagents 后，默认 middleware stack 中会包含 `AsyncSubAgentMiddleware`。它会给 supervisor 提供五个工具：

| Tool | 作用 | 返回 |
| --- | --- | --- |
| `start_async_task` | 启动新的后台任务 | 立即返回 task ID |
| `check_async_task` | 查询任务当前状态和结果 | 状态，完成时包含结果 |
| `update_async_task` | 给运行中任务发送新指令 | 确认信息和更新后状态 |
| `cancel_async_task` | 停止运行中的任务 | 确认信息 |
| `list_async_tasks` | 列出所有被追踪的任务及 live status | 任务摘要列表 |

Supervisor 的 LLM 会像调用普通工具一样调用这些工具。Middleware 负责 thread 创建、run 管理和状态持久化。开发者不需要让模型直接操作底层 LangGraph SDK。

这组工具定义了 async subagent 的生命周期接口。用户可以说“启动一个研究任务”，supervisor 调用 `start_async_task`；用户稍后问“进展如何”，supervisor 调用 `check_async_task` 或 `list_async_tasks`；用户改变方向时，supervisor 调用 `update_async_task`；用户不想继续时，supervisor 调用 `cancel_async_task`。

## 12.6 生命周期：从启动到取消

官方文档给出了典型生命周期，可以整理为五个阶段。

**Launch**

启动会在 server 上创建一个新 thread，用任务描述作为输入启动 run，并把 thread ID 返回为 task ID。Supervisor 应把这个 task ID 告诉用户，但不应该立即轮询完成状态。

**Check**

查询会获取当前 run 状态。如果 run 已成功，系统会读取 thread state，提取 subagent 的最终输出。如果仍在运行，则向用户报告任务还在进行。

**Update**

更新会在同一个 thread 上创建一个新的 run，并使用 interrupt multitask strategy。之前的 run 会被中断，subagent 会带着完整 conversation history 和新指令重新开始。Task ID 保持不变。

**Cancel**

取消会调用 server 的 `runs.cancel()`，并把任务标记为 `"cancelled"`。

**List**

列出任务会遍历所有已追踪任务。对于非终态任务，系统会并发从 server 获取 live status；对于终态任务，例如 `success`、`error`、`cancelled`，则从本地缓存返回。

这个生命周期说明 async subagent 并不是 fire-and-forget。它是可追踪、可更新、可取消的后台 Agent thread。

## 12.7 状态管理：为什么需要 `async_tasks` channel

Async subagent 的任务元数据存储在 supervisor graph 的专用 state channel：`async_tasks`。它与 message history 分开。

这是一个关键设计。Deep Agents 在上下文窗口接近限制时会 compact message history。如果 task ID 只存在于工具消息或对话文本中，summarization 后可能丢失。专用 state channel 可以保证 supervisor 即使经历多轮 summarization，也能通过 `list_async_tasks` 找回任务。

每个任务记录通常包含：

- task ID；
- agent name；
- thread ID；
- run ID；
- status；
- created_at；
- last_checked_at；
- last_updated_at。

从工程角度看，任务状态不应该依赖模型记忆。模型可能忘记、截断或改写 task ID。任务元数据必须由 graph state 管理。

## 12.8 Transport：ASGI 与 HTTP

Async subagents 支持两种 transport。

**ASGI transport**

当 `AsyncSubAgent` 没有设置 `url` 字段时，LangGraph SDK 使用 ASGI transport。SDK 调用会通过 in-process function call 路由，而不是经过 HTTP。对 LangGraph 部署来说，要求 supervisor 和 subagent 的 graphs 注册在同一个 `langgraph.json` 中。

ASGI transport 的特点：

- 无网络延迟；
- 不需要额外认证配置；
- subagent 仍然运行在独立 thread 上，有自己的 state；
- 官方推荐作为默认起点。

**HTTP transport**

当设置 `url` 后，SDK 通过网络调用远程 Agent Protocol server：

```python
AsyncSubAgent(
    name="researcher",
    description="Research agent",
    graph_id="researcher",
    url="https://my-research-deployment.langsmith.dev",
)
```

对于 LangGraph deployments，认证通常由 LangGraph SDK 使用环境变量中的 `LANGSMITH_API_KEY` 或 `LANGGRAPH_API_KEY` 处理。自托管 Agent Protocol servers 可能使用不同认证方式，此时可以通过 `headers` 提供额外请求头。

HTTP transport 适合 subagents 需要独立扩缩容、不同资源配置、不同团队维护，或部署在不同环境中的场景。

## 12.9 部署拓扑：单部署、拆分部署与混合部署

Async subagents 的部署方式主要有三类。

| 拓扑 | 说明 | 适合场景 |
| --- | --- | --- |
| Single deployment | 所有 agents co-deployed，同一个 server，ASGI transport | 推荐起点，管理简单，无网络延迟 |
| Split deployment | Supervisor 与 subagents 分别部署，通过 HTTP 通信 | 子 Agent 需要不同计算资源或独立扩缩容 |
| Hybrid | 一部分 subagents ASGI，一部分 HTTP | 系统逐步演化，部分能力远程化 |

单部署示例是把 `supervisor`、`researcher`、`coder` 都注册在同一个 `langgraph.json` 中。拆分部署则是 supervisor 保持在一个服务，`coder` 或 `researcher` 作为远程 Agent Protocol server 运行。混合部署可以让轻量研究 subagent co-deployed，而高资源 coding subagent 远程部署。

拓扑选择不只是部署便利性问题，也影响延迟、认证、扩缩容、故障隔离和团队边界。

## 12.10 Worker pool：本地开发最容易踩的坑

本地使用 `langgraph dev` 时，要注意 worker pool 大小。每个 active run 都占用一个 worker slot。如果 supervisor 启动 3 个并发 subagent tasks，就至少需要 4 个 slots：1 个 supervisor，加 3 个 subagents。

如果 worker pool 不够，subagent launch 会排队，看起来像任务卡住或迟迟不启动。

官方建议在本地开发时增加 worker pool：

```bash
langgraph dev --n-jobs-per-worker 10
```

这条规则在理解 async subagents 时很重要。异步不等于无限并发；实际并发能力由 worker pool、部署资源、LLM provider 限流和外部工具吞吐共同决定。

## 12.11 描述设计：让 supervisor 会选正确的后台 Agent

Supervisor 依靠 `description` 决定何时启动哪个 async subagent。因此 description 必须具体、动作导向、边界清楚。

好的描述：

```python
AsyncSubAgent(
    name="researcher",
    description=(
        "Conducts in-depth research using web search. "
        "Use for questions requiring multiple searches and synthesis."
    ),
    graph_id="researcher",
)
```

不好的描述：

```python
AsyncSubAgent(
    name="helper",
    description="helps with stuff",
    graph_id="helper",
)
```

Description 的好坏直接影响委派质量。模糊描述会导致 supervisor 不启动任务、选错 subagent，或把本该同步处理的简单任务丢给后台。

## 12.12 Trace：用 thread ID 关联 supervisor 与 subagent

在 LangGraph 部署中，每个 async subagent run 都是标准 LangGraph run，可在 LangSmith 中完整观察。

Supervisor 的 trace 会显示对 `start_async_task`、`check_async_task`、`update_async_task`、`cancel_async_task` 和 `list_async_tasks` 的工具调用。每个 subagent run 则是单独 trace，并通过 thread ID 关联。

由于 task ID 本质上就是 subagent thread ID，排查问题时应使用 task ID/thread ID 做关联：

- supervisor 何时启动了任务；
- 任务对应哪个 subagent；
- subagent run 是否开始；
- 是否被 update 中断并重启；
- 是否成功、失败或取消；
- 最终输出是什么。

没有这层 trace，很难判断问题发生在 supervisor 委派、Agent Protocol 调用、worker pool、subagent graph 还是外部工具。

## 12.13 Troubleshooting：常见失败模式

**Supervisor 启动后立即轮询**

问题表现是 supervisor 调用 `start_async_task` 后立刻反复 `check`，把异步执行变成同步阻塞。Middleware 会注入 system prompt 规则避免这种行为。如果仍然发生，应在 supervisor system prompt 中强化规则：

```python
agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    system_prompt="""...your instructions...
    After launching an async subagent, ALWAYS return control to the user.
    Never call check_async_task immediately after launch.""",
    subagents=async_subagents,
)
```

**Supervisor 报告过期状态**

模型可能引用对话历史中的旧状态，而不是重新查询。解决方式是明确要求：任务状态历史记录总是可能过期，报告状态前必须调用 `check_async_task` 或 `list_async_tasks`。

**Task ID lookup failures**

如果模型截断、改写或格式化 task ID，后续 check 或 cancel 会失败。应要求模型始终展示完整 task ID，不要缩写、截断或重新格式化。如果仍发生，可能是模型特定问题，需要换模型或加强 prompt。

**Subagent launch 排队**

如果任务启动耗时很久，常见原因是 worker pool 耗尽。增加 `--n-jobs-per-worker`，并检查并发任务数是否超过本地或部署资源。

## 12.14 与前端体验的关系

Async subagents 对前端提出了更高要求。同步 subagent 只需要展示“正在处理”；async subagent 则需要展示任务生命周期：

- 已启动的任务列表；
- 每个任务的 task ID；
- 对应 subagent 名称；
- 当前状态；
- 上次检查时间；
- 是否可取消；
- 是否可追加指令；
- 完成后的结果或错误。

用户体验上，启动 async task 后 supervisor 应返回控制权，告诉用户任务已开始，并给出后续可执行操作。例如：“研究任务已启动，task ID 是 ...。你可以稍后让我检查进度，或提供新的方向。”

如果前端不展示任务状态，async subagent 的优势会被削弱。用户会不知道后台是否仍在运行，也无法有效 steering。

## 12.15 设计检查表

设计 async subagents 时，可以用下面清单评审：

| 问题 | 检查点 |
| --- | --- |
| 是否真的需要 async | 子任务是否长时间运行、可并发或需要中途控制 |
| graph 是否注册 | `graph_id` 是否存在于 Agent Protocol server |
| transport 是否合适 | ASGI 还是 HTTP，是否需要 headers 认证 |
| worker pool 是否足够 | 并发任务数 + supervisor 是否有足够 worker slots |
| description 是否清晰 | supervisor 能否判断何时启动哪个 subagent |
| system prompt 是否约束轮询 | 启动后是否返回用户，而不是立即 check loop |
| task ID 是否完整保留 | 模型是否会截断或改写 task ID |
| 状态是否可恢复 | `async_tasks` 是否能在 compaction 后保留任务元数据 |
| trace 是否可关联 | 是否用 task ID/thread ID 关联 supervisor 和 subagent runs |
| 前端是否支持任务管理 | 是否能展示 check、update、cancel、list |

## 12.16 何时不用 async subagents

Async subagents 很强，但并非所有委派都应该异步。

不建议使用 async subagents 的情况包括：

- 子任务很短，启动后台任务的开销大于收益；
- 主 Agent 必须立即拿到结果才能继续；
- 系统没有前端或交互方式展示任务状态；
- 部署资源不足，后台任务只会排队；
- 任务不可取消，也不需要中途更新；
- 团队还没有 trace 和任务状态治理能力。

在这些场景中，同步 subagents 或普通 tools 反而更清晰。异步能力应该用于确实需要后台生命周期管理的任务，而不是作为默认委派方式。

## 12.17 Reference implementation

官方文档指向 `async-deep-agents` repository，包含 Python 和 TypeScript 的工作示例，并可部署到 LangSmith Deployments。它演示了一个 supervisor 启动 researcher 和 coder subagents 作为后台任务运行。

对团队来说，参考实现的价值不只是看 API 用法，还包括：

- 如何组织 supervisor 与 subagent graphs；
- 如何配置 `langgraph.json`；
- 如何在部署环境中运行多个 agents；
- 如何通过 Agent Protocol 管理任务；
- 如何在前端或调用侧处理任务状态。

在正式引入 async subagents 前，建议先运行参考实现，观察 trace、thread ID 和 worker pool 行为，再迁移到自己的业务场景。

## 本章小结

Async subagents 把 Deep Agent 的子任务从“同步委派”推进到“后台任务管理”。Supervisor 可以启动长时间运行的 subagent，立即把控制权还给用户，然后按需查询、更新、取消或列出任务。每个 async subagent 都运行在 Agent Protocol server 上，并以独立 thread 和 run 维护状态。

本章最重要的结论是：async subagents 是分布式任务编排能力，不只是普通并行调用。要用好它，需要清晰的 subagent description、合适的 transport 和部署拓扑、足够 worker pool、稳定的 task ID 管理、LangSmith trace 关联，以及能展示任务生命周期的前端体验。

## 参考资料

- [Async subagents](https://docs.langchain.com/oss/python/deepagents/async-subagents)
- [Subagents](https://docs.langchain.com/oss/python/deepagents/subagents)
- [Agent Protocol](https://github.com/langchain-ai/agent-protocol)
- [LangSmith Deployments](https://docs.langchain.com/langsmith/deployments)
- [Deep Agents Event Streaming](https://docs.langchain.com/oss/python/deepagents/event-streaming)
- [Deep Agents Context Engineering](https://docs.langchain.com/oss/python/deepagents/context-engineering)
- [async-deep-agents reference implementation](https://github.com/langchain-ai/async-deep-agents)
