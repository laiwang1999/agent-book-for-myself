# 第 23 章 Frontend Overview：Deep Agent 前端架构总览

## 导读

这一章对应 Deep Agents 官方文档中的 Frontend Overview 页面。前面章节主要讨论 Deep Agent 的后端能力：subagents、memory、skills、sandbox、streaming、rubric 和 permissions。本章开始进入前端层：当 Agent 运行时间变长、会委派任务、会读写文件、会产出 artifacts 时，前端应该如何呈现它？

Deep Agent 的前端不应该只是一个普通聊天窗口。普通聊天 UI 只需要显示用户消息和 assistant 回复；Deep Agent UI 还要显示 coordinator、subagent 发现、任务进度、todo list、sandbox 文件、工具调用和中断审批。换句话说，Deep Agent 前端更接近 IDE、任务板或 workflow monitor，而不是单纯的聊天气泡。

本章会把官方页面整理为一个前端架构总览：先解释为什么 Deep Agent 需要专门的 UI，再介绍 coordinator-worker architecture、`useStream`、`stream.subagents`、`stream.values`、tool-call state、interrupts，以及后续几个前端 patterns 的位置。

## 23.1 本章要解决的问题

Deep Agent 的运行过程包含很多用户看不见就会误解的状态：

- 主 Agent 是否已经拆分任务？
- 哪些 subagents 正在工作？
- 任务计划是否更新？
- 当前 todo list 完成到哪里？
- Agent 是否正在读文件、调用搜索、运行代码？
- sandbox 中生成了哪些 artifacts？
- 是否有工具调用等待人工批准？
- 长任务是否仍在运行，还是已经失败？

如果前端只显示一个“正在生成”的气泡，用户无法理解系统在做什么，也无法及时介入。Deep Agent 前端的目标是把这些隐藏状态结构化呈现出来。

## 23.2 Deep Agent 前端的基本定位

官方文档给出的核心判断是：Deep Agents are most useful when the UI makes delegation visible。也就是说，Deep Agent 的价值并不只在最终答案，而在它如何把长任务拆分、委派、执行和整合。

因此，前端要从“聊天记录”升级为“工作流界面”：

| 普通聊天 UI | Deep Agent UI |
| --- | --- |
| 显示用户与 assistant 消息 | 显示 coordinator、subagents、tools 和 state |
| 关注最终回答 | 同时关注过程、进度和 artifacts |
| 消息是核心单位 | 任务、子任务、文件、工具调用都是核心单位 |
| 用户只能等待结果 | 用户可以查看进度、展开细节、审批中断 |
| 更像聊天软件 | 更像 IDE、任务板或 workflow monitor |

这并不意味着 Deep Agent UI 不需要聊天。聊天仍是入口，但它不应该是唯一呈现层。

## 23.3 Coordinator-worker architecture

Deep Agents 使用 coordinator-worker architecture。主 Agent 负责规划、协调和最终综合；specialized subagents 在隔离上下文中完成具体任务。

后端示例：

```python
from deepagents import create_deep_agent

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    tools=[get_weather],
    system_prompt="You are a helpful assistant",
    subagents=[
        {
            "name": "researcher",
            "description": "Research assistant",
        }
    ],
)
```

前端要反映这个架构：

```mermaid
flowchart LR
    User["用户"] --> UI["Frontend"]
    UI --> Stream["useStream"]
    Stream --> Coordinator["Coordinator messages"]
    Stream --> Subagents["Subagent discovery"]
    Stream --> Values["Shared state"]
    Stream --> Tools["Tool-call state"]
    Stream --> Artifacts["Sandbox artifacts"]
```

主对话流展示 coordinator messages；subagent 面板展示 worker 任务；state 面板展示 todos、plans、report sections；sandbox 面板展示文件和 diff。

## 23.4 `useStream`：前端连接 Deep Agent 的入口

官方文档使用 v1 frontend SDK。前端通过 `@langchain/react` 的 `useStream` 连接 Deep Agent，方式与普通 `createAgent` 类似。

示例：

```tsx
import { useStream } from "@langchain/react";

function App() {
  const stream = useStream<typeof agent>({
    apiUrl: "http://localhost:2024",
    assistantId: "agent",
  });

  const todos = stream.values?.todos;
  const subagents = [...stream.subagents.values()];
}
```

几个关键点：

- `apiUrl` 指向 LangGraph/Agent backend；
- `assistantId` 指向要运行的 assistant；
- type parameter 可以让 stream state 类型更安全；
- Deep Agent patterns 使用 `stream.subagents`、selector helpers 和 `stream.values`。

这说明 Deep Agent 前端不是自己手写 SSE/WebSocket parser，而是通过 SDK 获得结构化 stream handle。

## 23.5 SDK 暴露了哪些结构

官方页面列出 frontend SDK 对 Deep Agent UI 最重要的 projections：

| Projection | 用途 |
| --- | --- |
| `stream.messages` | coordinator conversation 和最终综合 |
| `stream.subagents` | specialist workers 的 live discovery、status 和 task metadata |
| `stream.values` | shared state，例如 todos、plans、report sections、sandbox metadata 或 custom state |
| Tool-call state | 把 filesystem、search、browser 或业务工具渲染成 progress/result cards |
| Interrupts | 暂停 delegated work，等待用户审批或补充输入，同时不丢失 run state |

这些结构共同让前端能够从“对话界面”升级到“任务界面”。用户可以看到 Agent 当前计划、谁在执行、执行到哪一步、是否需要用户介入。

## 23.6 `stream.messages`：主线对话与最终综合

`stream.messages` 对应 coordinator conversation。它适合展示：

- 用户消息；
- 主 Agent 的高层说明；
- 最终回答；
- 任务完成后的总结；
- 需要用户直接阅读的主要内容。

不建议把所有 subagent 输出都混进 `stream.messages` 所在的主聊天流。Subagent 的内部消息、工具调用和中间结论更适合显示在可展开区域。主线应该保持清晰，承担“用户与 coordinator 对话”的角色。

## 23.7 `stream.subagents`：让委派变得可见

`stream.subagents` 是 Deep Agent 前端区别于普通聊天 UI 的关键。它可以显示：

- 哪个 subagent 被启动；
- subagent 的名称；
- 当前 status；
- task metadata；
- 子任务消息；
- 子任务结果；
- nested subagents。

前端可以把每个 subagent 渲染成任务卡片：

| 卡片字段 | 作用 |
| --- | --- |
| Name | 展示 worker 类型，例如 researcher、coder、auditor |
| Status | running、completed、failed、interrupted |
| Task | 该 worker 被委派的任务描述 |
| Progress | 当前工具调用或消息摘要 |
| Output | 子任务最终结果 |
| Expand | 展开查看详细 messages 和 tool calls |

这样用户能看到 Deep Agent 正在分解任务，而不是盲等结果。

## 23.8 `stream.values`：把 Agent state 映射成 UI state

Deep Agent 的 state 不只是 messages。`stream.values` 可以暴露 shared state，例如：

- todos；
- plan；
- report sections；
- sandbox metadata；
- current files；
- generated artifacts；
- custom state keys。

官方示例中：

```tsx
const todos = stream.values?.todos;
```

Todo list 是最常见的 UI state。它让用户看到 Agent 计划、已完成项、进行中项和剩余任务。对于长任务，这比 token streaming 更能建立信任。

工程上，建议把用户关心的长任务状态设计成明确 state keys，而不是让前端从文本中解析。

## 23.9 Tool-call state：工具调用应该是卡片，不只是文本

Deep Agent 会调用各种工具：

- filesystem tools；
- search tools；
- browser tools；
- sandbox execute；
- domain tools；
- approval tools。

这些工具调用不应该全部渲染成普通文本。更好的方式是用卡片展示：

- 工具名；
- 参数摘要；
- 进度；
- 成功或失败；
- 结果 preview；
- 可展开原始输出；
- 生成 artifacts 的链接。

例如，`execute` 可以显示命令、exit code、stdout preview；`read_file` 可以显示文件路径和读取范围；搜索工具可以显示查询和 top results。

这样用户能理解 Agent 的行动路径，也能在失败时定位问题。

## 23.10 Interrupts：前端必须支持暂停与恢复

Human-in-the-loop、permissions 和某些工具会触发 interrupts。前端需要识别这些状态，并展示审批或输入界面。

常见 interrupt UI 包括：

- 工具调用审批；
- 文件写入审批；
- 删除、发送、支付、部署确认；
- OAuth 授权；
- 缺少用户输入；
- 中断后恢复运行。

关键是不要把 interrupt 当成普通错误。Interrupt 是预期控制流：Agent 暂停，等待用户决定，然后从同一个 run state 恢复。前端必须保留 thread/run context，不能重新开始一个新任务。

## 23.11 Sandbox UI：从聊天到 IDE-like experience

官方页面把 sandbox 作为 Deep Agent 前端的一个重要 pattern。Sandbox-backed Agent 会生成和修改文件，前端可以提供类似 IDE 的体验：

- 文件浏览器；
- 代码查看器；
- diff panel；
- artifact preview；
- 命令输出；
- 测试结果；
- 下载按钮。

如果 Agent 是 coding assistant 或 data analysis assistant，只显示最终文本会浪费大量能力。用户需要看到生成了哪些文件、哪些文件被修改、测试是否通过、图表或报告在哪里。

Sandbox UI 是 Deep Agent 前端区别于普通聊天产品的重要方向。

## 23.12 三个官方前端 patterns

Frontend Overview 页面列出三个 Deep Agent 专属 pattern。

| Pattern | 目标 |
| --- | --- |
| Subagent streaming | 展示 specialist subagents 的 streaming content、progress tracking 和 collapsible cards |
| Todo list | 从 Agent state 实时同步 todo list，展示任务进度 |
| Sandbox | 构建带 file browser、code viewer、diff panel 的 IDE-like UI |

这三个 pattern 分别对应 Deep Agent 的三个核心用户体验问题：

- “谁在做什么？”对应 subagent streaming；
- “任务进展如何？”对应 todo list；
- “Agent 产出了什么文件？”对应 sandbox。

后续章节可以把这三类 pattern 分别展开。

## 23.13 与通用 LangChain 前端 patterns 的关系

官方文档说明，LangChain frontend patterns 也适用于 Deep Agents，例如：

- markdown messages；
- tool calling；
- human-in-the-loop；
- branching chat；
- structured output；
- message queues；
- join/rejoin；
- time travel；
- generative UI。

Deep Agents 建立在同一套 LangGraph runtime 上，因此 `useStream` 的核心 API 仍然一致。区别在于 Deep Agent 更强调 subagent、state、sandbox 和长任务可见性。

如果需要更底层的 graph visualization，可以参考 LangGraph frontend patterns，用 graph nodes 和 state keys 映射 UI components。

## 23.14 前端设计原则

结合本页和前面 streaming 章节，可以总结出几条 Deep Agent 前端原则：

| 原则 | 说明 |
| --- | --- |
| 不要只做单气泡聊天 | Deep Agent 的过程也需要可见 |
| Coordinator 与 subagents 分层 | 主线对话与 worker 细节分开展示 |
| State 优先于文本解析 | todos、plans、artifacts 应作为 state values 暴露 |
| Tool calls 结构化展示 | 工具调用用卡片、进度和结果 preview 表达 |
| Interrupt 是控制流 | 审批和补充输入应保留 run state |
| Sandbox artifacts 可浏览 | 文件、diff、命令结果和下载应可视化 |
| 默认折叠细节 | 避免把所有 token 和工具输出直接淹没用户 |

这些原则的目标是降低长任务的不透明感。用户看到系统如何分解任务、谁在执行、是否卡住、是否需要介入，才会信任 Agent。

## 23.15 常见失败模式

**只显示最终回答**

用户无法理解长任务过程，也无法知道 subagent 是否失败。应至少展示 subagent 状态和 todo list。

**把所有内容塞进聊天流**

Subagent messages、tool calls、logs 和 artifacts 全部混在聊天里，会让主线不可读。应分区展示。

**从文本中解析进度**

依赖 assistant 文本解析 todo 或状态不稳定。应使用 `stream.values`。

**没有 interrupt UI**

HITL 或 permission interrupt 触发后，前端没有审批界面，任务会像卡住一样。应设计审批与 resume 流程。

**忽略 sandbox artifacts**

如果 Agent 生成文件但前端不展示，用户只能看到文字摘要，无法检查真实产物。

## 23.16 设计检查表

设计 Deep Agent 前端时，可以使用下面清单：

| 问题 | 检查点 |
| --- | --- |
| 是否使用 v1 frontend SDK | 是否通过 `useStream` 连接 Agent |
| 主线是否清晰 | `stream.messages` 是否只展示 coordinator 主线 |
| Subagents 是否可见 | 是否渲染 `stream.subagents` |
| Todo 是否实时同步 | 是否从 `stream.values.todos` 读取 |
| 自定义 state 是否设计 | plans、sections、artifacts 是否有 state keys |
| Tool calls 是否结构化 | 是否用卡片展示工具状态和结果 |
| Interrupts 是否支持 | 是否能 approve/edit/reject/respond 并恢复 |
| Sandbox 是否可浏览 | 是否有 file browser、code viewer、diff panel |
| 细节是否可折叠 | 是否避免 token 和 logs 淹没用户 |
| 是否支持长任务 | 是否考虑断线重连、join/rejoin 和任务状态恢复 |

## 本章小结

Deep Agent 前端的核心任务是让 delegation visible。用户不应只看到一个 opaque assistant bubble，而应看到 coordinator、subagents、todos、tool calls、interrupts 和 sandbox artifacts。LangChain v1 frontend SDK 通过 `useStream` 暴露 `stream.messages`、`stream.subagents`、`stream.values` 和 tool-call state，为这种工作流式 UI 提供基础。

本章最重要的结论是：Deep Agent 前端更像任务监控与 IDE 混合体，而不是普通聊天窗口。聊天是入口，subagent streaming 展示分工，todo list 展示进度，sandbox UI 展示产物，interrupt UI 支持人工控制。只有这些状态都可见，长时间运行的 Agent 才具备可理解和可操作的用户体验。

## 参考资料

- [Frontend overview](https://docs.langchain.com/oss/python/deepagents/frontend/overview)
- [Subagent streaming](https://docs.langchain.com/oss/python/deepagents/frontend/subagent-streaming)
- [Todo list](https://docs.langchain.com/oss/python/deepagents/frontend/todo-list)
- [Sandbox frontend](https://docs.langchain.com/oss/python/deepagents/frontend/sandbox)
- [Deep Agents Event Streaming](https://docs.langchain.com/oss/python/deepagents/event-streaming)
- [LangChain frontend patterns](https://docs.langchain.com/oss/python/langchain/frontend/overview)
- [LangGraph frontend patterns](https://docs.langchain.com/oss/python/langgraph/frontend/overview)
