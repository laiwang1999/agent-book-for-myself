# 第 16 章 Frontend Overview：把 Agent 前端做成运行控制台

## 导读

这一章对应 LangChain 官方文档中的 Frontend overview 页面。前面的章节主要站在后端视角讲 Agent：模型、消息、工具、短期记忆、Streaming、Structured Output、Middleware。到了前端章节，问题发生了变化：用户看到的不是 `create_agent`、state schema 或 tool call，而是一个可以观察、控制、恢复和分支的交互界面。

LangChain 的前端 SDK 不是只为“把 token 一个个追加到聊天窗口”而设计。官方页面强调，它面向的是 Agent 应用：长时间运行、可恢复、可中断、有工具调用、有 checkpoint、有 thread state、有 typed state 的应用。换句话说，前端不只是展示层，它可以成为 Agent 工作过程的控制平面。

本章的重点不是讲某个 React 组件怎么写，而是建立一个前端架构模型：后端的 `create_agent` 产生可 streaming 的 LangGraph graph；前端通过 SDK stream API 连接后端；UI 读取 messages、tool calls、interrupts、values、thread metadata 和 checkpoint history，并把这些运行语义转化为用户可理解的操作界面。

## 16.1 本章要解决的问题

很多 AI 应用的第一版前端很像普通聊天框：用户输入一句话，后端返回一段文本，前端把文本追加到 transcript。这个模式适合简单问答，但不适合生产级 Agent。

生产级 Agent 前端通常要回答更多问题：

- Agent 当前在做什么？是在思考、调用工具、等待人工审批，还是已经失败？
- 工具调用的参数、状态、结果和错误如何展示给用户？
- 用户刷新页面、切换设备或网络中断后，能否重新接回正在运行的任务？
- Agent 暂停等待 human-in-the-loop 时，前端如何展示 approve、edit、reject？
- 长任务如何允许用户追加消息、排队提交或取消？
- 用户是否可以从某个 checkpoint 回退、重试或分支？
- 除了聊天消息，前端是否能渲染 todos、引用、文件、指标、业务对象等自定义 state？

LangChain frontend SDK 要解决的正是这些问题。它把 Agent runtime 的语义暴露给前端，而不是只暴露一条文本流。

## 16.2 总体架构：create_agent 后端与 Stream 前端

官方页面给出的架构很直接：每个前端模式都基于同一个路径。

```mermaid
flowchart LR
    U["用户界面"] --> S["Frontend SDK stream handle"]
    S --> API["LangGraph stream API"]
    API --> G["create_agent 编译出的 LangGraph graph"]
    G --> M["Model"]
    G --> T["Tools"]
    G --> C["Checkpointer / Thread State"]
    G --> S
```

后端使用 `create_agent` 创建 Agent。这个 Agent 底层会编译成 LangGraph graph，并暴露 streaming API。

```python
from langchain import create_agent
from langgraph.checkpoint.memory import MemorySaver

agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather, search_web],
    checkpointer=MemorySaver(),
)
```

前端使用 SDK 连接这个 stream API。React、Vue、Svelte 使用 `useStream`，Angular 使用 `injectStream`。

```ts
import { useStream } from "@langchain/react";      // React
import { useStream } from "@langchain/vue";        // Vue
import { useStream } from "@langchain/svelte";     // Svelte
import { injectStream } from "@langchain/angular"; // Angular
```

这套架构有一个重要含义：前端不需要自己重新实现 Agent 状态机。Agent 的 durable thread state、tool-call lifecycle、interrupt、checkpoint history 和 custom state 都来自后端图执行。前端的任务是把这些状态以合适的交互形式呈现出来。

## 16.3 为什么不是普通 AI Chat UI

官方页面列出了一组 LangChain frontend SDK 的能力。可以把它们理解为“Agent UI 与普通聊天 UI 的分界线”。

| 能力 | 前端获得什么 |
| --- | --- |
| Durable threads | 页面刷新、设备切换或重新连接后，不丢失 conversation state |
| Typed agent state | 不只渲染 messages，还能渲染 todos、pipeline outputs、citations、sandbox files、metrics、业务对象 |
| Tool-call lifecycle | 把工具调用展示为有 loading、success、error 状态的 UI 卡片，而不是 raw JSON |
| Interrupts | 支持人工审批、编辑、补充信息，然后从暂停点继续 |
| Checkpoints | 基于状态快照构建 edit、retry、branch、audit、time travel |
| Nested execution | 可视化 deep agents、subagents 和 graph nodes，避免把所有事件压成一条混乱文本流 |
| Framework-native reactivity | 在 React、Vue、Svelte、Angular 中使用各自惯用的 hooks、composables、stores 或 signals |

这些能力说明，Agent 前端的核心不是“显示回复”，而是“显示运行”。当 Agent 会调用工具、暂停、恢复、分支、生成结构化状态时，前端就必须理解这些 runtime semantics。

## 16.4 Type Inference：让前端理解 Agent State

前端 SDK 支持通过类型参数让 stream state 变得类型安全。最小状态通常包含 `messages`：

```ts
import type { BaseMessage } from "langchain";

interface AgentState {
  messages: BaseMessage[];
}

const stream = useStream<AgentState>({
  apiUrl: "http://localhost:2024",
  assistantId: "agent",
});
```

这里的 `assistantId` 对应 `langgraph.json` 中的 graph name。也就是说，前端不是随意连接一个 endpoint，而是连接某个可运行的 graph。

如果 Agent state 暴露了自定义字段，前端接口也应该扩展：

```ts
import type { BaseMessage, Todo } from "langchain";

interface AgentState {
  messages: BaseMessage[];
  todos: Todo[];
}
```

这种类型设计很重要。没有类型约束时，前端很容易把 Agent state 当作任意 JSON 处理，最后 UI 和后端 state schema 脱节。加入类型后，前端可以明确知道哪些字段可渲染、哪些字段可能为空、哪些字段是业务对象。

在工程上，Agent state schema 应该成为前后端契约的一部分。后端添加 `todos`、`citations`、`files` 或 `metrics` 时，前端也要更新对应类型和渲染策略。

## 16.5 渲染消息与输出：从 Markdown 到 Generative UI

官方页面把第一类 pattern 称为 Render messages and output。它覆盖从普通 Markdown 到结构化 UI 的路径。

| Pattern | 解决的问题 |
| --- | --- |
| Markdown messages | 解析并渲染 streamed markdown，包括格式和代码高亮 |
| Structured output | 把 typed agent responses 渲染成自定义 UI，而不是纯文本 |
| Reasoning tokens | 把模型推理过程放在可折叠区块中展示 |
| Generative UI | 基于自然语言提示和 `json-render` 渲染 AI 生成的 UI |

这组能力说明，Agent 输出不一定是“最终答案字符串”。有些输出是 Markdown 文档，有些是结构化 JSON，有些是 reasoning trace，有些是 UI 组件描述。

设计前端时，应该先判断输出类型：

- 如果结果是解释性文本，Markdown 渲染是合理默认。
- 如果结果是订单、报告、引用、任务列表、文件树，应该使用结构化组件。
- 如果需要展示模型思考或中间推理，应使用折叠式区域，避免干扰主流程。
- 如果 Agent 生成的是 dashboard、form、report 这类界面，Generative UI 才有意义。

不要把所有 Agent 输出都塞进一个聊天气泡。聊天气泡适合对话，不适合承载所有业务状态。

## 16.6 展示 Agent 动作：工具调用与 Human-in-the-loop

第二类 pattern 是 Display agent actions。这里的核心是让用户看见 Agent 正在做什么，以及在必要时介入。

`Tool calling` pattern 用来把工具调用渲染成 UI 卡片。一个好的工具卡片至少应该展示：

| 信息 | 意义 |
| --- | --- |
| 工具名称 | 让用户知道 Agent 准备执行什么能力 |
| 参数摘要 | 让用户理解这次调用的范围 |
| 执行状态 | pending、running、success、error |
| 结果摘要 | 避免直接展示过长 raw JSON |
| 错误信息 | 帮助用户理解失败原因和下一步 |

`Headless tools` pattern 则让前端执行浏览器和设备 API，同时保持 Agent 侧的 typed tool schema。这适合需要客户端能力的场景，例如浏览器权限、设备状态、本地交互。

`Human-in-the-loop` pattern 对应前面 Middleware 章节讲过的 interrupt。后端在高风险工具前暂停，前端展示 approve、reject、edit 等操作，用户提交决策后，Agent 从暂停点继续。

这里要注意：human-in-the-loop 不是前端弹窗技巧，而是后端 state、checkpointer、interrupt 和前端交互的组合。前端只负责呈现和提交决策；真正的暂停和恢复语义由 Agent runtime 维护。

## 16.7 管理会话：分支、队列与长任务

第三类 pattern 是 Manage conversations。普通聊天应用通常只有线性历史，而 Agent 应用更接近一个可编辑、可恢复的工作流。

`Branching chat` 允许用户编辑消息、重新生成回复、在多个 conversation branches 之间导航。它依赖 checkpoint history：每个重要状态都是一个可回到的点。

`Message queues` 解决的是另一个常见问题：Agent 正在运行时，用户还想继续发送指令。如果直接把消息插进去，可能破坏当前执行；如果禁止输入，体验又很僵硬。队列模式允许前端收集多个消息，并让 Agent 按顺序处理。

这两个模式体现了 Agent 前端的一个设计原则：会话不是单纯 transcript，而是 thread state 的可视化。Transcript 只是 state 的一部分，分支、队列、checkpoint、run 状态同样属于会话体验。

## 16.8 高级 Streaming：重连与 Time Travel

第四类 pattern 是 Advanced streaming。

`Join & rejoin streams` 允许用户断开后重新连接正在运行的 Agent stream。它适合长任务、弱网络、移动设备切换、浏览器刷新等场景。没有这类能力时，长时间运行的 Agent 很容易因为前端连接中断而变得不可用。

`Time travel` 则允许用户查看、导航并从 conversation history 中任意 checkpoint 恢复。这与 LangGraph 的 checkpoint 机制直接相关。前端可以用它构建调试、审计、重试、回滚、分支等能力。

可以把两者放在一起理解：

| 能力 | 关注点 |
| --- | --- |
| Join & rejoin | 当前 run 还在进行，前端重新接上它 |
| Time travel | 历史 state 已经存在，用户选择回到某个点 |

一个生产级 Agent UI 往往两者都需要。长任务需要 rejoin；复杂任务需要从历史状态重试或分支。

## 16.9 如何选择前端 Pattern

官方页面给出一个以用户需求为起点的选择表。可以整理为：

| 如果用户需要 | 优先使用 |
| --- | --- |
| 理解 Agent 正在做什么 | Tool calling、Reasoning tokens |
| 安全审批敏感动作 | Human-in-the-loop |
| Agent 运行中继续提交任务 | Message queues |
| 离开后回来继续长任务 | Join & rejoin streams |
| 编辑、重试或从早期状态分支 | Branching chat、Time travel |
| 把 state 渲染成应用，而不是聊天 | Structured output、Generative UI、Deep Agents frontend patterns |

这个表的意义在于：不要从组件库开始设计 Agent 前端，而要从用户要完成的控制动作开始。用户只是要看答案，Markdown messages 就够了；用户要监督工具执行，就需要 tool call cards；用户要批准高风险动作，就需要 interrupt UI；用户要回滚和分支，就必须暴露 checkpoint history。

## 16.10 Integrations：组件库负责展示，SDK 负责运行语义

官方页面最后列出几个 integration：

| Integration | 定位 |
| --- | --- |
| AI Elements | 基于 shadcn/ui 的 AI chat 组件，如 `Conversation`、`Message`、`Tool`、`Reasoning` |
| assistant-ui | Headless React framework，内置 thread management、branching、attachment support |
| OpenUI | 面向数据报告和 dashboard 的 generative UI 库，使用 openui-lang component DSL |

这些 integration 可以负责视觉层和交互组件，但它们不应替代 Agent runtime。LangChain frontend SDK 的职责是提供 state、resumability、interrupt、checkpoint semantics；组件库的职责是把这些数据渲染成合适的界面。

因此，架构边界可以这样划分：

| 层次 | 负责什么 |
| --- | --- |
| Agent backend | 模型、工具、state schema、middleware、checkpoint、stream API |
| Frontend SDK | 连接 stream API，暴露 reactive state 和运行语义 |
| Component library | 渲染消息、工具卡片、审批框、分支导航、报告 UI |
| Application UI | 组织业务流程、权限、页面结构和用户任务 |

这个边界清晰后，前端不会被迫理解所有 Agent 内部实现，后端也不会把 UI 展示细节塞进工具结果里。

## 16.11 与前面章节的关系

Frontend overview 是前面多个概念在用户界面中的汇合点：

| 前面章节 | 前端如何使用 |
| --- | --- |
| Messages | 渲染对话、Markdown、reasoning、最终回复 |
| Tools | 展示 tool call lifecycle、参数、结果和错误 |
| Short-term memory | 依赖 thread state 维持上下文连续性 |
| Streaming / Event streaming | 实时展示模型输出、工具事件、运行状态 |
| Structured output | 把 typed response 渲染成业务 UI |
| Middleware | Human-in-the-loop、PII、工具选择等控制逻辑会反映到前端 |
| Checkpoints | 支撑分支、重试、time travel 和 rejoin |
| LangGraph graph | 前端连接的是编译后的 graph stream API |

因此，Agent 前端不是后端完成后的附属页面，而是 Agent 系统设计的一部分。如果后端没有清晰的 state schema、checkpoint 策略和 streaming 事件，前端很难做出稳定的交互。

## 16.12 设计 Agent 前端的工程原则

基于这一页的内容，可以提炼出几条工程原则。

首先，前端要渲染 state，而不只是渲染 text。messages 是最基础的 state，但不是唯一 state。todos、citations、files、tool calls、interrupts、checkpoints 都可能是核心 UI。

其次，长任务必须考虑恢复。只要 Agent 可能运行超过几秒，就要考虑刷新、断网、切换设备和重连。

第三，工具调用要有专门 UI。把工具参数和结果直接塞进聊天消息，会让用户难以理解 Agent 正在做什么，也难以处理错误。

第四，human-in-the-loop 要从后端语义开始设计。前端只做弹窗是不够的，必须有 checkpoint 和 interrupt 支撑暂停与恢复。

第五，类型是前后端契约。Agent state schema 变化时，前端类型和组件也应同步变化。

最后，不要把所有 Agent UI 都做成聊天。聊天是入口之一，但对于报告、审批、文件处理、自动化任务和多步骤工作流，应用式界面往往更清晰。

## 本章小结

LangChain frontend SDK 的核心价值，是把 Agent runtime 的语义带到前端：durable threads、typed state、tool-call lifecycle、interrupts、checkpoints、nested execution 和 framework-native reactivity。它不是普通 token streaming UI，而是面向 Agent 应用的前端连接层。

本章最重要的结论是：Agent 前端应该被设计成运行控制台。它不仅显示模型说了什么，还要显示 Agent 正在做什么、为什么暂停、调用了哪些工具、能否恢复、能否分支、哪些 state 可以被业务组件渲染。理解这一点后，后续的 Markdown messages、tool calling、human-in-the-loop、message queues、time travel 等页面就不再是零散功能，而是一套完整 Agent UI 体系的不同切面。

## 参考资料

- LangChain Docs: Frontend overview, https://docs.langchain.com/oss/python/langchain/frontend/overview
- LangChain Docs: Agents, https://docs.langchain.com/oss/python/langchain/agents
- LangChain Docs: Messages, https://docs.langchain.com/oss/python/langchain/messages
- LangChain Docs: Tools, https://docs.langchain.com/oss/python/langchain/tools
- LangChain Docs: Streaming, https://docs.langchain.com/oss/python/langchain/streaming
- LangChain Docs: Event streaming, https://docs.langchain.com/oss/python/langchain/event-streaming
- LangChain Docs: Structured output, https://docs.langchain.com/oss/python/langchain/structured-output
- LangGraph Docs: Checkpointers, https://docs.langchain.com/oss/python/langgraph/checkpointers
