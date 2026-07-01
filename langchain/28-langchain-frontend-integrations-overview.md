# 第 28 章 Frontend Integrations Overview：在 useStream 与 UI 库之间划清边界

## 导读

这一章对应 LangChain 官方文档中的 Frontend integrations overview 页面。前面一组章节已经讲完 LangChain 前端 SDK 的核心 patterns：Markdown messages、Tool calling、Headless tools、Human-in-the-Loop、Branching chat、Reasoning tokens、Structured output、Message queues、Join & rejoin、Time travel、Generative UI。本章开始进入 integrations：当你已经有 `useStream` 提供的状态，应该选择什么 UI 库来呈现它？

这页官方文档很短，但定位很关键。它强调 `useStream` 是 UI-agnostic 的：它只返回普通 reactive state，例如 messages、tool calls、loading flags、values 和 thread metadata。真正的视觉层可以自己写，也可以接入 CopilotKit、AI Elements、assistant-ui 或 OpenUI。

因此，本章的重点不是“哪个库最好”，而是建立选型边界：LangChain frontend SDK 负责 Agent runtime state；integration library 负责视觉组件、交互框架或生成式 UI 容器。选错边界会导致前端架构混乱：要么把运行语义塞进组件库，要么把组件样式写进 Agent 输出。

## 28.1 本章要解决的问题

当 Agent 后端已经通过 `useStream` 暴露状态后，前端团队通常会遇到三个问题：

- 是否要从零写聊天 UI？
- 是否需要一个完整 chat runtime，而不仅是组件？
- 是否要支持 tool call cards、reasoning blocks、thread management、branching、structured/generative UI？
- 如果用了第三方库，LangChain 的 `useStream` 和这个库谁负责什么？

Integrations overview 给出的答案是：`useStream` 不绑定任何 UI 库。它是连接 Agent runtime 的数据层。你可以把它接到自己写的 React/Vue/Svelte/Angular UI，也可以接到专门的 AI UI 库。

这意味着 integration 选择应从产品形态出发，而不是从流行程度出发。

## 28.2 useStream 的职责：提供运行状态，不提供视觉决策

官方页面明确说，`useStream` is UI-agnostic。它返回 plain reactive state，包括：

| 状态 | 前端用途 |
| --- | --- |
| `messages` | 渲染用户消息、AI 回复、Markdown、reasoning、tool call 归属 |
| `toolCalls` | 渲染工具调用生命周期 |
| `loading flags` | 表示当前 run 是否正在执行 |
| `values` | 渲染 typed agent state 或 structured output |
| `thread metadata` | 支持 checkpoint、branching、rejoin、time travel |

这些状态是 Agent runtime 的语义，不是视觉组件。`useStream` 不规定消息气泡长什么样，不规定工具卡片怎么排版，也不规定 dashboard 如何布局。

可以把边界画成：

```mermaid
flowchart LR
    A["LangGraph Agent"] --> B["useStream"]
    B --> C["Plain reactive state"]
    C --> D["Your custom UI"]
    C --> E["AI Elements"]
    C --> F["assistant-ui"]
    C --> G["OpenUI"]
    A --> H["CopilotKit endpoint"]
    H --> I["CopilotKit runtime"]
```

这张图里，`useStream` 是多数集成的公共数据入口；CopilotKit 更偏完整 runtime 和自定义 endpoint。

## 28.3 四类 Integration 的定位

官方页面列出四个 integration：CopilotKit、AI Elements、assistant-ui、OpenUI。

| Integration | 官方定位 | 可以理解为 |
| --- | --- | --- |
| CopilotKit | Full AI chat runtime with structured generative UI support | 带 runtime 的 React AI copilot 框架 |
| AI Elements | Composable shadcn/ui-based components for AI chat | 可组合的 AI 聊天组件库 |
| assistant-ui | Headless React framework with a full runtime layer | Headless + 可主题化的聊天 runtime 框架 |
| OpenUI | Generative UI library for interactive dashboards | 面向数据报告和 dashboard 的生成式 UI DSL |

这四个库并不处在同一抽象层。AI Elements 更像组件拼装；assistant-ui 更像聊天应用框架；CopilotKit 更像带 endpoint/runtime 的 copilot 系统；OpenUI 则是生成式 dashboard/report 方向。

因此，不能只问“哪个最好”。更准确的问题是：你的前端需要的是组件、chat runtime、copilot runtime，还是 generated dashboard？

## 28.4 CopilotKit：完整运行时与结构化生成式 UI

官方说明 CopilotKit 适合 full AI chat runtime plus structured generative UI。它通常需要在 LangGraph deployment 旁边添加 custom CopilotKit endpoint，然后在 React 中渲染动态 component trees。

可以把 CopilotKit 放在这个位置理解：

| 维度 | CopilotKit |
| --- | --- |
| Best for | 完整 chat runtime，加 structured generative UI |
| UI style | CopilotKit chat shell + custom message renderers |
| Customisation | 自定义 backend endpoint、agent context、renderers |
| Streaming UX | Runtime-managed chat stream with structured assistant payloads |
| Tool calls | 通过 CopilotKit runtime 和 custom renderers |
| Agent format | Structured assistant responses plus optional Markdown |

CopilotKit 更适合你想把 Agent 做成应用内 copilot，而不是只想把 `stream.messages` 渲染成聊天列表。它有更完整的 runtime 层，但也意味着架构耦合更强，需要理解它自己的 endpoint 和 runtime 模型。

选择它的典型信号是：你需要一个成熟 copilot shell、上下文注入、结构化生成式 UI，以及和 LangGraph deployment 并行的 dedicated endpoint。

## 28.5 AI Elements：shadcn/ui 风格的可组合消息组件

官方说明 AI Elements 提供 composable shadcn/ui-based components，例如 `Conversation`、`Message`、`Tool`、`Reasoning`，可以直接接到 `stream.messages`。

它更像一个视觉组件层：

| 维度 | AI Elements |
| --- | --- |
| Best for | 带 rich message types 的聊天 UI |
| UI style | Composable shadcn/ui components |
| Customisation | 直接编辑 source files |
| Streaming UX | Component-level progressive render |
| Tool calls | `Tool`、`ToolHeader`、`ToolOutput` 等组件 |
| Agent format | 任意 `stream.messages` |

AI Elements 适合已经使用 shadcn/ui 或想要组件级控制的项目。它不会强行接管你的整个 chat runtime，而是提供一组可组合 building blocks。你仍然可以保留自己的状态管理、路由、权限和业务布局。

选择它的典型信号是：你需要漂亮、可改、贴近现有设计系统的 AI chat components，并且愿意自己把 `useStream` 状态映射到这些组件。

## 28.6 assistant-ui：Headless React 聊天框架

官方说明 assistant-ui 是 headless React framework with a full runtime layer。它可以通过 `useExternalStoreRuntime` adapter 把 `useStream` bridge 到 `AssistantRuntimeProvider`。

它比 AI Elements 更偏框架：

| 维度 | assistant-ui |
| --- | --- |
| Best for | 最小配置获得完整聊天体验 |
| UI style | Headless slots + default theme |
| Customisation | 覆盖 component slots |
| Streaming UX | Built-in thread management |
| Tool calls | 通过 message slots 自定义 |
| Agent format | 任意 `stream.messages` |

assistant-ui 适合你想快速得到完整 chat app 行为，同时仍然保留较强定制能力。它的重点不是某几个组件，而是把 thread、message、composer、attachment、branching 等聊天体验组织起来。

选择它的典型信号是：你不想自己从零处理完整聊天 UI 的所有交互，但也不想引入 CopilotKit 那样的 dedicated copilot endpoint。

## 28.7 OpenUI：面向数据密集报告的生成式 UI

官方说明 OpenUI 是 generative UI library，允许 agent 生成 declarative component DSL，适合 complete, interactive dashboards，尤其是 data-rich、report-style UIs。

它和第 27 章 Generative UI 的关系最直接：

| 维度 | OpenUI |
| --- | --- |
| Best for | Generated dashboards and reports |
| UI style | Prebuilt component library with declarative DSL |
| Customisation | 通过 CSS custom properties 主题化 |
| Streaming UX | Hoisting：shell 先出现，data 后填充 |
| Tool calls | 可 inline 在 generated UI 中展示 |
| Agent format | 输出 openui-lang text |

OpenUI 不只是聊天组件。它更适合让 Agent 生成数据报告、dashboard、分析页或交互式结果。用户关心的不是一条条聊天消息，而是最终界面本身。

选择它的典型信号是：你的 Agent 主要输出报告、图表、表格、指标和 dashboard，而不是普通对话。

## 28.8 选型矩阵：从产品形态倒推

官方页面提供了比较表。可以整理成更工程化的选型矩阵：

| 如果你要构建 | 优先考虑 | 原因 |
| --- | --- | --- |
| 简单自定义聊天 | 自己写 UI + `useStream` | 状态少，完全可控 |
| shadcn/ui 风格 AI 聊天 | AI Elements | 组件现成，可组合，可编辑 |
| 快速完整聊天应用 | assistant-ui | 内置 thread/runtime 体验 |
| 应用内 Copilot | CopilotKit | runtime、context、structured generative UI 更完整 |
| 数据报告或 dashboard | OpenUI | DSL 和组件更适合 report-style UI |
| 高度定制的企业工作台 | `useStream` + 自有设计系统 | 权限、布局、业务流程通常很特殊 |

这张表背后的原则是：先确定用户要使用什么界面，再选库。不要把聊天组件库强行用于 dashboard，也不要为了普通消息列表引入完整 copilot runtime。

## 28.9 集成边界：UI 库不应该替代 Agent runtime

无论选择哪个 integration，都要守住一个边界：Agent runtime state 来自 LangGraph/LangChain，视觉库只是消费这些状态。

| 层次 | 负责什么 |
| --- | --- |
| Agent backend | 模型、工具、middleware、checkpoint、thread、interrupt、structured output |
| `useStream` | 把运行状态暴露给前端 |
| Integration library | 渲染组件、聊天交互、生成式 UI 容器 |
| Application shell | 路由、权限、业务导航、页面布局 |

如果把工具执行、HITL 审批、checkpoint 恢复这些 runtime 语义塞进 UI 组件内部，系统会变得难以调试。相反，如果 Agent 输出里写满 UI 组件细节，后端也会过度耦合前端实现。

正确的方式是：后端输出结构化 state；`useStream` 暴露 state；UI 库负责显示和交互；应用层决定业务流程。

## 28.10 与前面章节的关系

Integrations overview 是前面 patterns 的落地选型层：

| 前面章节 | Integration 关注点 |
| --- | --- |
| Markdown messages | AI Elements / assistant-ui 可提供消息和 Markdown 容器 |
| Tool calling | 组件库可以提供 Tool 卡片或 slot |
| Human-in-the-Loop | 需要自定义审批卡片或 runtime 支持 |
| Branching chat | assistant-ui 这类 runtime 更适合复杂 thread 体验 |
| Reasoning tokens | AI Elements 提供 Reasoning 组件思路 |
| Structured output | CopilotKit 和自定义组件可渲染 structured assistant payloads |
| Generative UI | CopilotKit 和 OpenUI 更相关 |
| Time travel | 多数需要自定义 inspector 和 timeline |

没有一个 integration 能自动覆盖所有复杂 Agent UX。越接近业务系统、审批流程、调试界面和 time travel，越可能需要自定义组件。

## 28.11 实现检查表

选择前端 integration 时，可以按以下清单判断：

| 检查项 | 问题 |
| --- | --- |
| UI 形态 | 你是在做聊天、copilot、dashboard，还是企业工作台？ |
| Runtime 需求 | 你需要库接管 thread management，还是只要组件？ |
| `useStream` 兼容 | 是否能直接消费 `stream.messages`、`toolCalls`、metadata？ |
| Tool call 展示 | 是否有 tool card 或 slot 机制？ |
| HITL 支持 | 审批 UI 是否容易自定义？ |
| Structured output | 是否支持 typed payload 或 custom renderers？ |
| Generative UI | 是否需要模型生成界面树或 DSL？ |
| 设计系统 | 是否能匹配现有样式和组件规范？ |
| 可维护性 | 团队能否长期维护自定义 slots/renderers？ |
| 业务权限 | Integration 是否会遮蔽必要的权限和审计边界？ |

这份清单能避免一个常见决策错误：只看 demo 漂亮程度，而忽略 Agent runtime 和业务系统的真实复杂度。

## 本章小结

Frontend integrations 的核心前提是：`useStream` 是 UI-agnostic 的。它提供 messages、tool calls、loading flags、values 和 thread metadata；至于这些状态如何渲染，可以由自定义 UI、AI Elements、assistant-ui、CopilotKit 或 OpenUI 完成。

本章最重要的工程结论是：选择 integration 时要先判断产品形态。AI Elements 适合可组合 shadcn/ui 聊天组件，assistant-ui 适合完整 headless chat runtime，CopilotKit 适合应用内 copilot 与 structured generative UI，OpenUI 适合生成 dashboard 和报告。UI 库应消费 Agent state，而不应替代 Agent runtime 或业务权限边界。

## 参考资料

- LangChain Docs: Frontend integrations overview, https://docs.langchain.com/oss/python/langchain/frontend/integrations/overview
- LangChain Docs: Frontend overview, https://docs.langchain.com/oss/python/langchain/frontend/overview
- LangChain Docs: Generative UI, https://docs.langchain.com/oss/python/langchain/frontend/generative-ui
- LangChain Docs: Tool calling, https://docs.langchain.com/oss/python/langchain/frontend/tool-calling
- LangChain Docs: Human-in-the-Loop, https://docs.langchain.com/oss/python/langchain/frontend/human-in-the-loop
- LangChain Docs: Time travel, https://docs.langchain.com/oss/python/langchain/frontend/time-travel
- LangChain Reference: useStream, https://reference.langchain.com
