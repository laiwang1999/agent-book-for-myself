# 第 24 章 Frontend Overview：把 LangGraph 的执行结构渲染到前端

## 导读

这一章对应 LangGraph 官方文档中的 Frontend Overview 页面。前面第 21 章讲了 Agent Chat UI，它提供了一个现成的聊天前端。本章讨论的是更底层的前端模式：当你不是只想展示一条 assistant message，而是想把整个 LangGraph pipeline 的执行过程实时渲染出来时，前端应该如何理解 graph。

LangGraph 的前端优势在于：后端执行结构本身就是可见概念。Named nodes、state keys、checkpoints、interrupts、subgraphs 和 streamed messages 都可以作为 UI 信号。前端不必把复杂 Agent 隐藏成一个黑盒聊天框，而可以把每个节点、每段状态、每个子图和每次暂停都呈现为用户能理解的界面。

## 24.1 本章要解决的问题

传统聊天前端通常只关心两件事：

- 用户发了什么。
- Assistant 回复了什么。

但 LangGraph 应用往往不是普通聊天。它可能是研究流水线、审批流、数据处理流程、代码审查流程、多步骤分析或 multi-agent workflow。用户不只想看最终答案，还想知道系统正在做什么。

Frontend Overview 要解决的是：

| 问题 | 前端模式 |
| --- | --- |
| Graph 有多个节点，如何展示执行进度 | 每个 named node 对应 card、timeline step 或 status badge。 |
| 每个节点输出不同字段，如何展示 | 按 state key 渲染 dedicated UI region。 |
| Streaming 内容来自不同节点，如何分流 | 使用 streaming metadata 或 node-scoped helper。 |
| Graph 中有 subgraph，如何展示嵌套执行 | 在需要时展开 nested execution。 |
| Graph 可能 interrupt，如何让用户参与 | 将 interrupt payload 渲染成表单、确认框或修正入口。 |
| 需要调试或审计，如何回看状态 | 利用 checkpoints 和 state snapshots。 |

这是一种 graph-native UI 思维，而不是 chat-only UI 思维。

## 24.2 与 Agent Chat UI 的关系

Agent Chat UI 是一个开箱即用的 Next.js 应用；Frontend SDK 模式则是构建自定义前端的底层能力。

| 层级 | 作用 |
| --- | --- |
| Agent Chat UI | 快速获得聊天界面，适合验证、演示和定制起点。 |
| Frontend SDK patterns | 直接使用 stream API 渲染 graph execution，适合自定义产品 UI。 |

如果你的产品只是一个通用聊天助手，Agent Chat UI 可能已经足够。如果你的产品需要展示 workflow、状态卡片、分阶段分析、人工审批或嵌套任务，就需要理解本章的 frontend overview。

## 24.3 架构：Graph 结构如何映射到 UI

LangGraph graph 由 named nodes 和 edges 组成。每个 node 执行一个步骤，并把结果写入 state key。

官方页面中的示例可以理解为：

```python
from langgraph.graph import StateGraph, MessagesState, START, END

class State(MessagesState):
    classification: str
    research: str
    analysis: str
    synthesis: str

graph = StateGraph(State)
graph.add_node("classify", classify_node)
graph.add_node("do_research", research_node)
graph.add_node("analyze", analyze_node)
graph.add_node("synthesize", synthesize_node)
graph.add_edge(START, "classify")
graph.add_edge("classify", "do_research")
graph.add_edge("do_research", "analyze")
graph.add_edge("analyze", "synthesize")
graph.add_edge("synthesize", END)

app = graph.compile()
```

这个 graph 天然适合映射成前端 pipeline：

```mermaid
flowchart LR
  A["classify"] --> B["do_research"]
  B --> C["analyze"]
  C --> D["synthesize"]
```

前端可以为四个节点分别展示状态和内容，而不是等最后 `synthesis` 生成后才显示结果。

## 24.4 State Keys 是前端布局的结构依据

在这个示例中，state schema 有四个业务字段：

| State key | 前端展示 |
| --- | --- |
| `classification` | 分类结果区域。 |
| `research` | 资料检索或研究过程区域。 |
| `analysis` | 分析过程区域。 |
| `synthesis` | 最终综合结果区域。 |

这说明 state schema 不只是后端类型定义，也会影响前端信息架构。

如果 state key 设计混乱，例如所有内容都塞进一个 `messages`，前端只能渲染聊天流；如果 state key 按业务阶段清晰拆分，前端就能创建清楚的 workflow UI。

工程上，设计 LangGraph state 时应同时考虑：

- 后端节点如何读写。
- checkpoint 如何保存。
- trace 如何观察。
- 前端如何展示。
- 用户是否需要看到该字段。

## 24.5 `useStream`：前端连接 Graph 的核心入口

官方文档展示了 React SDK 中的 `useStream`：

```tsx
import { useStream } from "@langchain/react";

function Pipeline() {
  const stream = useStream<typeof graph>({
    apiUrl: "http://localhost:2024",
    assistantId: "pipeline",
  });

  const classification = stream.values?.classification;
  const research = stream.values?.research;
  const analysis = stream.values?.analysis;
  const graphNodes = [...stream.subgraphs.values()];
}
```

这里几个概念很关键：

| 字段 | 含义 |
| --- | --- |
| `apiUrl` | Agent Server 地址，本地常见为 `http://localhost:2024`。 |
| `assistantId` | Graph ID，来自 `langgraph.json` 中的 `graphs` key。 |
| `stream.values` | 当前完整 graph state。 |
| `stream.subgraphs` | 发现到的 graph / subgraph 结构。 |

`useStream` 不是只返回一段文本流，而是提供对 graph runtime 的 reactive access。前端可以订阅 state、消息、subgraph 和扩展 channel。

## 24.6 Node-Scoped Streaming：把内容归属到节点

普通聊天流的问题是：所有 token 都像从同一个 assistant 口中说出。对于 graph pipeline，这会丢失“哪个节点产生了这段内容”的信息。

Frontend SDK 提供 selector helpers，例如 `useMessages(stream, node)`，用于读取某个 node 范围内的 streaming content。

这让前端可以实现：

- `classify` 卡片只显示分类节点的消息。
- `do_research` 卡片显示研究节点的搜索过程。
- `analyze` 卡片显示分析节点的中间推理或摘要。
- `synthesize` 区域显示最终输出。

换句话说，streaming metadata 可以把实时内容路由回 graph 结构，而不是混在一个全局文本流里。

## 24.7 `stream.values`：读取完整 Graph State

虽然 node-scoped helpers 适合展示局部流，`stream.values` 仍然是读取完整 state 的入口。

例如最终结果可能在：

```tsx
const final = stream.values?.synthesis;
```

或者某个产品页面需要同时展示多个 state key：

```tsx
const { classification, research, analysis, synthesis } = stream.values ?? {};
```

这适合：

- 最终报告区域。
- 总览面板。
- 状态摘要。
- 条件渲染。
- 调试面板。

但要注意：`stream.values` 是完整 state，不代表所有字段都适合展示给用户。敏感字段、内部 routing 字段、tool result 原文都应该经过过滤或映射。

## 24.8 `stream.subgraphs`：发现 Graph 结构

官方页面说明，`stream.subgraphs` 可以用于 graph-node discovery。也就是说，前端可以知道当前 graph 或 nested graph 中有哪些可见结构。

这适合构建：

- 动态 pipeline timeline。
- Graph 节点卡片。
- 可展开的 subgraph 面板。
- Multi-agent 执行树。
- Debug sidebar。

示例：

```tsx
const graphNodes = [...stream.subgraphs.values()];
```

在复杂 Agent 中，graph 结构可能不是前端硬编码的。通过 `stream.subgraphs`，UI 可以根据 runtime 发现的结构渲染，而不是为每个后端改动手写前端。

## 24.9 Angular、Vue、Svelte 与 SDK 版本

官方页面说明，这些 patterns 使用 v1 frontend SDK packages；如果使用旧版本，需要查看 React、Vue、Svelte、Angular 的 migration guides。

React 使用：

```tsx
useStream(...)
```

Angular 使用同样形状的 stream API：

```ts
injectStream(...)
```

这说明 LangGraph 前端能力不是只绑定 React 的概念。不同框架会有不同 hook 或 injection API，但核心数据模型一致：

- stream。
- values。
- messages。
- subgraphs。
- extension channels。

如果团队已有前端技术栈，不一定要迁移到 React；但要确保使用的是兼容 v1 的前端 SDK。

## 24.10 它为什么不同于 Chat Stream

官方页面明确提出：这些 patterns 不只是 chat stream。原因是很多自定义 graph 服务的是 product workflows，而不是开放式聊天。

典型 workflow 包括：

- Research pipelines。
- Approval flows。
- Data pipelines。
- Data enrichment。
- Code review。
- Planning。
- Multi-step analysis。

这些场景中的用户问题不是“机器人说了什么”，而是：

- 现在进行到哪一步？
- 哪一步失败了？
- 哪一步需要我确认？
- 哪些中间结果已经产生？
- 最终输出基于哪些阶段？
- 是否可以展开某个子任务？

Chat stream 只能回答最终文本；graph-native stream 能回答执行过程。

## 24.11 Runtime Concept 到 Frontend UX 的映射

官方页面给出一张很重要的映射表，可以整理为：

| Runtime concept | Frontend UX |
| --- | --- |
| Named nodes | 每个 graph node 对应一个 card、timeline step 或 status badge。 |
| State keys | 对 typed outputs 建立专门 UI 区域，例如 classification、sources、analysis、final synthesis。 |
| Streaming metadata | 把 partial messages 路由到产生它们的节点。 |
| Checkpoints | 为调试和审计提供历史状态查看或恢复入口。 |
| Interrupts | 暂停某个节点，等待人类输入、审批或修正后继续。 |
| Subgraphs | 在用户需要时揭示嵌套执行细节。 |

这张表可以作为 LangGraph 前端设计的起点。不要先设计一个普通聊天框，再想办法塞入 graph 信息；应该从 graph runtime concepts 出发，决定哪些概念需要被用户看到，哪些只给开发者或管理员看到。

## 24.12 从简单 Chat 到 Workflow Debugger

官方页面指出，因为 SDK 直接暴露这些 runtime concepts，前端可以从简单 chat panel 扩展到完整 workflow debugger，而无需改变 backend protocol。

可以理解为一个渐进路径：

| 阶段 | 前端形态 |
| --- | --- |
| 第 1 阶段 | 普通聊天面板，只显示 messages。 |
| 第 2 阶段 | 展示 tool calls 和 tool results。 |
| 第 3 阶段 | 按 node 展示 pipeline progress。 |
| 第 4 阶段 | 展示 state key 对应的结构化区域。 |
| 第 5 阶段 | 支持 interrupt、resume、time travel。 |
| 第 6 阶段 | 支持 subgraph 展开和 workflow debugging。 |

这说明前端复杂度可以随产品成熟度增长。你不必一开始就做完整调试器，但后端协议已经保留了扩展空间。

## 24.13 Patterns：Graph Execution

Frontend Overview 页面列出第一个相关 pattern：Graph execution。

它的目标是可视化 multi-step graph pipelines，提供 per-node status 和 streaming content。

适合场景：

- 研究 Agent 显示“分类、检索、分析、综合”四阶段。
- 审批 Agent 显示“收集信息、风险分析、人工确认、执行动作”。
- 数据处理 Agent 显示“读取、清洗、增强、写入”。
- 代码审查 Agent 显示“扫描、定位、解释、建议修复”。

Graph execution UI 的关键不是让图更炫，而是降低用户等待期间的不确定感。用户能看到系统正在进行哪一步，就更容易理解长运行 Agent。

## 24.14 Patterns：Custom Stream Channels

第二个 pattern 是 Custom stream channels。它允许从 server 端 stream 自定义数据到前端，并用 `useExtension` 和 `useChannel` 读取。

这适合默认 messages / values 不够表达的场景：

- 进度百分比。
- 文件处理数量。
- 搜索结果增量。
- 中间指标。
- 后端事件。
- UI-only 状态信号。

Custom channels 的价值在于：前端不必把所有实时信息都塞进 assistant message。后端可以定义更结构化的 stream channel，前端用专门组件渲染。

## 24.15 Related Patterns：与通用 LangChain 前端模式的关系

官方页面说明，LangChain frontend patterns 也适用于任意 LangGraph graph，包括：

- Markdown messages。
- Tool calling。
- Human-in-the-loop。
- Resumable streams。
- Time travel。

这些模式和 LangGraph 的 graph-native UI 并不冲突。它们共享同一个核心 stream data model。

例如：

- Markdown messages 可以用于渲染 `synthesize` 节点输出。
- Tool calling 可以嵌入某个 node card。
- Human-in-the-loop 可以由 interrupt payload 驱动。
- Resumable streams 可以恢复 long-running thread。
- Time travel 可以在 debug 面板中暴露。

这说明前端可以既保留聊天体验，又展示 workflow 结构。

## 24.16 前端设计的工程原则

把 LangGraph 渲染到前端时，建议遵守几条原则：

| 原则 | 说明 |
| --- | --- |
| 先决定用户需要看什么 | 不是所有 state 和 subgraph 都要展示。 |
| 按 node 显示进度 | 长流程比单一 spinner 更可解释。 |
| 按 state key 显示结果 | 结构化输出比长文本更容易扫描。 |
| 默认折叠低价值细节 | Tool result 和 subgraph 可按需展开。 |
| Interrupt 要转成产品交互 | 不要把原始 JSON payload 直接丢给用户。 |
| Debug 信息与用户信息分层 | 管理员、开发者、普通用户看到的粒度不同。 |
| 注意敏感数据 | `stream.values` 可能包含不该展示的字段。 |

Frontend SDK 提供能力，但 UI 设计仍需要产品判断。Graph 的每个概念都“可见”，不代表都应该“默认可见”。

## 24.17 本章在整组资料中的位置

Frontend Overview 是前后端连接的概念总览。

- 它承接 Agent Chat UI，但更偏自定义前端。
- 它依赖 Local Server / Deployment 提供 `apiUrl`。
- 它使用 Streaming 和 Event Streaming 暴露 runtime state。
- 它和 Interrupts 共同实现 human-in-the-loop UI。
- 它和 Time Travel 共同支持 rerun / fork / debugger。
- 它和 Subgraphs 共同支持 nested workflow 可视化。

学完本章后，读者应该理解：LangGraph 前端不必只是聊天窗口。只要后端 graph 结构清晰，前端就能把执行过程转化为可解释的 workflow UI。

## 本章小结

LangGraph Frontend Overview 的核心思想是：前端可以直接映射 graph runtime concepts。Named nodes 可以成为卡片或时间线步骤；state keys 可以成为结构化展示区域；streaming metadata 可以把局部内容路由到对应节点；checkpoints 支持审计和恢复；interrupts 支持人工参与；subgraphs 支持嵌套执行展示。

在 React 中，`useStream` 是核心入口，它通过 `apiUrl` 和 `assistantId` 连接 Agent Server，并暴露 `stream.values`、`stream.subgraphs` 以及 node-scoped message helpers。Angular 等框架也使用相同形状的 stream API。工程上，应该从 graph 的节点和 state 设计前端布局，而不是把所有内容都塞进一个聊天流。这样 Agent 才能从“黑盒回复”变成“可解释的工作流”。

## 参考资料

- LangChain Docs: [Frontend Overview](https://docs.langchain.com/oss/python/langgraph/frontend/overview)
- LangChain Docs: [Graph execution](https://docs.langchain.com/oss/python/langgraph/frontend/graph-execution)
- LangChain Docs: [Custom stream channels](https://docs.langchain.com/oss/python/langgraph/frontend/custom-stream-channels)
- LangChain Docs: [Agent Chat UI](https://docs.langchain.com/oss/python/langgraph/ui)
- LangChain Docs: [Streaming](https://docs.langchain.com/oss/python/langgraph/streaming)
- LangChain Docs: [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
