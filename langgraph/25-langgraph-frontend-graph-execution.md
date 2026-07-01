# 第 25 章 Graph Execution UI：把多步骤 Agent 流程变成可见进度

## 导读

这一章对应 LangGraph 官方文档中的 Frontend Graph execution 页面。上一章讲的是 Frontend Overview：前端可以把 graph 的 nodes、state、subgraphs、interrupts 和 stream 信息直接映射为 UI。本章进一步聚焦一个具体模式：Graph execution cards。

Graph execution cards 的目标是把多步骤 LangGraph pipeline 可视化。用户不再只看到一个长时间等待后的最终回复，而是能看到每个节点是否 pending、running、complete 或 error，以及每一步实时产生了什么内容。这对生产 Agent 很重要，因为它把内部执行结构转化为产品体验，减少黑盒感，也方便调试和用户理解。

## 25.1 本章要解决的问题

当 Agent 执行时间超过几秒，普通聊天 UI 很容易让用户困惑：

- 系统现在卡住了吗？
- 是在检索、分析，还是生成最终答案？
- 哪一步失败了？
- 中间结果是什么？
- 为什么最后答案是这样？

Graph execution UI 用一组节点卡片和进度条回答这些问题：

| 问题 | UI 答案 |
| --- | --- |
| 当前执行到哪一步 | 顶部 pipeline progress bar。 |
| 每个节点是否完成 | 节点 status badge。 |
| 某节点正在生成什么 | node-scoped streaming content。 |
| 节点输出太长怎么办 | collapsible NodeCard。 |
| 图有条件分支怎么办 | 从 `stream.subgraphs` 只渲染当前 run 真实出现的节点。 |
| 并行节点内容如何分流 | 使用 scoped messages，而不是按全局消息顺序猜。 |

这让 Agent 从“一个回答”变成“一个可观察的工作流”。

## 25.2 为什么 Graph Execution UI 适合生产 Agent

官方页面强调：LangGraph agents 不是黑盒。Graph 由具名节点组成，这些节点按顺序或并行执行，例如 `classify`、`research`、`analyze`、`synthesize`。

Graph execution cards 把这些节点显示出来：

- 每个 node 一个 card。
- card 显示 node name。
- card 显示 status。
- card 显示该 node 的 streaming content。
- 顶部进度条显示整体完成情况。

这比单一 spinner 更接近用户心理模型。用户看到“Research 正在运行”，比看到“Loading...”更容易等待，也更容易相信系统确实在做事。

## 25.3 从节点到卡片：Node 是 UI 的基本单元

一个研究型 graph 可能包含四个节点：

1. `classify`：分类用户问题。
2. `research`：收集相关信息。
3. `analyze`：分析资料并得出结论。
4. `synthesize`：生成最终回复。

在前端中，它们可以映射为四张卡片：

```mermaid
flowchart LR
  A["Classify Card"] --> B["Research Card"]
  B --> C["Analyze Card"]
  C --> D["Synthesize Card"]
```

每张卡片展示自己的状态和内容。这样用户能区分“系统正在研究资料”和“系统正在组织最终答案”，而不是把所有中间文本混成一段 assistant message。

## 25.4 不要硬编码节点列表：用 `stream.subgraphs` 自动发现

官方文档强调，前端不需要硬编码节点列表。`useStream` 会通过 `stream.subgraphs` 发现当前 run 中观察到的节点，并为每个节点暴露 `SubgraphDiscoverySnapshot`。

示例：

```tsx
const graphNodes = [...stream.subgraphs.values()];

graphNodes.forEach((node) => {
  console.log(node.nodeName, node.status);
});
```

这样做有两个好处：

| 好处 | 说明 |
| --- | --- |
| 适应动态 graph | 条件分支跳过的节点不会出现，不会留下空卡片。 |
| 降低前后端耦合 | 后端调整节点顺序时，前端仍能从 stream 发现实际执行结构。 |

当然，节点名仍然是 UI 体验的一部分。后端作者应有意识地给节点命名，因为 `node.nodeName` 会出现在 progress bar 和 card header 中。

## 25.5 `useStream` 的基本设置

React 中的核心入口是：

```tsx
import { useStream } from "@langchain/react";

const AGENT_URL = "http://localhost:2024";

export function PipelineChat() {
  const stream = useStream<typeof myAgent>({
    apiUrl: AGENT_URL,
    assistantId: "graph_execution_cards",
  });

  const graphNodes = [...stream.subgraphs.values()];

  return (
    <div>
      <PipelineProgress nodes={graphNodes} isLoading={stream.isLoading} />
      <NodeCardList
        nodes={graphNodes}
        stream={stream}
        isLoading={stream.isLoading}
      />
    </div>
  );
}
```

这里关键字段包括：

| 字段 | 含义 |
| --- | --- |
| `apiUrl` | Agent Server 地址，本地通常是 `http://localhost:2024`。 |
| `assistantId` | Graph ID，对应 `langgraph.json` 中的 graph key。 |
| `stream.subgraphs` | 当前 run 发现的节点快照。 |
| `stream.isLoading` | 当前 stream 是否仍在运行。 |

`useStream<typeof myAgent>` 提供 type-safe stream state。文档也提示，如果使用 Python 或 JavaScript 后端，可以参考对应的 type inference 资料。

## 25.6 用 `useMessages(stream, node)` 路由节点内容

Graph execution UI 的核心不是拿全局 messages，而是读取某个 node 范围内的 messages。

官方示例：

```tsx
import {
  useMessages,
  type AnyStream,
  type SubgraphDiscoverySnapshot,
} from "@langchain/react";
import { AIMessage } from "langchain";

function NodeCard({
  node,
  stream,
}: {
  node: SubgraphDiscoverySnapshot;
  stream: AnyStream;
}) {
  const messages = useMessages(stream, node);
  const lastAIMessage = messages.find(AIMessage.isInstance);
  const streamingContent = lastAIMessage?.text ?? "";

  return <NodeCardBody node={node} content={streamingContent} />;
}
```

`useMessages(stream, node)` 会打开一个 scoped subscription，订阅该节点 namespace 下的消息。节点卡片卸载时，订阅会自动释放。

这个模式避免了一个常见错误：按全局消息顺序猜“哪段内容属于哪个节点”。并行路径、条件分支或 subgraph 出现后，全局顺序很容易误导 UI。

## 25.7 节点状态：pending、running、complete、error

每个 `SubgraphDiscoverySnapshot` 都携带状态：

```tsx
type NodeStatus = SubgraphDiscoverySnapshot["status"];
const status: NodeStatus = node.status;
```

状态可能是：

| 状态 | UI 含义 |
| --- | --- |
| `pending` | 已发现但尚未完成，或等待执行。 |
| `running` | 当前节点正在执行。 |
| `complete` | 节点已完成。 |
| `error` | 节点执行出错。 |

前端不应该自己用计时器推断状态。直接使用 `node.status` 更可靠，因为它来自 LangGraph stream 的执行信息。

## 25.8 构建 Pipeline Progress Bar

顶部进度条提供全局视图。官方示例的思路是：

1. 找到第一个尚未 complete 的节点。
2. 如果 stream 仍在 loading，把这个节点显示为 running。
3. 已完成节点显示绿色。
4. 错误节点显示红色。
5. pending 节点显示灰色。

简化后的状态映射：

```tsx
const colors = {
  pending: "bg-gray-200 text-gray-500",
  running: "bg-blue-400 text-white animate-pulse",
  complete: "bg-green-500 text-white",
  error: "bg-red-500 text-white",
};
```

这种进度条适合线性 pipeline，也可用于动态 pipeline。对于复杂并行流程，可以把 progress bar 扩展成分组视图或执行树，但核心仍然是：从 discovered nodes 读取状态，而不是在前端重新实现调度逻辑。

## 25.9 NodeCard：把状态和内容放在一起

NodeCard 通常包含：

- Node name。
- Status badge。
- 折叠 / 展开按钮。
- 当前 streaming content 或 completed content。
- 空状态，例如 `Processing...`。

官方示例中，卡片在节点 running 时自动展开，complete 时自动折叠：

```tsx
const [open, setOpen] = useState(node.status === "running");

useEffect(() => {
  if (node.status === "running") setOpen(true);
  if (node.status === "complete") setOpen(false);
}, [node.status]);
```

这个交互设计很实用。长 pipeline 中，如果所有完成节点都展开，页面会变得很吵；自动折叠完成节点，让用户专注当前正在运行的步骤。

## 25.10 Streaming Content 与 Completed Content

官方文档强调：NodeCard 读取 scoped messages 可以同时支持 streaming 和 final content。

这比直接读取 state key 更稳，原因是 node name 不一定等于它写入的 state key。例如：

- node name 是 `do_research`。
- state key 是 `research`。

如果前端假设二者一致，就会出错。更好的模式是：

| 数据来源 | 使用场景 |
| --- | --- |
| `useMessages(stream, node)` | 渲染某个 node 的 streaming 和 completed messages。 |
| `stream.values` | 有意读取 whole-graph state，例如最终 `synthesis` 字段。 |

因此，NodeCard 用 scoped messages；总览、最终输出或结构化区域才用 `stream.values`。

## 25.11 Markdown 渲染要容忍不完整语法

Streaming content 可能包含未完成的 Markdown。例如模型刚输出了：

```markdown
**关键结论
```

但还没输出闭合的 `**`。如果 Markdown renderer 对不完整语法不稳，UI 可能闪烁或报错。

因此，节点卡片中的 Markdown 渲染应满足：

- 能处理 partial tokens。
- 能处理未闭合列表、代码块、粗体标记。
- 在 streaming 过程中不要频繁造成布局大幅跳动。
- 对长文本使用折叠或最大高度。

这类问题在 Graph execution UI 中更常见，因为多个 node 可能同时或连续 streaming。

## 25.12 NodeCardList：只显示相关节点

官方示例中，`NodeCardList` 会跳过尚未 complete 且非 running 的节点：

```tsx
if (!isComplete && !isRunning) return null;
```

这让 UI 只展示已经发生或正在发生的步骤，而不是一开始就铺满所有可能节点。

这种做法适合动态 pipeline：

- 简单问题可能跳过 research。
- 某些输入可能走安全审查。
- 某些工具失败后进入 repair 节点。
- 某些用户没有权限触发某些分支。

如果前端硬编码全量节点，用户会看到很多永远不会运行的空卡片。使用 discovered nodes 可以避免这种噪音。

## 25.13 处理动态 Pipeline

并不是所有 graph 都有固定路径。LangGraph 可以根据输入条件跳过节点、选择分支或并行执行。官方文档说明，discovery map 只包含当前 thread 实际观察到的节点：

```tsx
const activeNodes = [...stream.subgraphs.values()];
```

前端有两种展示策略：

| 策略 | 适用情况 |
| --- | --- |
| 只显示 discovered nodes | 用户只关心实际发生的步骤。 |
| 显示预期节点，并 dim 掉未出现节点 | 用户需要理解完整流程模板。 |

对于普通用户，第一种更简洁。对于开发者或管理员，第二种有助于解释“为什么某个节点被跳过”。

## 25.14 错误节点不要拖垮整个 Pipeline UI

Best practices 提到要按节点处理错误。如果某个节点失败，应在该节点 card 中展示错误，而不是让整个 pipeline UI 崩掉。

错误展示可以包括：

- 节点名。
- 错误摘要。
- 是否可重试。
- 是否需要人工介入。
- trace 链接。
- 已完成节点是否保留。

这对用户体验很重要。一个节点失败时，前面完成的节点仍然有价值。UI 应该保留已生成内容，并明确指出失败位置。

## 25.15 使用场景

官方文档列出 Graph execution cards 适合任何需要可见性的多步骤 pipeline：

| 场景 | 示例流程 |
| --- | --- |
| Research pipeline | classify -> gather sources -> analyze -> synthesize report |
| Content generation | outline -> draft -> fact-check -> edit -> publish |
| Data processing | ingest -> validate -> transform -> aggregate -> export |
| Code generation | understand requirements -> plan architecture -> write code -> review -> test |
| Decision workflow | gather context -> evaluate options -> score alternatives -> recommend |

这些场景都有一个共同点：最终输出不是唯一价值，中间步骤也需要被看见。

## 25.16 最佳实践

官方页面给出几条实践建议，可以整理为：

| 实践 | 解释 |
| --- | --- |
| 从 stream 发现节点 | 用 `stream.subgraphs` 渲染 card，不要硬编码所有节点。 |
| 把 state keys 当作 UI contracts | 哪些 graph outputs 给前端稳定使用，要写清楚。 |
| NodeCard 使用 scoped messages | 同时支持 streaming 和完成态，且不耦合 state key。 |
| 自动折叠完成节点 | 长流程中让用户聚焦当前步骤。 |
| 显示预计时间 | 如果有历史耗时数据，可展示预估等待时间。 |
| 添加全局进度 | 例如 “Step 2 of 4”。 |
| 按节点处理错误 | 节点失败显示在节点卡中，不要让整个 pipeline 消失。 |

这些建议的核心是：让 UI 跟随 graph runtime，而不是前端自己模拟一套 runtime。

## 25.17 工程边界：前端与后端如何协作

Graph execution UI 会把 node name 展示给用户，因此后端设计也要考虑前端可读性。

建议：

- Node name 使用稳定、可理解的英文或业务名。
- 重要 state key 写入稳定字段。
- 需要用户看到的输出使用明确结构。
- 内部调试字段不要暴露给普通用户。
- 条件分支的命名要能解释为什么跳过。
- 错误信息要转成用户能理解的摘要。

前端不应该被迫解析任意内部 state。后端应提供稳定的节点、消息和 state contract；前端再决定如何展示。

## 25.18 本章在整组资料中的位置

Graph Execution UI 是 Frontend Overview 的第一个具体模式。

- 它基于 `useStream` 连接 Agent Server。
- 它使用 `stream.subgraphs` 发现 nodes。
- 它用 `useMessages(stream, node)` 渲染节点级消息。
- 它用 `node.status` 构建进度与状态。
- 它和 Streaming 共同支持实时内容。
- 它和 Observability / Studio 共同帮助解释运行过程。

学完本章后，读者应该能够为一个多节点 LangGraph pipeline 设计前端：顶部进度条、节点卡片、节点级流式内容、错误展示和动态分支处理。

## 本章小结

Graph execution cards 把 LangGraph 的多步骤执行过程转成前端 UI。前端通过 `useStream` 连接 Agent Server，通过 `stream.subgraphs` 自动发现当前 run 中实际出现的节点，通过 `node.status` 判断 pending、running、complete 或 error，通过 `useMessages(stream, node)` 渲染节点级 streaming content。这样 UI 不需要硬编码节点列表，也不需要从全局消息顺序中猜测内容归属。

工程上，NodeCard 应该自动展开正在运行的节点、折叠已完成节点、支持不完整 Markdown、按节点展示错误，并对动态 pipeline 只展示实际出现的节点。更重要的是，后端 node name 和 state key 会成为前端体验的一部分，需要像 API contract 一样有意识地设计和维护。

## 参考资料

- LangChain Docs: [Graph execution](https://docs.langchain.com/oss/python/langgraph/frontend/graph-execution)
- LangChain Docs: [Frontend Overview](https://docs.langchain.com/oss/python/langgraph/frontend/overview)
- LangChain Docs: [Custom stream channels](https://docs.langchain.com/oss/python/langgraph/frontend/custom-stream-channels)
- LangChain Docs: [Streaming](https://docs.langchain.com/oss/python/langgraph/streaming)
- LangChain Docs: [Agent Chat UI](https://docs.langchain.com/oss/python/langgraph/ui)
