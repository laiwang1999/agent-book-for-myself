# 第 24 章 Subagent Streaming：把子 Agent 的执行过程呈现给用户

## 导读

这一章对应 Deep Agents 官方文档中的 Frontend Subagent Streaming 页面。上一章介绍了 Deep Agent 前端的整体定位：它不应该只是聊天气泡，而应该把 coordinator、subagents、tools、state 和 artifacts 都呈现出来。本章进一步聚焦其中一个核心问题：当 coordinator 把任务委派给多个 specialist subagents 时，前端如何显示这些子 Agent 的流式输出？

普通聊天 UI 通常只有一条主消息流。Deep Agent 不同，它的运行过程可能同时包含主 Agent 的计划、研究型 subagent 的搜索结果、分析型 subagent 的中间判断、写作型 subagent 的草稿，以及这些 subagent 各自的 tool calls。如果把所有 token 混在一条 transcript 里，用户会很快失去上下文。

官方文档给出的解决方式是 selector-based subagent streams：root stream 继续承载 coordinator 的主线对话；`stream.subagents` 只暴露 subagent discovery snapshots；每个 subagent 的 messages、tool calls 和 values 通过 selector helpers 在需要时订阅。这样前端可以把委派关系、任务进度和 specialist 输出做成可展开的卡片，而不是把所有内容挤进同一个对话气泡。

## 24.1 本章要解决的问题

Deep Agent 前端要解决的不是“能不能显示文本”，而是“能不能让用户理解任务正在被谁执行”。当一个 coordinator 创建 researcher、analyst、writer 等 specialist subagents 时，前端需要回答几个具体问题：

- coordinator 当前说了什么；
- 哪个 coordinator tool call 触发了哪个 subagent；
- subagent 是 running、complete 还是 error；
- subagent 内部产生了哪些 messages；
- subagent 调用了哪些 tools；
- 用户是否需要展开子任务细节；
- 子任务完成后如何回到 coordinator 的最终综合。

如果这些问题没有被 UI 结构化表达，Deep Agent 的优势会被隐藏起来。用户只能看到“模型正在工作”，却看不到系统如何分解任务、并行推进和整合结果。

## 24.2 为什么要使用 selector-based streams

selector-based subagent streams 的核心思想是：主线和子线分离，按需订阅子线。

| 数据层 | 负责内容 | 前端用途 |
| --- | --- | --- |
| `stream.messages` | coordinator 的消息 | 渲染主聊天 transcript |
| `stream.subagents` | subagent discovery snapshots | 发现有哪些 specialist workers |
| `useMessages(stream, subagent)` | 某个 subagent 的 scoped messages | 渲染子 Agent 卡片内容 |
| `useToolCalls(stream, subagent)` | 某个 subagent 的 scoped tool calls | 展示工具调用、计数和状态 |
| `useValues(stream, subagent)` | 某个 subagent 的 scoped state values | 构建更细的状态面板 |

这种设计避免了一个常见失败模式：所有 Agent 的输出共享同一个消息数组。共享数组看似简单，但会让 UI 无法区分“这是 coordinator 的计划”还是“这是 researcher 的中间发现”。一旦子 Agent 数量增加，混合 transcript 会变得难以阅读，也难以调试。

selector 的价值在于延迟加载和作用域隔离。只有当某个 `SubagentCard` 被挂载时，它才通过 snapshot 的 namespace 订阅对应 subagent 的 messages 和 tool calls。前端可以默认展示简洁的主线对话，把细节收纳到可展开卡片或侧边栏中。

## 24.3 Root stream 与 subagent snapshots

官方文档强调：subagent 的 discovery snapshot 不是完整运行日志。它只是一个轻量记录，用来告诉前端“这里有一个 subagent，它是谁，它位于哪条 namespace，它现在处于什么生命周期状态”。

可以把它理解为两层结构：

```mermaid
flowchart TB
    Root["Root stream"] --> Messages["stream.messages<br/>Coordinator transcript"]
    Root --> Discoveries["stream.subagents<br/>Discovery snapshots"]
    Discoveries --> SelectorA["useMessages(stream, subagent)"]
    Discoveries --> SelectorB["useToolCalls(stream, subagent)"]
    Discoveries --> SelectorC["useValues(stream, subagent)"]
    SelectorA --> Card["Subagent card / panel"]
    SelectorB --> Card
    SelectorC --> Card
```

这种结构有一个重要工程含义：不要把 `stream.subagents` 当成完整消息源。它适合做索引、布局和生命周期展示；真正的子任务内容应该通过 selector helpers 读取。

## 24.4 设置 `useStream`

在前端入口处，仍然使用 `useStream` 连接 Deep Agent。官方文档指出，这里不需要额外的 stream options。前端只需要把 stream 指向 deep agent，然后分别消费 `stream.messages` 和 `stream.subagents`。

一个 React 版本的简化结构如下：

```tsx
import { useStream } from "@langchain/react";
import { AIMessage, HumanMessage } from "langchain";

const AGENT_URL = "http://localhost:2024";

export function DeepAgentChat() {
  const stream = useStream<typeof myAgent>({
    apiUrl: AGENT_URL,
    assistantId: "deep_agent_subagent_cards",
  });

  const subagents = [...stream.subagents.values()];
  const subagentsByCallId = new Map(subagents.map((item) => [item.id, item]));

  return (
    <div>
      {stream.messages.map((message) => {
        const turnSubagents = AIMessage.isInstance(message)
          ? (message.tool_calls ?? [])
              .map((call) => subagentsByCallId.get(call.id ?? ""))
              .filter(Boolean)
          : [];

        return (
          <section key={message.id}>
            {HumanMessage.isInstance(message) && <HumanBubble message={message} />}
            {AIMessage.isInstance(message) && <AIBubble message={message} />}
            {turnSubagents.map((subagent) => (
              <SubagentCard
                key={subagent.id}
                stream={stream}
                subagent={subagent}
              />
            ))}
          </section>
        );
      })}
    </div>
  );
}
```

这里最关键的不是 JSX 细节，而是索引方式：用 subagent snapshot 的 `id` 与 coordinator message 中的 `tool_calls` 建立关系。这样每个 subagent card 就能放在触发它的 coordinator turn 下方，用户可以自然理解“主 Agent 在这里委派了任务，下面这些卡片就是被委派出去的工作”。

## 24.5 提交消息与 recursion limit

用户消息仍然提交到 root stream，而不是提交到某个 subagent。Deep Agent 的委派、递归和子图执行由后端 workflow 决定，前端只负责把用户输入交给 coordinator。

```ts
stream.submit(
  { messages: [{ type: "human", content: text }] },
  { config: { recursion_limit: 100 } }
);
```

`recursion_limit` 用来限制图执行的递归深度。Deep Agents 本身会设置较高的默认递归限制，通常足以覆盖多 expert 工作流。只有当你明确知道自己的自定义 workflow 会出现很深的嵌套委派时，才需要手动覆盖。

在工程上，前端不应该随意把 recursion limit 调得极高来掩盖设计问题。如果一个任务需要层层委派到很深才能完成，优先检查 Agent 拆解逻辑、subagent 边界和退出条件是否清晰。

## 24.6 `SubagentDiscoverySnapshot` 的职责

`SubagentDiscoverySnapshot` 是前端 SDK 暴露的子 Agent 发现记录。它通常包含 identity、namespace、status、output 等用于展示和订阅的信息。

它的职责可以分成三类：

| 职责 | 含义 | UI 使用方式 |
| --- | --- | --- |
| 身份识别 | 子 Agent 的 `id`、`name` 等 | 显示 specialist 名称，建立 tool call 映射 |
| 作用域定位 | 子 Agent 在执行树中的 namespace | 传给 selector hooks 订阅 scoped stream |
| 生命周期展示 | running、complete、error 等状态 | 显示状态徽章、进度条、错误卡片 |

注意，snapshot 不应该承载所有 messages 和 tool calls。把完整内容塞进 snapshot 会让 discovery 数据变重，也会导致未展开的卡片持续接收大量细节。官方的 selector 设计正是为了避免这种耦合。

## 24.7 构建 `SubagentCard`

`SubagentCard` 是本章的核心 UI 单元。它把一个 specialist worker 的身份、状态、流式内容和工具调用放进一个可折叠容器。

一个简化的 React 结构可以写成：

```tsx
import { useState } from "react";
import { AIMessage } from "langchain";
import {
  useMessages,
  useToolCalls,
  type AnyStream,
  type SubagentDiscoverySnapshot,
} from "@langchain/react";

function SubagentCard({
  stream,
  subagent,
}: {
  stream: AnyStream;
  subagent: SubagentDiscoverySnapshot;
}) {
  const [expanded, setExpanded] = useState(true);
  const messages = useMessages(stream, subagent);
  const toolCalls = useToolCalls(stream, subagent);

  const latestText =
    messages.filter(AIMessage.isInstance).at(-1)?.text ??
    subagent.output ??
    "";

  return (
    <article>
      <button onClick={() => setExpanded((value) => !value)}>
        <span>{subagent.name}</span>
        <span>{subagent.status}</span>
        <span>{toolCalls.length} tools</span>
      </button>

      {expanded && latestText && (
        <div>
          {latestText}
          {subagent.status === "running" && <span className="cursor" />}
        </div>
      )}
    </article>
  );
}
```

这段代码体现了几个设计原则。第一，卡片自身订阅自己的 scoped messages 和 scoped tool calls；第二，卡片头部优先显示可扫描的信息，比如 name、status、tool call count；第三，正文默认展示最新 AI message 或最终输出，而不是把所有中间事件一次性摊开。

对于真实产品，可以继续扩展：

- 在卡片头部放 specialist icon 或角色标签；
- running 状态显示 streaming cursor；
- completed 状态自动折叠；
- error 状态展示错误摘要和重试入口；
- 工具调用以小型 timeline 或 badges 呈现；
- 长内容提供“展开全部”而不是撑高整个聊天界面。

## 24.8 进度追踪

当一个 coordinator 同时启动多个 subagents 时，用户需要知道整体进度。官方示例建议显示完成数量和进度条，例如 `3/5 complete`。

进度计算可以非常直接：

```tsx
function SubagentProgress({
  subagents,
}: {
  subagents: SubagentDiscoverySnapshot[];
}) {
  const completed = subagents.filter((item) => item.status === "complete").length;
  const total = subagents.length;
  const percentage = total === 0 ? 0 : Math.round((completed / total) * 100);

  return (
    <div>
      <div>
        <span>Subagent progress</span>
        <span>{completed}/{total} complete</span>
      </div>
      <div>
        <div style={{ width: `${percentage}%` }} />
      </div>
    </div>
  );
}
```

进度条的价值不是精确预测剩余时间，而是降低用户等待时的不确定感。尤其在长任务中，用户不一定需要马上读取每个 subagent 的详细输出，但需要知道系统是否还在推进、哪些子任务已经完成、是否有某个子任务失败。

## 24.9 把 subagent card 放回触发它的消息下面

本章最重要的布局模式是：coordinator messages 来自 root stream；subagent cards 挂载到触发它们的 AI message 下方。

```tsx
function DeepAgentLayout({ stream }: { stream: AnyStream }) {
  const subagents = [...stream.subagents.values()];
  const subagentsByCallId = new Map(subagents.map((item) => [item.id, item]));

  return (
    <div>
      {stream.messages.map((message) => {
        const children = AIMessage.isInstance(message)
          ? (message.tool_calls ?? [])
              .map((call) => subagentsByCallId.get(call.id ?? ""))
              .filter(Boolean)
          : [];

        return (
          <section key={message.id}>
            <Message message={message} />
            {children.length > 0 && (
              <div className="subagent-stack">
                <SubagentProgress subagents={children} />
                {children.map((subagent) => (
                  <SubagentCard
                    key={subagent.id}
                    stream={stream}
                    subagent={subagent}
                  />
                ))}
              </div>
            )}
          </section>
        );
      })}
    </div>
  );
}
```

这比全局平铺 subagents 更容易阅读。用户看到 coordinator 的某一轮消息后，紧接着就能看到这轮消息派生出的子任务。对于调试也更友好：如果最终答案有问题，开发者可以回到具体 coordinator turn，检查当时启动的 subagents 和它们的工具调用。

## 24.10 Inline cards 与 global subagent view

官方文档也提醒，可以把 inline cards 与 global subagent view 组合使用。

inline cards 解决局部上下文问题：某个 coordinator message 下面启动了哪些子任务，用户应该在对应位置看到它们。

global subagent view 解决全局监控问题：当任务很长、subagents 很多时，用户可能需要一个侧边栏或任务面板，持续显示所有 active workers、完成数量和失败状态。

两种视图可以共享同一份 `stream.subagents` 数据：

| 视图 | 数据组织方式 | 适合场景 |
| --- | --- | --- |
| Inline card | 按 coordinator tool call 分组 | 阅读单轮委派上下文 |
| Global sidebar | 按 subagent status 或时间排序 | 监控长任务整体进度 |
| Debug panel | 按 namespace 展示完整 trace | 排查错误、审计执行路径 |

一个成熟的 Deep Agent 前端通常不会只选择其中一种。更实用的做法是：聊天主线使用 inline cards，右侧任务栏显示所有 subagents 的摘要，展开后进入更完整的 trace 视图。

## 24.11 错误处理不能只放在全局

Subagent streaming 还有一个容易被忽视的工程点：错误应该尽量按 subagent 局部呈现。一个 subagent 失败，不一定意味着整个 Deep Agent run 失败。coordinator 可能会重试、换工具、调用其他 specialist，或者在最终答案中说明某个分支没有成功。

因此 UI 不应该只做一个全局 error banner。更好的结构是：

- 在失败 subagent card 上显示错误状态；
- 保留其他 running 或 complete subagents 的可读内容；
- 在 coordinator 最终消息中呈现整体处理结果；
- 给开发者提供 namespace、tool call id 或 trace 链接；
- 对用户提供“重试该子任务”或“继续忽略该分支”的产品级操作，前提是后端支持。

这让错误从“整个界面坏了”变成“某个 worker 出现问题”。对于多 Agent 系统，这种局部失败表达非常关键。

## 24.12 最佳实践

官方页面给出的最佳实践可以整理为以下几条工程原则。

第一，只在需要的地方挂载 selector。`useMessages(stream, subagent)` 和 `useToolCalls(stream, subagent)` 应该出现在卡片或面板内部，而不是在顶层一次性订阅所有 subagent 的所有内容。这样可以降低不必要的渲染和状态复杂度。

第二，明确显示 specialist 名称。用户需要知道当前是 researcher、analyst、writer，还是其他自定义 worker 在执行任务。只有显示角色，委派过程才是可理解的。

第三，使用可折叠卡片。超过 5 个 subagents 后，如果所有内容都展开，聊天界面会迅速失去可读性。一个常见策略是：running 卡片展开，complete 卡片折叠，error 卡片保持醒目。

第四，不要随意覆盖 recursion limit。Deep Agents 已经提供较高默认值，只有确实存在深层自定义委派时才传入 `config.recursion_limit`。

第五，按 subagent 处理错误。局部失败应该留在对应卡片中，除非它已经导致整个 run 无法继续。

## 24.13 与前面章节的关系

本章连接了三个前面已经讲过的主题。

首先，它是第 11 章 Subagents 的前端表达。后端可以创建 specialist subagents，但如果前端不显示这些 worker，用户仍然只能感知一个黑盒 assistant。

其次，它是第 20 章 Event Streaming 的产品化结果。event streaming 提供了 typed projections，本章则说明这些 projections 如何落到 UI 组件上。

最后，它延续第 23 章 Frontend Overview 的判断：Deep Agent UI 应该更像 workflow monitor 或 IDE-like experience，而不仅是聊天窗口。Subagent cards 正是这种前端形态的基础组件。

## 本章小结

Subagent streaming 的关键不是把更多 token 显示出来，而是把委派关系显示清楚。root stream 负责 coordinator 主线，`stream.subagents` 负责发现 specialist workers，selector helpers 负责按 namespace 订阅子 Agent 的 messages、tool calls 和 values。

在前端实现上，应把 subagent card 挂载到触发它的 coordinator tool call 下方，并提供进度条、状态徽章、折叠交互和局部错误展示。这样用户既能阅读主线对话，也能在需要时展开 specialist 的工作过程。

读完本章后，读者应该理解：Deep Agent 前端不是把所有输出拼成一条 transcript，而是通过 root stream、discovery snapshots 和 scoped selectors 构建一个可阅读、可调试、可扩展的多 Agent 运行界面。

## 参考资料

- https://docs.langchain.com/oss/python/deepagents/frontend/subagent-streaming
- https://docs.langchain.com/oss/python/deepagents/frontend/overview
- https://docs.langchain.com/oss/python/deepagents/event-streaming
- https://docs.langchain.com/oss/python/deepagents/subagents
- https://reference.langchain.com/javascript/langchain-react/SubagentDiscoverySnapshot
