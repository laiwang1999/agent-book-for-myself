# 第 24 章 Message Queues：让用户在 Agent 运行时继续提交消息

## 导读

这一章对应 LangChain 官方文档中的 Message queues 页面。前面的前端章节已经讲过消息渲染、工具调用、人工审批、分支对话和结构化输出。本章处理一个非常具体但对体验影响很大的问题：当 Agent 正在处理当前请求时，用户能不能继续输入下一条消息？

传统聊天界面的做法通常是禁用输入框，等待 Agent 完成后再允许用户发送。这对简单问答可以接受，但对 Agent 应用会造成明显摩擦。用户可能想连续提交多个问题、追加上下文、做自动化测试，或者把一批结构化输入逐条交给 Agent。Message queues 允许前端立即接受这些提交，把它们放进当前 thread 的队列，并在当前 run 完成后按顺序自动处理。

这个能力需要 LangGraph Agent Server。也就是说，需要本地使用 `langgraph dev` 运行 Agent，或部署到 LangSmith。

## 24.1 本章要解决的问题

Agent 运行往往比普通 LLM 回复更长。它可能调用工具、等待 API、执行搜索、触发 HITL、生成结构化结果。此时禁用输入框会带来几个问题：

- 用户有一组相关问题，却必须等每一条完成后才能发下一条。
- 用户在 Agent 运行中想到补充信息，无法立即提交。
- 自动化测试想按顺序发送多条 prompt，需要自己维护复杂调度。
- 数据录入流程希望逐条提交记录，而不是手动等待。
- 当前任务很慢时，用户不知道后续输入是否会被接收。

Message queues 的目标是把“等待输入框解锁”改成“排队等待处理”。前端仍然接收用户输入，但后端保证 active thread 中的提交按顺序处理。

## 24.2 核心机制：multitaskStrategy 为 enqueue

官方页面说明，当希望某次提交排在当前 run 后面时，需要传入：

```ts
multitaskStrategy: "enqueue"
```

当 Agent 正在运行时，新的 submission 会进入 active thread 的 queue。当前 run 完成后，队列中的下一条消息会自动 dispatch。

```mermaid
sequenceDiagram
    participant User as User
    participant UI as Frontend
    participant Queue as Submission Queue
    participant Agent as Agent Run

    User->>UI: submit message A
    UI->>Agent: start run A
    User->>UI: submit message B while A running
    UI->>Queue: enqueue B
    User->>UI: submit message C while A running
    UI->>Queue: enqueue C
    Agent-->>UI: run A completed
    Queue->>Agent: dispatch B
    Agent-->>UI: run B completed
    Queue->>Agent: dispatch C
```

这里的关键是顺序。队列不是并发执行多个 Agent run，而是把多个提交排在同一个 thread 中依次处理。这样可以避免多个 run 同时修改同一 thread state，造成上下文冲突。

## 24.3 Submission Queue 的数据结构

前端通过对应框架的 queue helper 读取队列状态。React 中是 `useSubmissionQueue(stream)`。

官方页面列出 queue helper 提供的能力：

| 属性或方法 | 类型 | 作用 |
| --- | --- | --- |
| `queue.entries` | `SubmissionQueueEntry[]` | 当前所有 pending entries |
| `queue.size` | `number` | 当前队列长度 |
| `queue.cancel(id)` | `(id: string) => Promise<void>` | 取消某个还未开始处理的 entry |
| `queue.clear()` | `() => Promise<void>` | 清空所有 pending entries |

每个 `SubmissionQueueEntry` 包含：

| 字段 | 含义 |
| --- | --- |
| `id` | 队列项唯一 ID |
| `values` | 提交的输入值，例如 messages |
| `options` | 提交时附带的 options |
| `createdAt` | 创建时间，ISO timestamp |

这套结构说明 Message queues 不是前端临时数组。SDK 维护的是与 stream controller 绑定的 submission queue。前端可以读取、展示、取消和清空，但不应该自己绕过它直接操作内部状态。

## 24.4 接入 useStream 与 useSubmissionQueue

React 示例中，先创建 stream，再用 `useSubmissionQueue(stream)` 获取队列：

```tsx
import { useStream, useSubmissionQueue } from "@langchain/react";

function Chat() {
  const stream = useStream<typeof myAgent>({
    apiUrl: "http://localhost:2024",
    assistantId: "simple_agent",
  });

  const queue = useSubmissionQueue(stream);

  const handleSubmit = (text: string) => {
    stream.submit(
      {
        messages: [{ type: "human", content: text }],
      },
      {
        multitaskStrategy: stream.isLoading ? "enqueue" : undefined,
      },
    );
  };

  return (
    <div>
      <MessageList messages={stream.messages} />
      {queue.size > 0 && <QueueList entries={queue.entries} queue={queue} />}
      <ChatInput onSubmit={handleSubmit} />
    </div>
  );
}
```

官方示例展示的是基础连接方式。实际产品中，建议在 Agent 正在运行时显式传入 `"enqueue"`，让行为更清楚。否则某些默认 multitask 策略可能不是排队，而是 reject、interrupt 或其它行为，具体取决于后端配置。

输入框不应因为 `stream.isLoading` 就完全禁用。Message queues 的价值正是让用户在运行中继续提交。更合理的做法是保持 input 可用，但在提交按钮或队列面板中明确提示“将排队处理”。

## 24.5 显示队列：让 pending work 可见

队列如果不可见，用户会以为输入丢失。因此官方建议构建 `QueueList`，显示每个 pending message 和取消按钮。

```tsx
function QueueList({ entries, queue }) {
  return (
    <div className="queue-panel">
      <div className="queue-header">
        <span>Queued messages ({entries.length})</span>
        <button onClick={() => queue.clear()}>Clear all</button>
      </div>

      <ul className="queue-entries">
        {entries.map((entry, index) => {
          const text =
            entry.values?.messages?.at(-1)?.content ?? "Pending...";

          return (
            <li key={entry.id} className="queue-entry">
              <span className="queue-position">{index + 1}</span>
              <span className="queue-text">{String(text).slice(0, 80)}</span>
              <span className="queue-time">
                {new Date(entry.createdAt).toLocaleTimeString()}
              </span>
              <button onClick={() => queue.cancel(entry.id)}>Cancel</button>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
```

一个好的队列面板至少要展示：

| 信息 | 目的 |
| --- | --- |
| 队列长度 | 用户知道还有多少待处理 |
| 顺序编号 | 用户知道哪条会先执行 |
| 消息预览 | 用户能识别要取消哪一条 |
| 创建时间 | 长队列时帮助判断是否过期 |
| 单条取消 | 移除不再需要的消息 |
| 清空全部 | 上下文变化时快速放弃旧队列 |

队列面板的目标不是展示完整 transcript，而是展示 pending work。

## 24.6 取消队列项：只能取消尚未开始的消息

官方页面区分两种取消：

```ts
await queue.cancel(entryId);
```

用于取消单个队列项。

```ts
await queue.clear();
```

用于清空所有 pending entries。

这里必须理解一个边界：取消队列项只影响还没开始处理的消息。如果 Agent 已经开始处理某条消息，它已经不在 pending queue 中，`queue.cancel()` 不会影响它。要中断当前正在运行的 run，应使用：

```ts
stream.stop();
```

因此，UI 上应区分三类状态：

| 状态 | 用户操作 |
| --- | --- |
| 当前运行中 | 可考虑 Stop current run |
| 队列等待中 | 可 Cancel entry |
| 已完成 | 不能取消，只能通过分支、重试或新消息继续 |

不要把 `Cancel` 按钮放在已经开始处理的消息上，否则会让用户误解系统能撤回已经执行的工具调用或已经写入的 state。

## 24.7 onCreated：在 run 创建后链式提交

官方页面介绍了 `onCreated` callback。它会在新 run 创建时触发，适合程序化提交 follow-up。

```ts
stream.submit(
  {
    messages: [{ type: "human", content: "What is quantum computing?" }],
  },
  {
    onCreated(run) {
      console.log("Run created:", run.runId);
      stream.submit(
        {
          messages: [
            { type: "human", content: "Give me a simple analogy." },
          ],
        },
        { multitaskStrategy: "enqueue" },
      );
    },
  },
);
```

这个模式自然会填充队列：第一条消息立即开始处理，后续消息排在它后面。它适合多步骤工作流，例如：

- 先让 Agent 读取问题，再要求生成类比。
- 先提取数据，再要求总结。
- 自动化测试中按序发送一组 prompt。
- 数据录入中逐条提交记录。

需要注意，链式提交不应无限递归。每次 `onCreated` 都可能再创建新的 submission，如果没有边界条件，很容易形成很长队列。

## 24.8 开始新 Thread：清空当前会话绑定

当用户想开始新会话时，官方建议更新传给 stream 的 reactive `threadId`。传入 `null` 会清除当前 thread binding，下一次 submission 会创建新 thread。

```tsx
function NewThreadButton() {
  const [threadId, setThreadId] = useState<string | null>(null);

  const stream = useStream<typeof myAgent>({
    threadId,
    onThreadId: setThreadId,
  });

  return (
    <button onClick={() => setThreadId(null)}>
      New conversation
    </button>
  );
}
```

这里有一个产品层面的决定：如果当前 thread 还有 pending queue，点击 New conversation 时应该怎么处理？

常见策略有三种：

| 策略 | 适合场景 |
| --- | --- |
| 提示用户清空队列 | 普通聊天，避免误丢 pending 输入 |
| 自动 `queue.clear()` | 用户明确要放弃当前 thread |
| 保留旧 thread queue | 多 thread 管理器，用户可能稍后回来 |

不要在没有提示的情况下悄悄丢弃队列，尤其是用户刚连续输入多条内容时。

## 24.9 队列大小与用户体验边界

官方最佳实践提醒：虽然客户端没有硬性队列长度限制，但过大的 queue 会明显降低体验。可以在超过合理阈值时提示用户，例如超过 10 条。

队列过大带来的问题包括：

- 用户难以预测第 12 条消息什么时候会执行。
- 后续消息可能依赖前面结果，过早排队会产生语义错误。
- 当前上下文可能在前几条执行后已经变化，后面的输入变得过期。
- Agent 失败或卡住时，队列会长期积压。
- UI 面板变得难以浏览和取消。

工程上可以使用：

| 控制 | 作用 |
| --- | --- |
| queue size warning | 提醒用户队列已经很长 |
| max pending limit | 阻止无限追加 |
| confirmation | 大量批量提交前确认 |
| debounce | 程序化提交时降低压力 |
| batch import UI | 对真正批量任务使用专门入口 |

Message queues 适合“用户快速提交几条后续消息”，不应被滥用成无限任务队列。如果需要大规模任务调度，应设计专门的后台 job queue。

## 24.10 错误处理：失败不应阻塞后续队列

官方最佳实践要求优雅处理错误：如果某条 queued message 失败，应展示错误，但不应阻塞后续 queue entries。

前端要考虑几种失败：

| 失败类型 | UI 处理 |
| --- | --- |
| 当前 run 模型失败 | 显示当前消息错误，继续或允许用户重试 |
| 工具失败 | Tool calling UI 展示错误，Agent 可能继续 |
| 队列项提交失败 | 标记该 entry failed，允许重新提交 |
| 网络断开 | 结合 Join & rejoin streams 恢复 |
| 用户取消 | 显示已取消或直接移除 pending item |

不要让用户面对一个静默消失的 queued message。尤其是自动化测试或数据录入场景，每条输入是否处理成功都很重要。

## 24.11 动画与焦点：队列是交互状态，不只是数据结构

官方最佳实践还提到：保持 input focus、平滑动画移动队列项。

这两个细节背后是同一个原则：Message queues 让用户能连续输入，因此 UI 不应打断输入节奏。

建议：

- 提交后保持输入框 focus。
- 不要因为队列面板出现导致输入框跳动。
- 队列项开始处理时，平滑移入消息列表或标记为 “now processing”。
- 保持当前运行消息、pending queue 和 composer 的空间关系稳定。
- 对屏幕阅读器用户，队列长度变化应有合适 announcement。

如果队列 UI 一出现就把输入框挤走，用户会觉得功能反而更难用。

## 24.12 与其它前端 Pattern 的关系

Message queues 与前面几章有明确关系：

| Pattern | 关系 |
| --- | --- |
| Streaming | 当前 run streaming 时，后续消息进入 queue |
| Tool calling | 当前 run 调工具期间，队列仍可接收后续输入 |
| Human-in-the-Loop | HITL pending 时是否允许排队，要根据产品策略决定 |
| Branching chat | queued messages 应属于当前 active thread path |
| Join & rejoin streams | 断线后需要恢复当前 run 和 pending queue 可见性 |
| Time travel | 从历史 checkpoint 继续时，要明确旧队列是否仍有效 |

特别要注意 HITL。Agent 暂停等待人工审批时，用户继续排队提交新消息可能合理，也可能造成混乱。例如审批退款时，用户又排队提交“取消退款”，系统需要明确处理顺序和 UI 提示。

## 24.13 实现检查表

构建 Message queues UI 时，可以按以下清单检查：

| 检查项 | 要求 |
| --- | --- |
| 使用 LangGraph Agent Server | 本地 `langgraph dev` 或 LangSmith 部署 |
| 使用 `useSubmissionQueue` | 不自己维护 pending submissions |
| 提交时使用 `multitaskStrategy: "enqueue"` | 运行中消息排队处理 |
| 输入框保持可用 | 用户可连续提交 |
| 显示 queue size | 队列状态可见 |
| 显示消息预览和顺序 | 用户知道 pending work 内容与顺序 |
| 支持单条取消 | `queue.cancel(entry.id)` |
| 支持清空全部 | `queue.clear()` |
| 区分取消队列和停止当前 run | 当前运行用 `stream.stop()` |
| 控制队列上限 | 队列过长时提示或限制 |
| 错误不阻塞后续项 | 失败项可见，后续继续 |
| 新 thread 前处理旧队列 | 提示、清空或保留策略明确 |

这份清单能避免一个常见误解：Message queues 不是“把输入框永远开放”这么简单，而是要让 pending submissions 有可见、可取消、可恢复的顺序控制。

## 本章小结

Message queues 让用户在 Agent 正在处理当前请求时继续提交消息。前端通过 `useSubmissionQueue(stream)` 读取 pending entries，通过 `multitaskStrategy: "enqueue"` 把运行中的后续提交排入当前 thread 队列。队列项会在当前 run 完成后按顺序自动处理，并可在开始前被单独取消或整体清空。

本章最重要的工程结论是：队列是 Agent UX primitive，而不是装饰性聊天功能。它让输入保持流畅，同时保留执行顺序和用户控制权。好的实现必须展示队列长度、顺序、消息预览和取消入口，并清楚区分“取消 pending entry”和“停止当前 run”。

## 参考资料

- LangChain Docs: Message queues, https://docs.langchain.com/oss/python/langchain/frontend/message-queues
- LangChain Docs: Frontend overview, https://docs.langchain.com/oss/python/langchain/frontend/overview
- LangChain Docs: Join & rejoin streams, https://docs.langchain.com/oss/python/langchain/frontend/join-and-rejoin
- LangChain Docs: Branching chat, https://docs.langchain.com/oss/python/langchain/frontend/branching-chat
- LangChain Docs: Human-in-the-Loop, https://docs.langchain.com/oss/python/langchain/frontend/human-in-the-loop
- LangChain Docs: Tool calling, https://docs.langchain.com/oss/python/langchain/frontend/tool-calling
- LangGraph Agent Server, https://docs.langchain.com/langgraph-platform/langgraph-server
