# 第 26 章 Time Travel：把 Agent 历史变成可检查、可恢复的时间线

## 导读

这一章对应 LangChain 官方文档中的 Time travel 页面。前面第 21 章讲过 Branching chat，它把编辑和重新生成理解为从某个 parent checkpoint fork 出新路径。本章讨论更通用的能力：用户不仅能从消息附近分支，还能查看整个 Agent 执行历史，检查任意 checkpoint 的完整 state，并从任意 checkpoint 恢复执行。

Time travel 可以同时被理解为三种工具：调试器、撤销按钮和审计日志。它让开发者看到 Agent 在每一步知道什么、准备执行什么、下一步节点是什么；也让用户在 Agent 走错路时回到之前状态重新尝试；在合规和质量场景下，它还提供完整的行动历史。

这个能力需要 LangGraph Agent Server。也就是说，需要本地用 `langgraph dev` 运行 Agent，或部署到 LangSmith。

## 26.1 本章要解决的问题

Agent 的执行过程经常不是一次模型调用能解释清楚的。它可能经历多轮模型调用、工具调用、状态更新、人工中断、恢复、分支和重试。只看最终消息，很多问题都无法回答：

- Agent 为什么选择了这个工具？
- 某次工具调用前，state 里有哪些 messages 和自定义字段？
- 哪个节点之后开始偏离预期？
- 用户能否回到错误发生前重新执行？
- 审计时能否看到每一步的状态快照？
- HITL interrupt 发生在哪个 checkpoint？

Time travel 的目标是把这些问题可视化。它不是简单的聊天历史，而是 checkpoint history：每次 state change 后的完整快照。

## 26.2 Checkpoint 如何工作

官方页面说明，LangGraph 会在每个 node execution 后持久化 Agent state。每个持久化 state 是一个 `ThreadState` 对象，主要包含：

| 字段 | 含义 |
| --- | --- |
| `checkpoint` | 当前快照的元数据，例如 checkpoint ID、timestamp |
| `values` | 该时刻完整 Agent state，包括 messages 和自定义 key |
| `tasks` | 接下来被调度执行的 graph nodes |
| `next` | 执行计划中即将运行的 node names |

可以把它理解为每一步执行后的系统快照：

```mermaid
flowchart LR
    A["checkpoint 1: user message"] --> B["checkpoint 2: model decides tool"]
    B --> C["checkpoint 3: tool result"]
    C --> D["checkpoint 4: model response"]
    D --> E["checkpoint 5: interrupt or next user input"]
```

这些 checkpoint 共同形成一条时间线。Branching chat 关注其中与消息相关的 fork 点；Time travel 则关注整个图执行过程，包括模型节点、工具节点、interrupt 节点和自定义 state 更新。

## 26.3 设置 useStream：主动拉取 checkpoint history

官方示例中，前端先创建 stream，再通过 LangGraph client 显式拉取当前 thread 的 checkpoint history。

```tsx
import { useStream } from "@langchain/react";
import { useEffect, useState } from "react";

const AGENT_URL = "http://localhost:2024";

export function TimeTravelChat() {
  const [threadId, setThreadId] = useState<string | null>(null);
  const [history, setHistory] = useState<ThreadState[]>([]);

  const stream = useStream<typeof myAgent>({
    apiUrl: AGENT_URL,
    assistantId: "time_travel",
    threadId,
    onThreadId: setThreadId,
  });

  useEffect(() => {
    if (!threadId || stream.isLoading) return;
    stream.client.threads.getHistory(threadId).then(setHistory);
  }, [stream.client, threadId, stream.isLoading]);

  function resumeFrom(cp: ThreadState) {
    stream.submit(
      {},
      {
        forkFrom: { checkpointId: cp.checkpoint.checkpoint_id },
      },
    );
  }

  return (
    <div className="flex h-screen">
      <ChatPanel messages={stream.messages} />
      <TimelineSidebar history={history} onSelect={resumeFrom} />
    </div>
  );
}
```

这里有两个关键点。

首先，history 不是自动塞进 `stream.messages` 的。它需要通过 `stream.client.threads.getHistory(threadId)` 显式获取。

其次，示例在 `stream.isLoading` 为 false 时拉取 history。这样可以避免在 run 正在进行时频繁刷新 history，也能确保 checkpoint 相对稳定。

## 26.4 Timeline Sidebar：用 checkpoint 形成可点击时间线

时间线的基础 UI 是 `TimelineSidebar`。它把每个 checkpoint 渲染为一个 entry，显示节点名称、消息数量和序号。

```tsx
function TimelineSidebar({
  history,
  onSelect,
}: {
  history: ThreadState[];
  onSelect: (cp: ThreadState) => void;
}) {
  return (
    <aside className="w-80 overflow-y-auto border-l bg-gray-50 p-4">
      <h2 className="mb-4 text-sm font-semibold uppercase text-gray-500">
        Checkpoint Timeline
      </h2>
      <div className="space-y-2">
        {history.map((cp, i) => {
          const taskName = cp.tasks?.[0]?.name ?? "unknown";
          const msgCount = (cp.values?.messages as unknown[])?.length ?? 0;

          return (
            <button
              key={cp.checkpoint.checkpoint_id}
              onClick={() => onSelect(cp)}
              className="w-full rounded-lg border bg-white p-3 text-left"
            >
              <div className="flex items-center justify-between">
                <span className="text-xs text-gray-400">#{i + 1}</span>
                <NodeBadge name={taskName} />
              </div>
              <p className="mt-1 text-sm font-medium">{taskName}</p>
              <p className="text-xs text-gray-500">
                {msgCount} message{msgCount !== 1 ? "s" : ""}
              </p>
            </button>
          );
        })}
      </div>
    </aside>
  );
}
```

这段 UI 的核心是把 raw checkpoint ID 翻译成用户能理解的标签。checkpoint ID 本身对人没有意义；节点名、消息数量、是否有 interrupt、下一步节点才是有用上下文。

## 26.5 Inspecting State：检查某一刻 Agent 知道什么

Time travel 不只是“跳回历史”。它还允许用户查看某个 checkpoint 的完整 state。

```tsx
function CheckpointInspector({ checkpoint }: { checkpoint: ThreadState }) {
  const [expanded, setExpanded] = useState(false);

  return (
    <div className="rounded-lg border bg-white p-4">
      <div className="flex items-center justify-between">
        <h3 className="font-semibold">
          Checkpoint {checkpoint.checkpoint.checkpoint_id.slice(0, 8)}...
        </h3>
        <button onClick={() => setExpanded(!expanded)}>
          {expanded ? "Collapse" : "Expand"} state
        </button>
      </div>

      <div className="mt-2 space-y-1 text-sm">
        <p><strong>Node:</strong> {checkpoint.tasks?.[0]?.name ?? "-"}</p>
        <p><strong>Next:</strong> {checkpoint.next?.join(", ") || "-"}</p>
        <p>
          <strong>Messages:</strong>{" "}
          {(checkpoint.values?.messages as unknown[])?.length ?? 0}
        </p>
      </div>

      {expanded && (
        <pre className="mt-3 max-h-96 overflow-auto rounded bg-gray-900 p-3 text-xs text-gray-200">
          {JSON.stringify(checkpoint.values, null, 2)}
        </pre>
      )}
    </div>
  );
}
```

生产级 UI 不建议长期使用裸 `JSON.stringify`。官方也建议考虑 `react-json-view` 或 `react-json-tree` 这类可折叠 JSON viewer。原因很简单：Agent state 可能很大，messages、tool calls、custom state、interrupt payload 都可能嵌套多层。

State inspector 的目标是回答：在这一刻，Agent 到底知道什么？这对调试模型误判、工具输入错误、memory 污染、structured output 缺字段等问题非常有用。

## 26.6 从 checkpoint 恢复执行

Time travel 的核心操作是从任意 checkpoint 恢复执行。官方示例使用：

```tsx
stream.submit(
  {},
  {
    forkFrom: {
      checkpointId: selectedCheckpoint.checkpoint.checkpoint_id,
    },
  },
);
```

这会告诉 LangGraph：

1. 回滚到所选 checkpoint 的 state。
2. 从该点重新执行 graph。
3. 将新结果 stream 给客户端。

需要注意措辞：“回滚”不是删除原历史。原 timeline 仍然保留在 history 中。新的执行路径会形成一个分支，当前对话会切换到新路径。

因此，恢复 checkpoint 前最好显示确认提示。用户可能以为只是查看历史，但实际上 resume 会让当前执行路径发生变化。

## 26.7 SplitView：聊天与时间线并排

官方建议 Time travel 采用 split layout：主聊天区域在左侧，checkpoint timeline 和 inspector 在右侧。

这种布局有明确价值：

| 区域 | 作用 |
| --- | --- |
| Main chat | 显示当前 active path 的消息 |
| Timeline sidebar | 显示所有 checkpoint |
| Inspector | 显示选中 checkpoint 的 state |
| Resume action | 从选中 checkpoint fork 新执行 |

在桌面端，split view 适合调试和审计。移动端空间有限，可以改成 bottom sheet 或独立页面，但仍应保留“当前对话”和“历史快照”的分区。

不要把 checkpoint inspector 混进普通消息列表。它属于调试/审计视图，不是普通对话内容。

## 26.8 提取可读 Metadata

官方页面给出 `formatCheckpoints`，把 raw checkpoint 转成更适合渲染的条目：

```ts
function formatCheckpoints(history: ThreadState[]) {
  return history.map((cp, index) => ({
    index,
    id: cp.checkpoint?.checkpoint_id,
    taskName: cp.tasks?.[0]?.name ?? "unknown",
    messageCount: (cp.values?.messages as unknown[])?.length ?? 0,
    hasInterrupts: cp.tasks?.some((t) => t.interrupts?.length) ?? false,
    nextNodes: cp.next ?? [],
  }));
}
```

这个函数体现了 Time travel UI 的一个原则：不要把底层数据结构原样丢给用户。raw checkpoint 很完整，但不适合直接阅读。UI 应提取少量关键元数据，帮助用户快速定位：

- 这是第几个 checkpoint。
- 哪个 node 或 task 相关。
- 当时有多少 messages。
- 是否包含 interrupt。
- 接下来会运行哪些 nodes。

完整 state 应放在 inspector 中按需展开。

## 26.9 Interrupts：时间线中的人工暂停点

官方页面特别指出，包含 interrupts 的 checkpoint 应有特殊视觉处理。它们代表 Agent 暂停并等待人类输入的时刻。

```tsx
function TimelineEntry({
  checkpoint,
  index,
}: {
  checkpoint: ThreadState;
  index: number;
}) {
  const hasInterrupt = checkpoint.tasks?.some(
    (t) => t.interrupts && t.interrupts.length > 0,
  );

  return (
    <div
      className={`rounded-lg border p-3 ${
        hasInterrupt
          ? "border-amber-300 bg-amber-50"
          : "border-gray-200 bg-white"
      }`}
    >
      <div className="flex items-center gap-2">
        <span className="text-xs text-gray-400">#{index + 1}</span>
        {hasInterrupt && (
          <span className="rounded bg-amber-200 px-1.5 py-0.5 text-xs">
            Interrupt
          </span>
        )}
      </div>
      <p className="mt-1 text-sm font-medium">
        {checkpoint.tasks?.[0]?.name ?? "-"}
      </p>
    </div>
  );
}
```

这与第 20 章 Human-in-the-Loop 直接相关。HITL 是前端审批流程；Time travel 则能显示审批发生在整个 Agent 时间线的哪一步。如果人类拒绝某个动作，可以从该动作之前的 checkpoint 恢复，给出修正输入，再探索新路径。

## 26.10 Use Cases：调试、撤销、替代路径、审计、教学

官方页面列出 Time travel 的典型用途，可以归纳为五类。

| 用途 | 说明 |
| --- | --- |
| Debugging | 逐步查看 Agent 决策，定位为什么选择某条路径 |
| Undoing actions | Agent 走错路后，从早期 checkpoint 重新开始 |
| Exploring alternatives | 从中间状态分支，观察不同输入如何改变结果 |
| Auditing | 检查完整行动历史，满足合规、质量或事故复盘 |
| Teaching | 用时间线解释多步骤推理和工具调用过程 |

这些用途覆盖不同用户。开发者需要 debug，业务用户需要 undo，审计人员需要 history，教学场景需要 step-by-step 展示。因此 Time travel UI 可以按角色显示不同深度：

| 用户 | 需要的视图 |
| --- | --- |
| 普通用户 | 简单 timeline、恢复按钮 |
| 高级用户 | checkpoint label、消息数量、分支提示 |
| 开发者 | JSON state inspector、node names、next nodes |
| 审计人员 | immutable history、审批记录、工具调用摘要 |

## 26.11 Best Practices：让时间线可用而不是只完整

官方最佳实践可以整理为以下原则：

| 原则 | 说明 |
| --- | --- |
| Lazy load history | checkpoint 很多时分页或只加载最近 N 个 |
| Meaningful labels | 显示 node names、message counts，而不是 raw UUID |
| Confirm before resume | 从旧 checkpoint 恢复会替换当前执行路径 |
| Highlight current checkpoint | 用户需要知道当前状态对应哪个 checkpoint |
| Keyboard navigation | 高级用户需要用方向键逐步查看 |
| Diff state between checkpoints | 显示相邻 checkpoint 的 state 差异 |

其中最容易忽视的是 diff。单个 checkpoint 很完整，但调试时更有价值的问题是“这一步相比上一步发生了什么变化”。例如：

- messages 增加了哪条？
- 哪个 tool call 被加入？
- custom state 中哪个字段变化？
- next nodes 从 `model` 变成了 `tools` 吗？

因此，高级 Time travel UI 最终往往会从“查看状态”走向“比较状态”。

## 26.12 与 Branching Chat 的区别

Branching chat 和 Time travel 都使用 checkpoint 与 `forkFrom`，但产品目标不同。

| 能力 | 主要入口 | 主要目的 |
| --- | --- | --- |
| Branching chat | 消息旁的 edit/regenerate 控件 | 改写对话路径，探索不同回复 |
| Time travel | checkpoint timeline 和 inspector | 检查任意状态，并从任意状态恢复 |

Branching chat 面向聊天体验，用户通常只关心某条消息附近的分支。Time travel 面向调试、审计和复杂恢复，用户需要看到完整 checkpoint timeline。

可以说：Branching chat 是 Time travel 在聊天 UI 中的轻量形式；Time travel 是 checkpoint 能力的完整调试界面。

## 26.13 实现检查表

构建 Time travel UI 时，可以按以下清单检查：

| 检查项 | 要求 |
| --- | --- |
| 使用 LangGraph Agent Server | 本地 `langgraph dev` 或 LangSmith 部署 |
| 保存并传入 `threadId` | 需要知道拉取哪个 thread 的 history |
| 显式获取 history | 使用 `stream.client.threads.getHistory(threadId)` |
| 避免运行中频繁拉取 | 通常等 `stream.isLoading` false 后刷新 |
| 时间线显示 meaningful labels | node、message count、interrupt 等 |
| inspector 可查看 state | 至少能展开 `checkpoint.values` |
| resume 使用 `forkFrom` | 从 `checkpoint.checkpoint_id` 恢复 |
| 恢复前确认 | 避免用户误改当前路径 |
| 标记当前 checkpoint | 用户知道当前 active state |
| 懒加载或分页 | 处理深历史和大量 checkpoint |
| 特殊标记 interrupts | HITL 暂停点要醒目 |
| 支持差异查看 | 高级调试可比较相邻 state |

这份清单能避免把 Time travel 做成“普通历史列表”。它真正的价值在于 checkpoint state inspection 和 controlled resume。

## 本章小结

Time travel 把 LangGraph Agent 的每次 state change 变成可浏览、可检查、可恢复的 checkpoint 时间线。前端通过 `stream.client.threads.getHistory(threadId)` 拉取 `ThreadState[]`，用 timeline sidebar 展示 node、message count 和 interrupt 等信息，用 inspector 查看完整 state，并通过 `stream.submit({}, { forkFrom: { checkpointId } })` 从任意 checkpoint 重新执行。

本章最重要的工程结论是：Time travel 不是聊天记录，而是 Agent 运行时的状态调试器。它允许用户理解 Agent 为什么走到当前结果、从错误前恢复、探索替代路径，并保留审计证据。与 Branching chat 相比，它更底层、更完整，也更适合作为复杂 Agent 应用的调试和审计界面。

## 参考资料

- LangChain Docs: Time travel, https://docs.langchain.com/oss/python/langchain/frontend/time-travel
- LangChain Docs: Branching chat, https://docs.langchain.com/oss/python/langchain/frontend/branching-chat
- LangChain Docs: Join & rejoin streams, https://docs.langchain.com/oss/python/langchain/frontend/join-rejoin
- LangChain Docs: Human-in-the-Loop, https://docs.langchain.com/oss/python/langchain/frontend/human-in-the-loop
- LangGraph Docs: Time travel, https://docs.langchain.com/oss/python/langgraph/use-time-travel
- LangGraph Docs: Checkpointers, https://docs.langchain.com/oss/python/langgraph/checkpointers
- LangGraph Agent Server, https://docs.langchain.com/langgraph-platform/langgraph-server
