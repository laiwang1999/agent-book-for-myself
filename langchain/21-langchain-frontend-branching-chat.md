# 第 21 章 Branching Chat：把线性对话升级为可分支时间线

## 导读

这一章对应 LangChain 官方文档中的 Branching chat 页面。前面的前端章节已经讲过消息渲染、工具调用、Headless tools 和 Human-in-the-Loop。它们都默认对话沿着一条主线向前推进。本章处理另一个常见但更复杂的需求：用户想编辑历史问题、重新生成某个回答，或者探索另一条对话路径，同时又不想丢掉原来的历史。

Branching chat 的核心是：对话不是一个扁平消息列表，而是一条由 LangGraph checkpoints 支撑的可分支时间线。每条消息都有 metadata，指向该消息创建前的 parent checkpoint。编辑用户消息或重新生成 AI 回复时，前端不会覆盖旧消息，而是从对应 parent checkpoint 提交一个新 run，形成新的 conversation branch。

这项能力依赖 LangGraph Agent Server。也就是说，需要用 `langgraph dev` 本地运行 Agent，或把 Agent 部署到 LangSmith，才能使用这个 pattern。

## 21.1 本章要解决的问题

真实对话很少是完全线性的。用户经常会遇到这些情况：

- 发现前面的问题写得不清楚，想改写后重新让 Agent 执行。
- 不满意某个 AI 回复，想在同样输入下重新生成一个答案。
- 想比较两个不同提示词会带来怎样的后续路径。
- 想保留旧结果，同时继续探索一个替代方案。
- 调试 Agent 时，需要知道某次结果来自哪个 checkpoint。

如果前端只有一个数组 `messages`，常见做法是直接修改或删除历史消息。但这会带来问题：旧路径丢失，后续消息和工具调用的因果关系被破坏，审计和调试也变困难。

Branching chat 的做法是：保留历史路径，把编辑和重新生成都视为从某个 checkpoint fork 出来的新执行。

## 21.2 核心模型：Checkpointed Timeline，而不是 Flat List

官方页面用一句话概括了这个机制：Branching chat treats a conversation as a checkpointed timeline rather than a flat list。

可以把它想象成下面的结构：

```mermaid
flowchart TD
    C0["checkpoint 0"]
    U1["User: What is React?"]
    C1["checkpoint before AI response"]
    A1["AI branch A: React is a JavaScript library..."]
    A2["AI branch B: React is a UI framework..."]
    U2["User branch A: Tell me about hooks"]
    U3["Edited branch: Tell me about JSX"]

    C0 --> U1 --> C1
    C1 --> A1 --> U2
    C1 --> A2
    A1 --> U3
```

在这个模型里，每条消息不是孤立文本，而是某个 checkpoint 之后的状态变化。消息 metadata 中的 `parentCheckpointId` 指向“这条消息创建之前”的状态。编辑消息和重新生成回答，都是从这个 parent checkpoint 开始新 run。

这带来两个结果：

| 行为 | 结果 |
| --- | --- |
| 编辑一条用户消息 | 从该消息的 parent checkpoint 重新提交修改后的 HumanMessage |
| 重新生成一条 AI 消息 | 从该 AI 消息的 parent checkpoint 空提交，让 Agent 重新生成 |
| 查看历史 | 原路径和新路径都保留在 checkpoint store 中 |

换句话说，Branching chat 不破坏历史，它增加历史分支。

## 21.3 基础接入：根 Stream 渲染消息

官方示例仍然从 `useStream` 开始。前端使用 root stream 渲染消息，并在每条消息组件中读取该消息自己的 metadata。

```tsx
import { useStream } from "@langchain/react";

const AGENT_URL = "http://localhost:2024";

export function Chat() {
  const stream = useStream<typeof myAgent>({
    apiUrl: AGENT_URL,
    assistantId: "simple_agent",
  });

  return (
    <div>
      {stream.messages.map((msg) => (
        <MessageWithForkControls
          key={msg.id}
          stream={stream}
          message={msg}
        />
      ))}
    </div>
  );
}
```

这里的关键不是 `map` 本身，而是组件边界。每条消息都要能拿到自己的 checkpoint metadata，因此编辑和重新生成控件应该放在 message-level component 里，而不是在父级一次性处理所有 metadata。

## 21.4 Message Metadata：parentCheckpointId 是分支入口

前端通过 `useMessageMetadata(stream, message.id)` 获取某条消息的 metadata。最重要的字段是 `parentCheckpointId`。

```tsx
import type { BaseMessage } from "langchain";
import { useState } from "react";
import { useMessageMetadata, useStream } from "@langchain/react";

function MessageWithForkControls({
  stream,
  message,
}: {
  stream: ReturnType<typeof useStream>;
  message: BaseMessage;
}) {
  const metadata = useMessageMetadata(stream, message.id);
  const checkpointId = metadata?.parentCheckpointId;
  const [editedText, setEditedText] = useState(message.text);

  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        if (!checkpointId) return;
        stream.submit(
          { messages: [{ type: "human", content: editedText }] },
          { forkFrom: { checkpointId } },
        );
      }}
    >
      <textarea
        value={editedText}
        onChange={(event) => setEditedText(event.target.value)}
      />
      <button disabled={!checkpointId || editedText === message.text}>
        Submit edited branch
      </button>
    </form>
  );
}
```

`parentCheckpointId` 是“这条消息之前的状态”。因此：

- 编辑用户消息时，要从用户消息的 parent checkpoint 开始。
- 重新生成 AI 回复时，要从 AI 消息的 parent checkpoint 开始。

如果没有 `parentCheckpointId`，前端不应启用分支操作。缺失 metadata 说明当前消息无法安全作为 fork 点，可能是历史加载不完整、服务端不支持，或消息不是由 checkpointed stream 产生。

## 21.5 编辑用户消息：不是改文本，而是 fork 新 run

编辑用户消息的流程是：

1. 从该用户消息 metadata 中读取 `parentCheckpointId`。
2. 用编辑后的文本构造新的 HumanMessage。
3. 调用 `stream.submit(..., { forkFrom: { checkpointId } })`。
4. Agent 从该 checkpoint 重新运行。

```tsx
function handleEdit(
  stream: ReturnType<typeof useStream>,
  originalMsg: HumanMessage,
  metadata: MessageMetadata | undefined,
  newText: string,
) {
  if (!metadata?.parentCheckpointId) return;

  stream.submit(
    {
      messages: [{ type: "human", content: newText }],
    },
    {
      forkFrom: { checkpointId: metadata.parentCheckpointId },
    },
  );
}
```

这里需要强调：编辑不是原地 mutation。旧消息和旧路径仍然存在于 thread history 中。新的编辑版本会成为一条新路径的起点。

这对用户体验很重要。用户点击“编辑并提交”后，界面应让用户明白：当前对话切换到新分支，但旧路径仍可通过历史或分支导航找回。

## 21.6 重新生成 AI 回复：空输入，从父 checkpoint 重跑

重新生成 AI 回复不需要修改用户输入。流程是：

1. 读取 AI message metadata 中的 `parentCheckpointId`。
2. 调用 `stream.submit(undefined, { forkFrom: { checkpointId } })`。
3. Agent 从同一输入之后重新生成回复。

```tsx
function handleRegenerate(
  stream: ReturnType<typeof useStream>,
  metadata: MessageMetadata | undefined,
) {
  if (!metadata?.parentCheckpointId) return;

  stream.submit(undefined, {
    forkFrom: { checkpointId: metadata.parentCheckpointId },
  });
}
```

重新生成对非确定性 Agent 特别有用。只要模型温度、工具结果、外部状态或 middleware 逻辑带来变化，同一个输入也可能生成不同结果。

需要注意，重新生成不是“覆盖原 AI message”。每次 regenerate 都会在同一位置产生一个新的 AI response path。前端如果只显示当前 active branch，用户可能看不到旧回答；如果提供 branch timeline，则应允许用户在多个版本之间切换。

## 21.7 forkFrom 的语义：从某个状态继续，而不是从头开始

`forkFrom: { checkpointId }` 是 Branching chat 的核心参数。它告诉后端：不要把本次提交追加到当前末尾，而是从指定 checkpoint 开始执行。

```tsx
stream.submit(
  { messages: [{ type: "human", content: editedText }] },
  { forkFrom: { checkpointId } },
);
```

这个参数有三个工程含义：

| 含义 | 说明 |
| --- | --- |
| 状态恢复 | 后端先恢复 checkpoint 对应的 thread state |
| 新路径执行 | 新输入或空输入从该状态继续 |
| 历史保留 | 原路径不被覆盖，checkpoint store 保留多个分支 |

因此，Branching chat 与普通“删除后重发”不同。删除后重发通常丢失旧路径；`forkFrom` 则明确建立新分支。

## 21.8 底层机制：checkpoint store 形成树

LangGraph 会持久化每个 state transition 为 checkpoint。当 `forkFrom` 被使用时，后端从指定 checkpoint 启动一条新执行路径。最终结果是一棵树，而不是一条链。

官方页面给出的概念可以整理为：

```text
User: "What is React?"
  ├─ AI: "React is a JavaScript library..." (branch A)
  └─ AI: "React is a UI framework..." (branch B, regenerated)

User: "Tell me about hooks" (branch A)
  └─ AI: "Hooks are functions..."
User: "Tell me about JSX" (edited from branch A)
  └─ AI: "JSX is a syntax extension..."
```

每条路径都保存在 checkpoint store 中。前端如果需要构建完整时间线，可以使用：

```ts
stream.client.threads.getHistory(threadId)
```

不过，官方最佳实践提醒，不要每次渲染消息都频繁调用 history。只有在需要展示 timeline 或 fork 完成后刷新历史时，再按需加载。

## 21.9 UI 设计：分支控制应该轻量但可发现

Branching chat 的操作很有用，但如果把每条消息的编辑和重新生成按钮长期显示出来，聊天界面会变得很重。官方建议在 hover 时显示 fork controls。

一个合理的 UI 策略是：

| 控件 | 显示位置 | 触发条件 |
| --- | --- | --- |
| Edit | 用户消息旁 | hover 或更多菜单 |
| Regenerate | AI 消息旁 | hover 或更多菜单 |
| Branch indicator | 有多个分支的位置 | 常驻或轻量 badge |
| Timeline view | 侧栏或弹层 | 用户主动打开 |

移动端没有 hover，因此需要用长按、更多菜单或固定的小按钮替代。无论哪种交互，都要避免让普通阅读被分支控件淹没。

## 21.10 Streaming 中禁用分支操作

官方最佳实践明确提出：Agent 正在 streaming 时，不要允许编辑或重新生成。前端应检查 `stream.isLoading`。

原因很实际：

- 当前 run 还没有稳定结束，对应 checkpoint 可能还在变化。
- 用户此时 fork 可能造成多个并发路径难以解释。
- 工具调用、HITL、streaming 文本都可能还未完成。

因此，按钮状态应至少考虑：

```tsx
const disabled =
  stream.isLoading ||
  !metadata?.parentCheckpointId ||
  editedText === message.text;
```

这不是单纯 UX 限制，而是避免状态分叉过早造成语义混乱。

## 21.11 编辑体验：取消时恢复原文

官方最佳实践还提醒：用户开始编辑后，如果取消，应把 textarea 重置为原始消息内容。

这个细节看似小，但对分支模型很重要。因为编辑框里的文本不是已经修改的历史，而是即将提交的新分支输入。用户取消时，应该回到原始显示状态，避免界面暗示旧消息已经被修改。

可以把编辑态分成三层：

| 状态 | 含义 |
| --- | --- |
| Display mode | 显示原始消息 |
| Draft edit mode | 用户正在准备一个新分支输入 |
| Submitted branch | 用户提交后，后端从 checkpoint fork 新路径 |

这种区分能避免把“草稿编辑”和“历史变更”混为一谈。

## 21.12 分支历史视图：不要只看当前 messages

`stream.messages` 通常表示当前 active path。它足够支撑普通聊天和当前分支显示，但不足以展示完整 branch tree。如果产品需要让用户切换不同分支、比较多个回答，或者审计分支历史，就需要加载 checkpoint history。

官方页面建议在需要 timeline view 时使用：

```ts
const history = await stream.client.threads.getHistory(threadId);
```

可以把分支历史视图设计成：

| 视图 | 适合用途 |
| --- | --- |
| Inline selector | 在某条消息旁显示“版本 1 / 2 / 3” |
| Side timeline | 显示整条对话树和 fork 点 |
| Diff view | 比较两个分支的用户输入或 AI 回复差异 |
| Debug view | 展示 checkpoint id、parent id、run id、时间戳 |

对于普通用户，inline selector 通常足够；对于开发调试和复杂工作流，side timeline 更有价值。

## 21.13 性能与深 checkpoint 树

官方最佳实践要求测试 deep checkpoint trees。频繁编辑和重新生成会产生很多分支。如果前端每次都加载、解析和渲染完整历史树，性能会很快下降。

可以采用几条策略：

- 默认只渲染当前 active path。
- 用户打开 timeline 时再加载 history。
- 对深树做分页、折叠或虚拟列表。
- 缓存已加载的 checkpoint metadata。
- fork 完成后只刷新受影响部分，而不是重载全部历史。
- 在 UI 中限制无限 regenerate 的可见混乱，例如只显示最近几个版本。

Branching chat 的难点不在单次 edit 或 regenerate，而在用户大量使用后，系统仍能解释清楚当前路径和历史路径。

## 21.14 与 Time Travel 的关系

Branching chat 与 Time travel 关系很近，但用途不同。

| 能力 | 主要目的 |
| --- | --- |
| Branching chat | 用户编辑消息或重新生成回复，从某个 checkpoint fork 新路径 |
| Time travel | 用户浏览、恢复或从历史 checkpoint 继续执行 |

可以说 Branching chat 是面向聊天 UX 的 checkpoint fork；Time travel 是更通用的 checkpoint 浏览和恢复能力。后续 Time travel 章节会更系统地讲如何查看 checkpoint、恢复状态和从历史继续。

在本章中，只要记住：所有分支能力都建立在 checkpoint 之上。没有 durable checkpoint，就没有可靠的编辑、重新生成和历史分支。

## 21.15 实现检查表

构建 Branching chat 时，可以按以下清单检查：

| 检查项 | 要求 |
| --- | --- |
| 使用 LangGraph Agent Server | 本地 `langgraph dev` 或部署到 LangSmith |
| Agent 有 checkpoint 支持 | 每个 state transition 可作为 fork 基础 |
| 消息组件读取 metadata | 在 message-level component 中使用 `useMessageMetadata` |
| 使用 `parentCheckpointId` | 编辑和 regenerate 都从 parent checkpoint fork |
| 编辑用户消息用新 HumanMessage | `stream.submit({ messages: [...] }, { forkFrom })` |
| 重新生成 AI 消息用空输入 | `stream.submit(undefined, { forkFrom })` |
| streaming 时禁用操作 | 检查 `stream.isLoading` |
| hover 或菜单显示控件 | 保持消息流干净 |
| 取消编辑恢复原文 | 草稿不应污染历史消息 |
| 需要历史视图时按需加载 | 使用 `client.threads.getHistory()` |
| 测试深分支树 | 确认 UI 性能和路径解释能力 |

这份清单能帮助避免一个常见误解：Branching chat 不是修改数组里的历史消息，而是基于 checkpoint 的新运行路径。

## 本章小结

Branching chat 把 AI 对话从线性 transcript 升级为 checkpointed timeline。每条消息都有 metadata，指向该消息创建前的 parent checkpoint。编辑用户消息时，前端从该 checkpoint 提交修改后的 HumanMessage；重新生成 AI 回复时，前端从同一 checkpoint 空提交，让 Agent 生成新的回答。旧路径不会丢失，而是保存在 checkpoint store 中。

本章最重要的工程结论是：编辑和重新生成都不是覆盖历史，而是 fork。前端需要在每条消息附近读取 `parentCheckpointId`，使用 `forkFrom` 启动新 run，并在 UI 中清楚表达当前路径和历史分支。这样，Agent 应用才能支持探索、比较、调试和回退，而不破坏原始对话记录。

## 参考资料

- LangChain Docs: Branching chat, https://docs.langchain.com/oss/python/langchain/frontend/branching-chat
- LangChain Docs: Frontend overview, https://docs.langchain.com/oss/python/langchain/frontend/overview
- LangChain Docs: Markdown messages, https://docs.langchain.com/oss/python/langchain/frontend/markdown-messages
- LangChain Docs: Tool calling, https://docs.langchain.com/oss/python/langchain/frontend/tool-calling
- LangChain Docs: Human-in-the-Loop, https://docs.langchain.com/oss/python/langchain/frontend/human-in-the-loop
- LangGraph Docs: Checkpointers, https://docs.langchain.com/oss/python/langgraph/checkpointers
- LangGraph Docs: Time travel, https://docs.langchain.com/oss/python/langgraph/use-time-travel
- LangGraph Agent Server, https://docs.langchain.com/langgraph-platform/langgraph-server
