# 第 31 章 assistant-ui Integration：用 Headless Runtime 承接 LangGraph Stream

## 导读

这一章对应 LangChain 官方文档中的 assistant-ui integration 页面。前两章分别讲了 CopilotKit 和 AI Elements：CopilotKit 是完整 Copilot runtime，需要自定义 endpoint；AI Elements 是 shadcn/ui 风格组件库，直接消费 `useStream`。assistant-ui 位于这两者之间：它是一个 headless React chat framework，提供完整的聊天 runtime 和组件槽位，但仍然可以通过 `useStream` 接入 LangGraph Agent。

assistant-ui 的关键机制是 `useExternalStoreRuntime`。LangChain 的 `useStream` 负责连接 Agent Server、维护 messages 和 submit；assistant-ui 的 runtime adapter 把这些外部状态转换成 assistant-ui 能理解的 thread、message、composer 和 run lifecycle。然后你用 `AssistantRuntimeProvider` 包住 UI，用 `ThreadPrimitive.Root`、`ThreadPrimitive.Viewport`、`MessagePrimitive` 等组件构建聊天界面。

本章重点讲清楚：assistant-ui 不是只给你一组视觉组件，而是要求你把 LangChain stream 映射成它的 runtime contract。

## 31.1 本章要解决的问题

如果你从零写聊天 UI，需要处理很多交互状态：消息列表、输入框、发送状态、自动滚动、消息角色、运行状态、取消、错误、附件、分支等。AI Elements 提供组件积木，但 runtime 仍然主要由你自己组织。assistant-ui 则提供更完整的 chat runtime 抽象。

它适合这些场景：

| 场景 | 为什么适合 assistant-ui |
| --- | --- |
| 想快速得到完整聊天框架 | 内置 thread、message、composer primitives |
| 需要自定义视觉但不想重写 runtime | Headless slots 可以换 UI |
| 后端仍然是 LangGraph | 通过 `useStream` 和 external store bridge 接入 |
| 需要较强聊天交互能力 | 比单纯组件库更像 app framework |
| 不想引入 CopilotKit endpoint | 前端直接桥接 LangChain stream |

换句话说，assistant-ui 解决的是“把外部 Agent stream 放进一个成熟聊天运行时”的问题。

## 31.2 架构：useStream 到 AssistantRuntimeProvider

官方页面的核心链路如下：

```mermaid
flowchart LR
    A["LangGraph Agent Server"] --> B["useStream"]
    B --> C["External store adapter"]
    C --> D["useExternalStoreRuntime"]
    D --> E["AssistantRuntimeProvider"]
    E --> F["assistant-ui primitives"]
```

这里有两个状态系统：

| 层次 | 负责 |
| --- | --- |
| LangChain `useStream` | 连接 Agent Server，维护 `messages`、`isLoading`、`submit`、`stop` |
| assistant-ui runtime | 提供 thread/message/composer primitives 和 UI runtime context |

`useExternalStoreRuntime` 是桥梁。它把 LangChain messages 转成 assistant-ui messages，把 assistant-ui 的 send action 转回 `stream.submit(...)`。

## 31.3 安装：运行时、React 组件和 Markdown

官方安装命令：

```bash
npm install @langchain/react @assistant-ui/react @assistant-ui/react-markdown
```

三个包分别负责：

| 包 | 作用 |
| --- | --- |
| `@langchain/react` | 提供 `useStream`，连接 LangGraph Agent |
| `@assistant-ui/react` | 提供 assistant-ui runtime 和 primitives |
| `@assistant-ui/react-markdown` | 提供 markdown text rendering 组件 |

assistant-ui 自身不替代 LangChain frontend SDK。它需要 `@langchain/react` 提供底层 stream state。

## 31.4 LangGraphAssistant 组件：桥接的入口

官方示例中，`LangGraphAssistant` 同时创建 LangChain stream 和 assistant-ui runtime：

```tsx
import {
  AssistantRuntimeProvider,
  ChatModelAdapter,
  ThreadMessage,
  useExternalStoreRuntime,
} from "@assistant-ui/react";
import { useStream } from "@langchain/react";

const AGENT_URL = "http://localhost:2024";

export function LangGraphAssistant() {
  const stream = useStream({
    apiUrl: AGENT_URL,
    assistantId: "assistant_ui_agent",
  });

  const runtime = useExternalStoreRuntime({
    messages: toThreadMessages(stream.messages),
    isRunning: stream.isLoading,
    onNew(message) {
      stream.submit({
        messages: [{ type: "human", content: toText(message) }],
      });
    },
    onCancel() {
      stream.stop();
    },
  });

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread />
    </AssistantRuntimeProvider>
  );
}
```

这段代码展示了 adapter 的三条主线：

| adapter 字段 | 对应 LangChain |
| --- | --- |
| `messages` | `stream.messages` 经过转换后的 assistant-ui messages |
| `isRunning` | `stream.isLoading` |
| `onNew` | `stream.submit({ messages: [...] })` |
| `onCancel` | `stream.stop()` |

assistant-ui 通过这些回调驱动 LangGraph Agent，而不是直接知道 LangGraph API。

## 31.5 Message 转换：从 BaseMessage 到 ThreadMessage

assistant-ui 有自己的 `ThreadMessage` 结构。官方示例需要把 LangChain `HumanMessage`、`AIMessage` 转成 assistant-ui messages。

```tsx
import { AIMessage, HumanMessage } from "langchain";
import type { ThreadMessage } from "@assistant-ui/react";

function toThreadMessages(messages: unknown[]): ThreadMessage[] {
  return messages.flatMap((message, index) => {
    if (HumanMessage.isInstance(message)) {
      return [
        {
          id: message.id ?? `human-${index}`,
          role: "user",
          content: [{ type: "text", text: message.text }],
        } satisfies ThreadMessage,
      ];
    }

    if (AIMessage.isInstance(message)) {
      return [
        {
          id: message.id ?? `assistant-${index}`,
          role: "assistant",
          content: [{ type: "text", text: message.text }],
        } satisfies ThreadMessage,
      ];
    }

    return [];
  });
}
```

这是最小转换，只处理文本。生产实现中，你可能还要映射：

| LangChain 信息 | assistant-ui 展示方式 |
| --- | --- |
| `AIMessage.contentBlocks` | text、reasoning、possibly custom parts |
| `AIMessage.tool_calls` | tool call message parts 或 custom components |
| structured output | 自定义 renderers |
| errors | assistant-ui error state |
| metadata | message metadata 或 custom fields |

因此，建议把转换逻辑集中在 adapter 文件中，而不是散落在 UI 组件里。

## 31.6 onNew：把 assistant-ui 输入转回 LangChain submit

assistant-ui 的 composer 产生自己的 message 对象。官方示例通过 helper 提取文本：

```tsx
function toText(message: ChatModelAdapter.CreateMessage): string {
  return message.content
    .filter((part) => part.type === "text")
    .map((part) => part.text)
    .join("");
}
```

然后传给 LangChain：

```tsx
stream.submit({
  messages: [{ type: "human", content: toText(message) }],
});
```

这里要注意一个边界：如果 assistant-ui message 里包含附件、文件、图片或其它非文本 part，最小示例会忽略它们。生产项目如果支持 attachments，就必须扩展 `toText` 或构造更完整的 LangChain message content blocks。

否则用户以为上传了文件，但 Agent 实际只收到了文本。

## 31.7 Thread Primitives：headless 组件拼出聊天界面

assistant-ui 使用 primitive 组件构建界面。官方示例可能类似：

```tsx
import {
  ComposerPrimitive,
  MessagePrimitive,
  ThreadPrimitive,
} from "@assistant-ui/react";
import { MarkdownText } from "@assistant-ui/react-markdown";

function Thread() {
  return (
    <ThreadPrimitive.Root className="flex h-full flex-col">
      <ThreadPrimitive.Viewport className="flex-1 overflow-y-auto p-4">
        <ThreadPrimitive.Messages
          components={{
            UserMessage,
            AssistantMessage,
          }}
        />
      </ThreadPrimitive.Viewport>
      <Composer />
    </ThreadPrimitive.Root>
  );
}

function AssistantMessage() {
  return (
    <MessagePrimitive.Root className="assistant-message">
      <MessagePrimitive.Content components={{ Text: MarkdownText }} />
    </MessagePrimitive.Root>
  );
}
```

这些 primitives 的意义是：assistant-ui 负责运行时上下文，组件负责结构和样式。你可以保留自己的 CSS、设计系统、布局和 message renderer。

它和 AI Elements 的区别在这里更明显：AI Elements 给你消息和输入组件；assistant-ui 给你一个 runtime-aware primitive system。

## 31.8 Markdown 渲染：react-markdown 的封装层

官方安装了 `@assistant-ui/react-markdown`，通常用 `MarkdownText` 作为 text renderer。

这和第 17 章 Markdown Messages 的原则一致：AI 回复不要直接当纯文本，也不要随意把 HTML 注入 DOM。assistant-ui 的 Markdown renderer 负责把 assistant message content 中的 text part 渲染为 Markdown。

不过，仍然需要注意：

| 问题 | 建议 |
| --- | --- |
| 未闭合代码块 | 测试 streaming 中间态 |
| 宽表格 | 给消息区域加 overflow |
| raw HTML | 保持安全默认，不要轻易启用 |
| 长文本性能 | 必要时优化 message rendering |

assistant-ui 提供渲染层，但聊天内容安全和布局仍然是应用责任。

## 31.9 Cancel：onCancel 与 stream.stop 的语义

adapter 中的 `onCancel` 通常调用：

```tsx
stream.stop();
```

这表示用户在 assistant-ui 中点击取消或停止生成时，会取消当前 active run。

结合第 25 章 Join & Rejoin Streams，需要区分：

| 行为 | 应调用 |
| --- | --- |
| 用户点击停止生成 | `stream.stop()` |
| 页面离开但希望服务端继续 | `stream.disconnect()` 或 `stream.stop({ cancel: false })` |

assistant-ui 的 `onCancel` 适合映射“用户主动停止”。不要把页面 unmount 或路由切换都映射到 `onCancel`，否则长任务会被意外取消。

## 31.10 Message Queues、Branching 和高级能力的适配

最小 adapter 只处理 messages、isRunning、onNew、onCancel。前面章节讲过的高级能力需要额外适配。

| 能力 | 适配思路 |
| --- | --- |
| Message queues | `onNew` 中根据 `stream.isLoading` 使用 `multitaskStrategy: "enqueue"` |
| Tool calling | 从 `stream.toolCalls` 或 AI message metadata 映射到 custom message parts |
| Reasoning tokens | 将 `contentBlocks` 中 reasoning 转为自定义 assistant-ui part |
| Branching chat | 需要把 checkpoint metadata 接入 assistant-ui 的 branch/thread UI |
| HITL | 在 Thread 外或 message part 中渲染 `stream.interrupt` |
| Join/Rejoin | 仍要保存 `threadId`，assistant-ui runtime 不自动解决后端重连 |

这说明 assistant-ui 能承接完整聊天框架，但 LangGraph 的高级 runtime semantics 仍然需要你在 adapter 层显式接入。

## 31.11 与 AI Elements 和 CopilotKit 的区别

assistant-ui、AI Elements、CopilotKit 三者可以这样比较：

| 维度 | AI Elements | assistant-ui | CopilotKit |
| --- | --- | --- | --- |
| 抽象层 | 源码组件库 | Headless chat runtime | 完整 Copilot runtime |
| 后端连接 | 直接 `useStream` | `useStream` + external store adapter | custom endpoint / AG-UI bridge |
| UI 控制 | 改组件源码 | slots/primitives | CopilotChat + custom renderers |
| 适合 | 已有应用，只缺组件 | 想要完整聊天框架 | 想要 Copilot runtime 和 structured generative UI |
| 复杂度 | 低到中 | 中 | 中到高 |

assistant-ui 的优势是 chat runtime 体验更完整，同时不要求自定义 CopilotKit endpoint。它的代价是你需要维护 adapter，把 LangChain message/state 映射到 assistant-ui contract。

## 31.12 Best Practices：桥接层要显式、集中、可测试

从官方示例可以提炼出几条实践：

| 实践 | 工程含义 |
| --- | --- |
| 用 `useExternalStoreRuntime` | 不要绕过 assistant-ui runtime 手动塞 UI 状态 |
| 集中转换 messages | `toThreadMessages` 是重要边界 |
| 集中转换输入 | `toText` 或附件转换应可测试 |
| 保留 LangChain stream 作为 source of truth | assistant-ui 消费状态，不拥有 Agent state |
| 明确 cancel 语义 | `onCancel` 应代表用户停止 run |

还可以补充：

| 补充实践 | 原因 |
| --- | --- |
| 不要丢弃非文本 content parts | 否则附件、结构化内容、reasoning 会丢失 |
| 稳定 message id | 避免 rerender 时消息闪烁 |
| 将 tool/reasoning/structured output 做 custom parts | 不要压平成普通文本 |
| 单测 adapter | 复杂 Agent UI 的大部分 bug 在映射层 |

assistant-ui 集成的风险点通常不是 UI primitive 本身，而是 adapter 太简陋，导致 LangGraph 状态被压扁成普通文本聊天。

## 31.13 实现检查表

构建 assistant-ui + LangChain 前端时，可以按以下清单检查：

| 检查项 | 要求 |
| --- | --- |
| 安装三个包 | `@langchain/react`、`@assistant-ui/react`、`@assistant-ui/react-markdown` |
| `useStream` 连接 Agent | `apiUrl` 和 `assistantId` 正确 |
| 使用 `useExternalStoreRuntime` | 建立 assistant-ui runtime adapter |
| `messages` 转成 `ThreadMessage[]` | Human/AI 消息角色和内容正确 |
| `isRunning` 接 `stream.isLoading` | 运行状态同步 |
| `onNew` 调用 `stream.submit` | 用户输入回到 LangGraph |
| `onCancel` 调用 `stream.stop` | 主动停止当前 run |
| 用 `AssistantRuntimeProvider` 包住 Thread | primitives 能读取 runtime |
| Markdown 用 `MarkdownText` | assistant text 正确渲染 |
| 非文本内容不被静默丢弃 | 附件、tool calls、reasoning 需要扩展 adapter |
| 高级 LangGraph 能力显式接入 | queue、HITL、branching、rejoin 不会自动出现 |

这份清单能帮助你把 assistant-ui 用在正确层次：它是 headless chat runtime，需要一个清晰 adapter 才能承接 LangChain 的 Agent stream。

## 本章小结

assistant-ui integration 通过 `useExternalStoreRuntime` 把 LangChain `useStream` 接入 assistant-ui 的 headless chat runtime。`useStream` 仍然是 Agent state 的来源；adapter 把 `stream.messages` 转成 `ThreadMessage[]`，把 `stream.isLoading` 转成 `isRunning`，把 assistant-ui 的新消息提交回 `stream.submit`，把取消映射到 `stream.stop`。然后 `AssistantRuntimeProvider` 和 Thread primitives 负责聊天 UI。

本章最重要的工程结论是：assistant-ui 不是简单组件库，也不是 CopilotKit 那样的独立 runtime endpoint。它是一套前端 chat runtime，需要你维护 LangChain 到 assistant-ui 的桥接层。桥接层越清晰，越能保留 LangGraph 的工具调用、reasoning、HITL、队列和 checkpoint 语义。

## 参考资料

- LangChain Docs: assistant-ui integration, https://docs.langchain.com/oss/python/langchain/frontend/integrations/assistant-ui
- assistant-ui, https://www.assistant-ui.com
- LangChain Docs: Frontend integrations overview, https://docs.langchain.com/oss/python/langchain/frontend/integrations/overview
- LangChain Docs: AI Elements integration, https://docs.langchain.com/oss/python/langchain/frontend/integrations/ai-elements
- LangChain Docs: CopilotKit integration, https://docs.langchain.com/oss/python/langchain/frontend/integrations/copilotkit
- LangChain Docs: Message queues, https://docs.langchain.com/oss/python/langchain/frontend/message-queues
- LangChain Docs: Join & rejoin streams, https://docs.langchain.com/oss/python/langchain/frontend/join-rejoin
