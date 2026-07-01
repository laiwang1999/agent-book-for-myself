# 第 30 章 AI Elements Integration：用可编辑源码组件承接 useStream 状态

## 导读

这一章对应 LangChain 官方文档中的 AI Elements integration 页面。上一章讲 CopilotKit，它通过自定义 runtime endpoint 和 AG-UI bridge 把 LangGraph 接入完整 Copilot 运行时。本章的 AI Elements 路线更轻：它不是新的 Agent runtime，而是一组 shadcn/ui 风格的可组合 React 组件，直接消费 `useStream` 返回的 `stream.messages`、`stream.isLoading` 等状态。

AI Elements 的定位可以概括为：你继续用 LangChain frontend SDK 管理 Agent stream，用自己的 React 应用管理业务页面和状态；AI Elements 负责提供聊天界面的组件积木，例如 `Conversation`、`Message`、`Tool`、`Reasoning`、`PromptInput`。这些组件通过 CLI 添加到项目源码中，因此可以自由修改，而不是被锁在外部包里。

本章重点讲清楚它的三层关系：`useStream` 负责运行状态，LangChain `HumanMessage`/`AIMessage` 负责消息类型，AI Elements 负责视觉和交互组件。

## 30.1 本章要解决的问题

如果从零写 Agent chat UI，前端要处理很多细节：

- 消息列表如何自动滚动。
- 用户消息和 AI 消息如何布局。
- streamed Markdown 或 partial tokens 如何稳定渲染。
- tool call 输入、输出、错误如何展示。
- reasoning blocks 如何折叠。
- prompt input、submit button、loading 状态如何组合。

这些都不是 Agent runtime 的核心，但每个项目都要写一遍也很浪费。AI Elements 解决的是这个 UI 组件层问题。它不替代 LangGraph，也不替代 `useStream`；它让你少写一批聊天界面基础组件。

适合使用 AI Elements 的场景：

| 场景 | 为什么适合 |
| --- | --- |
| React 项目已经使用 shadcn/ui 风格 | 组件风格接近，可直接编辑源码 |
| 希望快速搭出 AI chat UI | Conversation、Message、PromptInput 已有基础实现 |
| 需要展示 tool calls 和 reasoning | 已有 Tool、Reasoning 组件 |
| 不想引入完整 Copilot runtime | 仍然直接使用 `useStream` |
| 需要高度改样式 | 组件在项目中，不是黑盒包 |

## 30.2 工作机制：安装源码组件，映射 stream.messages

官方页面把 AI Elements 的工作方式拆成三步：

1. 通过 CLI 把组件作为源码文件加入项目，类似 shadcn/ui registry。
2. 遍历 `stream.messages`，把 `HumanMessage` 渲染成用户气泡，把 `AIMessage` 渲染成 assistant response。
3. 用 `Conversation` 管理滚动，用 `Tool` 展示工具调用，用 `Reasoning` 展示 thinking tokens，用 `PromptInput` 处理输入。

可以用这张图表示：

```mermaid
flowchart LR
    A["LangGraph Agent"] --> B["useStream"]
    B --> C["stream.messages"]
    C --> D["HumanMessage / AIMessage narrowing"]
    D --> E["AI Elements components"]
    E --> F["Conversation UI"]
```

这里没有额外 runtime endpoint，也没有 AG-UI bridge。AI Elements 的输入就是普通 `useStream` state。

## 30.3 安装：组件进入你的项目源码

官方安装命令如下：

```bash
npm install @langchain/react
npx ai-elements@latest add conversation message prompt-input tool reasoning suggestion
```

第一行安装 LangChain React frontend SDK；第二行把 AI Elements 组件添加到项目中。

官方强调：这些组件是 editable source files。也就是说，安装之后你会在项目中拥有类似这样的导入路径：

```ts
import {
  Conversation,
  ConversationContent,
  ConversationScrollButton,
} from "@/components/ai-elements/conversation";
```

这和普通 npm 组件库不一样。它的优点是：

| 优点 | 含义 |
| --- | --- |
| 可直接改源码 | 不需要 fork 包 |
| 容易贴合设计系统 | 可以改 className、结构、交互细节 |
| 方便扩展 | 可以给 Tool、Reasoning、Message 增加业务字段 |
| 不被运行时框架绑定 | 仍然由你的应用组织状态和路由 |

代价是：组件升级不是透明的包升级。你改过源码后，再拉新版本时需要自己处理差异。

## 30.4 基础接线：useStream 仍然是状态来源

官方示例中，React 组件通过 `useStream` 连接 LangGraph Agent Server：

```tsx
import { useStream } from "@langchain/react";

export function Chat() {
  const stream = useStream({
    apiUrl: "http://localhost:2024",
    assistantId: "ai_elements",
  });

  return (
    <div className="flex h-dvh flex-col">
      {/* render messages */}
    </div>
  );
}
```

这段代码说明 AI Elements 不改变 `useStream` 的基本使用方式。`apiUrl` 指向 LangGraph dev server 或 deployment，`assistantId` 指向 graph name。

后续所有组件都从 `stream` 派生：

| `stream` 字段 | AI Elements 用途 |
| --- | --- |
| `stream.messages` | 渲染 Conversation 中的消息 |
| `stream.isLoading` | 控制 submit button 状态 |
| `stream.submit(...)` | 发送用户输入 |
| `AIMessage.contentBlocks` | 提取 reasoning |
| `AIMessage.tool_calls` | 渲染 tool inputs |

因此，调试时也应该先看 `stream` 状态是否正确，再看 UI 组件是否映射正确。

## 30.5 Conversation：滚动容器不是普通 div

AI Elements 中 `Conversation` 负责对话容器和滚动行为：

```tsx
<Conversation className="flex-1">
  <ConversationContent>
    {stream.messages.map((msg, i) => {
      // render messages
    })}
  </ConversationContent>
  <ConversationScrollButton />
</Conversation>
```

官方最佳实践特别提到：Wrap in `Conversation`，因为它管理 scroll behaviour，让新消息自动滚动到可见区域。

这看似只是 UI 细节，但对 streaming chat 很重要。没有合适滚动管理时，常见问题包括：

- 新 token 到来时页面反复跳动。
- 用户向上查看历史时被强行拉到底部。
- 长 tool output 撑开消息区后滚动位置错乱。
- 移动端输入框弹起后最后一条消息被遮住。

`Conversation` 的价值是把这些滚动细节集中在一个容器里处理，而不是散落在每条消息组件里。

## 30.6 Message：用 isInstance 做类型收窄

官方示例用 `HumanMessage.isInstance(msg)` 和 `AIMessage.isInstance(msg)` 判断消息类型：

```tsx
import { HumanMessage, AIMessage } from "langchain";

{stream.messages.map((msg, i) => {
  if (HumanMessage.isInstance(msg)) {
    return (
      <Message key={i} from="user">
        <MessageContent>{msg.text}</MessageContent>
      </Message>
    );
  }

  if (AIMessage.isInstance(msg)) {
    return <AssistantMessage key={i} msg={msg} />;
  }

  return null;
})}
```

官方最佳实践强调：使用 `isInstance`，而不是检查 `msg.getType()`。原因是 `isInstance` 能带来更好的 TypeScript narrowing。进入 `AIMessage.isInstance(msg)` 分支后，TypeScript 能知道 `msg` 是 `AIMessage`，从而安全访问 `contentBlocks`、`tool_calls`、`text` 等字段。

用户消息和 AI 消息的组件分工也很清楚：

| 消息类型 | 渲染 |
| --- | --- |
| `HumanMessage` | `<Message from="user"><MessageContent>{msg.text}</MessageContent></Message>` |
| `AIMessage` | Reasoning、Tool、Assistant MessageResponse 组合 |

不要把所有 message 都用同一个分支渲染，否则很快会在 reasoning、tool calls、structured output 上失去清晰边界。

## 30.7 MessageResponse：为 streaming 文本准备的渲染层

官方最佳实践提醒：Use `MessageResponse` for streaming，避免在 streaming 期间直接渲染 raw message content。

示例：

```tsx
<Message from="assistant">
  <MessageContent>
    <MessageResponse>{getTextContent(msg)}</MessageResponse>
  </MessageContent>
</Message>
```

`MessageResponse` 的价值是处理 streamed partial tokens。LLM 输出在 streaming 过程中可能是不完整 Markdown、不完整代码块或正在增长的段落。专门的 response 组件可以更好地处理渲染和布局。

结合第 17 章 Markdown Messages 的内容，可以把规则总结为：

| 输出类型 | 推荐 |
| --- | --- |
| 用户输入 | 普通 `MessageContent` |
| AI streamed text | `MessageResponse` |
| tool call | `Tool` 系列组件 |
| reasoning | `Reasoning` 系列组件 |

这能避免把所有内容都塞进一个文本 bubble。

## 30.8 Reasoning：折叠展示 thinking tokens

AI Elements 提供 `Reasoning`、`ReasoningTrigger`、`ReasoningContent`：

```tsx
function getReasoningText(msg: AIMessage) {
  return (
    msg.contentBlocks.find((block) => block.type === "reasoning")?.reasoning ??
    ""
  );
}

<Reasoning>
  <ReasoningTrigger />
  <ReasoningContent>{getReasoningText(msg)}</ReasoningContent>
</Reasoning>
```

这与第 22 章 Reasoning Tokens 的模式一致：reasoning 不应直接混入最终答案，而应作为可折叠的思考区域。AI Elements 给出了现成组件，但你仍需要决定：

- 没有 reasoning 时是否隐藏整个 `Reasoning`。
- 多个 reasoning blocks 是否合并。
- 空 reasoning block 是否过滤。
- 是否默认展开。
- 是否按用户权限显示 reasoning。

官方示例只取第一个 reasoning block。生产实现如果需要完整性，应考虑合并所有 `type === "reasoning"` 的 block。

## 30.9 Tool：把 AIMessage.tool_calls 映射到工具卡片

AI Elements 提供 `Tool`、`ToolHeader`、`ToolContent`、`ToolInput`、`ToolOutput`。官方示例先从 `AIMessage.tool_calls` 提取 tool calls：

```tsx
function getToolCalls(msg: AIMessage) {
  return (msg.tool_calls ?? []).map((tc) => ({
    id: tc.id,
    name: tc.name,
    args: tc.args,
    state: "input-available" as const,
  }));
}
```

然后渲染：

```tsx
{getToolCalls(msg).map((tc) => (
  <Tool key={tc.id} defaultOpen>
    <ToolHeader type={`tool-${tc.name}`} state={tc.state} />
    <ToolContent>
      <ToolInput input={tc.args} />
      {tc.output && (
        <ToolOutput output={tc.output} errorText={undefined} />
      )}
    </ToolContent>
  </Tool>
))}
```

这里有一个边界需要注意。官方示例从 `msg.tool_calls` 中读取输入参数，状态写成 `"input-available"`。如果要展示完整生命周期，例如 running、finished、error，并显示 tool output，通常需要结合第 18 章讲过的 `stream.toolCalls` 或 assembled tool call 状态，而不是只看 AI message 自身。

因此可以分两层：

| 数据来源 | 适合展示 |
| --- | --- |
| `AIMessage.tool_calls` | 工具名和输入参数 |
| `stream.toolCalls` | 状态、输出、错误、assembled lifecycle |

AI Elements 的 Tool 组件负责 UI，完整生命周期数据仍应来自 LangChain stream state。

## 30.10 PromptInput：把提交动作接回 stream.submit

AI Elements 的输入区由 `PromptInput` 系列组件组成：

```tsx
<PromptInput
  onSubmit={({ text }) =>
    stream.submit({ messages: [{ type: "human", content: text }] })
  }
>
  <PromptInputBody>
    <PromptInputTextarea placeholder="Ask me something..." />
  </PromptInputBody>
  <PromptInputFooter>
    <PromptInputSubmit
      status={stream.isLoading ? "streaming" : "ready"}
    />
  </PromptInputFooter>
</PromptInput>
```

这个组件把 UI 交互转回 LangChain 的 submit contract：

```ts
stream.submit({ messages: [{ type: "human", content: text }] })
```

`PromptInputSubmit` 的 `status` 由 `stream.isLoading` 控制。对于普通聊天，这足够表达“正在生成”。如果结合第 24 章 Message queues，你可以进一步改造：streaming 时不禁用输入，而是把提交走 `multitaskStrategy: "enqueue"`，并在输入区显示 “will be queued”。

因为 AI Elements 是源码组件，你可以直接改 `PromptInput` 组件以适配这些更复杂的 Agent UX。

## 30.11 与 CopilotKit 的区别

AI Elements 和 CopilotKit 都出现在 integrations 列表中，但抽象层差异很大。

| 维度 | AI Elements | CopilotKit |
| --- | --- | --- |
| 主要定位 | 可组合 UI 组件 | 完整 Copilot runtime |
| 后端要求 | 直接使用 LangGraph stream API | 需要自定义 CopilotKit endpoint / AG-UI bridge |
| 前端入口 | `useStream` + components | `CopilotKit` provider + `CopilotChat` |
| 自定义方式 | 改组件源码 | runtime 配置 + custom renderer |
| 适合场景 | 自己掌控状态和页面，只需要好组件 | 想引入完整 copilot shell 和 runtime |

如果你的项目已经有自己的状态管理、页面布局、权限系统和业务流程，AI Elements 通常更轻。如果你希望 CopilotKit 接管 chat runtime、structured generative UI 和 context bridge，CopilotKit 更合适。

## 30.12 Best Practices：官方建议的工程含义

官方页面列出四条最佳实践：

| 官方建议 | 工程含义 |
| --- | --- |
| Edit source files freely | 安装后就是你项目里的组件，按设计系统直接改 |
| Use `MessageResponse` for streaming | 不要直接渲染 raw streamed content |
| Wrap in `Conversation` | 滚动管理交给对话容器 |
| Gate on `isInstance` | 用类型收窄安全访问消息字段 |

可以再补充几条：

| 补充建议 | 原因 |
| --- | --- |
| Tool lifecycle 用 `stream.toolCalls` 补齐 | `AIMessage.tool_calls` 只包含调用请求，不一定含完整结果状态 |
| Reasoning 过滤空内容 | 避免显示空的 thinking 面板 |
| PromptInput 根据产品策略处理 loading | 可禁用、排队或允许中断 |
| 保留源码改动记录 | CLI 组件升级时需要处理 diff |
| 抽出 Adapter 层 | 把 LangChain message 到 UI props 的映射集中管理 |

特别是 Adapter 层很有价值。不要在 JSX 中到处写 `msg.contentBlocks.find(...)` 和 `msg.tool_calls?.map(...)`。集中写成 `mapAIMessageToViewModel`，后续支持 structured output、tool status、reasoning 合并会容易很多。

## 30.13 实现检查表

构建 AI Elements + LangChain 前端时，可以按以下清单检查：

| 检查项 | 要求 |
| --- | --- |
| 安装 `@langchain/react` | 提供 `useStream` |
| 用 CLI 添加组件 | `conversation`、`message`、`prompt-input`、`tool`、`reasoning` 等 |
| `useStream` 连接 Agent | `apiUrl` 和 `assistantId` 正确 |
| 用 `Conversation` 包裹消息列表 | 管理滚动 |
| 使用 `HumanMessage.isInstance` / `AIMessage.isInstance` | TypeScript narrowing 正确 |
| AI 文本用 `MessageResponse` | 支持 streaming partial content |
| reasoning 用 `Reasoning` 系列组件 | 与最终答案分开 |
| tool calls 用 `Tool` 系列组件 | 输入、输出和状态分区展示 |
| submit 调用 `stream.submit` | 消息格式为 `{ messages: [...] }` |
| loading 状态接 `stream.isLoading` | 控制提交按钮或 queue 行为 |
| 源码组件按项目修改 | 不把默认样式当成不可变依赖 |

这份清单能帮助你把 AI Elements 用在正确层次：它是视觉组件工具箱，数据和运行语义仍来自 LangChain frontend SDK。

## 本章小结

AI Elements integration 提供一组 shadcn/ui 风格的源码组件，用来快速构建 AI chat UI。它通过 CLI 把 `Conversation`、`Message`、`Tool`、`Reasoning`、`PromptInput` 等组件添加到项目中，然后直接消费 `useStream` 返回的 `stream.messages`、`stream.isLoading` 和提交方法。用户消息通过 `HumanMessage.isInstance` 渲染为 user bubble，AI 消息通过 `AIMessage.isInstance` 拆成 reasoning、tool calls 和 streamed response。

本章最重要的工程结论是：AI Elements 是组件层，不是 runtime 层。它不会替代 LangGraph stream、thread、checkpoint、tool lifecycle 或 HITL 语义；它只是让这些状态更快、更一致地呈现在 React UI 中。想要轻量接入且高度可改，选 AI Elements；想要完整 Copilot runtime，则应考虑 CopilotKit。

## 参考资料

- LangChain Docs: AI Elements integration, https://docs.langchain.com/oss/python/langchain/frontend/integrations/ai-elements
- AI Elements, https://elements.ai-sdk.dev
- LangChain Docs: Frontend integrations overview, https://docs.langchain.com/oss/python/langchain/frontend/integrations/overview
- LangChain Docs: Markdown messages, https://docs.langchain.com/oss/python/langchain/frontend/markdown-messages
- LangChain Docs: Tool calling, https://docs.langchain.com/oss/python/langchain/frontend/tool-calling
- LangChain Docs: Reasoning tokens, https://docs.langchain.com/oss/python/langchain/frontend/reasoning-tokens
- LangChain Docs: Message queues, https://docs.langchain.com/oss/python/langchain/frontend/message-queues
- LangChain Docs: CopilotKit integration, https://docs.langchain.com/oss/python/langchain/frontend/integrations/copilotkit
