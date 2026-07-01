# 第 18 章 Tool Calling UI：把工具调用渲染成可观察的状态卡片

## 导读

这一章对应 LangChain 官方文档中的 Tool calling 页面。前一章讲 Markdown messages，解决的是“如何把 LLM 的自然语言输出渲染成富文本”。本章处理另一个更有 Agent 特征的问题：当 Agent 调用外部工具时，前端如何让用户看懂它正在做什么、传入了什么参数、执行是否完成、结果或错误是什么。

Tool calling UI 的核心不是展示 JSON，而是展示执行状态。Agent 调用天气 API、计算器、搜索、数据库、文件系统或业务服务时，后端会产生结构化 tool call 和 tool result。前端如果只把这些内容塞进聊天文本，用户会看到一堆不稳定、难读、难追踪的 raw data。更好的做法是为每个工具调用渲染成状态化 UI card：running、finished、error，并根据工具类型展示专门组件。

本章重点围绕 `useStream` 的 `toolCalls` 数组、`AssembledToolCall` 类型、按消息过滤工具调用、专用工具卡片、类型安全、流式文本中的 inline 更新，以及并发工具调用的前端处理。

## 18.1 本章要解决的问题

在 Agent 应用中，工具调用不是内部细节。用户经常需要知道：

- Agent 为什么停顿？它是在调用工具，还是模型还在生成？
- Agent 调用了哪个工具？参数是什么？
- 工具是否成功？失败原因是什么？
- 多个工具并发调用时，哪些已经完成，哪些还在运行？
- 工具结果是否可信，是否需要展示摘要、原始数据或错误信息？
- 前端如何避免为所有工具手写重复状态处理？

这些问题决定了 Tool calling UI 的设计目标：

| 目标 | 说明 |
| --- | --- |
| 可观察 | 用户能看见 Agent 正在调用什么 |
| 状态化 | 每个工具调用都有 running、finished、error 生命周期 |
| 类型安全 | 工具输入输出应尽量从 tool schema 推断 |
| 可扩展 | 特定工具有专用卡片，未知工具有 fallback |
| 紧凑 | 工具卡片嵌在聊天流中，不能压垮对话 |

因此，Tool calling UI 应该被看成 Agent runtime 的前端视图，而不是 debug log。

## 18.2 工具调用如何从后端流到前端

官方页面说明，当 LangGraph Agent 判断需要外部数据时，会在 AI message 中发出一个或多个 tool call。每个 tool call 至少包含三个关键字段：

| 字段 | 含义 |
| --- | --- |
| `name` | 要调用的工具名称，例如 `get_weather` 或 `calculator` |
| `args` | 传给工具的结构化参数 |
| `id` | 唯一标识，用来把 tool call 与后续 tool result 对应起来 |

Agent runtime 执行工具后，结果会作为 `ToolMessage` 返回。前端不需要自己拼接 AI message 和 ToolMessage；`useStream` 会把这些事件统一整理成 `toolCalls` 数组。

```mermaid
sequenceDiagram
    participant UI as Frontend UI
    participant Stream as useStream
    participant Agent as LangGraph Agent
    participant Tool as External Tool

    UI->>Stream: connect assistantId
    Stream->>Agent: start or join stream
    Agent-->>Stream: AIMessage with tool_call
    Stream-->>UI: toolCalls[] adds running call
    Agent->>Tool: execute tool(args)
    Tool-->>Agent: result or error
    Agent-->>Stream: ToolMessage
    Stream-->>UI: same callId updates to finished or error
```

这条链路的关键点是 `callId`。同一个工具调用从 `running` 变为 `finished` 或 `error`，前端应该更新同一个 UI card，而不是新增一张完全无关的卡片。

## 18.3 设置 useStream：消息和工具调用一起渲染

前端通过 `useStream` 连接 Agent 后端，并把 `stream.messages` 与 `stream.toolCalls` 一起传给消息组件。

```tsx
import { useStream } from "@langchain/react";

const AGENT_URL = "http://localhost:2024";

export function Chat() {
  const stream = useStream<typeof myAgent>({
    apiUrl: AGENT_URL,
    assistantId: "tool_calling",
  });

  return (
    <div>
      {stream.messages.map((msg) => (
        <Message key={msg.id} message={msg} toolCalls={stream.toolCalls} />
      ))}
    </div>
  );
}
```

这里的设计有一个含义：聊天消息和工具调用不是两个完全独立的列表。AI message 可能包含文本，也可能触发工具调用；工具调用结果稍后返回。前端要把它们放回同一个 conversation flow 中，才能让用户理解“这段文字”和“这个工具调用”之间的关系。

`useStream<typeof myAgent>` 也延续了前面章节提到的类型推断思路。前端不应把 Agent stream 当作无结构 JSON，而应尽量从后端 Agent 类型中获得 state 和 tool call 的类型信息。

## 18.4 AssembledToolCall：前端真正要渲染的对象

`stream.toolCalls` 中的每一项是一个 `AssembledToolCall`。官方页面给出的结构如下：

```ts
interface AssembledToolCall<
  TName extends string = string,
  TInput = unknown,
  TOutput = unknown,
> {
  name: TName;
  callId: string;
  id: string;
  namespace: string[];
  input: TInput;
  args: TInput;
  output: TOutput | null;
  status: "running" | "finished" | "error";
  error: string | undefined;
}
```

可以把它理解为一个已经组装好的工具调用视图模型。

| 字段 | 前端用途 |
| --- | --- |
| `name` | 选择渲染哪个工具卡片 |
| `callId` / `id` | 作为 React key，并与 AI message 中的 tool call 对齐 |
| `namespace` | 标识工具调用来自哪个 graph 或 subgraph 作用域 |
| `input` / `args` | 展示工具参数，或传给专用卡片 |
| `output` | 工具完成后的结果，运行中或错误时为 `null` |
| `status` | 决定显示 loading、success 还是 error |
| `error` | 工具失败时展示错误信息 |

`input` 和 `args` 是同一类信息的两个别名。`args` 更贴近消息层 tool call 术语，`input` 更贴近前端组件 props 语义。

## 18.5 按消息过滤工具调用

一个聊天 thread 中会有很多 AI message，而每条 AI message 可能触发多个工具调用。因此，不能简单把所有 `toolCalls` 全部渲染在最后。官方推荐做法是：按 `callId` 与 message 的 `tool_calls` 数组匹配。

```tsx
function Message({
  message,
  toolCalls,
}: {
  message: AIMessage;
  toolCalls: AssembledToolCall[];
}) {
  const messageToolCalls = toolCalls.filter((tc) =>
    message.tool_calls?.find((t) => t.id === tc.callId)
  );

  return (
    <div>
      <p>{message.text}</p>
      {messageToolCalls.map((tc) => (
        <ToolCard key={tc.callId} toolCall={tc} />
      ))}
    </div>
  );
}
```

这一步解决的是上下文归属问题。用户看到某个工具卡片时，需要知道它是由哪条 AI message 触发的。如果所有工具卡片都集中显示，工具调用和模型文本之间的因果关系会变得模糊。

在支持 subgraph 或 deep agents 的系统中，还要结合 `namespace` 判断来源。否则主 Agent 与子 Agent 的工具调用可能混在一起，前端很难展示执行层级。

## 18.6 专用工具卡片：不要把 raw JSON 当 UI

官方页面强调，不要直接 dump raw JSON，而应为不同工具构建专门 UI。通用入口可以根据 `toolCall.name` 分发：

```tsx
function ToolCard({ toolCall }: { toolCall: AssembledToolCall }) {
  if (toolCall.status === "running") {
    return <LoadingCard name={toolCall.name} input={toolCall.input} />;
  }

  if (toolCall.status === "error") {
    return <ErrorCard name={toolCall.name} error={toolCall.error} />;
  }

  switch (toolCall.name) {
    case "get_weather":
      return <WeatherCard input={toolCall.input} output={toolCall.output} />;
    case "calculator":
      return <CalculatorCard input={toolCall.input} output={toolCall.output} />;
    case "web_search":
      return <SearchCard input={toolCall.input} output={toolCall.output} />;
    default:
      return <GenericToolCard toolCall={toolCall} />;
  }
}
```

这个模式的价值在于分层：

| 层次 | 职责 |
| --- | --- |
| `ToolCard` 分发层 | 处理状态和工具名称路由 |
| 专用卡片 | 用业务友好的方式展示特定工具结果 |
| fallback 卡片 | 处理未知或低频工具 |

例如 `get_weather` 工具可以渲染成地点、温度、天气状况；搜索工具可以渲染成结果列表；数据库查询可以渲染成表格摘要；文件搜索可以渲染成路径列表。用户不应该被迫理解工具返回的原始 JSON 结构。

## 18.7 Loading 与 Error：三态必须完整

每个工具卡片至少要处理三种状态：

| 状态 | UI 应该表达 |
| --- | --- |
| `running` | 工具正在执行，显示工具名称和参数摘要 |
| `finished` | 工具成功完成，展示结果摘要或专用视图 |
| `error` | 工具失败，展示错误说明和可能的下一步 |

官方页面特别提醒：不要让用户看到空白卡片。即使工具还没返回，也应该显示 loading 状态。

```tsx
function LoadingCard({ name, input }: { name: string; input: unknown }) {
  return (
    <div className="tool-card loading">
      <span>Running {name}...</span>
      <pre>{JSON.stringify(input, null, 2)}</pre>
    </div>
  );
}

function ErrorCard({ name, error }: { name: string; error?: unknown }) {
  return (
    <div className="tool-card error">
      <strong>Error in {name}</strong>
      <p>{String(error ?? "Tool execution failed")}</p>
    </div>
  );
}
```

加载态里展示工具名称和参数摘要很重要。用户等待时最需要知道的不是 spinner 本身，而是 Agent 正在尝试做什么。

错误态也不应只显示“失败”。至少要展示工具名、错误摘要，并在业务允许时给出可重试或重新输入的路径。对敏感工具，还要避免把完整错误堆栈暴露给终端用户。

## 18.8 类型安全：ToolCallFromTool 的价值

如果工具使用结构化 schema 定义，前端可以用 `ToolCallFromTool` 从工具定义中推断输入输出类型。

```ts
import { tool } from "@langchain/core/tools";
import { z } from "zod";

const getWeather = tool(async ({ location }) => {
  // ...
}, {
  name: "get_weather",
  description: "Get the current weather for a location",
  schema: z.object({
    location: z.string().describe("City name"),
  }),
});

type WeatherToolCall = ToolCallFromTool<typeof getWeather>;
// WeatherToolCall.input and WeatherToolCall.args are now { location: string }
```

类型安全的意义不是写起来更优雅，而是让工具 schema 变化能及时暴露到 UI。如果 `get_weather` 的参数从 `{ location: string }` 变成 `{ city: string; unit: string }`，专用卡片应该在编译期提醒开发者更新。

不过，工具输出在前端仍然要谨慎处理。官方页面提醒，tool outputs 在 narrowing 之前是 `unknown`。不要假设外部工具永远返回预期结构；前端应在具体卡片中做类型收窄或运行时校验。

## 18.9 Inline Streaming：文本与工具卡片交错出现

Tool calling 的体验不是“先等模型说完，再显示工具”。在 streaming 中，工具调用可能与模型文本交错出现。

用户通常会看到这样的过程：

1. AI 文本开始流式输出，例如“我先查询一下天气”。
2. Agent 发出 tool call，前端立刻出现 loading card。
3. 工具完成后，同一张卡片更新为结果或错误。
4. 模型继续基于工具结果生成后续文本。

这意味着前端组件要支持 in-place update。不要在工具完成时新增第二张“结果卡片”，而应通过同一个 `callId` 更新原来的卡片状态。这样用户看到的是一个连续生命周期，而不是割裂事件。

在布局上，工具卡片应嵌在相关 AI message 下方或相邻位置。它既不能完全隐藏，也不能喧宾夺主。工具卡片是“Agent 行动证据”，不是最终回答本身。

## 18.10 并发工具调用：允许部分完成

Agent 可以同时调用多个工具。此时 `toolCalls` 数组中可能同时存在多个 `status: "running"` 的条目，并且它们会独立完成。

```tsx
function ToolCallList({ toolCalls }: { toolCalls: AssembledToolCall[] }) {
  const pending = toolCalls.filter((tc) => tc.status === "running");
  const completed = toolCalls.filter((tc) => tc.status === "finished");

  return (
    <div className="space-y-2">
      {completed.map((tc) => (
        <ToolCard key={tc.callId} toolCall={tc} />
      ))}
      {pending.map((tc) => (
        <LoadingCard key={tc.callId} name={tc.name} input={tc.input} />
      ))}
    </div>
  );
}
```

并发场景下，前端不能假设工具结果按发起顺序返回。更稳妥的做法是以 `callId` 为稳定 key，以 `status` 驱动 UI。

还要注意“部分完成”的表达。三个工具里两个完成、一个失败时，不应该把整组工具调用显示成失败；每个工具都应独立呈现状态。最终 Agent 是否失败，应由上层运行状态或模型后续回复决定。

## 18.11 Tool UI 的信息密度

官方最佳实践建议保持卡片紧凑。原因是工具卡片通常嵌在聊天消息流里，如果每次工具调用都占据半屏，用户会很快失去对话节奏。

可以采用分层展示：

| 层级 | 展示内容 |
| --- | --- |
| 默认视图 | 工具名、关键参数、状态、结果摘要 |
| 展开视图 | 完整参数、完整输出、耗时、调用 ID |
| Debug 模式 | raw JSON、namespace、错误详情、trace 链接 |

这种分层让普通用户看到必要信息，让开发者或高级用户仍然可以检查细节。

对于不同工具，默认摘要应该不同：

| 工具类型 | 默认摘要 |
| --- | --- |
| 搜索 | query、命中数量、前几个结果标题 |
| 天气 | 地点、温度、天气状况 |
| 计算器 | 表达式与结果 |
| 数据库查询 | 查询对象、行数、关键字段 |
| 文件搜索 | 搜索模式、匹配文件数、代表路径 |
| 外部 API | endpoint 语义、状态码、业务结果 |

工具卡片的设计目标是解释 Agent 行为，而不是暴露系统内部。

## 18.12 安全与隐私边界

Tool calling UI 会展示工具参数和结果，因此比普通文本回复更容易暴露敏感信息。

需要重点处理几类风险：

| 风险 | 处理建议 |
| --- | --- |
| 参数含敏感数据 | 默认摘要中隐藏 token、密钥、邮箱、手机号、地址等 |
| 结果含内部字段 | 专用卡片只展示用户需要的信息 |
| 错误含堆栈或 SQL | 生产环境显示安全摘要，详情进入日志 |
| 工具名暴露内部系统 | 对用户显示友好名称，保留内部 name 用于调试 |
| raw JSON 过度暴露 | 放到可折叠 debug 区，并受权限控制 |

这与前面 Middleware 章节的 PII 和 Human-in-the-loop 有直接关系。后端可以做检测、阻断、redaction；前端仍然要避免把敏感字段无差别渲染出来。

## 18.13 与其他前端 Pattern 的关系

Tool calling UI 与前后章节有清晰边界：

| Pattern | 关系 |
| --- | --- |
| Markdown messages | 模型文本用 Markdown 渲染，工具状态用卡片渲染 |
| Headless tools | 工具由前端执行时，仍需要 tool call 生命周期展示 |
| Human-in-the-loop | 高风险工具调用前可能进入 interrupt UI |
| Reasoning tokens | reasoning 解释“为什么这么做”，tool card 展示“实际做了什么” |
| Structured output | 工具结果可以进入结构化 state，再由业务组件渲染 |
| Join & rejoin streams | 长工具调用中断后，前端需要重新接回同一 `callId` 状态 |
| Time travel | 回到 checkpoint 后，工具调用历史也应能对应历史状态 |

最重要的分界是：工具卡片不是最终答案，也不是 debug 日志。它是 Agent 行动过程的可视化。

## 18.14 实现检查表

构建 Tool calling UI 时，可以按以下清单检查：

| 检查项 | 要求 |
| --- | --- |
| `useStream` 已接入 | 能读取 `stream.messages` 和 `stream.toolCalls` |
| 按消息过滤 | 使用 `message.tool_calls[].id` 匹配 `toolCall.callId` |
| 三态完整 | `running`、`finished`、`error` 都有 UI |
| 稳定 key | 使用 `callId`，避免状态更新时卡片重建 |
| 专用卡片 | 高频工具有专门 UI，不直接 dump JSON |
| fallback | 未知工具有通用折叠卡片 |
| 类型收窄 | `unknown` output 在卡片内校验后再使用 |
| 并发支持 | 多个 running 工具独立更新 |
| 紧凑布局 | 卡片适合嵌入聊天流 |
| 安全处理 | 参数、结果、错误信息经过脱敏或限制 |

如果这些条件都满足，前端就能把 Agent 的工具行为从“黑盒等待”变成“可观察执行”。

## 本章小结

Tool calling UI 是 Agent 前端的核心能力之一。它把后端的 tool call、ToolMessage 和执行状态，整理成用户能理解的状态卡片。`useStream` 提供统一的 `toolCalls` 数组，`AssembledToolCall` 描述每次工具调用的名称、参数、输出、状态和错误，前端则负责按消息归属过滤并渲染。

本章最重要的工程结论是：工具调用应该作为状态化 UI 渲染，而不是 raw JSON 或普通文本。每个工具调用都有生命周期，有输入、有输出、有错误、有归属消息，也可能与其他工具并发执行。只有把这些语义保留下来，Agent 前端才真正能让用户理解系统正在做什么。

## 参考资料

- LangChain Docs: Tool calling, https://docs.langchain.com/oss/python/langchain/frontend/tool-calling
- LangChain Docs: Frontend overview, https://docs.langchain.com/oss/python/langchain/frontend/overview
- LangChain Docs: Markdown messages, https://docs.langchain.com/oss/python/langchain/frontend/markdown-messages
- LangChain Docs: Tools, https://docs.langchain.com/oss/python/langchain/tools
- LangChain Docs: Messages, https://docs.langchain.com/oss/python/langchain/messages
- LangChain Docs: Streaming, https://docs.langchain.com/oss/python/langchain/streaming
- LangChain Docs: Human-in-the-loop, https://docs.langchain.com/oss/python/langchain/human-in-the-loop
- LangChain Docs: Middleware overview, https://docs.langchain.com/oss/python/langchain/middleware/overview
