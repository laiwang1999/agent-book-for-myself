# 第 32 章 OpenUI Integration：用 openui-lang 生成交互式报告与仪表盘

## 导读

这一章对应 LangChain 官方文档中的 OpenUI integration 页面。前面几章已经讲过 CopilotKit、AI Elements 和 assistant-ui：它们分别偏完整 copilot runtime、源码组件库和 headless chat runtime。OpenUI 的定位不同，它不是为了把聊天消息排得更好看，而是让 Agent 直接生成完整的交互式 dashboard、report 和 data explorer。

OpenUI 使用一种声明式格式 `openui-lang`。模型不是返回 Markdown，也不是返回 JSON spec，而是返回一段程序式组件声明，例如 `root = Stack([header, kpis, chart])`。前端把这段文本交给 OpenUI 的 `Renderer`，由 `openuiLibrary` 解析并渲染成 React UI。它适合数据密集输出：市场报告、经营分析、指标仪表盘、表格、图表和后续探索按钮。

本章的关键是理解：OpenUI 的核心不是“生成一段 UI 文本”，而是用 system prompt 教模型写合法 `openui-lang`，再用 Renderer 将其稳定、渐进地渲染。

## 32.1 本章要解决的问题

有些 Agent 输出天然不是一段聊天回复，而是一整页报告：

- 包含执行摘要、多个 KPI 卡片、趋势图和明细表。
- 用户需要筛选、对比、继续追问，而不是只读一段文字。
- 输出结构会随问题变化，但仍应使用固定组件库。
- 模型既做数据分析，也决定报告布局。

这种场景用 Markdown 会显得松散，用固定 Structured Output 又不够灵活，用通用 Generative UI 则需要自己维护 component catalog 和 renderer。OpenUI 提供了一套现成的组件库和 DSL，让模型直接写 report-style UI。

## 32.2 工作机制：System Prompt、openui-lang、Renderer

官方页面把 OpenUI 流程分成四步：

1. 调用 `openuiLibrary.prompt()` 生成完整 system prompt。
2. 新 thread 的第一条消息中注入这个 system prompt。
3. 模型返回 raw `openui-lang`，而不是 prose、Markdown 或 code fence。
4. 前端把 AI message 的文本交给 `Renderer`，由 OpenUI 组件库渲染。

```mermaid
flowchart LR
    P["openuiLibrary.prompt()"] --> S["System message"]
    U["User request"] --> LC["useStream submit"]
    S --> LC
    LC --> A["LangGraph Agent"]
    A --> O["openui-lang response"]
    O --> R["OpenUI Renderer"]
    R --> UI["Dashboard / Report UI"]
```

这里的 system prompt 很重要。OpenUI 不是靠模型“自然知道”组件签名，而是通过 `openuiLibrary.prompt()` 生成完整 reference，包括组件签名、语法规则、streaming 提示和示例。

## 32.3 安装与样式导入

官方安装命令：

```bash
npm install @langchain/react @openuidev/react-ui @openuidev/react-headless @openuidev/react-lang
```

OpenUI 要求 React 19+，并依赖 Zustand。前端是 React-only；后端 LangGraph Agent 可以用 TypeScript 或 Python 编写。

还需要导入 OpenUI bundled styles：

```css
@import "@openuidev/react-ui/components.css";
@import "@openuidev/react-ui/styles/index.css";
```

这说明 OpenUI 比 AI Elements 更偏整套 report component library。它不只是给几个聊天组件，而是提供一组可渲染报告和 dashboard 的 UI primitives。

## 32.4 生成 System Prompt：只在模块加载时做一次

官方示例使用 `openuiLibrary.prompt()`：

```ts
import {
  openuiLibrary,
  openuiPromptOptions,
} from "@openuidev/react-ui/genui-lib";

const SYSTEM_PROMPT = openuiLibrary.prompt({
  ...openuiPromptOptions,
  preamble:
    "You are a report generator. When asked for a report, produce a detailed, " +
    "data-rich report using openui-lang: executive summary, KPI cards, charts, " +
    "tables, and multiple sections. Your ENTIRE response must be raw openui-lang " +
    "-- no code fences, no markdown, no prose.",
});
```

这个 prompt 可能有几 KB，因此应在模块加载时生成一次，不要放进 React component render 中反复计算。

`preamble` 用来覆盖默认 persona。`additionalRules` 可以注入任务约束，例如强制每份报告最后生成 follow-up buttons：

```ts
const SYSTEM_PROMPT = openuiLibrary.prompt({
  ...openuiPromptOptions,
  preamble: "You are a report generator...",
  additionalRules: [
    ...(openuiPromptOptions.additionalRules ?? []),
    "Always end the report with 3-4 follow-up query buttons using " +
      "Button({ type: 'continue_conversation' }, 'secondary') inside a " +
      "Card([CardHeader('Explore Further'), Buttons([...])], 'sunk').",
  ],
});
```

## 32.5 通过 useStream 注入 System Prompt

OpenUI 的 system prompt 只应注入新 thread 的第一条消息。官方示例用 `stream.messages.length === 0` 判断：

```tsx
import { useCallback } from "react";
import { useStream } from "@langchain/react";

export function App() {
  const stream = useStream({
    apiUrl: import.meta.env.VITE_LANGGRAPH_API_URL ?? "/api/langgraph",
    assistantId: "openui",
  });

  const handleSubmit = useCallback(
    (text: string) => {
      const isNewThread = stream.messages.length === 0;

      stream.submit({
        messages: [
          ...(isNewThread
            ? [{ type: "system", content: SYSTEM_PROMPT }]
            : []),
          { type: "human", content: text },
        ],
      });
    },
    [stream],
  );
}
```

不要每轮都重复注入 system prompt。LangGraph thread 会持久化历史；重复注入会膨胀上下文，也可能让模型误解任务边界。

## 32.6 Renderer：把 AI 文本当作 openui-lang 渲染

OpenUI 不从 `tool_calls[].args` 取 JSON spec，而是直接读取 AI message 的 text：

```tsx
import { Renderer } from "@openuidev/react-lang";
import { openuiLibrary } from "@openuidev/react-ui/genui-lib";
import { AIMessage } from "langchain";

function MessageList({ messages, isLoading }) {
  const lastAiIdx = messages.reduce(
    (acc, msg, i) => (AIMessage.isInstance(msg) ? i : acc),
    -1,
  );

  return messages.map((msg, i) => {
    if (AIMessage.isInstance(msg)) {
      return (
        <Renderer
          key={msg.id ?? i}
          response={msg.text}
          library={openuiLibrary}
          isStreaming={isLoading && i === lastAiIdx}
        />
      );
    }

    return <HumanMessageBubble key={msg.id ?? i} message={msg} />;
  });
}
```

`isStreaming={true}` 会让 Renderer 在 active stream 中更好地处理尚未定义的引用。这里仍然建议用 `AIMessage.isInstance` 做类型收窄，而不是只检查字符串 role。

## 32.7 openui-lang：程序式组件声明

OpenUI 的输出是 program，而不是 JSON。每条 statement 都是 assignment，`root` 是入口：

```text
root = Stack([header, execSummary, kpis, marketSection])

header = CardHeader("State of AI in 2025", "Comprehensive Analysis")
execSummary = MarkDownRenderer("## Executive Summary\n\nThe AI market reached...")
kpi1 = Card([CardHeader("$826B", "Global Market"), TextContent("42% YoY", "small")], "sunk")
kpi2 = Card([CardHeader("78%", "Adoption"), TextContent("Fortune 500", "small")], "sunk")
kpis = Stack([kpi1, kpi2], "row", "m", "stretch", "start", true)
col1 = Col("Segment", "string")
col2 = Col("Revenue ($B)", "number")
tbl = Table([col1, col2], [["Generative AI", 286], ["ML Infra", 198]])
s1 = Series("Revenue", [286, 198, 147])
ch1 = BarChart(["Gen AI", "ML Infra", "Vision"], [s1])
marketSection = Card([CardHeader("Market Breakdown"), tbl, ch1])
```

官方推荐 hoisting：先写 `root = Stack([...])`，再逐步定义 header、KPI、chart 等变量。这样 UI shell 可以立即出现，后续 sections 在 streaming 中逐步填充。

这和第 27 章 Generative UI 的 JSON tree 不同：

| 维度 | Generative UI JSON spec | OpenUI openui-lang |
| --- | --- | --- |
| 输出格式 | `root` + `elements` JSON | assignment program |
| 渲染器 | json-render `Renderer` | OpenUI `Renderer` |
| 适合场景 | 自定义组件 catalog | 现成 report/dashboard library |
| Streaming 关键 | 过滤完整 elements | 稳定完整 statements |

## 32.8 渐进渲染：不要每个 token 都重新 parse

官方页面特别强调：如果直接把 `useStream` 的每个 token 都传给 `Renderer`，会导致每次响应产生大量无效 re-parse；图表组件还可能因为数据没到齐而崩溃。

文档给出几类稳定化工具：

| 问题 | 解决方式 |
| --- | --- |
| 不完整字符串 | `truncateAtOpenString` / `closeOrTruncateOpenString` |
| token 抖动 | `useStableText` 只在完整 statement 到达时更新 |
| chart 数据未定义 | `chartDataRefsResolved` 检查 Series 和 label arrays |
| 尚未生成 root | `buildProgressiveRoot` 合成 `root = Stack([...])` |
| snake_case 变量 | `sanitizeIdentifiers` 转成 camelCase |

工程含义是：OpenUI streaming 的单位不应该是 token，而应该是 statement。只有当模型输出了完整的 `name = ComponentCall(...)`，Renderer 才值得重新解析。

## 32.9 稳定化管线：从 raw text 到 Renderer

官方示例中的处理流程可以整理为：

```mermaid
flowchart LR
    A["AI msg.text"] --> B["stripCodeFence"]
    B --> C["sanitizeIdentifiers"]
    C --> D["useStableText"]
    D --> E["buildProgressiveRoot"]
    E --> F["Renderer"]
```

每一步都有边界：

| 步骤 | 作用 |
| --- | --- |
| `stripCodeFence` | 去掉模型偶尔输出的 markdown code fence |
| `sanitizeIdentifiers` | 将 snake_case 变量改为 parser 接受的 camelCase |
| `truncateAtOpenString` | 避免未闭合字符串吞掉后续合成 root |
| `closeOrTruncateOpenString` | 对 `TextContent` 支持 token 级展示 |
| `countCompleteStatements` | 统计完整 assignment |
| `chartDataRefsResolved` | 避免 chart 在数据未定义时渲染 |
| `buildProgressiveRoot` | 模型没写 root 时也能渐进渲染 |

这些工具看起来繁琐，但它们解决的是生成式 UI streaming 的真实问题：模型输出的是逐 token 文本，而 Renderer 需要相对完整的 DSL 程序。

## 32.10 Follow-up Queries：按钮触发下一轮对话

OpenUI 的 `Button` 支持 `continue_conversation` action type。用户点击后，`Renderer` 会触发 `onAction`，前端把按钮的人类可读消息作为下一条用户输入提交。

```tsx
function AIMessageView({ raw, isStreaming, onSubmit }) {
  const stable = useStableText(raw, isStreaming);
  const processed = useMemo(() => buildProgressiveRoot(stable), [stable]);

  const handleAction = useCallback(
    (event: ActionEvent) => {
      if (event.type === BuiltinActionType.ContinueConversation) {
        onSubmit(event.humanFriendlyMessage);
      }
    },
    [onSubmit],
  );

  if (!processed) return null;

  return (
    <Renderer
      response={processed}
      library={openuiLibrary}
      isStreaming={isStreaming}
      onAction={handleAction}
    />
  );
}
```

OpenUI 报告可以在末尾生成类似：

```text
followUp1 = Button("Compare AI leaders 2024 vs 2025", { type: "continue_conversation" }, "secondary")
followUp2 = Button("Global AI investment breakdown", { type: "continue_conversation" }, "secondary")
followUpBtns = Buttons([followUp1, followUp2], "row")
followUpCard = Card([CardHeader("Explore Further"), followUpBtns], "sunk")
root = Stack([..., followUpCard])
```

这让报告不只是结果页，也成为探索入口。按钮和手动输入走同一个 `onSubmit` 代码路径，后续对话仍由 LangGraph thread 管理。

## 32.11 与其它 Integration 的区别

OpenUI 和前三个 integration 的区别非常清晰：

| Integration | 主要用途 | LangGraph 连接方式 |
| --- | --- | --- |
| AI Elements | 聊天组件库 | 直接消费 `useStream` messages |
| assistant-ui | Headless chat runtime | `useExternalStoreRuntime` adapter |
| CopilotKit | 完整 Copilot runtime | custom endpoint + AG-UI bridge |
| OpenUI | 报告、dashboard、data explorer | `useStream` + system prompt + OpenUI Renderer |

OpenUI 仍然可以用 `useStream`，但它渲染的不是普通 chat bubble，而是一整页由 AI 生成的 report UI。它更适合 output surface，而不是 chat shell。

## 32.12 Best Practices：官方建议的工程化解释

官方最佳实践可以整理为：

| 实践 | 工程含义 |
| --- | --- |
| 模块加载时生成 system prompt | prompt 很大，不要在 React render 中计算 |
| 只在 fresh thread 注入 system prompt | 避免重复占用上下文 |
| 使用 hoisting order | 先输出 root，让 UI shell 尽早出现 |
| 按完整 statement 更新 Renderer | 避免每 token 重新 parse |
| 渲染 chart 前校验数据引用 | 防止 chart 在 null data 下崩溃 |
| 保持 camelCase 变量名 | parser 不接受 snake_case |

还可以补充：

| 补充实践 | 原因 |
| --- | --- |
| 强制 raw openui-lang | 禁止 code fences、Markdown、prose |
| 给 Renderer 加 fallback | parse 失败时显示错误和原始输出摘要 |
| 限制报告长度 | 大型 report 会膨胀上下文和前端渲染成本 |
| 对 follow-up action 做权限控制 | 按钮仍会触发新用户消息 |
| 用真实 streaming 测试 | 静态完整字符串不能暴露渐进渲染问题 |

## 32.13 实现检查表

构建 OpenUI + LangChain 前端时，可以按以下清单检查：

| 检查项 | 要求 |
| --- | --- |
| 安装 OpenUI 包 | `@openuidev/react-ui`、`react-headless`、`react-lang` |
| 导入 OpenUI styles | `components.css` 和 `styles/index.css` |
| 生成 `SYSTEM_PROMPT` | 使用 `openuiLibrary.prompt()`，模块级生成 |
| 新 thread 注入 system prompt | `stream.messages.length === 0` 时加入 system message |
| 模型输出 raw openui-lang | 不要 code fence、Markdown 或普通 prose |
| AI 消息交给 `Renderer` | `response={msg.text}`，`library={openuiLibrary}` |
| 只标记最后 AI message streaming | `isStreaming={isLoading && i === lastAiIdx}` |
| 稳定化 streaming 文本 | 使用 statement-level gating |
| 图表渲染前检查数据引用 | 防止未定义 Series/labels |
| follow-up buttons 接 `onAction` | `continue_conversation` 走同一 submit 路径 |
| parse 失败有 fallback | 不让报告区空白或崩溃 |

这份清单能避免把 OpenUI 当作普通 Markdown renderer 使用。它真正需要的是 prompt、DSL、Renderer 和 streaming 稳定化的完整配合。

## 本章小结

OpenUI integration 让 LangChain Agent 直接生成完整交互式报告和仪表盘。前端通过 `openuiLibrary.prompt()` 生成 system prompt，只在新 thread 第一条消息中注入；模型返回 raw `openui-lang` program；前端把 AI message text 交给 OpenUI `Renderer` 渲染。为了支持 streaming，需要按完整 statement 更新、处理未闭合字符串、校验图表数据引用，并在必要时合成 progressive root。

本章最重要的工程结论是：OpenUI 是 report/dashboard integration，不是普通聊天组件。它适合数据密集、结构丰富、需要图表和 follow-up 探索的输出界面。要让它稳定工作，必须把 prompt 注入、openui-lang 约束、Renderer、渐进渲染工具和 action handling 作为一条完整链路设计。

## 参考资料

- LangChain Docs: OpenUI integration, https://docs.langchain.com/oss/python/langchain/frontend/integrations/openui
- OpenUI, https://github.com/openuidev/openui
- LangChain Docs: Frontend integrations overview, https://docs.langchain.com/oss/python/langchain/frontend/integrations/overview
- LangChain Docs: Generative UI, https://docs.langchain.com/oss/python/langchain/frontend/generative-ui
- LangChain Docs: Structured output, https://docs.langchain.com/oss/python/langchain/frontend/structured-output
- LangChain Docs: Message queues, https://docs.langchain.com/oss/python/langchain/frontend/message-queues
- LangChain Docs: useStream reference, https://reference.langchain.com
