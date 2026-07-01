# 第 17 章 Markdown Messages：把流式 LLM 文本渲染成可靠的富文本

## 导读

这一章对应 LangChain 官方文档中的 Markdown messages 页面。上一章从整体上解释了 LangChain frontend SDK：前端不只是显示聊天气泡，而是 Agent 运行控制台。本章进入第一个具体前端 pattern：如何把 LLM 持续输出的 Markdown 文本渲染成稳定、安全、可读的界面。

这个问题看似基础，却非常关键。LLM 天然会生成 Markdown：标题、列表、代码块、表格、引用、行内代码、链接、任务列表。如果前端把这些内容当纯文本显示，就会浪费模型已经提供的结构；如果直接把解析后的 HTML 插入 DOM，又可能引入 XSS 风险；如果在每个 token 到达时粗暴重渲染，长文本可能造成滚动卡顿和布局抖动。

因此，本章的核心不是“选一个 Markdown 库”，而是理解完整渲染链路：stream 接收文本、解析 Markdown、渲染 DOM、处理安全、优化流式更新，并为聊天场景做合适的排版。

## 17.1 本章要解决的问题

Agent 前端中的 Markdown 渲染要同时满足五个目标：

| 目标 | 说明 |
| --- | --- |
| 实时 | 模型 token 到达时，UI 能逐步显示内容 |
| 结构化 | 标题、列表、代码块、表格等语义应被正确呈现 |
| 安全 | LLM 输出不能被当作可信 HTML 执行 |
| 稳定 | 流式更新过程中不应频繁闪烁、跳动或破坏滚动体验 |
| 适配聊天 | 样式应适合气泡或消息区，而不是整篇技术文章布局 |

这五个目标经常互相拉扯。比如，越实时就越频繁解析；越接近 HTML 能力就越需要安全处理；越完整支持表格和代码块，就越容易遇到移动端溢出。好的 Markdown messages 实现，需要把这些问题放在一个 pipeline 中解决。

## 17.2 Markdown 渲染的三步 Pipeline

官方页面把渲染过程拆成三步：Receive、Parse、Render。

```mermaid
flowchart LR
    A["Agent stream"] --> B["Receive: useStream 累积 msg.text"]
    B --> C["Parse: Markdown parser 转为 HTML 或组件树"]
    C --> D["Render: DOM / React elements"]
```

第一步是接收。`useStream` 会把 streamed text 累积到每条 AI message 的 `msg.text` 上。随着 token 到达，`msg.text` 反应式更新。

第二步是解析。Markdown parser 会把原始文本转换成 HTML，或者在 React 中转换成 React element tree。解析会在每次更新时发生。官方文档指出，对于聊天长度的内容，这通常足够快；例如 5 KB 消息的解析通常在毫秒级。

第三步是渲染。React 通过 virtual DOM diffing 更新界面；Vue、Svelte、Angular 通常把 sanitized HTML 注入到 DOM 中。

这个 pipeline 带来一个工程结论：Markdown 渲染不是一次性操作，而是 streaming state 的派生视图。只要 `msg.text` 变化，视图就要重新生成。因此，渲染组件必须接受“不完整 Markdown”的现实，例如代码块还没闭合、表格还没结束、列表还在继续。

## 17.3 useStream：前端从 Agent 接收消息

Markdown messages pattern 使用普通聊天 Agent，不需要后端做特殊配置。前端通过 `useStream` 连接 Agent URL 和 assistant ID。

```ts
import { useStream } from "@langchain/react";
import { AIMessage, HumanMessage } from "langchain";

const AGENT_URL = "http://localhost:2024";

export function Chat() {
  const stream = useStream<typeof myAgent>({
    apiUrl: AGENT_URL,
    assistantId: "simple_agent",
  });

  return (
    <div>
      {stream.messages.map((msg) => {
        if (AIMessage.isInstance(msg)) {
          return <Markdown key={msg.id}>{msg.text}</Markdown>;
        }
        if (HumanMessage.isInstance(msg)) {
          return <p key={msg.id}>{msg.text}</p>;
        }
      })}
    </div>
  );
}
```

这里有几个细节值得注意。

首先，AI message 和 human message 的渲染方式不同。用户消息通常不需要 Markdown 解析，直接作为文本显示更安全、更符合预期；AI 消息则更适合 Markdown 渲染。

其次，示例使用 `useStream<typeof myAgent>` 做类型安全的 stream state。这样前端可以从后端 Agent 类型推断消息结构，减少手写 JSON 契约带来的错误。

第三，`assistantId` 对应后端 graph 的名称。它不是随便起的字符串，而是前端连接后端可运行 Agent 的标识。

## 17.4 不同框架的 Markdown 库选择

官方页面给出了各前端框架的推荐组合：

| 框架 | 推荐库 | 输出形式 | 选择理由 |
| --- | --- | --- | --- |
| React | `react-markdown` + `remark-gfm` | React elements | 组件化渲染，使用 virtual DOM diffing，不需要 `dangerouslySetInnerHTML` |
| Vue | `marked` + `dompurify` | Sanitized HTML via `v-html` | 轻量、快速、支持 GFM |
| Svelte | `marked` + `dompurify` | Sanitized HTML via `{@html}` | 与 Vue 类似，API 简洁 |
| Angular | `marked` + `dompurify` | Sanitized HTML via `[innerHTML]` | 使用 sanitized HTML 注入 |

React 的特殊点在于，`react-markdown` 会把 Markdown 转换成 React element tree，而不是先生成 HTML 字符串再注入 DOM。因此它通常不需要 `dompurify`，也不涉及 `dangerouslySetInnerHTML`。

Vue、Svelte、Angular 的常见实现会把 Markdown 解析成 HTML 字符串，再通过框架提供的 HTML 注入机制渲染。这时就必须先做 sanitization。不要因为内容来自模型，就把它当作可信内容。

## 17.5 React 组件：用 react-markdown 渲染 AI 消息

React 中的最小 Markdown 组件如下：

```tsx
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

export function Markdown({ children }: { children: string }) {
  return (
    <div className="markdown-content">
      <ReactMarkdown remarkPlugins={[remarkGfm]}>
        {children}
      </ReactMarkdown>
    </div>
  );
}
```

`remark-gfm` 用来支持 GitHub Flavored Markdown，包括表格、删除线、任务列表和自动链接。这些格式很常见，因为 LLM 经常用表格做比较，用任务列表表达步骤，用代码块展示命令或 JSON。

在真实项目里，这个组件还应该处理三件事：

| 问题 | 建议 |
| --- | --- |
| 空内容 | `children` 为空时不要渲染空容器，或显示轻量 loading state |
| 代码块过宽 | 给 `pre` 和 `code` 设置 overflow，避免撑破消息区 |
| 表格过宽 | 给表格外层加水平滚动容器，尤其是移动端 |

React 版本的主要优势是安全边界更清晰。只要不启用 raw HTML 插件，Markdown 内容会作为 React 元素渲染，而不是直接执行 HTML。

## 17.6 HTML Sanitization：LLM 输出不能直接进 DOM

对于 Vue、Svelte、Angular 这类使用 HTML 注入的方案，官方文档明确要求使用 `dompurify` 清洗输出。

```ts
import DOMPurify from "dompurify";

const safeHtml = DOMPurify.sanitize(rawHtml);
```

原因很简单：LLM response 是任意文本。它可能包含 HTML、事件处理属性、`javascript:` URL 或其它危险片段。Markdown parser 可能把这些片段转换成浏览器会解释的 HTML。如果未经清洗就通过 `v-html`、`{@html}` 或 `[innerHTML]` 注入，就可能产生 XSS。

`DOMPurify` 会移除危险元素和属性，例如：

| 风险类型 | 示例 |
| --- | --- |
| 脚本标签 | `<script>` |
| 事件属性 | `onclick` |
| 危险 URL | `javascript:` |
| 其它 XSS 向量 | 恶意 HTML 结构或属性 |

这里的原则要更严格一些：不是“如果用户不可信才 sanitize”，而是“只要是 LLM 输出再转 HTML，就 sanitize”。模型输出并不具备可信边界，它可能复述用户输入，也可能生成可执行标记。

## 17.7 Streaming 场景下的性能判断

`useStream` 会随着 token 到达更新 `msg.text`，Markdown 组件会随之重新解析。官方页面给出的判断是：对于典型聊天消息，完整重解析通常足够快。

可以把性能策略分成三档：

| 消息长度 | 推荐策略 |
| --- | --- |
| 普通聊天消息 | 每次更新完整重解析，简单可靠 |
| 较长回复 | 观察是否出现滚动卡顿或掉帧，再考虑节流 |
| 超长回复，例如超过 50 KB | 使用 `requestAnimationFrame` 批处理，必要时考虑增量解析 |

这里不要过早优化。增量 Markdown 解析很复杂，因为 Markdown 语义可能跨行、跨块甚至跨未闭合代码块。相比之下，重新解析完整消息虽然看起来粗糙，但对多数聊天长度内容足够稳定。

如果确实出现问题，优先考虑用 `requestAnimationFrame` 把多次 token 更新合并到浏览器一帧内，而不是立即实现复杂的增量 parser。

## 17.8 流式 Markdown 的不完整状态

官方文档没有展开这一点，但它是实现 Markdown messages 时必须考虑的工程现实：streaming 过程中的 Markdown 经常是“不完整”的。

例如：

```markdown
```python
def hello():
```

在模型还没输出结束前，代码块可能没有闭合；表格可能只有表头没有分隔线；列表可能只输出了第一层缩进；链接可能刚出现左括号还没有右括号。

因此，Markdown 组件要接受中间态，而不是假设每次输入都是完整文档。好的 parser 通常能容忍这些情况，但样式层也要避免因为结构变化导致严重跳动。

工程上可以采用几条策略：

- 消息容器保持稳定宽度，不随内容突变。
- 代码块和表格使用 `overflow-x: auto`。
- 不要在流式过程中频繁重置滚动位置。
- 对正在生成的最后一条消息，可以使用轻量 pending 状态提示。
- 对长代码块，可以等完整结束后再做高成本语法高亮。

这些策略让用户感到“内容正在自然生长”，而不是页面不断重排。

## 17.9 聊天上下文中的样式原则

官方最佳实践提醒：Markdown 样式应适合聊天场景，而不是全宽文章排版。这一点很容易被忽略。

一套用于文档站的 Markdown 样式通常有较大的标题、宽表格、宽代码块、长段落和文章级间距。如果直接套到聊天气泡里，会显得松散、撑破布局，甚至让一条消息占用过多屏幕。

聊天场景中的 Markdown 样式应更克制：

| 元素 | 聊天中的建议 |
| --- | --- |
| 标题 | 降低字号层级，避免像文章标题一样巨大 |
| 段落 | 使用紧凑 margin，避免气泡内空洞 |
| 列表 | 保持缩进清晰，但不要过深 |
| 代码块 | 固定最大宽度，允许横向滚动 |
| 表格 | 外层滚动，表头清晰，移动端可读 |
| 引用 | 轻量边框或背景，不要占用过多空间 |
| 链接 | 明显可点击，但避免破坏文本节奏 |

Markdown messages 的目标不是把聊天消息变成一篇文章，而是在保留结构的同时保持对话节奏。

## 17.10 Best Practices：从官方建议到工程检查表

官方页面列出的最佳实践可以整理成一份检查表：

| 检查项 | 说明 |
| --- | --- |
| Always sanitize | 使用 raw HTML 注入时必须先通过 `dompurify` |
| Enable GFM | 开启 GitHub Flavored Markdown，支持表格、任务列表、自动链接等 |
| Handle empty content | 空字符串不要触发无意义渲染 |
| Use `breaks: true` | 将单换行转为 `<br>`，更符合 LLM 输出习惯 |
| Style for chat context | 样式紧凑，适合消息气泡和聊天列表 |
| Test rich content | 用标题、嵌套列表、长代码、宽表格、引用测试布局 |

这里还可以补充几项生产检查：

| 补充检查 | 为什么重要 |
| --- | --- |
| 测试未闭合代码块 | 流式输出常见中间态 |
| 测试恶意 HTML | 验证 sanitization 是否真正生效 |
| 测试移动端宽表格 | 防止横向撑破页面 |
| 测试长链接和长代码行 | 防止消息气泡溢出 |
| 测试滚动行为 | 防止每个 token 到达都把用户强行拉到底部 |

这些检查比“看起来能渲染 Markdown”更接近生产要求。

## 17.11 与 Agent 前端体系的关系

Markdown messages 是 LangChain frontend patterns 中最基础的一环，但它并不等于完整 Agent UI。

| 相邻 Pattern | 与 Markdown messages 的区别 |
| --- | --- |
| Tool calling | 展示工具状态和结果，不应全部塞进 Markdown 文本 |
| Reasoning tokens | 推理内容通常需要折叠和分区，不等同于普通回复 |
| Structured output | 结构化数据应渲染成业务组件，而不是 Markdown 表格 |
| Human-in-the-loop | 需要交互控件，不只是文本说明 |
| Generative UI | 生成的是 UI 结构，不只是富文本 |

因此，Markdown messages 应用于“AI 回复主体文本”。一旦内容具有强交互性、状态性或业务结构，就应该交给更专门的前端 pattern。

在一个成熟 Agent 应用中，Markdown 渲染通常只是消息区域的基础能力。工具调用卡片、审批面板、文件列表、任务清单、引用面板、分支导航和运行状态栏，应该作为独立 UI 结构存在。

## 17.12 一个推荐实现路径

如果从零实现 LangChain Agent 的 Markdown messages，可以按以下顺序推进：

1. 先用 `useStream` 接通后端 Agent，确保 `stream.messages` 正常更新。
2. 区分 `AIMessage` 和 `HumanMessage`，只对 AI 回复做 Markdown 渲染。
3. React 项目使用 `react-markdown` + `remark-gfm`；Vue、Svelte、Angular 使用 `marked` + `dompurify`。
4. 关闭 raw HTML 或对 raw HTML 做严格 sanitization。
5. 为代码块、表格、长链接、嵌套列表写聊天上下文样式。
6. 用真实 LLM 输出测试流式中间态，而不只测试完整 Markdown 文档。
7. 只有在观察到明显性能问题时，再加入 render throttling 或更高级优化。

这条路径的优点是先建立正确安全边界，再逐步优化体验。不要一开始就追求复杂的增量解析，也不要在没有安全处理的情况下快速上线 HTML 注入。

## 本章小结

Markdown messages 是 Agent 前端最基础但不能草率处理的能力。LLM 天然会输出 Markdown，前端应该保留这些结构，让标题、列表、代码块、表格和链接更易读。但在 streaming 场景下，Markdown 渲染必须同时处理实时更新、不完整语法、安全清洗、性能和聊天布局。

本章最重要的工程结论是：Markdown 渲染是一条 pipeline，而不是一个组件。`useStream` 负责接收并累积 `msg.text`，Markdown parser 负责结构化文本，渲染层负责 DOM 更新，sanitization 负责安全边界，样式层负责聊天场景可读性。只有这些环节都清楚，Agent 前端才能既好看又可靠。

## 参考资料

- LangChain Docs: Markdown messages, https://docs.langchain.com/oss/python/langchain/frontend/markdown-messages
- LangChain Docs: Frontend overview, https://docs.langchain.com/oss/python/langchain/frontend/overview
- LangChain Docs: Streaming, https://docs.langchain.com/oss/python/langchain/streaming
- LangChain Docs: Event streaming, https://docs.langchain.com/oss/python/langchain/event-streaming
- LangChain Docs: Messages, https://docs.langchain.com/oss/python/langchain/messages
- React Markdown, https://github.com/remarkjs/react-markdown
- DOMPurify, https://github.com/cure53/DOMPurify
- marked, https://github.com/markedjs/marked
