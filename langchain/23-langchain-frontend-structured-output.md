# 第 23 章 Structured Output UI：把 Agent 回复渲染成领域组件

## 导读

这一章对应 LangChain 官方文档中的 Structured output 前端页面。第 12 章已经讲过 LangChain 核心能力中的 Structured Output：让模型按预定义 schema 返回结构化数据。本章站在前端视角继续追问：拿到结构化对象之后，前端应该如何渲染？

普通聊天界面把 AI 回复当作一段字符串。Structured output UI 则把 AI 回复当作 typed data：产品对比可以渲染成表格，数学推导可以渲染成步骤卡片和 LaTeX，旅行计划可以渲染成日程，数据分析可以渲染成指标、图表和高亮结论。前端不再被迫解析自由文本，而是直接把字段映射到合适的 UI 元素。

本章的关键不是“让模型输出 JSON”，而是建立完整链路：定义 schema，Agent 通过 structured-output tool call 返回参数，前端从最后的 `AIMessage.tool_calls` 中提取 `args`，判断字段是否完整，再选择一次性渲染或 progressive rendering。

## 23.1 本章要解决的问题

当 AI 回复有稳定结构时，用 Markdown 或普通文本展示往往不够好。例如：

- 产品比较需要 feature table、评分、优缺点。
- 数据分析需要指标卡片、趋势图、异常高亮。
- 数学解题需要公式、步骤、最终答案。
- 食谱需要食材、步骤、时间、营养信息。
- 旅行计划需要日期、地点、预算、交通安排。
- 任务规划需要状态、优先级、依赖关系和负责人。

如果这些内容都用一段自然语言表达，前端很难保证布局稳定，也很难让用户筛选、排序、复制或二次编辑。Structured output 的价值是把“模型生成内容”转成“应用可渲染数据”。

因此，本章要解决的是：

| 问题 | Structured output UI 的回答 |
| --- | --- |
| AI 回复能否稳定渲染成组件 | 用 schema 固定字段结构 |
| 前端如何拿到结构化对象 | 从 AI message 的 tool call args 中提取 |
| streaming 时数据不完整怎么办 | 检查 required fields，必要时部分渲染 |
| 不同字段如何展示 | 按字段类型映射到卡片、表格、图表、LaTeX、Markdown |
| schema 如何影响体验 | 越平坦、越有顺序，越适合 progressive rendering |

## 23.2 Structured Output 与普通文本的区别

普通文本回复的前端流程是：模型输出字符串，前端用 Markdown 或纯文本渲染。Structured output 的流程不同：模型通过一个专门的 structured-output tool call，把字段作为 tool arguments 返回。

```mermaid
flowchart LR
    U["User prompt"] --> A["Agent"]
    A --> M["Model"]
    M --> T["Structured output tool call"]
    T --> Args["tool_call.args"]
    Args --> UI["Custom UI components"]
```

这里的 structured-output tool 不一定执行真实业务逻辑。它更像一个类型化返回通道：模型把符合 schema 的数据放进 tool call arguments，前端读取这些 arguments 并渲染。

这带来三个好处：

| 好处 | 含义 |
| --- | --- |
| Type-safe data | 前端可以把结果当作已知 TypeScript 类型处理 |
| Precise rendering | 每个字段有自己的 UI，而不是整段文本统一渲染 |
| Consistent layout | 不同模型输出也尽量遵循同一结构 |

但它也带来一个要求：前端不能假设数据永远完整。尤其在 streaming 中，tool call args 可能逐步填充，某些字段一开始还不存在。

## 23.3 定义 Schema：UI 从数据结构开始

官方页面用数学解题作为示例。可以定义一个 `MathSolution` 类型：

```ts
interface MathSolution {
  problem: string;
  steps: Array<{
    explanation: string;
    latex?: string;
  }>;
  finalAnswer: string;
  finalAnswerLatex?: string;
}
```

这个 schema 已经隐含了 UI 设计：

| 字段 | UI 映射 |
| --- | --- |
| `problem` | 题目标题或卡片 header |
| `steps` | 有序步骤列表 |
| `steps[].explanation` | 每步说明 |
| `steps[].latex` | 可选公式块 |
| `finalAnswer` | 最终答案文本 |
| `finalAnswerLatex` | 最终公式展示 |

这说明 Structured output UI 的设计不是从组件开始，而是从 schema 开始。schema 决定用户能看到哪些字段、字段之间是否有顺序、是否适合逐步渲染、是否需要 fallback。

如果 schema 是深层嵌套、字段语义模糊、数组内部结构不稳定，前端就很难做出清晰 UI。相反，一个面向展示设计的 schema，可以让渲染逻辑简单很多。

## 23.4 从 AIMessage 中提取结构化对象

官方页面指出，结构化输出位于最后一个 `AIMessage` 的 `tool_calls` 数组中。前端通常要找到最新 AI message，再读取第一个 tool call 的 `args`。

```ts
import { AIMessage } from "langchain";

function getLatestStructuredOutput<T>(messages: unknown[]): T | null {
  const aiMessages = messages.filter(AIMessage.isInstance);
  const latest = aiMessages.at(-1);
  const call = latest?.tool_calls?.[0];

  if (!call?.args) {
    return null;
  }

  return call.args as T;
}
```

这里有两个工程细节。

首先，要读取最新 AI message，而不是任意第一条 AI message。一个 thread 可能已经生成过多次结构化输出，如果读取旧消息，UI 会显示过时结果。

其次，`args` 在 streaming 过程中可能是 `undefined` 或部分对象。提取函数应该返回 `null`，让 UI 显示 loading、skeleton 或等待更多字段，而不是直接访问字段导致运行时错误。

## 23.5 接入 useStream：把 typed payload 交给组件

前端仍然通过 `useStream` 连接 structured-output agent。

```tsx
import { useStream } from "@langchain/react";

function MathSolutionView() {
  const stream = useStream<typeof myAgent>({
    apiUrl: "http://localhost:2024",
    assistantId: "structured_output_latex",
  });

  const solution = getLatestStructuredOutput<MathSolution>(stream.messages);

  if (!solution && stream.isLoading) {
    return <LoadingCard label="Solving..." />;
  }

  if (!solution) {
    return (
      <PromptInput
        onSubmit={(content) =>
          stream.submit({ messages: [{ type: "human", content }] })
        }
      />
    );
  }

  return <SolutionCard solution={solution} />;
}
```

这段代码体现了三种状态：

| 状态 | UI |
| --- | --- |
| 没有结果且未运行 | 输入框 |
| 正在运行但结果未完整 | loading 或 progressive card |
| 已取得结构化对象 | 领域组件 |

Structured output UI 不一定需要展示完整聊天 transcript。很多场景中，用户更关心生成的卡片、报告或图表，聊天只是输入入口。

## 23.6 渲染结构化数据：字段决定组件

拿到 typed object 后，前端应把字段映射到合适的 UI，而不是把 JSON dump 出来。

```tsx
function FormulaBlock({ latex }: { latex?: string }) {
  if (!latex) return null;
  return <div className="formula-block">{latex}</div>;
}

function SolutionCard({ solution }: { solution: MathSolution }) {
  return (
    <article className="solution-card">
      <header>
        <h3>{solution.problem}</h3>
      </header>

      <ol className="solution-steps">
        {solution.steps.map((step, index) => (
          <li key={index}>
            <p>{step.explanation}</p>
            <FormulaBlock latex={step.latex} />
          </li>
        ))}
      </ol>

      <section className="final-answer">
        <strong>{solution.finalAnswer}</strong>
        <FormulaBlock latex={solution.finalAnswerLatex} />
      </section>
    </article>
  );
}
```

同样的原则可以迁移到其它领域：

| 数据类型 | 推荐 UI |
| --- | --- |
| 数组对象 | 表格、列表、卡片网格 |
| 数值指标 | metric cards、sparkline、badge |
| 状态字段 | badge、progress step、timeline |
| 长文本 | Markdown block 或折叠区 |
| 公式 | KaTeX / MathJax |
| 地点和时间 | itinerary、calendar、map marker |
| 引用 | citation list、source cards |

Structured output 的目标是让 UI 匹配数据语义。字段越明确，组件越自然。

## 23.7 Partial Streaming：字段可能尚未完整

Streaming 期间，tool call args 可能逐步填充。前端不能要求一开始就拿到完整对象。更稳妥的提取函数应支持 required fields：

```ts
function extractOutput<T>(
  messages: unknown[],
  requiredFields: string[] = [],
): T | null {
  const aiMessages = messages.filter(AIMessage.isInstance);
  const latest = aiMessages.at(-1);
  const args = latest?.tool_calls?.[0]?.args as Record<string, unknown> | undefined;

  if (!args) return null;

  const complete = requiredFields.every((field) => args[field] !== undefined);
  if (!complete) return null;

  return args as T;
}
```

例如数学解题至少需要 `problem`、`steps` 和 `finalAnswer`：

```ts
const solution = extractOutput<MathSolution>(stream.messages, [
  "problem",
  "steps",
  "finalAnswer",
]);
```

required fields 的选择会影响体验。如果要求太严格，用户在 streaming 中会长时间只看到 loading；如果要求太宽松，组件可能渲染空区域或报错。应把“用户理解当前结果所必需的字段”设为 required，其它字段可以渐进出现。

## 23.8 Progressive Rendering：边生成边填充 UI

官方页面建议：如果 schema 有自然的自上而下顺序，可以 progressive rendering。数学解题就是典型例子：先有题目，再有步骤，最后有答案。

```tsx
function ProgressiveSolutionCard({ messages }: { messages: unknown[] }) {
  const partial = extractOutput<Partial<MathSolution>>(messages);
  if (!partial) return null;

  return (
    <article className="solution-card">
      {partial.problem && <h3>{partial.problem}</h3>}

      {partial.steps?.length ? (
        <ol>
          {partial.steps.map((step, index) => (
            <li key={index}>
              <p>{step.explanation}</p>
              <FormulaBlock latex={step.latex} />
            </li>
          ))}
        </ol>
      ) : (
        <Skeleton label="Preparing steps..." />
      )}

      {partial.finalAnswer ? (
        <strong>{partial.finalAnswer}</strong>
      ) : (
        <Skeleton label="Waiting for final answer..." />
      )}
    </article>
  );
}
```

Progressive rendering 的价值是让用户立即看到结构正在形成，而不是等待完整 JSON 结束后才显示。但它适合有顺序的 schema，不适合高度交叉依赖的对象。

| Schema 特征 | 是否适合渐进渲染 |
| --- | --- |
| 字段按自然顺序生成 | 适合 |
| 数组项可逐个展示 | 适合 |
| final answer 依赖前面步骤 | 适合 |
| 多字段互相依赖才能解释 | 不太适合 |
| 深层嵌套且字段顺序不稳定 | 不太适合 |

如果 schema 过深，progressive rendering 会变得脆弱。前端会被迫处理大量半成品状态。

## 23.9 Schema 设计会决定前端体验

官方最佳实践建议 schema 尽量保持扁平。原因不是模型不能生成深层对象，而是深层对象更难部分渲染，也更容易在 streaming 中出现中间态不一致。

例如，下面的结构更容易渲染：

```ts
interface TravelPlan {
  title: string;
  days: Array<{
    date: string;
    city: string;
    activities: string[];
    estimatedCost: number;
  }>;
  totalCost: number;
  notes: string;
}
```

而如果把交通、酒店、景点、预算、风险提示都嵌套到多层对象里，前端就很难在字段逐步到达时自然展示。

一个面向 UI 的 schema 应遵循：

| 原则 | 说明 |
| --- | --- |
| 字段语义明确 | 每个字段能对应一个 UI 区域 |
| 顺序自然 | 字段生成顺序与阅读顺序接近 |
| 必填少而关键 | required fields 不要过多 |
| 富内容有 fallback | LaTeX、Markdown、图表数据应有 plain-text 替代 |
| 数组项结构稳定 | 表格和列表需要一致字段 |

结构化输出不是后端单方面决定的契约。前端应该参与 schema 设计。

## 23.10 Fallback：富渲染失败时仍能读

官方页面建议：如果字段支持富渲染，例如 LaTeX、Markdown 或 chart data，schema 中也应包含 plain-text fallback。

例如：

```ts
interface FinalAnswer {
  text: string;
  latex?: string;
}
```

这样前端可以先尝试渲染 `latex`，失败时展示 `text`。图表同理：

```ts
interface ChartAnswer {
  title: string;
  chartSpec?: unknown;
  summary: string;
}
```

不要让用户因为 KaTeX、图表库或 Markdown parser 出错而完全看不到结果。Structured output 的一项优势是可以显式提供多个展示层级：机器可读字段、富渲染字段、人类可读 fallback。

## 23.11 与核心 Structured Output 的区别

第 12 章讲的是 LangChain 核心层：如何让 Agent 返回符合 schema 的结构化数据。本章讲的是前端层：如何把这些数据展示出来。

| 层次 | 关注点 |
| --- | --- |
| 核心 Structured Output | schema、response format、模型约束、tool strategy、provider strategy |
| Frontend Structured Output | 从 message 中提取 args、判断完整性、渲染组件、处理 partial streaming |

这两个层次要配合。后端 schema 如果没有考虑 UI，前端会难以渲染；前端如果不理解 streaming partial state，就会在结构化输出尚未完整时崩溃或空白。

因此，Structured output 应该被视为前后端共同设计的契约，而不是模型输出格式的小技巧。

## 23.12 与其他前端 Pattern 的关系

Structured output 与前面章节的关系如下：

| Pattern | 区别与关系 |
| --- | --- |
| Markdown messages | Markdown 适合自由文本；Structured output 适合稳定数据结构 |
| Tool calling UI | Structured output 本身通过 tool call 返回，但它不是普通外部工具结果 |
| Reasoning tokens | reasoning 是中间分析；structured output 是最终可渲染结果 |
| Human-in-the-Loop | 审批表单可以使用 structured fields 展示动作参数 |
| Branching chat | 不同分支可能产生不同结构化结果，UI 应随 active branch 更新 |
| Generative UI | Generative UI 更进一步，让模型生成 UI 描述；Structured output 仍由前端固定组件渲染 |

最容易混淆的是 Tool calling UI。普通 tool call 表示 Agent 执行某个外部动作；structured-output tool call 主要是模型把最终答案放入类型化参数。前端可以同样从 tool call 中读取数据，但产品语义不同。

## 23.13 实现检查表

构建 Structured output UI 时，可以按以下清单检查：

| 检查项 | 要求 |
| --- | --- |
| schema 面向 UI 设计 | 字段清晰、顺序自然、不过度嵌套 |
| 从最新 AIMessage 提取 | 不读取过时的 tool call |
| 检查 `tool_calls[0].args` | `args` 可能不存在或未完整 |
| required fields 明确 | 关键字段齐全后再完整渲染 |
| 支持 progressive rendering | 对可逐步展示的 schema 用 partial 类型 |
| 字段映射组件 | 表格、卡片、图表、公式、列表各用合适组件 |
| 富渲染有 fallback | LaTeX、Markdown、chart data 都要有文本兜底 |
| streaming loading 清晰 | 不让用户面对空白等待 |
| 运行时校验 | 对外部或复杂字段做必要校验 |
| 分支和重试同步 | active branch 切换后更新结构化结果 |

这份清单能避免一个常见错误：把 Structured output 当成“JSON 版 Markdown”。它真正的价值在于让 AI 结果进入应用自己的 UI 体系。

## 本章小结

Structured output UI 让 Agent 回复从自由文本变成 typed data。模型通过 structured-output tool call 把数据放入 `AIMessage.tool_calls[].args`，前端从最新 AI message 中提取参数，检查 required fields，并把对象映射成卡片、表格、图表、公式、步骤列表或其它领域组件。

本章最重要的工程结论是：结构化输出的前端体验由 schema 决定。好的 schema 字段清晰、顺序自然、适合渐进渲染，并为富内容提供 fallback。前端则要处理 streaming partial data，不要假设对象一开始就完整。只有后端 schema 与前端组件共同设计，Structured output 才能真正从“模型返回 JSON”变成“应用渲染业务结果”。

## 参考资料

- LangChain Docs: Structured output, https://docs.langchain.com/oss/python/langchain/frontend/structured-output
- LangChain Docs: Frontend overview, https://docs.langchain.com/oss/python/langchain/frontend/overview
- LangChain Docs: Structured output core, https://docs.langchain.com/oss/python/langchain/structured-output
- LangChain Docs: Markdown messages, https://docs.langchain.com/oss/python/langchain/frontend/markdown-messages
- LangChain Docs: Tool calling, https://docs.langchain.com/oss/python/langchain/frontend/tool-calling
- LangChain Docs: Reasoning tokens, https://docs.langchain.com/oss/python/langchain/frontend/reasoning-tokens
- LangChain Docs: Branching chat, https://docs.langchain.com/oss/python/langchain/frontend/branching-chat
- LangChain Docs: Messages, https://docs.langchain.com/oss/python/langchain/messages
