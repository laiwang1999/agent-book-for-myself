# 第 27 章 Generative UI：让 Agent 生成受约束的界面树

## 导读

这一章对应 LangChain 官方文档中的 Generative UI 页面。上一章讲 Structured Output UI：模型返回一个类型化对象，前端把这个对象映射成固定组件。本章再往前走一步：模型不只是返回数据，而是返回一棵 UI tree。前端不再只决定“怎么展示字段”，而是允许 AI 在开发者给定的组件集合中组合出表单、卡片、dashboard、布局和交互控件。

Generative UI 的核心不是让模型生成任意 HTML。相反，它必须受约束：开发者先定义 component catalog，声明模型可以使用哪些组件、每个组件有什么 typed props、组件描述是什么；模型根据自然语言 prompt 生成一个 JSON spec；前端用 `json-render` 的 `Renderer` 把 spec 渲染成真实组件。模型只能组合 catalog 中已有组件，不能随意执行代码或注入 DOM。

本章重点讲清楚四件事：catalog 是 guardrail，registry 是真实渲染绑定，spec 是扁平 JSON 组件树，streaming 时要过滤未完整元素并用 `loading` 渲染。

## 27.1 本章要解决的问题

Structured output 适合数据结构稳定的场景，例如数学解题、产品对比、旅行计划、报告摘要。但有些场景不仅数据不同，界面结构也会变化：

- 用户要求“生成一个登录表单”和“生成一个销售 dashboard”，需要完全不同的布局。
- 同一份数据可能需要卡片视图、表格视图或步骤视图。
- 用户通过自然语言描述想要的界面，而不是选择固定模板。
- Agent 应用需要快速生成内部工具、表单、配置面板或报告页。

如果所有 UI 都由开发者提前写死，灵活性会很低。如果让模型直接输出 HTML 或 JSX，安全和稳定性又不可接受。Generative UI 的目标是在两者之间建立边界：模型负责组合，开发者负责可用组件和安全渲染。

## 27.2 工作机制：Catalog、Prompt、Spec、Renderer

官方页面把 Generative UI 的流程拆成四步：

1. Define a catalog：声明 AI 可以使用的组件和 typed props。
2. Prompt the AI：用户用自然语言描述想要的 UI。
3. AI generates a spec：Agent 返回一个 JSON 文档，描述组件树。
4. Render safely：`json-render` 的 `Renderer` 用开发者注册的组件渲染 spec。

可以用这张图理解：

```mermaid
flowchart LR
    P["Natural language prompt"] --> A["Agent"]
    C["Component catalog"] --> A
    A --> S["JSON UI spec"]
    S --> R["json-render Renderer"]
    G["Component registry"] --> R
    R --> U["Rendered UI"]
```

这里最重要的是 catalog。它不是单纯文档，而是 guardrail。模型只能使用 catalog 中定义的组件，并且 props 必须符合 schema。这样输出就不是任意 UI 代码，而是可验证、可渲染、可限制的 JSON spec。

## 27.3 Catalog：告诉模型可以用哪些积木

Catalog 描述所有允许 AI 使用的组件。每个组件包含 description 和 Zod props schema。官方示例使用 `defineCatalog`：

```ts
import { defineCatalog } from "@json-render/core";
import { schema } from "@json-render/react/schema";
import { z } from "zod";

const catalog = defineCatalog(schema, {
  components: {
    Card: {
      description: "A card container with optional title and padding",
      props: z.object({
        title: z.string().optional(),
        padding: z.enum(["sm", "md", "lg"]).optional(),
      }),
    },
    Stack: {
      description: "Layout children vertically or horizontally with consistent spacing",
      props: z.object({
        direction: z.enum(["vertical", "horizontal"]).optional(),
        gap: z.enum(["sm", "md", "lg"]).optional(),
      }),
    },
    TextInput: {
      description: "A text input field with optional label and placeholder",
      props: z.object({
        label: z.string().optional(),
        placeholder: z.string().optional(),
        type: z.enum(["text", "email", "password", "number", "textarea"]).optional(),
      }),
    },
    Button: {
      description: "A clickable button with label and style variants",
      props: z.object({
        label: z.string(),
        variant: z.enum(["primary", "secondary", "ghost", "link"]).optional(),
        fullWidth: z.boolean().optional(),
      }),
    },
  },
  actions: {},
});
```

Catalog 设计决定模型能生成什么。组件越少，模型越容易做出稳定选择；组件越多，能力越强，但出错空间也越大。官方特别提醒：catalog 应保持 focused，不要做成 kitchen-sink。

可以按场景建立不同 catalog：

| 场景 | Catalog 组件 |
| --- | --- |
| 表单生成 | Form、TextInput、Select、Checkbox、Button、FieldGroup |
| Dashboard | MetricCard、Chart、Table、FilterBar、Section |
| 报告页 | Title、Summary、Quote、DataTable、Callout |
| 工作流 | Stepper、TaskCard、StatusBadge、Timeline |

不要把所有组件塞进一个全局 catalog。模型需要的是清晰可选项，而不是完整设计系统。

## 27.4 Registry：把 catalog 组件映射成真实实现

Catalog 只是声明组件能力，Registry 才是实际渲染实现。官方示例使用 `defineRegistry`：

```tsx
import { defineRegistry, Renderer, JSONUIProvider } from "@json-render/react";

const { registry } = defineRegistry(catalog, {
  components: {
    Card: ({ props, children }) => (
      <div className="card">
        {props.title && <h2>{props.title}</h2>}
        {children}
      </div>
    ),
    Stack: ({ props, children }) => (
      <div className={`stack stack-${props.direction ?? "vertical"} gap-${props.gap ?? "md"}`}>
        {children}
      </div>
    ),
    TextInput: ({ props }) => (
      <div>
        {props.label && <label>{props.label}</label>}
        <input type={props.type ?? "text"} placeholder={props.placeholder} />
      </div>
    ),
    Button: ({ props }) => (
      <button className={props.variant ?? "primary"}>
        {props.label}
      </button>
    ),
  },
});
```

Registry 是类型安全绑定层。它保证 catalog 中的 props schema 与组件实现的 props 一致。模型生成的 spec 只会引用组件名和 props；真正的 DOM、样式、事件处理、可访问性和安全边界都由 registry 里的实现控制。

这也是 Generative UI 与“模型生成 HTML”的根本区别：模型不能发明任意标签和脚本，它只能调用开发者已经绑定好的组件。

## 27.5 连接 Agent：从 AIMessage 的 tool call 中取 spec

Generative UI agent 使用 structured output 返回 `json-render` spec。前端通过 `useStream` 连接 Agent，再从 AI message 的 tool call args 中提取 raw spec。

```tsx
import { useStream } from "@langchain/react";
import { AIMessage } from "langchain";

function GenerativeUI() {
  const stream = useStream<typeof myAgent>({
    apiUrl: "http://localhost:2024",
    assistantId: "generative_ui",
  });

  const aiMessage = stream.messages.find(AIMessage.isInstance);
  const rawSpec = aiMessage?.tool_calls?.[0]?.args;

  // ... filter and render
}
```

这与上一章 Structured output 的路径非常接近：结果都从 `AIMessage.tool_calls[].args` 中取出。差异在于，上一章的 args 是领域对象，例如 `MathSolution`；本章的 args 是 UI spec，即用于渲染组件树的结构。

实际实现中，通常应读取最新 AI message，而不是第一条 AI message。官方示例为了简洁使用 `find`，但多轮对话中更稳妥的做法是取最后一个包含 tool call spec 的 AI message。

## 27.6 Spec Format：扁平 JSON 组件树

官方页面给出的 spec 是一个扁平 JSON 对象，包含 `root` 和 `elements`：

```json
{
  "root": "login-card",
  "elements": {
    "login-card": {
      "type": "Card",
      "props": { "title": "Login" },
      "children": ["login-stack"]
    },
    "login-stack": {
      "type": "Stack",
      "props": { "direction": "vertical", "gap": "md" },
      "children": ["email-input", "password-input", "submit-btn"]
    },
    "email-input": {
      "type": "TextInput",
      "props": { "label": "Email", "placeholder": "Enter your email", "type": "email" },
      "children": []
    },
    "submit-btn": {
      "type": "Button",
      "props": { "label": "Sign In", "variant": "primary", "fullWidth": true },
      "children": []
    }
  }
}
```

这套格式有几个特点：

| 字段 | 含义 |
| --- | --- |
| `root` | 根元素 ID |
| `elements` | 所有元素的 map |
| `elements[id].type` | catalog 中的组件名 |
| `elements[id].props` | 传给组件的 props |
| `elements[id].children` | 子元素 ID 列表 |

它采用扁平 map，而不是深层嵌套树。这对 streaming 和局部更新更友好：元素可以一个个到达，前端只需要等某个元素的 `type` 和 `props` 都完整，再加入 safe spec。

## 27.7 Streaming：过滤未完整元素再渲染

官方页面强调，streaming 时 spec 会逐步构建。元素可能先到 ID，但还没有 `type` 或 `props`。前端必须过滤，只把完整元素传给 `Renderer`。

```tsx
const spec = (() => {
  if (!rawSpec?.root || !rawSpec?.elements) return null;

  const rootEl = rawSpec.elements[rawSpec.root];
  if (!rootEl?.type || rootEl?.props == null) return null;

  const safeElements = {};
  for (const [key, el] of Object.entries(rawSpec.elements)) {
    if (el?.type && el?.props != null) {
      safeElements[key] = el;
    }
  }

  return { root: rawSpec.root, elements: safeElements };
})();
```

这个过滤步骤非常重要。没有它，Renderer 可能收到半成品元素，导致渲染错误或空白。使用 `loading={stream.isLoading}` 时，`Renderer` 会在 streaming 中静默跳过尚未到达的 children，让 UI 逐块生长。

这与第 23 章的 progressive rendering 类似，但对象更复杂：这里渐进生成的是 UI tree，而不是业务数据对象。

## 27.8 Renderer 与 JSONUIProvider

过滤后的 spec 需要放入 `JSONUIProvider` 和 `Renderer`：

```tsx
return (
  <>
    {spec && (
      <JSONUIProvider registry={registry}>
        <Renderer
          spec={spec}
          registry={registry}
          loading={stream.isLoading}
        />
      </JSONUIProvider>
    )}
  </>
);
```

官方说明：`JSONUIProvider` 是必须的。它提供 json-render 内部需要的 context，包括 state、visibility、validation 和 actions。`Renderer` 必须渲染在 `JSONUIProvider` 内部。

可以把这层理解为运行时容器：

| 组件 | 职责 |
| --- | --- |
| `JSONUIProvider` | 提供 json-render 内部上下文 |
| `Renderer` | 读取 spec，根据 registry 渲染组件树 |
| `registry` | 把组件名映射到真实实现 |
| `loading` | 允许 streaming 中跳过尚未到达的 children |

如果缺少 Provider，Renderer 可能无法处理状态、可见性、校验或动作。

## 27.9 Catalog 是安全边界，不是建议列表

Generative UI 最容易被误解为“让 AI 写前端”。更准确的说法是：让 AI 在受控组件 catalog 中生成 UI spec。

Catalog 的安全边界包括：

| 边界 | 说明 |
| --- | --- |
| 组件白名单 | AI 只能使用 catalog 中的组件 |
| Props schema | 每个组件只能接受符合 Zod schema 的 props |
| 无任意 HTML | 模型不能直接注入脚本或 DOM |
| 实现由开发者控制 | 样式、事件、权限、验证都在 registry 里 |
| Actions 可控 | 可执行动作也应通过 catalog/actions 明确定义 |

这并不意味着完全没有风险。模型仍可能组合出不合适的 UI，例如把按钮标签写错、布局过深、字段过多、表单含义不清。因此，catalog 设计和 spec validation 都很重要。

## 27.10 Component Descriptions 决定生成质量

官方最佳实践强调：使用清晰的 component descriptions。模型会读取这些描述来判断什么时候使用某个组件。

好的 description 应包含：

- 组件用途。
- 适合的场景。
- 不适合的场景。
- 关键 props 的语义。
- 与相邻组件的区别。

例如：

```ts
MetricCard: {
  description:
    "Displays one KPI with a label, numeric value, optional delta, and trend direction. Use for dashboard summary metrics, not for arbitrary text blocks.",
  props: z.object({
    label: z.string(),
    value: z.string(),
    delta: z.string().optional(),
    trend: z.enum(["up", "down", "neutral"]).optional(),
  }),
}
```

相比 “A card for metric”，这个描述更能帮助模型做正确选择。

## 27.11 设计 Tokens：生成 UI 也必须服从主题

官方建议使用 CSS custom properties，让渲染出的组件自动适配 light/dark themes。原因很简单：Generative UI 生成的是组件树，不应该生成临时颜色和样式。

Registry 里的组件应使用设计 token：

```css
.card {
  background: var(--surface);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: var(--space-md);
}
```

这样模型只决定组件结构和 props，不决定视觉系统。视觉一致性仍由应用自己的设计系统控制。

这也是 Generative UI 与随意生成 HTML 的另一个重要区别：可变的是布局组合，不是设计规范。

## 27.12 与 Structured Output 的区别

Structured output 和 Generative UI 都使用 structured output 返回数据，但抽象层不同。

| 能力 | 返回内容 | 前端角色 |
| --- | --- | --- |
| Structured Output UI | 领域数据对象，例如 `MathSolution`、`TravelPlan` | 前端固定组件读取字段并渲染 |
| Generative UI | UI spec，例如 root/elements 组件树 | 前端 Renderer 根据 registry 动态渲染 |

选择依据可以这样判断：

| 场景 | 更适合 |
| --- | --- |
| 数据结构稳定，展示方式固定 | Structured Output |
| 展示结构会随用户需求变化 | Generative UI |
| 需要严格业务流程 | Structured Output |
| 需要快速生成内部工具或可变表单 | Generative UI |
| 合规要求高、UI 必须完全审核 | Structured Output 或受限 Generative UI |

不要因为 Generative UI 灵活，就把所有输出都改成 UI spec。固定业务流程仍然应该用固定组件。

## 27.13 与其它前端 Pattern 的关系

Generative UI 是前端 pattern 中最接近“动态应用生成”的一类，但它仍然与其它能力配合：

| Pattern | 关系 |
| --- | --- |
| Markdown messages | 文本解释仍可用 Markdown，UI spec 负责界面 |
| Tool calling | 生成的 UI 可展示工具结果，但工具执行仍走 tool calling |
| Human-in-the-Loop | 审批表单可以通过受限 catalog 生成 |
| Structured output | Generative UI 的 spec 本身是 structured output |
| Message queues | 多次 UI 生成请求可以排队 |
| Time travel | 可回看不同 checkpoint 下生成的 UI spec |

需要注意：生成 UI 不等于生成业务权限。按钮或表单如果触发真实动作，仍应通过受控 actions、HITL 或后端权限校验处理。

## 27.14 实现检查表

构建 Generative UI 时，可以按以下清单检查：

| 检查项 | 要求 |
| --- | --- |
| Catalog 聚焦 | 只包含该场景需要的组件 |
| Props 使用 Zod schema | 模型输出可验证 |
| Description 清楚 | 模型能判断何时使用组件 |
| Registry 类型安全绑定 | 每个 catalog component 都有真实实现 |
| 不允许任意 HTML | 使用受控组件树，不渲染模型 HTML |
| 从 tool call args 取 spec | 读取 AI message 的 structured output |
| Streaming 时过滤不完整元素 | 只保留有 `type` 和非空 `props` 的元素 |
| Renderer 设置 `loading` | 允许 children 未到达时渐进渲染 |
| 包裹 `JSONUIProvider` | 提供 json-render 内部 context |
| 使用设计 tokens | 生成 UI 服从应用主题 |
| 保留 fallback | spec 无效时显示错误或结构化摘要 |
| 关键动作受控 | 真实业务动作不由模型任意触发 |

这份清单能避免一个常见错误：把 Generative UI 做成“模型输出 HTML”。正确方式是让模型输出受 catalog 约束的 JSON UI spec。

## 本章小结

Generative UI 让 Agent 根据自然语言生成完整用户界面，但它不是任意代码生成。开发者先定义 component catalog，用 Zod schema 描述每个组件 props；再用 registry 把组件名映射到真实实现；Agent 通过 structured output 返回 `json-render` spec；前端过滤 streaming 中不完整元素，并在 `JSONUIProvider` 内用 `Renderer` 安全渲染。

本章最重要的工程结论是：Generative UI 的自由度来自组合，安全性来自约束。Catalog 是模型的组件白名单，registry 是真实渲染边界，spec 是可验证的 JSON，而不是 HTML 或 JSX。只有把这三层分清楚，生成式界面才能在真实 Agent 应用中可控、可维护、可审计。

## 参考资料

- LangChain Docs: Generative UI, https://docs.langchain.com/oss/python/langchain/frontend/generative-ui
- json-render, https://json-render.dev
- LangChain Docs: Structured output, https://docs.langchain.com/oss/python/langchain/frontend/structured-output
- LangChain Docs: Frontend overview, https://docs.langchain.com/oss/python/langchain/frontend/overview
- LangChain Docs: Tool calling, https://docs.langchain.com/oss/python/langchain/frontend/tool-calling
- LangChain Docs: Human-in-the-Loop, https://docs.langchain.com/oss/python/langchain/frontend/human-in-the-loop
- LangChain Docs: Time travel, https://docs.langchain.com/oss/python/langchain/frontend/time-travel
