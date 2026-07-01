# 第 25 章 Todo List：用 Agent State 构建实时任务进度面板

## 导读

这一章对应 Deep Agents 官方文档中的 Frontend Todo List 页面。前两章已经说明，Deep Agent 的前端不应该只显示聊天气泡：第 23 章讨论了整体前端架构，第 24 章讨论了如何把 subagent 的执行过程呈现为可展开卡片。本章继续向前走一步，讨论另一类重要 UI：todo list。

并不是所有 Agent 交互都以聊天为中心。当 Agent 正在执行一个多步骤计划时，用户最关心的往往不是下一句话，而是“现在进行到哪一步了”“还有多少任务没做”“当前卡在哪个任务上”。这时，todo list 比聊天 transcript 更适合作为主进度视图。

Deep Agents 内置 `todos` state。前端可以通过 `useStream` 读取 `stream.values.todos`，并把它渲染为实时更新的任务列表。这个模式说明了一个关键判断：Agent state 不只是后端内部数据，它可以直接成为产品 UI 的数据源。

## 25.1 本章要解决的问题

计划型 Agent 通常会经历以下过程：理解目标、拆分任务、逐项执行、更新状态、整合结果。如果前端只显示聊天消息，用户很难知道 Agent 的真实进度。

Todo list pattern 要解决的是这些具体问题：

- Agent 是否已经生成计划；
- 计划里有多少个任务；
- 哪些任务还在 `pending`；
- 哪个任务正在 `in_progress`；
- 哪些任务已经 `completed`；
- 整体完成比例是多少；
- 任务状态变化是否能实时反映到 UI；
- 聊天消息和任务进度应该如何放在同一个界面里。

这类问题的答案不应该从自然语言回复里解析。更稳妥的做法是让 Agent 把结构化进度写入 state，再让前端直接消费 state。

## 25.2 Todo list 在 Deep Agent 前端中的位置

Todo list 是一种 state-driven UI。它不是从 `stream.messages` 里抽取信息，而是从 `stream.values.todos` 中读取结构化任务数组。

| UI 类型 | 数据来源 | 主要用途 |
| --- | --- | --- |
| Chat transcript | `stream.messages` | 展示用户与 coordinator 的对话 |
| Subagent cards | `stream.subagents` 与 selector hooks | 展示 specialist workers 的执行过程 |
| Todo list | `stream.values.todos` | 展示计划、进度和当前任务 |
| Sandbox view | sandbox files 或 artifacts state | 展示生成文件、代码和结果 |

因此，todo list 不是聊天窗口里的装饰组件，而是 Deep Agent 前端的进度仪表盘。对于长任务、研究任务、数据处理任务和报告生成任务，它甚至应该比聊天消息更靠前。

## 25.3 工作机制：从 Agent state 到 UI

官方文档给出的流程很直接：

1. 用户提交请求；
2. Agent 创建计划，并把任务写入 `todos` state；
3. Agent 执行任务时，让每个 todo 在 `pending`、`in_progress`、`completed` 之间变化；
4. `stream.values.todos` 实时更新；
5. 前端根据最新 `todos` 重新渲染任务列表。

可以把数据流理解为：

```mermaid
flowchart LR
    User["用户请求"] --> Agent["Deep Agent"]
    Agent --> Plan["创建计划"]
    Plan --> Todos["todos state"]
    Todos --> Stream["stream.values.todos"]
    Stream --> UI["TodoList UI"]
    Agent --> Update["执行并更新状态"]
    Update --> Todos
```

这个机制的关键点是：前端不需要轮询，也不需要自己维护一份任务状态副本。只要 `stream.values` 是响应式的，UI 就会随着 Agent state 改变而更新。

## 25.4 `todos` 的状态模型

官方页面使用三个基本状态：

| 状态 | 含义 | UI 表达 |
| --- | --- | --- |
| `pending` | 任务已在计划中，但尚未开始 | 灰色、空心标记、低视觉权重 |
| `in_progress` | 当前正在执行 | 高亮、脉冲动画、强调当前焦点 |
| `completed` | 任务已完成 | 绿色、勾选、删除线或降低视觉权重 |

这个状态模型看起来简单，但它非常重要。它把 Agent 的内部执行过程转成用户可以快速理解的任务板。用户不需要阅读长段推理，也能知道系统当前处于哪个阶段。

在工程上，建议保持状态集合克制。除非产品确实需要，不要一开始就引入大量状态，比如 `blocked`、`skipped`、`retrying`、`cancelled`。状态越多，后端更新逻辑和前端视觉语义越复杂。可以先用三个基础状态跑通主流程，再根据真实场景扩展。

## 25.5 设置 `useStream`

Todo list pattern 仍然使用 `useStream`。官方文档指出，这里不需要特殊配置，只要把 stream 指向 agent，并从 `stream.values` 中读取 `todos`。

React 版本的基本形态如下：

```tsx
import { useStream } from "@langchain/react";

const AGENT_URL = "http://localhost:2024";

export function TodoAgent() {
  const stream = useStream<typeof myAgent>({
    apiUrl: AGENT_URL,
    assistantId: "deep_agent_todo_list",
  });

  const todos = stream.values?.todos ?? [];

  return (
    <div>
      <TodoList todos={todos} />
      {stream.messages.map((message) => (
        <Message key={message.id} message={message} />
      ))}
    </div>
  );
}
```

这里有两个细节值得注意。

第一，`todos` 来自 `stream.values`，不是来自 messages。它是 Agent state 的直接投影。

第二，`todos` 和 `stream.messages` 可以同时存在。todo list 负责表达进度，messages 负责表达对话和最终说明。不要让聊天消息承担所有 UI 职责。

## 25.6 构建 `TodoList` 组件

Todo list 组件的职责包括：统计完成数量、计算进度百分比、渲染进度条、渲染每个 todo item。

一个简化结构可以写成：

```tsx
function TodoList({ todos }: { todos: Todo[] }) {
  const completed = todos.filter((todo) => todo.status === "completed").length;
  const percentage = todos.length
    ? Math.round((completed / todos.length) * 100)
    : 0;

  return (
    <section>
      <header>
        <h2>Agent Progress</h2>
        <span>{completed}/{todos.length} tasks</span>
      </header>

      <ProgressBar percentage={percentage} />

      <ul>
        {todos.map((todo, index) => (
          <TodoItem key={index} todo={todo} />
        ))}
      </ul>
    </section>
  );
}
```

真实产品里，`key={index}` 只适合示例。如果 todo 对象有稳定 `id`，应优先使用 `todo.id`。这样在任务重新排序、插入或删除时，前端状态不会被错误复用。

## 25.7 Progress bar：让整体进度一眼可见

进度条不是为了精确预测剩余时间，而是为了降低用户等待的不确定性。对用户来说，`67% complete` 这样的数字比“正在处理，请稍候”更可理解。

进度条的核心计算来自 completed count：

```tsx
function ProgressBar({ percentage }: { percentage: number }) {
  return (
    <div>
      <div>
        <span>Progress</span>
        <span>{percentage}%</span>
      </div>
      <div>
        <div style={{ width: `${percentage}%` }} />
      </div>
    </div>
  );
}
```

在视觉设计上，进度条应该稳定、克制、可扫描。它不需要复杂动画，但状态变化最好有轻微过渡，让用户感觉 Agent 的执行是连续推进的。

## 25.8 Todo item：把任务状态做成可读的视觉语言

单个 todo item 需要表达三件事：任务内容、当前状态、视觉优先级。官方示例使用不同 icon、颜色和文字样式来区分状态。

```tsx
function TodoItem({ todo }: { todo: Todo }) {
  const config = {
    pending: {
      icon: "○",
      textClass: "text-gray-600",
    },
    in_progress: {
      icon: "◉",
      textClass: "text-amber-800",
    },
    completed: {
      icon: "✓",
      textClass: "text-green-800 line-through",
    },
  };

  const style = config[todo.status];

  return (
    <li>
      <span>{style.icon}</span>
      <span className={style.textClass}>{todo.content}</span>
    </li>
  );
}
```

`in_progress` 项可以使用轻微的 pulse 动画，但不要让所有状态都动起来。动画应该只指向当前焦点，否则会让 UI 显得嘈杂。

对于 completed 项，删除线和降低视觉权重是合理的，因为它们已经不是当前注意力中心。但不要完全隐藏已完成任务。已完成任务仍然提供进度证据，让用户知道 Agent 不是停在原地。

## 25.9 直接从 `todos` 派生进度指标

进度指标应该从 `todos` 数组派生，而不是维护另一份手动状态。

```ts
const todos = stream.values?.todos ?? [];

const completed = todos.filter((todo) => todo.status === "completed").length;
const inProgress = todos.filter((todo) => todo.status === "in_progress").length;
const pending = todos.filter((todo) => todo.status === "pending").length;
const percentage = todos.length
  ? Math.round((completed / todos.length) * 100)
  : 0;
```

这种派生方式有两个好处。首先，数据源单一，减少不一致。其次，`stream.values` 更新时，所有指标自然重新计算，不需要额外刷新逻辑。

在更复杂的产品中，可以继续派生：

- 当前任务：第一个 `in_progress` item；
- 剩余任务数：`pending + inProgress`；
- 是否完成：`todos.length > 0 && completed === todos.length`；
- 是否卡住：某个 `in_progress` 状态持续过久；
- 分组进度：按任务类别或 subagent 分组统计。

这些扩展仍然应该从同一份 `todos` state 派生，避免前端自己创造第二套事实来源。

## 25.10 与聊天消息组合

Todo list 可以和普通聊天界面一起工作。官方建议的布局是：todo list 作为 persistent sidebar 或 header panel，聊天消息放在下方或旁边。

```tsx
function TodoAgentLayout() {
  const stream = useStream<typeof myAgent>({
    apiUrl: AGENT_URL,
    assistantId: "deep_agent_todo_list",
  });

  const todos = stream.values?.todos ?? [];

  return (
    <div>
      {todos.length > 0 && <TodoList todos={todos} />}

      <main>
        {stream.messages.map((message) => (
          <Message key={message.id} message={message} />
        ))}
      </main>

      <ChatInput
        onSubmit={(text) =>
          stream.submit({ messages: [{ type: "human", content: text }] })
        }
        isLoading={stream.isLoading}
      />
    </div>
  );
}
```

关键原则是：todo list 应该在用户等待时保持可见。如果它被放到聊天记录深处，用户滚动后就看不到进度；这会削弱它作为进度面板的价值。

常见布局可以分为三类：

| 布局 | 适合场景 | 注意点 |
| --- | --- | --- |
| 顶部进度面板 | 单任务、移动端、报告生成 | 不要占用过多垂直空间 |
| 右侧 sidebar | 桌面端、长任务、多步骤流程 | 宽度要足够显示任务内容 |
| 折叠抽屉 | 任务很多但用户只偶尔查看 | 当前 `in_progress` 应保持可见 |

## 25.11 空状态与加载状态

在 Agent 创建计划之前，`todos` 可能为空。官方文档建议：如果没有 todos 且不在 loading，就不要显示空组件；如果正在 loading 且 todos 为空，可以显示“Agent 正在创建计划”的状态。

```tsx
function TodoList({
  todos,
  isLoading,
}: {
  todos: Todo[];
  isLoading: boolean;
}) {
  if (todos.length === 0 && !isLoading) {
    return null;
  }

  if (todos.length === 0 && isLoading) {
    return <div>Agent is creating a plan...</div>;
  }

  return <div>{/* render full todo list */}</div>;
}
```

这个细节影响用户体验。空白列表会让用户误以为系统没有计划；一直显示 loading 又会让界面显得卡住。更好的做法是根据状态区分：

- 尚未开始：不显示 todo list；
- 正在创建计划：显示轻量 loading；
- 已有 todos：显示完整进度；
- 任务完成：保留摘要，弱化已完成项；
- 任务失败：在对应任务旁显示错误或中断状态。

## 25.12 适用场景

Todo list pattern 适合任何“Agent 在执行结构化计划”的场景。

| 场景 | Todo list 如何帮助用户 |
| --- | --- |
| Project planning | 展示项目被拆成哪些任务，以及执行到哪一步 |
| Research workflows | 把每个研究问题变成可追踪任务 |
| Data processing | 展示 ingestion、validation、transformation、export 等步骤 |
| Onboarding flows | 逐项检查配置、授权、初始化和验证步骤 |
| Report generation | 把收集数据、分析趋势、撰写摘要、格式化输出拆成任务 |

这些场景的共同点是：用户需要信任 Agent 正在按计划推进。Todo list 提供的是过程透明度，而不仅是最终结果。

## 25.13 最佳实践

第一，todo list 要足够醒目。对于计划型 Agent，它是主要进度指示器，不应该被埋在页面底部。

第二，状态变化要有轻微动画。背景色、透明度、文字装饰和进度条宽度的过渡，可以让执行过程更清晰。但动画应该服务于状态理解，而不是制造视觉噪声。

第三，通常只高亮一个 `in_progress` 项。大多数 Agent 一次只执行一个当前任务；如果多个任务同时高亮，用户会难以判断真正焦点。如果后端确实并行执行，可以按 subagent 或任务组明确区分。

第四，completed 项应降低视觉权重。任务越多，已完成项越应该退到背景，让用户关注仍在进行的工作。

第五，要显示进度百分比。一个明确数字比模糊文案更容易被快速理解。

第六，保持与 `stream.values` 同步。不要额外添加手动 polling 或刷新按钮；如果你发现必须轮询，说明前端没有正确接入 streaming state。

## 25.14 常见失败模式

第一个失败模式是从 messages 中解析 todos。这样做非常脆弱，因为自然语言格式可能变化，模型也可能改写任务列表。应让 Agent 写入结构化 `todos` state。

第二个失败模式是前端维护独立 todo 状态。只要前端自己复制和修改任务数组，就可能与后端 state 不一致。前端可以派生指标，但不应创造第二份事实来源。

第三个失败模式是空状态处理粗糙。计划尚未生成、正在生成、没有计划、任务完成，这些状态看起来都可能是“todos 为空”，但它们的用户含义不同。

第四个失败模式是所有 completed 项仍然占据同样视觉权重。任务一多，用户会被已完成内容淹没，看不到当前正在发生什么。

第五个失败模式是把 todo list 当成静态装饰。它应该实时变化，并且变化应与 Agent state 同步。如果用户看不到状态转移，todo list 就失去了进度面板的意义。

## 25.15 与前面章节的关系

本章和第 24 章 Subagent Streaming 是互补关系。Subagent cards 展示“谁在工作、如何工作”；todo list 展示“计划是什么、进度到哪里”。二者可以同时出现在一个 Deep Agent UI 中。

本章也延续第 23 章的核心判断：Deep Agent UI 的关键数据不只有 messages。`stream.values.todos` 说明，Agent state 可以直接驱动 UI。只要状态建模清晰，前端就可以构建聊天之外的交互界面。

从工程角度看，todo list 是最值得优先实现的 Deep Agent 前端组件之一。它成本低、收益高，能显著改善用户对长任务的理解和信任。

## 本章小结

Todo list pattern 把 Deep Agent 的计划执行过程从黑盒变成可见进度。Agent 把任务写入 `todos` state，前端通过 `stream.values.todos` 实时读取，并渲染任务状态、进度条和当前执行项。

这个模式的本质是 state-driven UI。聊天消息仍然重要，但它不应该承担所有交互职责。对于计划型 Agent，todo list 应作为用户理解执行进度的主界面之一。

读完本章后，读者应该理解：Deep Agent 前端可以直接由 Agent state 驱动；`todos` 提供了计划、状态和进度的结构化表达；优秀的 todo list UI 应该清晰、实时、克制，并且始终与 `stream.values` 保持同步。

## 参考资料

- https://docs.langchain.com/oss/python/deepagents/frontend/todo-list
- https://docs.langchain.com/oss/python/deepagents/frontend/overview
- https://docs.langchain.com/oss/python/deepagents/frontend/subagent-streaming
- https://docs.langchain.com/oss/python/deepagents/event-streaming
- https://reference.langchain.com/javascript/langchain-react/index/useStream
