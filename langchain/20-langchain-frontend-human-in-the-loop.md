# 第 20 章 Human-in-the-Loop UI：把高风险 Agent 动作变成可审批流程

## 导读

这一章对应 LangChain 官方文档中的 Human-in-the-Loop 页面。前几章已经讲过 Tool calling UI 和 Headless tools：前端可以观察工具调用，也可以在浏览器中执行某些工具。本章关注更高风险的场景：当 Agent 准备发送邮件、删除记录、执行金融交易、提交订单、写入生产系统时，不能让它无监督执行。

Human-in-the-Loop，简称 HITL，是 Agent 系统中的人工审查机制。它让 Agent 在关键动作前暂停，把待执行动作、参数和说明交给人类，由人选择 approve、reject、edit 或 respond。用户做出决策后，前端通过 resume command 恢复 Agent，Agent 从原暂停点继续，而不是从头重放整个任务。

本章的重点是前端实现：`stream.interrupt` 如何出现，`HITLRequest` 如何组织待审批动作，四种 decision type 分别表达什么语义，多动作审批如何收集决策，自定义 interrupt form 如何构建，以及怎样把已审批卡片写入 durable transcript。

## 20.1 本章要解决的问题

Agent 自动化越深入，越需要清晰的人类控制点。下面这些动作通常不应无监督执行：

| 动作类型 | 风险 |
| --- | --- |
| 发送邮件或消息 | 语气、对象、内容可能错误，且会影响外部关系 |
| 删除或修改记录 | 数据不可恢复，或恢复成本高 |
| 执行支付、退款、转账 | 金钱损失与合规风险 |
| 创建订单、预订航班、提交表单 | 会触发真实业务流程 |
| 执行 Shell 或部署命令 | 可能影响生产系统 |
| 访问敏感客户资料 | 涉及隐私和权限 |

HITL 的前端要解决四个问题：

- 让用户知道 Agent 想做什么，以及为什么。
- 给用户清晰的决策入口，而不是只展示一段文本说明。
- 在用户刷新、断线或换页面后，审批状态仍然存在。
- 用户决策后，Agent 从暂停点继续，而不是重复前面的模型和工具调用。

这就是为什么 HITL 依赖 LangGraph interrupts 和 checkpoints。中断必须是 durable 的，否则审批流程就只是前端临时状态。

## 20.2 Interrupt 工作机制：暂停不是失败

LangGraph agent 支持 interrupts，也就是显式暂停点。当 Agent 命中 interrupt 时，执行过程会停止，并把一个 payload 交给客户端。前端通过 `useStream` 读取这个 payload，并渲染审批界面。

```mermaid
sequenceDiagram
    participant Agent as Agent Runtime
    participant Stream as useStream
    participant UI as Approval UI
    participant User as Human Reviewer

    Agent-->>Stream: interrupt payload
    Stream-->>UI: stream.interrupt
    UI-->>User: render approve / reject / edit / respond
    User-->>UI: decision
    UI-->>Stream: stream.submit(null, { command: { resume } })
    Stream-->>Agent: resume command
    Agent-->>Stream: continue streaming from paused point
```

这里的“暂停”不是错误，也不是请求失败。它是 Agent 主动把控制权交给人类。因为状态已经 checkpoint，用户刷新页面、换组件、甚至由另一个审查界面处理，都可以从同一个暂停点恢复。

这和普通前端弹窗有本质区别。弹窗只是 UI 状态；interrupt 是运行状态的一部分。

## 20.3 设置 useStream：读取 interrupt 并提交 resume

前端通过 `useStream` 连接带有人类审批能力的 Agent。当后端 graph 命中 interrupt，hook 会把待处理 payload 暴露为 `stream.interrupt`。

```tsx
import { useStream } from "@langchain/react";

const AGENT_URL = "http://localhost:2024";

export function Chat() {
  const stream = useStream<typeof myAgent>({
    apiUrl: AGENT_URL,
    assistantId: "human_in_the_loop",
  });

  const interrupt = stream.interrupt;

  return (
    <div>
      {stream.messages.map((msg) => (
        <Message key={msg.id} message={msg} />
      ))}
      {interrupt && (
        <ApprovalCard
          interrupt={interrupt}
          onRespond={(response) =>
            stream.submit(null, { command: { resume: response } })
          }
        />
      )}
    </div>
  );
}
```

这段代码有两个关键点。

首先，审批 UI 是由 `stream.interrupt` 是否存在驱动的。只要 interrupt 还没被解决，前端就应持续显示待审批内容。

其次，恢复 Agent 的调用是：

```ts
stream.submit(null, { command: { resume: response } });
```

这里第一个参数是新的用户输入；HITL 恢复场景下不需要追加新消息，所以传 `null`。真正重要的是 `command.resume`，它携带用户决策。

## 20.4 HITLRequest：审批卡片的数据结构

当 Agent 暂停时，`stream.interrupt` 中包含一个 `HITLRequest`。官方页面给出的结构如下：

```ts
interface HITLRequest {
  actionRequests: ActionRequest[];
  reviewConfigs: ReviewConfig[];
}

interface ActionRequest {
  name: string;
  args: Record<string, unknown>;
  description?: string;
}

interface ReviewConfig {
  allowedDecisions: ("approve" | "reject" | "edit" | "respond")[];
}
```

可以把它理解为“待审批动作列表”和“每个动作允许哪些决策”。

| 字段 | 前端用途 |
| --- | --- |
| `actionRequests` | Agent 想执行的一个或多个动作 |
| `actionRequests[].name` | 动作名称，例如 `send_email`、`delete_record` |
| `actionRequests[].args` | 结构化参数，前端需要展示并可能允许编辑 |
| `actionRequests[].description` | 人类可读说明，帮助用户理解动作意图 |
| `reviewConfigs` | 每个动作对应的审批配置 |
| `reviewConfigs[].allowedDecisions` | 前端应该展示哪些按钮或表单入口 |

这套结构有一个设计含义：前端不应硬编码所有工具都可以 approve、reject、edit、respond。不同动作允许的决策不同。比如发送邮件可以 edit 内容，删除记录可能只能 approve 或 reject，询问用户偏好则适合 respond。

## 20.5 四种决策语义：Approve、Reject、Edit、Respond

HITL 支持四种 decision type。它们看起来都像按钮，但语义完全不同。

### 20.5.1 Approve：按原样执行

`approve` 表示用户确认动作可以按原始参数执行。

```ts
const response: HITLResponse = {
  decisions: [{ type: "approve" }],
};

stream.submit(null, { command: { resume: response } });
```

这是最简单、最常见的路径。官方最佳实践也建议：如果动作看起来正确，approve 应该是一键完成。

### 20.5.2 Reject：拒绝执行，并告诉 Agent 原因

`reject` 表示工具不执行。用户可以提供拒绝理由，Agent 会收到这条信息，并决定下一步。

```ts
const response: HITLResponse = {
  decisions: [
    {
      type: "reject",
      message: "The email tone is too aggressive. Do not send it.",
    },
  ],
};

stream.submit(null, { command: { resume: response } });
```

如果不传 `message`，后端会使用默认信息告诉模型工具没有执行，并且不要重复相同工具调用，除非用户要求。对有副作用的工具，拒绝理由应该写清楚：是放弃动作、改问用户、还是尝试更安全的替代方案。

### 20.5.3 Edit：修改参数后执行

`edit` 表示用户修改动作参数，然后批准执行。

```ts
const response: HITLResponse = {
  decisions: [
    {
      type: "edit",
      editedAction: {
        name: actionRequest.name,
        args: {
          ...actionRequest.args,
          subject: "Updated subject line",
          body: "Revised email body with softer language.",
        },
      },
    },
  ],
};

stream.submit(null, { command: { resume: response } });
```

前端必须校验编辑后的参数结构。不要把用户手写 JSON 原样提交给后端，至少要检查必填字段、字段类型和工具 schema 约束。

### 20.5.4 Respond：把人工回复作为工具结果

`respond` 用于 ask-user 风格工具。用户提供的 `message` 会作为工具结果返回给 Agent，工具本身不会执行。

```ts
const response: HITLResponse = {
  decisions: [{ type: "respond", message: "Blue." }],
};

stream.submit(null, { command: { resume: response } });
```

不要用 `respond` 来拒绝动作。因为 `respond` 会被模型视为成功的工具结果。如果你想表达“不允许执行”，应使用 `reject`。

## 20.6 ApprovalCard：UI 可以拆分，resume 必须完整

官方页面提醒：UI 可以把每个动作拆成独立 card，但 resume payload 是一个完整 `HITLResponse`，其中要为每个 pending action 提供一个 decision。

```ts
async function approveAll() {
  const resume: HITLResponse = {
    decisions: actionRequests.map(() => ({ type: "approve" })),
  };
  await stream.submit(null, { command: { resume } });
}

async function editOne(index: number, editedArgs: Record<string, unknown>) {
  const originalAction = actionRequests[index];
  const resume: HITLResponse = {
    decisions: actionRequests.map((_, i) =>
      i === index
        ? {
            type: "edit",
            editedAction: { name: originalAction.name, args: editedArgs },
          }
        : { type: "approve" },
    ),
  };
  await stream.submit(null, { command: { resume } });
}
```

这说明前端状态要能表达“每个动作的决策”。即使 UI 允许用户单独编辑某个动作，最终也要提交完整数组。否则后端不知道其它 pending actions 应该如何处理。

## 20.7 Resume Flow：恢复后 interrupt 会清空

用户提交决策后，完整流程如下：

1. 前端调用 `stream.submit(null, { command: { resume: hitlResponse } })`。
2. `useStream` 把 resume command 发送到 LangGraph backend。
3. Agent 接收 `HITLResponse` 并继续执行。
4. 每个 decision 决定对应 action 的后续行为。
5. `stream.interrupt` 重置为 `null`，streaming 继续。

这意味着审批卡片如果只依赖 `stream.interrupt` 渲染，那么恢复后它会消失。这对简单审批没问题，但对复杂审批场景可能不够好。比如用户批准退款后，希望在对话历史中继续看到“已批准退款、金额、理由、审批人”。

因此，复杂 HITL UI 需要把已解决的审批卡片写入 durable transcript。后面会讲 `respond(decision, { update })` 的做法。

## 20.8 多个 Pending Actions：先收集，再一次性提交

一个 interrupt 可以包含多个 `actionRequests`。例如 Agent 同时想发送邮件、更新 CRM、创建任务。前端应为每个 action 渲染 card，并在所有 action 都有 decision 后再提交。

```tsx
function MultiActionReview({
  interrupt,
  onRespond,
}: {
  interrupt: { value: HITLRequest };
  onRespond: (response: HITLResponse) => void;
}) {
  const [decisions, setDecisions] = useState<
    Record<number, HITLResponse["decisions"][number]>
  >({});

  const request = interrupt.value;
  const allDecided =
    Object.keys(decisions).length === request.actionRequests.length;

  return (
    <div>
      {request.actionRequests.map((action, i) => (
        <SingleActionCard
          key={i}
          action={action}
          config={request.reviewConfigs[i]}
          onDecide={(decision) =>
            setDecisions((prev) => ({ ...prev, [i]: decision }))
          }
        />
      ))}
      {allDecided && (
        <button
          onClick={() =>
            onRespond({
              decisions: request.actionRequests.map((_, i) => decisions[i]),
            })
          }
        >
          Submit All Decisions
        </button>
      )}
    </div>
  );
}
```

多动作审批要特别注意索引对齐。`actionRequests[i]` 应对应 `reviewConfigs[i]` 和 `decisions[i]`。如果 UI 支持排序、筛选或分组，必须保留原始索引或稳定 ID，避免把一个动作的 decision 应用到另一个动作上。

## 20.9 自定义 Interrupt Form：当通用按钮不够用

`HumanInTheLoopMiddleware` 适合通用 approve、reject、edit、respond 卡片。但有些动作需要专门表单：

- 预订航班要选择舱位、保险、乘客信息。
- 审批退款要核对金额、原因、退款渠道。
- 审核社交媒体内容要编辑文案、选择发布时间。
- 批准采购要填写预算科目和审批备注。

这时可以在工具内部直接调用 `interrupt()`，让 payload 描述前端应该渲染的 form。

```ts
export interface FormField {
  name: string;
  label: string;
  type: "select" | "checkbox" | "textarea" | "currency";
  options?: string[];
  default?: unknown;
}

export interface ReviewDecision {
  approved: boolean;
  values?: Record<string, unknown>;
}

export interface InterruptCard {
  formType: "flight-booking" | "refund-approval" | "content-review";
  tool: string;
  title: string;
  context: Record<string, unknown>;
  fields: FormField[];
  resolved?: boolean;
  decision?: ReviewDecision;
}
```

工具中断时返回这个 card：

```ts
const decision = interrupt<InterruptCard, ReviewDecision>({
  formType: "flight-booking",
  tool: "book_flight",
  title: "Confirm flight booking",
  context: { origin, destination, date, passengers },
  fields: [
    {
      name: "seatClass",
      label: "Seat class",
      type: "select",
      options: ["Economy", "Premium Economy", "Business"],
      default: "Economy",
    },
    {
      name: "insurance",
      label: "Add trip insurance",
      type: "checkbox",
      default: false,
    },
  ],
});
```

这里的关键是 `formType`。前端可以根据 `formType` 选择不同组件，而不是用一个通用 JSON 编辑器处理所有审批。

## 20.10 让审批卡片留在历史里：respond(decision, { update })

普通 interrupt 被解决后，`stream.interrupt` 会清空，审批卡片会从当前 UI 消失。对于富审批卡片，官方推荐使用 `respond(decision, { update })`：一边 resume interrupt，一边把一个带有 card metadata 的消息写入 state。

```tsx
import { AIMessage } from "langchain";

function handleResolve(decision: ReviewDecision) {
  const resolvedCard = { ...card, resolved: true, decision };
  const cardMessage = new AIMessage({
    content: `Review ${decision.approved ? "approved" : "declined"}.`,
    response_metadata: { cards: resolvedCard },
  });

  stream.respond(decision, {
    update: { messages: [cardMessage] },
  });
}
```

然后渲染历史消息时，从 `response_metadata.cards` 读回已解决卡片：

```tsx
{stream.messages.map((msg) => {
  const card = (msg.response_metadata as { cards?: InterruptCard })?.cards;
  if (card) return <InterruptForm key={msg.id} card={card} readOnly />;
  return <Message key={msg.id} message={msg} />;
})}
```

这一步很重要。审批记录不应只是 transient UI state。把 resolved card 写入消息历史后，它能在刷新后保留，也能被其他组件读取，还能成为审计链的一部分。

## 20.11 UI 布局：Inline、Queue、Dashboard、Modal

官方页面指出，前端 SDK 会把 interrupt 与 thread state 一起保存，因此 UI 可以把审批界面放在不同位置：

| 布局 | 适合场景 |
| --- | --- |
| Inline transcript | 简单聊天应用，审批与对话强相关 |
| Review queue | 多个任务集中待审，适合运营或客服后台 |
| Admin dashboard | 审批人不是发起用户，需要跨 thread 管理 |
| Blocking modal | 必须立即做出决定，不能继续其它操作 |

不要默认所有 HITL 都用弹窗。弹窗适合必须立即处理的高风险动作，但不适合长任务和异步审批。对于企业 Agent，审批队列和审计 dashboard 往往更符合真实工作流。

## 20.12 审计与超时：HITL 是业务流程，不只是交互组件

官方最佳实践提到要记录所有决策，并设置合理超时。这里需要强调：HITL 本质上是业务流程的一部分。

一个生产级 HITL 记录至少应该包含：

| 字段 | 说明 |
| --- | --- |
| thread / run id | 关联具体 Agent 执行 |
| action name | 被审批的动作 |
| original args | 原始参数，必要时脱敏 |
| decision type | approve、reject、edit、respond |
| edited args / message | 用户修改或拒绝理由 |
| reviewer | 审批人身份 |
| timestamp | 审批时间 |
| result | 工具最终是否执行成功 |

超时也需要设计。长时间没人审批时，系统可以继续等待、提醒审批人、自动拒绝、升级到管理员，或让 Agent 向用户说明任务暂停。不要让 run 无限期悬挂而没有可见状态。

## 20.13 与前面章节的关系

HITL UI 连接了多个前端与后端概念：

| 章节 | 与 HITL 的关系 |
| --- | --- |
| Tool calling UI | HITL 审批的通常是工具调用前的动作 |
| Headless tools | 客户端工具也可能需要人类确认 |
| Middleware built-in | `HumanInTheLoopMiddleware` 是通用 HITL 入口 |
| Custom middleware | 可用自定义 hook 或 interrupt 构建更复杂控制 |
| Checkpointers | 暂停和恢复依赖 durable checkpoint |
| Interrupts | HITL 的底层暂停机制 |
| Streaming | 恢复后继续从同一 run streaming |
| Time travel | 审批前后的状态可以成为可审计 checkpoint |

这说明 HITL 不是孤立前端页面，而是 Agent runtime、state、工具执行和用户界面的交汇点。

## 20.14 实现检查表

构建 Human-in-the-Loop UI 时，可以按以下清单检查：

| 检查项 | 要求 |
| --- | --- |
| 后端使用 checkpoint | interrupt 后可恢复 |
| 前端读取 `stream.interrupt` | 中断出现时持续显示审批 UI |
| 展示完整上下文 | 动作名、description、args、风险说明 |
| 按 `allowedDecisions` 显示按钮 | 不展示后端不允许的决策 |
| 四种 decision 语义清晰 | approve、reject、edit、respond 不混用 |
| 编辑参数有校验 | 符合工具 schema 后再提交 |
| 多动作审批索引正确 | 每个 action 都有对应 decision |
| 使用 `stream.submit` 或 `stream.respond` 恢复 | resume payload 完整 |
| 已审批记录可持久化 | 必要时写入 messages 或审计表 |
| 有超时和提醒策略 | 长时间 pending 不应隐形悬挂 |
| 敏感信息脱敏 | 参数和错误信息按权限展示 |

这份清单能帮助区分真正的 HITL 流程和普通“确认弹窗”。真正的 HITL 必须能暂停、持久化、审查、恢复和审计。

## 本章小结

Human-in-the-Loop UI 让 Agent 的高风险动作进入可审批流程。Agent 命中 interrupt 后暂停，`useStream` 暴露 `stream.interrupt`，前端渲染审批卡片，用户选择 approve、reject、edit 或 respond，然后通过 `stream.submit(null, { command: { resume } })` 恢复运行。对于复杂表单，可以直接从工具内部 `interrupt()`，让 payload 描述自定义 card；对于需要保留审批记录的场景，可以用 `respond(decision, { update })` 把 resolved card 写入 durable transcript。

本章最重要的工程结论是：HITL 不是前端弹窗，而是基于 LangGraph interrupts 和 checkpoints 的可恢复控制流。前端要做的不只是展示按钮，而是呈现上下文、收集决策、校验修改、恢复 run、保留审计记录，并让用户清楚知道 Agent 的哪些动作被人类批准或阻止。

## 参考资料

- LangChain Docs: Human-in-the-Loop, https://docs.langchain.com/oss/python/langchain/frontend/human-in-the-loop
- LangChain Docs: Frontend overview, https://docs.langchain.com/oss/python/langchain/frontend/overview
- LangChain Docs: Tool calling, https://docs.langchain.com/oss/python/langchain/frontend/tool-calling
- LangChain Docs: Headless tools, https://docs.langchain.com/oss/python/langchain/frontend/headless-tools
- LangChain Docs: Middleware overview, https://docs.langchain.com/oss/python/langchain/middleware/overview
- LangChain Docs: Prebuilt middleware, https://docs.langchain.com/oss/python/langchain/middleware/built-in
- LangGraph Docs: Interrupts, https://docs.langchain.com/oss/python/langgraph/interrupts
- LangGraph Docs: Checkpointers, https://docs.langchain.com/oss/python/langgraph/checkpointers
