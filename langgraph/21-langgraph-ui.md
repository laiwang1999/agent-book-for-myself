# 第 21 章 Agent Chat UI：为 LangGraph Agent 提供可用的对话前端

## 导读

这一章对应 LangGraph 官方文档中的 Agent Chat UI 页面。前面一章介绍的是 LangSmith Studio：它是开发者调试 Agent 的工作台。本章的 Agent Chat UI 则更接近用户界面：它是一个开源 Next.js 应用，用于和 LangChain / LangGraph Agent 进行实时对话。

Agent Chat UI 的定位不是 graph runtime，也不是 observability 平台。它是一个前端应用：负责展示聊天消息、tool call、tool result、interrupt，以及 time-travel debugging 和 state forking 这类交互能力。对 Agent 工程来说，它解决的是“已有 Agent Server 之后，如何快速给人一个能用的聊天界面”。

## 21.1 本章要解决的问题

开发者写完 Agent 后，经常会遇到一个现实问题：后端已经可以通过 API 调用，但缺少一个可用的 UI。

如果从零做 UI，需要处理很多细节：

- 消息列表渲染。
- 实时流式输出。
- tool call 与 tool result 展示。
- interrupt / human-in-the-loop 的交互入口。
- thread 恢复。
- time travel 和 state fork。
- 本地 Agent Server 与 deployed Agent URL 的配置。

Agent Chat UI 的价值是提供一个现成起点。它可以连接任何 LangChain agent，并自动识别一些 LangGraph 运行时特征。

## 21.2 Agent Chat UI 是什么

官方文档把 Agent Chat UI 描述为一个 Next.js application，用于和任意 LangChain agent 交互。它具备：

| 能力 | 说明 |
| --- | --- |
| Conversational interface | 提供聊天式交互界面。 |
| Real-time chat | 支持实时对话体验。 |
| Tool visualization | 自动展示 tool calls 和 tool results。 |
| Time-travel debugging | 支持从历史状态探索替代路径。 |
| State forking | 支持基于已有 thread 分叉状态。 |
| Local / deployed connection | 可以连接本地 Agent Server 或部署后的 agent。 |
| Open source | 可以按业务需要改造。 |

这意味着它既能用于开发期快速测试，也能作为产品前端的基础模板。

## 21.3 它和 LangSmith Studio 的区别

Agent Chat UI 和 Studio 都能连接 Agent，但目的不同。

| 工具 | 面向对象 | 主要用途 |
| --- | --- | --- |
| LangSmith Studio | 开发者 | 调试 graph、查看 trace、rerun、检查状态。 |
| Agent Chat UI | 用户或应用开发者 | 提供聊天前端、展示工具调用、处理中断交互。 |

Studio 更像调试器，Agent Chat UI 更像产品界面起点。

如果你只想理解 Agent 内部为什么这么运行，用 Studio；如果你想让用户和 Agent 对话，用 Agent Chat UI。实际项目中，两者可以同时存在：开发时用 Studio 调 graph，演示或产品集成时用 Agent Chat UI。

## 21.4 Quick Start：使用 Hosted Version

官方文档给出的最快方式是直接访问 hosted version：

```text
https://agentchat.vercel.app
```

使用步骤：

1. 打开 hosted Agent Chat UI。
2. 输入 agent 的 deployment URL 或 local server address。
3. 开始对话，UI 会自动检测并渲染 tool calls 和 interrupts。

这种方式最适合快速验证：

- Agent Server 是否能被前端连接。
- Graph ID 是否配置正确。
- Tool call 消息是否能显示。
- Interrupt 线程是否能被 UI 识别。
- 本地和部署环境的 API 行为是否一致。

但 hosted UI 不等于你的产品前端。它适合验证和演示，真正上线通常需要本地 fork 或创建自己的 Agent Chat UI 项目。

## 21.5 Local Development：创建本地项目

如果需要自定义 UI 或进行本地开发，可以使用 `npx create-agent-chat-app` 创建项目：

```bash
npx create-agent-chat-app --project-name my-chat-ui
cd my-chat-ui
pnpm install
pnpm dev
```

这会生成一个本地 Next.js 项目。之后你可以修改：

- 页面布局。
- 消息渲染。
- tool call 展示方式。
- interrupt 交互组件。
- 主题和样式。
- 登录、权限、租户选择等业务逻辑。

工程上，建议先用 hosted version 验证 agent 连接，再创建本地项目做定制。这样可以区分问题来源：如果 hosted version 都无法连接，优先排查 Agent Server；如果 hosted version 正常、本地项目异常，再排查前端工程。

## 21.6 连接 Agent 的三个配置项

启动 Agent Chat UI 后，需要配置它连接哪个 Agent。官方文档列出三个输入：

| 配置项 | 含义 |
| --- | --- |
| Graph ID | graph 名称，来自 `langgraph.json` 中的 `graphs` key。 |
| Deployment URL | Agent Server endpoint，本地开发常见为 `http://localhost:2024`。 |
| LangSmith API key | 可选；连接本地 Agent Server 时不需要。 |

例如你的 `langgraph.json` 是：

```json
{
  "graphs": {
    "agent": "./src/agent.py:agent"
  }
}
```

那么 Graph ID 就是：

```text
agent
```

如果本地通过 `langgraph dev` 启动，Deployment URL 通常是：

```text
http://localhost:2024
```

这和上一章 Studio 的本地连接模型一致：前端连接的是 Agent Server，而不是直接 import Python 文件。

## 21.7 Local Agent 与 Deployed Agent

Agent Chat UI 可以连接两类后端：

| 后端 | URL 示例 | 适合场景 |
| --- | --- | --- |
| Local Agent Server | `http://localhost:2024` | 本地开发、调试、演示。 |
| Deployed Agent | 部署后的 agent endpoint | 线上测试、团队共享、产品集成。 |

本地开发时，不需要 LangSmith API key 也能连接 local Agent Server。部署环境中，是否需要 API key 取决于 agent deployment 的鉴权方式和运行环境。

工程上不要把“前端能连上”当成全部验收。还要确认：

- Graph ID 是否正确。
- Agent Server 是否支持所需 endpoint。
- CORS / allowed origins 是否允许前端访问。
- 鉴权方式是否适合浏览器环境。
- 用户输入和 tool result 中的敏感数据是否被正确处理。

## 21.8 自动显示 Interrupted Threads

官方文档说明，配置完成后，Agent Chat UI 会自动 fetch 并展示 agent 中的 interrupted threads。

这和第 14 章 Interrupts 的机制直接相关。Agent 在执行中调用 `interrupt()` 后，会暂停并等待外部输入。UI 如果能发现 interrupted thread，就可以把它呈现为需要用户继续处理的对话。

对 human-in-the-loop 应用来说，这很重要：

- 审批请求可以显示在 UI 中。
- 用户可以看到 Agent 等待哪一步输入。
- UI 可以提交 resume value。
- 对话不必因为暂停而丢失上下文。

因此，Agent Chat UI 不只是普通聊天框。它理解 LangGraph 的中断语义，能把“等待人工输入”变成前端交互。

## 21.9 Tool Call 与 Tool Result 的可视化

Agent Chat UI 开箱支持渲染 tool calls 和 tool result messages。对用户和开发者来说，这能解决一个常见黑盒问题：Agent 为什么给出这个答案。

例如，当 Agent 调用 `search_docs`、`send_email` 或 `lookup_order` 时，UI 可以把工具调用展示出来，而不是只显示最终回复。

这种展示有几个价值：

| 价值 | 说明 |
| --- | --- |
| 可解释性 | 用户能看到 Agent 使用了哪些工具。 |
| 调试 | 开发者能发现参数是否构造错误。 |
| 信任 | 高风险操作前可以让用户确认。 |
| 审计 | 重要操作可以被记录和回看。 |

但生产产品不一定要把所有 tool message 原样展示给用户。官方文档链接了 hiding messages 的自定义资料，说明可以控制哪些消息显示、哪些隐藏。

## 21.10 自定义消息展示

真实产品中，tool call 既有价值，也可能太技术化。

例如：

- `lookup_customer_internal_id` 不适合展示给终端用户。
- 数据库查询结果可能包含敏感字段。
- 多次中间工具调用会让界面噪音过大。
- 某些 tool result 只应该作为模型上下文，不应该显示。

因此，Agent Chat UI 的自定义重点之一是 message rendering。

建议把消息分成几类处理：

| 消息类型 | 建议展示方式 |
| --- | --- |
| 用户消息 | 直接展示。 |
| Assistant 最终回复 | 直接展示。 |
| 安全的 tool call | 可以折叠展示。 |
| 高风险 tool call | 展示并要求确认。 |
| 内部工具调用 | 默认隐藏或仅开发模式显示。 |
| 敏感 tool result | 脱敏、摘要或不展示。 |
| Interrupt payload | 转成明确的表单、按钮或确认框。 |

这也是把 Agent Chat UI 从 demo 变成产品时最需要认真设计的部分。

## 21.11 Time Travel 与 State Forking 的前端意义

官方页面提到 Agent Chat UI 支持 time-travel debugging 和 state forking。前面第 15 章已经解释过后端机制：从历史 checkpoint replay 或 fork，探索另一条执行路径。

在 UI 层，这意味着：

- 用户或开发者可以回到某一步。
- 可以修改某个输入或状态。
- 可以从原 thread 派生新分支。
- 可以比较不同分支结果。

这对调试非常有用，但在产品界面中要谨慎使用。普通用户不一定理解 checkpoint、fork、state 这些概念。如果直接暴露，可能造成困惑。

更好的产品化方式是把它包装为业务动作：

| 技术能力 | 产品表达 |
| --- | --- |
| Time travel | “回到这一步重新尝试” |
| State fork | “基于当前内容创建一个新版本” |
| Interrupt resume | “确认 / 拒绝 / 编辑后继续” |
| Thread history | “历史对话” |

前端的职责是把运行时概念转译为用户能理解的交互。

## 21.12 Generative UI：让 Agent 输出界面

官方页面提到可以在 Agent Chat UI 中使用 generative UI，并链接到 LangGraph 的 generative UI 资料。

Generative UI 的核心思想是：Agent 不只输出文本，还可以输出或触发结构化 UI 组件。例如：

- 表单。
- 表格。
- 图表。
- 卡片。
- 审批控件。
- 多选项决策。

这和普通聊天 UI 的差别是：用户不必在自然语言中完成所有交互。Agent 可以根据任务状态生成合适的界面，让用户通过按钮、输入框或结构化组件继续流程。

在 LangGraph 场景中，generative UI 特别适合和 interrupt 结合：

```mermaid
flowchart LR
  A["Agent 运行"] --> B["interrupt payload"]
  B --> C["前端渲染表单 / 按钮 / 卡片"]
  C --> D["用户提交结构化输入"]
  D --> E["Command(resume=...)"]
```

这会让 human-in-the-loop 更像产品流程，而不是裸露的 JSON payload。

## 21.13 从 Demo 到产品的架构边界

Agent Chat UI 能快速提供可用前端，但上线产品还需要明确架构边界。

至少要考虑：

| 维度 | 需要补充的工程能力 |
| --- | --- |
| Authentication | 谁可以访问哪个 agent / thread。 |
| Authorization | 用户是否有权执行某个 tool 或 resume 某个 interrupt。 |
| Tenant isolation | 多租户场景下 thread 和 memory 不能串。 |
| Data privacy | tool result、memory、trace、UI 展示要脱敏。 |
| Rate limit | 防止前端被滥用触发大量 LLM 调用。 |
| Audit log | 高风险操作需要审计。 |
| Error handling | tool 失败、stream 断开、resume 失败要可恢复。 |
| Branding / UX | 消息、表单、确认流要符合业务场景。 |

也就是说，Agent Chat UI 是优秀起点，但不是完整产品治理方案。

## 21.14 本地调试建议

建议按下面顺序调试 Agent Chat UI：

1. 先用 `langgraph dev` 启动本地 Agent Server。
2. 用 Studio 或 API 确认 Agent Server 能正常运行。
3. 打开 hosted Agent Chat UI，填入 `http://localhost:2024` 和 Graph ID。
4. 确认基础对话、tool call 和 interrupt 能显示。
5. 再创建本地 Agent Chat UI 项目进行定制。
6. 最后接入部署环境、鉴权和业务 UI。

这样可以把问题拆开：

| 失败位置 | 可能原因 |
| --- | --- |
| Agent Server 启动失败 | Python 依赖、`langgraph.json`、环境变量。 |
| Studio 能用但 Chat UI 不能用 | 前端连接配置、CORS、Graph ID。 |
| Hosted UI 能用但本地 UI 不能用 | 本地 Next.js 项目配置或依赖。 |
| 本地能用部署不能用 | Deployment URL、鉴权、跨域、网络策略。 |

清晰的调试顺序能节省大量时间。

## 21.15 本章在整组资料中的位置

Agent Chat UI 是 LangGraph 生产链路中的前端入口。

- 它依赖 Local Server 或 Deployment 提供 Agent endpoint。
- 它和 Interrupts 结合，把暂停恢复变成交互流程。
- 它和 Time Travel 结合，支持历史步骤 rerun 和 state fork。
- 它和 Streaming 结合，提供实时聊天体验。
- 它和 Studio 互补：Studio 面向开发调试，Chat UI 面向用户交互。
- 它和 Observability、Testing、Backward Compatibility 一起构成生产应用闭环。

学完本章后，读者应该能理解：Agent 后端跑通只是第一步。要让人真正使用 Agent，还需要一个能表达消息、工具、中断、历史和结构化交互的前端层。

## 本章小结

Agent Chat UI 是一个开源 Next.js 应用，用于和 LangChain / LangGraph Agent 进行实时对话。它可以通过 hosted version 快速连接本地或部署后的 Agent Server，也可以用 `npx create-agent-chat-app` 创建本地项目进行定制。连接时需要提供 Graph ID、Deployment URL，必要时提供 LangSmith API key。

它的核心价值是把 Agent 的运行时行为前端化：实时消息、tool call、tool result、interrupt、time travel 和 state fork 都可以被展示或转成用户交互。但生产化时仍要补上鉴权、租户隔离、隐私、审计、错误处理和自定义消息展示。把 Agent Chat UI 当作产品前端起点，而不是把它当作完整生产治理方案。

## 参考资料

- LangChain Docs: [Agent Chat UI](https://docs.langchain.com/oss/python/langgraph/ui)
- GitHub: [Agent Chat UI](https://github.com/langchain-ai/agent-chat-ui)
- Agent Chat UI Hosted App: [agentchat.vercel.app](https://agentchat.vercel.app)
- LangChain Docs: [LangSmith Studio](https://docs.langchain.com/oss/python/langgraph/studio)
- LangChain Docs: [Local server](https://docs.langchain.com/oss/python/langgraph/local-server)
- LangChain Docs: [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- LangChain Docs: [Use time-travel](https://docs.langchain.com/oss/python/langgraph/use-time-travel)
