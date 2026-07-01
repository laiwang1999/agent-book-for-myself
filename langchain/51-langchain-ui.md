# 第 51 章 Agent Chat UI：把 LangChain Agent 接到可交互聊天界面

## 导读

这一章对应 LangChain 官方文档中的 Agent Chat UI 页面。前面几章讲了 Studio、Test 和 Evals，关注的是开发者如何调试、测试和评估 Agent。本章转向用户交互层：当 Agent 已经可以在本地或云端运行后，如何给它一个可用的聊天界面，让用户能看到模型回复、tool calls、interrupts 和执行状态。

Agent Chat UI 是一个开源 Next.js 应用，用于和任意 LangChain agent 交互。它可以连接本地 Agent Server，也可以连接已部署的 Agent endpoint。它支持实时聊天、tool visualization、time-travel debugging、state forking，并且可以自动检测和渲染 tool calls 与 interrupts。

本章不会把 Agent Chat UI 当成“漂亮前端模板”来讲，而是把它放在 Agent 系统架构中理解：它是连接用户与 LangChain Agent Runtime 的前端壳，负责把复杂 Agent 执行过程转成可交互、可观察、可恢复的用户体验。

## 51.1 本章要解决的问题

Agent 系统不只是后端 API。用户需要一个界面来输入问题、查看回复、理解工具执行、处理人工确认、恢复被中断的会话。尤其是当 Agent 具有 tool calls、human-in-the-loop、time travel、state forking 等能力时，普通文本框远远不够。

Agent Chat UI 要解决的是这些前端交互问题：

- 用户如何连接本地或远程 Agent；
- 如何显示实时聊天消息；
- 如何展示 tool call 和 tool result；
- 如何处理 interrupted threads；
- 如何支持 time-travel debugging 和 state forking；
- 如何在最少前端工程投入下体验 LangChain Agent；
- 如何在需要时把开源 UI 改造成自己的产品界面。

这意味着 Agent Chat UI 不只是 demo。对于开发者来说，它是快速试用和调试 Agent 的前端；对于产品团队来说，它是一个可以改造的开源起点。

## 51.2 Agent Chat UI 在系统中的位置

LangChain 文档明确说，Agent Chat UI 可以连接任何 LangChain agent。它本身不负责执行 Agent，而是连接到 Agent Server endpoint。

可以把架构理解为：

```mermaid
flowchart LR
    A["用户浏览器"] --> B["Agent Chat UI<br/>Next.js app"]
    B --> C["Agent Server endpoint"]
    C --> D["LangChain agent / LangGraph graph"]
    D --> E["Tools / Stores / Checkpointers / External APIs"]
```

其中：

| 组件 | 职责 |
| --- | --- |
| Agent Chat UI | 聊天界面、tool 可视化、interrupt thread 展示、用户输入 |
| Agent Server | 对外暴露 LangChain agent 或 LangGraph graph |
| Agent / Graph | 执行模型调用、工具调用、状态更新 |
| Tools / Stores | 访问外部系统、记忆和业务资源 |

这个分层很重要。前端不应该重新实现 Agent 逻辑。它只负责展示和交互；执行、状态、工具权限和持久化仍然属于 Agent Server 和 LangGraph runtime。

## 51.3 Agent Chat UI 与 Studio 的区别

上一章附近的 LangSmith Studio 也是界面，但它和 Agent Chat UI 的定位不同。

| 工具 | 主要对象 | 主要目的 |
| --- | --- | --- |
| LangSmith Studio | 开发者 | 本地可视化调试 Agent，查看 trace、prompt、state |
| Agent Chat UI | 用户或应用开发者 | 提供聊天界面，与本地或已部署 Agent 交互 |

Studio 更像开发调试工作台；Agent Chat UI 更像产品交互界面或 demo 应用。

二者可以配合使用。开发时用 Studio 检查内部执行轨迹；要给用户、团队成员或产品经理体验 Agent 时，用 Agent Chat UI 连接同一个本地 server 或部署 endpoint。

## 51.4 Quick Start：使用托管版本最快体验

官方文档推荐最快方式是使用 hosted version：

1. 打开 Agent Chat UI 托管站点。
2. 输入你的 deployment URL 或 local server address。
3. 开始聊天，UI 会自动检测并渲染 tool calls 和 interrupts。

托管版本适合快速验证 Agent 行为。你不需要克隆前端项目，也不需要安装 Node.js 依赖，只要有一个可访问的 Agent Server endpoint。

对于本地开发，常见 endpoint 是：

```text
http://localhost:2024
```

这通常来自 `langgraph dev` 启动的本地 Agent Server。对于部署后的 Agent，则填写部署平台提供的 endpoint。

## 51.5 Local Development：本地运行和定制 UI

如果需要定制界面或做本地前端开发，可以用 `npx create-agent-chat-app` 创建项目。

官方命令：

```bash
npx create-agent-chat-app --project-name my-chat-ui
cd my-chat-ui
pnpm install
pnpm dev
```

这会创建一个可运行的 Next.js 应用。它适合：

- 修改界面风格；
- 添加业务导航或品牌元素；
- 定制消息渲染；
- 集成登录和权限；
- 把 Agent Chat UI 嵌入更大的产品；
- 调整 tool calls、interrupts 和 generative UI 的展示方式。

如果只是体验 Agent，不需要本地开发；如果要做产品化前端，建议本地克隆并掌握项目结构。

## 51.6 连接 Agent：Graph ID、Deployment URL 与 LangSmith API key

Agent Chat UI 启动后，需要配置三个核心信息。

| 配置项 | 含义 |
| --- | --- |
| Graph ID | graph 名称，通常来自 `langgraph.json` 中 `graphs` 字段 |
| Deployment URL | Agent Server endpoint，例如 `http://localhost:2024` 或部署后的 URL |
| LangSmith API key | 可选；连接某些部署环境或 LangSmith 相关能力时使用 |

Graph ID 是很多人容易忽略的字段。如果 `langgraph.json` 里写的是：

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

Deployment URL 则是 Agent Server 的地址。它不是前端地址，而是后端 Agent 服务地址。

LangSmith API key 在连接 local Agent server 时不是必需的。这个区别很重要：本地开发时可以只填本地 server 地址和 graph ID；连接远程部署或 LangSmith 相关服务时，可能需要 key。

## 51.7 Tool calls 与 tool results 的可视化

Agent Chat UI 开箱支持渲染 tool calls 和 tool result messages。这对 Agent 应用非常关键。

普通聊天界面通常只显示用户消息和模型回复。但 Agent 的执行过程可能包含：

- 模型决定调用哪个 tool；
- tool 参数是什么；
- tool 返回了什么；
- tool 是否失败；
- 后续模型如何使用 tool result。

如果这些都隐藏起来，用户很难理解 Agent 为什么给出某个答案，也无法判断工具是否真的执行。Agent Chat UI 把这些中间步骤可视化，让聊天过程更透明。

这对于内部工具、数据查询、代码分析、客服流程尤其重要。用户不仅要看到最终答案，还要知道 Agent 是否查询了正确来源、执行了正确动作。

## 51.8 Interrupt threads：把 Human-in-the-loop 暴露给 UI

文档提到，Agent Chat UI 配置完成后会自动 fetch and display interrupted threads。这个能力与 Human-in-the-loop 章节直接相关。

当 Agent 执行过程中触发 interrupt，例如高风险工具调用需要人工审批，后端 graph 会暂停并保存状态。前端需要把这个暂停状态展示给用户或审核人，让他们提供 decision，然后恢复执行。

Agent Chat UI 对 interrupted threads 的支持意味着：

- 用户可以看到哪些会话等待处理；
- 前端可以展示待审核动作；
- 审核后可以恢复 Agent；
- 被暂停的流程不会在 UI 中变成“卡住”状态。

这也是 Agent Chat UI 相比普通聊天 UI 的重要差异。它理解 LangGraph Agent 的状态模型，而不是只把后端当成一问一答 API。

## 51.9 Time-travel debugging 与 state forking

文档提到 Agent Chat UI 支持 time-travel debugging 和 state forking。这两个概念来自 LangGraph 的状态和 checkpoint 能力。

| 能力 | 含义 | 价值 |
| --- | --- | --- |
| Time-travel debugging | 回到某个历史执行状态查看或继续 | 调试复杂执行路径 |
| State forking | 从某个历史状态分叉出新路径 | 比较不同用户输入或恢复策略 |

对于开发和产品验证，这些能力很有用。例如一个 Agent 在第三步调用了错误工具。你可以回到该步骤前，修改输入或选择不同路径，观察后续执行是否改善。

对于用户体验，state forking 也能支持“试试看另一个方案”。用户可以在某个决策点分叉，不破坏原有线程。

## 51.10 Generative UI：让 Agent 不只返回文本

文档提到，可以在 Agent Chat UI 中使用 generative UI，并指向 LangGraph 的 generative user interfaces 文档。

Generative UI 的核心是：Agent 不只生成文本，还可以生成或触发可交互 UI 组件。例如：

- 展示订单卡片；
- 生成表单；
- 渲染图表；
- 显示工具执行结果面板；
- 展示审批按钮；
- 根据 structured output 渲染自定义组件。

Agent Chat UI 作为 Next.js 应用，可以成为这类交互的承载层。后端 Agent 提供结构化消息或 UI 指令，前端根据约定渲染组件。

这对实际产品很重要。很多 Agent 任务不能只靠自然语言完成。用户需要点击确认、选择选项、填写表单、查看表格或对结果进行操作。

## 51.11 自定义消息显示：不是所有消息都应该暴露

官方文档提到，如果要自定义显示哪些消息，可以参考 Hiding Messages in the Chat。

这背后是一个重要产品问题：Agent 执行过程中有很多消息，但并不是所有都适合展示给用户。

| 消息类型 | 是否展示要考虑 |
| --- | --- |
| User messages | 通常展示 |
| Final AI response | 通常展示 |
| Tool calls | 内部工具可折叠展示，高风险工具应明确展示 |
| Tool results | 敏感数据需要过滤 |
| System prompts | 通常不展示 |
| Debug state | 开发模式可展示，生产一般隐藏 |
| Internal reasoning | 不应直接展示 |

自定义消息显示的目标是在透明和安全之间取得平衡。用户需要理解关键动作，但不应该看到系统提示词、内部凭证、敏感工具返回或无关调试信息。

## 51.12 本地与部署场景的连接差异

Agent Chat UI 可以连接 local 和 deployed agents。

本地场景：

- Deployment URL 通常是 `http://localhost:2024`。
- Graph ID 来自本地 `langgraph.json`。
- LangSmith API key 通常不是必需。
- 适合开发、调试、内部演示。

部署场景：

- Deployment URL 是云端 Agent endpoint。
- 可能需要 LangSmith API key 或部署鉴权。
- 需要考虑用户认证、跨域、访问权限和数据安全。
- 适合真实用户或团队使用。

从本地走向部署时，前端需要补足产品级能力，例如登录、租户隔离、权限控制、错误提示、加载状态、审计日志和隐私策略。Agent Chat UI 提供的是起点，而不是完整商业产品的全部边界。

## 51.13 工程落地建议

使用 Agent Chat UI 时，可以按三个阶段推进。

第一阶段，直接使用 hosted version。目标是验证 Agent Server 能否被前端连接，tool calls 和 interrupts 是否能被正确显示。

第二阶段，本地创建 Next.js 项目。目标是修改界面、接入自己的品牌、调整消息显示、适配业务流程。

第三阶段，产品化集成。目标是加入登录、权限、持久化会话列表、错误处理、审计、部署配置和自定义 UI 组件。

不要在第一天就重写所有前端。先用 Agent Chat UI 验证协议和 Agent 交互，再决定哪些部分需要定制。

## 51.14 实现检查表

接入 Agent Chat UI 时，可以按下面顺序检查。

| 检查项 | 推荐判断 |
| --- | --- |
| Agent Server 是否可访问 | 本地通常是 `http://localhost:2024` |
| Graph ID 是否正确 | 来自 `langgraph.json` 的 `graphs` key |
| 本地还是部署 | 本地通常不需要 LangSmith API key，部署可能需要 |
| Tool calls 是否渲染 | 检查工具调用和工具结果是否可见 |
| Interrupts 是否处理 | HITL 场景要能展示并恢复 interrupted threads |
| 是否需要定制 UI | 只体验用 hosted version，产品化用本地 Next.js 项目 |
| 是否过滤消息 | 不展示系统提示、敏感 tool results 和内部调试信息 |
| 是否需要 generative UI | 复杂交互用结构化组件，而不是纯文本 |
| 是否考虑部署安全 | 鉴权、CORS、租户隔离、API key 管理 |
| 是否支持调试 | 开发阶段使用 time travel 和 state forking |

Agent Chat UI 的关键价值是让 Agent 能被真实使用和观察。它把后端的 tool calls、interrupts 和 stateful conversations 转换成用户能理解和操作的界面。

## 本章小结

Agent Chat UI 是一个开源 Next.js 应用，用于和 LangChain agent 交互。它可以连接本地或部署后的 Agent Server，支持实时聊天、tool visualization、interrupt threads、time-travel debugging、state forking，并可扩展到 generative UI。

本章最重要的判断有三点。第一，Agent Chat UI 是前端交互层，不执行 Agent 逻辑；执行仍然发生在 Agent Server 和 LangGraph runtime 中。第二，连接时需要正确配置 Graph ID 和 Deployment URL，本地开发通常使用 `http://localhost:2024`。第三，Agent UI 不只是显示最终回答，还要处理 tool calls、tool results、interrupts 和状态分叉，这些是 Agent 应用区别于普通聊天机器人的关键体验。

读完这一章后，读者应该能把本地或部署后的 LangChain Agent 连接到 Agent Chat UI，并理解什么时候使用 hosted version，什么时候本地定制 Next.js 项目，以及如何处理工具可视化、人工中断和 generative UI。

## 参考资料

- LangChain Docs: Agent Chat UI  
  https://docs.langchain.com/oss/python/langchain/ui
- Agent Chat UI repository  
  https://github.com/langchain-ai/agent-chat-ui
- Hosted Agent Chat UI  
  https://agentchat.vercel.app
- LangGraph Docs: Studio / local Agent Server  
  https://docs.langchain.com/oss/python/langchain/studio
- LangChain Docs: Deployment  
  https://docs.langchain.com/oss/python/langchain/deploy
- LangGraph Docs: Generative UI  
  https://docs.langchain.com/oss/python/langgraph/frontend/generative-ui
