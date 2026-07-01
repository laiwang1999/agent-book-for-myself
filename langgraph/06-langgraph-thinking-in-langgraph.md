# 第 6 章 Thinking in LangGraph：用图思维设计 Agent

## 导读

这一章对应 LangGraph 官方文档中的 Thinking in LangGraph 页面。前面几章已经让读者知道 LangGraph 是什么、如何安装、如何写第一个 Agent、如何组织可部署应用，以及如何在本地启动 Agent Server。本章开始进入更本质的问题：面对一个真实业务流程，应该如何把它拆成 LangGraph 可以执行、恢复、调试和扩展的图。

官方文档用“客服邮件 Agent”作为贯穿案例。这个 Agent 需要阅读客户邮件、分类意图和紧急程度、检索相关文档、创建 bug 工单、起草回复、必要时交给人工审核，最后发送回复。这个案例的意义不在于客服场景本身，而在于展示 LangGraph 的思考方式：先拆流程，再识别每一步的职责与上下文，再设计共享 state，最后把节点连接起来。

## 6.1 本章要解决的问题

很多 Agent 失败，并不是因为模型不够强，而是因为开发者没有把业务流程拆清楚。一个复杂任务如果只写成“让 LLM 自己决定下一步”，就很难控制、观测和恢复。

Thinking in LangGraph 要解决的问题是：

| 问题 | LangGraph 的回答 |
| --- | --- |
| 业务流程如何变成 Agent | 把流程拆成离散 steps，每个 step 成为 node。 |
| 节点之间如何流转 | 用边和 `Command` 表达下一步路由。 |
| 节点之间如何共享上下文 | 使用 state 作为共享记忆。 |
| 哪些数据应该进入 state | 需要跨步骤保留、调试或恢复的数据。 |
| 错误如何处理 | 根据错误类型选择 retry、让 LLM 自我修复、interrupt、补偿或抛出。 |
| 人工介入如何接入 | 用 `interrupt()` 暂停，保存状态，等待用户输入后恢复。 |

这一章可以看作 LangGraph 的设计方法论章节。它不只是教 API，而是在教如何把现实流程翻译成一个可维护的 Agent graph。

## 6.2 从要自动化的流程开始

官方文档的第一步不是写代码，而是从产品需求出发。以客服邮件 Agent 为例，需求包括：

- 读取客户邮件。
- 按紧急程度和主题分类。
- 检索相关文档来回答问题。
- 起草合适的回复。
- 将复杂问题升级给人工客服。
- 必要时安排后续跟进。

示例场景包括密码重置、导出 PDF 崩溃、重复扣费、移动端暗色模式请求、API 集成间歇性 504 等。

这个起点很重要。Agent 设计不应该从“我想用几个 LLM 调用”开始，而应该从“业务流程中有哪些稳定步骤、决策点和外部动作”开始。模型只是其中一类节点，不是整个系统。

## 6.3 第一步：把 workflow 拆成离散步骤

在 LangGraph 中，每个清晰的业务步骤都可以成为一个 node。客服邮件案例被拆成这些节点：

| 节点 | 职责 |
| --- | --- |
| `Read Email` | 提取和解析邮件内容。 |
| `Classify Intent` | 用 LLM 判断意图、紧急程度和主题，并决定下一步。 |
| `Doc Search` | 查询知识库，找到相关答案材料。 |
| `Bug Track` | 在工单系统中创建或更新 bug。 |
| `Draft Reply` | 生成客户回复草稿。 |
| `Human Review` | 将高风险或复杂问题交给人工审核。 |
| `Send Reply` | 发送最终邮件回复。 |

这一步的关键不是把步骤拆得越多越好，而是把“职责边界”和“失败边界”拆清楚。比如文档检索和 bug 工单创建都调用外部系统，它们适合作为独立节点，因为它们有不同的失败模式、重试策略和调试价值。

一个简化的流程可以表示为：

```mermaid
flowchart TD
  A["Read Email"] --> B["Classify Intent"]
  B -->|"question / feature"| C["Doc Search"]
  B -->|"bug"| D["Bug Track"]
  B -->|"billing / critical"| E["Human Review"]
  B -->|"simple"| F["Draft Reply"]
  C --> F
  D --> F
  F -->|"needs review"| E
  F -->|"safe to send"| G["Send Reply"]
  E -->|"approved"| G
  E -->|"rejected / handled by human"| H([END])
  G --> H
```

注意，某些节点只做固定流转，例如 `Read Email` 总是进入 `Classify Intent`。另一些节点会决定下一步，例如 `Classify Intent`、`Draft Reply` 和 `Human Review`。这就是 LangGraph 中“流程图”和“节点内部决策”结合的地方。

## 6.4 第二步：识别每个节点的操作类型

官方文档把节点操作分成四类：LLM steps、Data steps、Action steps 和 User input steps。这种分类非常实用，因为不同类型节点需要不同上下文、错误处理和测试方式。

| 类型 | 什么时候使用 | 示例 |
| --- | --- | --- |
| LLM steps | 需要理解、分析、生成文本或做推理决策 | 分类邮件、起草回复 |
| Data steps | 需要从外部源检索信息 | 文档检索、客户历史查询 |
| Action steps | 需要执行外部动作 | 发送邮件、创建 bug 工单 |
| User input steps | 需要人工介入 | 人工审核、补充缺失信息 |

这种分类的价值在于，它迫使开发者问清楚每个节点要什么输入、产出什么结果、失败时谁来修复。

例如 LLM step 需要区分 static context 和 dynamic context。分类邮件时，static context 是分类标准、紧急程度定义、输出格式；dynamic context 是邮件内容和发件人信息。起草回复时，static context 是语气规范、公司政策和模板；dynamic context 是分类结果、检索结果和客户历史。

Data step 则要考虑查询参数、重试策略和缓存策略。文档检索可能适合指数退避重试，也可能缓存常见查询；客户历史查询可能需要在失败时降级为基本信息。

Action step 更需要谨慎。发送邮件不能缓存，因为每次发送都是唯一副作用；创建 bug 工单则不能轻易丢失，因为它代表真实客户反馈。

User input step 则要明确触发条件、展示给人的上下文，以及人类输入的格式。

## 6.5 第三步：设计 State

LangGraph 中的 state 是所有节点都可以读取和写入的共享记忆。官方文档把它比作 Agent 的 notebook：它记录 Agent 在流程中看到、学到和决定的东西。

设计 state 时，最重要的问题是：哪些数据需要跨步骤保留？

应该放进 state 的数据通常包括：

- 原始邮件内容和发件人信息，因为后续无法可靠重建。
- 分类结果，因为后续检索、回复和人工审核都会使用。
- 搜索结果和客户数据，因为重新获取可能昂贵或不稳定。
- 回复草稿，因为它需要经过审核或发送。
- 执行元数据，因为调试和恢复需要知道发生过什么。

不应该放进 state 的数据则包括：

- 可以从已有数据重新计算的内容。
- prompt 模板。
- 为某个节点临时拼接的格式化文本。
- 不需要跨步骤存在的中间变量。

官方文档特别强调一个原则：state 应该保存 raw data，而不是 formatted text。也就是说，state 存的是邮件原文、分类字典、搜索结果列表和客户数据；至于如何把这些内容格式化进 prompt，应该在节点运行时按需完成。

这个原则带来几个工程好处：

| 好处 | 解释 |
| --- | --- |
| 节点更灵活 | 不同节点可以用不同方式格式化同一份原始数据。 |
| prompt 可演进 | 修改 prompt 模板不需要迁移 state schema。 |
| 调试更清晰 | trace 中能看到节点收到的真实数据，而不是拼接后的 prompt。 |
| 兼容性更好 | Agent 结构演进时，原始 state 更容易复用。 |

## 6.6 第四步：把节点实现成函数

在 LangGraph 中，node 本质上是一个 Python 函数：它接收当前 state，完成一件事，然后返回对 state 的更新。如果节点还要决定下一步，可以返回 `Command`，同时包含 `update` 和 `goto`。

这带来一个重要的设计习惯：节点要小而清晰。一个节点最好只负责一个稳定职责，例如分类、检索、起草、审核或发送。这样做能带来更好的观测性和恢复能力。

官方示例中，`classify_intent` 会调用结构化 LLM 输出分类结果，然后根据 intent 和 urgency 路由到不同节点：

- billing 或 critical 进入 human review。
- question 或 feature 进入 documentation search。
- bug 进入 bug tracking。
- 其他情况进入 draft response。

这展示了 LangGraph 的一个常见模式：routing decision 可以由节点自己做，graph 只保留必要的主干连接。节点返回 `Command`，既更新 state，又显式声明下一步去哪里。

## 6.7 错误处理是流程的一部分

Thinking in LangGraph 对错误处理的讨论非常重要。它没有把错误看作“异常情况”，而是把错误当作 Agent flow 的一部分。

官方文档列出了几类错误及处理策略：

| 错误类型 | 谁来修复 | 策略 | 适用场景 |
| --- | --- | --- | --- |
| Transient errors | 系统自动修复 | Retry policy | 网络抖动、rate limit 等临时失败。 |
| LLM-recoverable errors | LLM 尝试修复 | 把错误写入 state 并回到 LLM | 工具失败、解析失败，但模型可以调整策略。 |
| User-fixable errors | 人类修复 | 使用 `interrupt()` 暂停并请求输入 | 缺少账号 ID、订单号或指令不清。 |
| Recoverable failure after retries | 开发者设计补偿 | `error_handler` 或补偿分支 | 重试耗尽后需要进入恢复流程。 |
| Unexpected errors | 开发者调试 | 抛出异常 | 未知问题，不应该被吞掉。 |

这张表背后的思想是：不要用同一种方式处理所有错误。网络失败适合 retry；工具错误可能需要让 LLM 看见错误内容后重新规划；缺少用户信息则应该暂停等待输入；真正未知的问题应该暴露出来，而不是被静默处理。

这种错误处理方式让 Agent 更像一个可靠系统，而不是一段脆弱的自动化脚本。

## 6.8 Human-in-the-loop：人工输入是一等能力

在客服邮件案例中，高紧急程度、复杂问题或质量风险都可能触发 `Human Review`。LangGraph 使用 `interrupt()` 来暂停执行，保存状态，并等待人类输入。

官方文档特别提醒：如果 `interrupt()` 和其他操作放在同一个节点里，`interrupt()` 必须先执行。原因是 graph resume 时，`interrupt()` 之前的代码可能会重新运行。如果在它之前执行了外部副作用，就可能导致重复发送、重复扣费或重复创建工单。

因此，使用 human-in-the-loop 时要遵守一个工程原则：

```text
需要暂停等待人的节点，先 interrupt，再处理人的决策。
```

一旦人类输入返回，节点可以根据审核结果继续路由。例如：

- 批准后进入 `send_reply`。
- 编辑后更新 `draft_response` 再发送。
- 拒绝后结束流程，由人工直接处理。

这说明 human-in-the-loop 不是附加在最终答案后的反馈按钮，而是 Agent 执行图中的正式控制点。

## 6.9 第五步：连接 graph

当节点已经实现后，就可以用 `StateGraph` 连接它们。官方文档指出，由于很多节点通过 `Command` 自己处理路由，graph 中只需要添加少量必要边。

例如客服邮件 Agent 的主干可以是：

```text
START -> read_email -> classify_intent
send_reply -> END
```

其他路径由节点内部的 `Command(goto=...)` 决定。这样既保持 graph 简洁，又让节点的路由决策显式可追踪。

如果要支持 `interrupt()` 和恢复执行，需要在编译时使用 checkpointer。checkpointer 的作用是保存状态，使 graph 在暂停或失败后能够继续。

这里有一个重要提示：官方文档的代码注释提到，如果运行 graph with Local Server，应避免手工编译时传入 checkpointer，因为 local server 会管理相关运行时能力。这个细节说明 LangGraph 的本地对象运行方式和 server 运行方式并不完全相同，部署形态会影响 graph 编译策略。

## 6.10 Node 粒度的取舍

官方文档的高级讨论集中在 node granularity。一个常见问题是：为什么不把 `Read Email` 和 `Classify Intent` 合并成一个节点？为什么要把 `Doc Search` 和 `Draft Reply` 分开？

答案主要来自恢复能力和可观察性。

LangGraph 的 persistence layer 会在 node 边界创建 checkpoint。当 workflow 在中断或失败后恢复时，通常会从失败节点的开始处重新执行。节点越小，checkpoint 越细，失败后需要重复的工作越少。

小节点的优势包括：

- 外部服务隔离：文档检索、工单系统、邮件发送可以分别重试。
- 中间结果可见：可以单独查看分类结果，理解为什么路由到人工审核。
- 不同失败模式分开处理：LLM、数据库、邮件服务可以使用不同策略。
- 更容易测试：小函数更容易单元测试和复用。

但节点也不是越碎越好。过度拆分会增加理解成本。合理粒度应该围绕职责边界、失败边界、checkpoint 边界和调试价值来决定。

官方文档还说明，更多节点不一定意味着更慢。LangGraph 默认可以在后台写 checkpoint，因此 graph 不必每次都等待 checkpoint 写完才继续执行。当然，开发者也可以调整 durability mode，例如只在完成时 checkpoint，或同步等待每次 checkpoint。

## 6.11 从客服邮件案例提炼 LangGraph 思维

Thinking in LangGraph 最后总结了几条核心洞察：

| 洞察 | 含义 |
| --- | --- |
| Break into discrete steps | 每个 node 做一件事，便于 stream、恢复和调试。 |
| State is shared memory | state 保存 raw data，不保存 prompt 拼接文本。 |
| Nodes are functions | node 接收 state，完成工作，返回 state 更新。 |
| Errors are part of the flow | 不同错误类型进入不同处理策略。 |
| Human input is first-class | `interrupt()` 可以长期暂停并恢复执行。 |
| Graph structure emerges naturally | 主干连接明确，节点通过 `Command` 表达路由。 |

这些洞察构成了 LangGraph 的基本设计观：Agent 不是一个巨大 prompt，也不是一个全自动黑盒，而是由清晰节点、共享 state、显式路由、错误策略和人工介入组成的可执行系统。

## 6.12 本章在整组资料中的位置

前面章节已经展示了 LangGraph 的安装、入门示例、应用结构和本地 server。本章则提供了设计复杂 Agent 的方法论。

它是后续能力章节的基础：

- 学习 persistence 时，要理解 node 边界为什么影响恢复。
- 学习 interrupts 时，要理解 human review 为什么是正式节点。
- 学习 memory 时，要区分 state 中的工作数据和长期记忆。
- 学习 streaming 时，要理解为什么离散节点能带来更好的进度展示。
- 学习 observability 时，要理解为什么中间 state 和 routing decision 值得追踪。

因此，本章应该反复阅读。它不是一次性的教程，而是设计 LangGraph Agent 时的思维框架。

## 本章小结

Thinking in LangGraph 教的不是某个单独 API，而是一套从业务流程到 Agent graph 的设计方法。先从要自动化的流程出发，把流程拆成离散节点；再识别每个节点属于 LLM、Data、Action 还是 User input；然后设计只保存 raw data 的共享 state；接着把节点实现成函数，并用 `Command`、retry policy、`interrupt()` 和 checkpointer 处理路由、错误与恢复；最后连接 graph，让结构自然浮现。

这套方法能把 Agent 从“让模型自己想办法”推进到“可观测、可恢复、可人工介入、可维护的执行系统”。这正是 LangGraph 相比普通 tool-calling loop 的工程价值。

## 参考资料

- LangChain Docs: [Thinking in LangGraph](https://docs.langchain.com/oss/python/langgraph/thinking-in-langgraph)
- LangChain Docs: [Fault tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)
- LangChain Docs: [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- LangChain Docs: [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- LangChain Docs: [Memory](https://docs.langchain.com/oss/python/langgraph/memory)
