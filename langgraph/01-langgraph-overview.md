# 第 1 章 LangGraph：面向有状态 Agent 的编排运行时

## 导读

LangGraph 的定位不是“又一个更高层的 Agent 框架”，而是一个更底层的 orchestration runtime。它关注的是 Agent 在真实工程环境中会遇到的运行问题：任务可能持续很久，执行过程需要保存状态，中途可能失败或等待人工介入，开发者还需要观察、调试和部署这些复杂流程。

这篇 overview 文档适合作为学习 LangGraph 的入口。它没有展开具体 API 的全部细节，而是在说明一个关键问题：当 Agent 从简单的 LLM 调用变成长期运行、可恢复、可观察、可人工干预的系统时，为什么需要 LangGraph 这样的运行时。

## 1.1 LangGraph 要解决的问题

### 1.1.1 从“调用模型”到“编排 Agent”

很多 LLM 应用一开始只是一次请求：用户输入问题，模型返回答案。但 Agent 系统通常不是一次调用就结束。它可能要调用工具、读写状态、等待用户确认、根据中间结果调整路径，甚至在运行一段时间后因为错误、超时或外部服务失败而中断。

因此，Agent 工程的核心问题不只是“如何让模型变聪明”，还包括：

| 工程问题     | 为什么重要                                   |
| -------- | --------------------------------------- |
| 状态如何保存   | Agent 需要记住当前任务进展、历史消息、工具结果和中间判断。        |
| 失败后如何恢复  | 长任务不能因为一次网络失败或工具异常就完全重来。                |
| 人如何介入    | 高风险动作、审批、纠错和状态修改往往需要 human-in-the-loop。 |
| 执行过程如何观察 | 多步 Agent 的问题通常发生在中间路径，而不是最终输出。          |
| 如何部署和扩展  | 生产环境需要处理长时间运行、有状态、可追踪的工作流。              |

LangGraph 试图补上的正是这些底层能力。它让开发者可以更明确地设计 Agent 的执行图、状态流转和运行控制，而不是把所有行为都隐藏在一个高层黑盒里。

### 1.1.2 LangGraph 的低层定位

LangGraph 是 low-level orchestration framework and runtime。这里的 low-level 并不是说它能力弱，而是说它不替开发者预设完整的 prompt、agent architecture 或业务流程。它提供的是支撑 Agent 编排的基础设施。

这意味着 LangGraph 更适合这样的场景：

- 你需要明确控制 Agent 的节点、边、状态和执行路径。
- 你希望 Agent 能够长期运行，并在失败后继续。
- 你需要在运行过程中查看或修改状态。
- 你希望把 Agent 行为接入 tracing、evaluation 和 deployment。
- 你不满足于通用的“LLM + tools loop”，而要实现自己的系统结构。

如果只是刚开始学习 Agent，或者只需要一个常见的工具调用循环，文档建议可以先使用 LangChain agents 这类更高层抽象。它们提供预构建架构，更容易起步。LangGraph 则更偏向底层运行能力和可控编排。

### 本章小结

LangGraph 的核心价值不在于替你写 prompt，也不在于替你决定 Agent 的思考方式，而在于让有状态、长时间运行、可恢复、可观察、可人工介入的 Agent 成为可工程化的系统。

## 1.2 LangChain 产品栈中的位置

### 1.2.1 为什么要区分 framework、runtime 和 harness

LangChain 文档把相关产品分成不同层次。这个区分很重要，因为很多 Agent 学习者会把“框架”“运行时”“平台”“应用壳”混在一起。

在这套产品栈里，可以这样理解：

| 层次                                               | 产品               | 主要职责                                                                           |
| ------------------------------------------------ | ---------------- | ------------------------------------------------------------------------------ |
| Agent harness                                    | Deep Agents      | 在 LangGraph 之上提供 planning、subagents、filesystem tools 和 context management 等能力。 |
| Agent framework                                  | LangChain        | 提供模型、工具、agent loop 等抽象与集成。                                                     |
| Orchestration runtime                            | LangGraph        | 提供 durable execution、streaming、human-in-the-loop、persistence 等底层运行能力。          |
| Observability / evaluation / deployment platform | LangSmith        | 提供 tracing、evaluation、prompts、deployment 等平台能力。                                |
| Issue detection and repair assistant             | LangSmith Engine | 从 LangGraph trace 中发现问题并提出修复建议。                                                |
| No-code agent builder                            | LangSmith Fleet  | 面向模板、集成和自动化的无代码 Agent 构建。                                                      |

这个层次关系可以用一张简图表示：

```mermaid
flowchart TD
  A["Deep Agents\nAgent harness"] --> B["LangGraph\nOrchestration runtime"]
  C["LangChain\nAgent framework"] --> B
  B --> D["LangSmith\nTracing, evaluation, deployment"]
  D --> E["LangSmith Engine\nIssue detection and fixes"]
  D --> F["LangSmith Fleet\nNo-code agent builder"]
```

### 1.2.2 LangGraph 与 LangChain 的关系

LangGraph 可以和 LangChain 一起使用，但并不强制依赖 LangChain。文档中会经常使用 LangChain 组件来集成模型和工具，因为 LangChain 在模型适配、工具抽象和 Agent loop 上已经提供了大量现成能力。

工程上可以这样理解：

- LangChain 更像是“组件层”：帮你连接 models、tools 和常见 Agent 模式。
- LangGraph 更像是“运行控制层”：帮你定义执行图、管理状态、处理中断、恢复和流式输出。
- LangSmith 更像是“生产平台层”：帮你观察、评估、调试和部署。

因此，LangGraph 不是 LangChain 的替代品，而是 LangChain 生态里负责底层编排和运行可靠性的关键组件。对于复杂 Agent 系统，二者通常是互补关系。

### 本章小结

理解 LangGraph，首先要理解它不站在“模型封装层”，而站在“Agent 运行时层”。它向上可以承载 Deep Agents 和 LangChain agents，向下则处理状态、持久化、执行恢复和可观察性。

## 1.3 最小可用路径：从图开始理解 LangGraph

### 1.3.1 安装与入口

LangGraph 的 Python 安装方式很直接：

```bash
pip install -U langgraph
```

安装之后，文档用一个最小示例展示了 LangGraph 的基本形态：定义状态类型，创建 `StateGraph`，添加 node，连接 `START` 到业务节点，再连接到 `END`，最后 `compile` 并 `invoke`。

这个示例虽然只是返回一条简单消息，但它揭示了 LangGraph 的基本思维方式：Agent 不是一段随意串起来的代码，而是由节点、边和状态组成的执行图。

### 1.3.2 图、节点、边与状态

在 LangGraph 中，最值得先掌握的不是某个具体模型调用，而是下面几个抽象：

| 抽象 | 含义 | 工程作用 |
| --- | --- | --- |
| `StateGraph` | 一个以状态为中心的执行图 | 定义 Agent 的运行结构。 |
| State | 图执行过程中持续传递和更新的数据 | 承载消息、工具结果、中间判断和业务上下文。 |
| Node | 图中的一个执行单元 | 可以是 LLM 调用、工具调用、判断逻辑或业务函数。 |
| Edge | 节点之间的流转关系 | 决定执行路径和控制流。 |
| `START` / `END` | 图的入口和出口 | 明确流程从哪里开始、在哪里结束。 |
| `compile` | 把声明式图结构编译成可运行对象 | 进入实际执行前的准备步骤。 |
| `invoke` | 运行图 | 用输入状态触发一次执行。 |

这套抽象让 Agent 的运行过程变得显式。开发者可以看见“哪一步之后去哪一步”，也可以把状态更新作为系统设计的一部分，而不是把所有上下文塞进 prompt。

### 1.3.3 为什么这个最小示例重要

最小示例的意义不在于功能复杂，而在于展示 LangGraph 的设计方向：先把 Agent 看成一个 graph，再把 LLM、tools、人类审批、持久化和流式输出接入这个 graph。

换句话说，LangGraph 让开发者从“写一个 Agent 函数”转向“设计一个 Agent 执行系统”。这正是它区别于更高层 Agent 框架的地方。

### 本章小结

LangGraph 的入门重点是 graph mindset：用节点表示可执行步骤，用边表示流转关系，用状态承载上下文。理解这个模型后，后续的 persistence、memory、human-in-the-loop 和 streaming 都可以看作围绕执行图展开的运行能力。

## 1.4 核心能力：让 Agent 能进入生产环境

### 1.4.1 Persistence：让执行可以延续

LangGraph 支持 persistence，即让 Agent 在运行过程中保存状态。对于长时间运行的 Agent，这一点非常关键。没有持久化，任何中断都可能意味着从头开始；有了持久化，系统就可以从已保存的位置继续。

在工程上，persistence 解决的是“运行过程可恢复”的问题。它适合处理：

- 长任务执行到一半时服务重启。
- 外部工具或 API 临时失败。
- 用户需要过一段时间再继续同一个任务。
- Agent 需要跨多轮、多步骤保持任务状态。

### 1.4.2 Human-in-the-loop：把人放回控制链路

复杂 Agent 不应该完全自动化所有动作。尤其是在审批、资金、权限、外部通信、生产变更等场景，人类需要能够查看并修改 Agent 状态。

LangGraph 的 human-in-the-loop 能力强调的是：开发者可以在执行过程中的某个点检查状态，必要时进行修改，然后让流程继续。这比简单地在最终输出后让用户反馈更强，因为它允许人在运行中介入控制流。

### 1.4.3 Memory：短期工作记忆与长期记忆

Agent 的 memory 不只是聊天历史。LangGraph overview 强调了两类记忆：

- short-term working memory：用于当前任务中的持续推理和上下文保持。
- long-term memory：用于跨 session 的状态和经验延续。

这一区分很重要。短期记忆解决“当前任务做到哪了”，长期记忆解决“这个用户、项目或系统过去发生过什么”。把二者混在一起，容易导致上下文污染、状态膨胀或召回不准。

### 1.4.4 Streaming：让长流程可见

Agent 执行可能包含多个步骤。如果系统只在最后返回一个结果，用户和开发者都很难知道中间发生了什么。LangGraph 将 streaming 作为核心能力之一，意味着运行过程可以逐步暴露出来。

这对用户体验和调试都有价值：

- 用户可以看到任务正在推进，而不是等待一个黑盒。
- 开发者可以观察中间状态和路径。
- UI 可以按步骤展示模型输出、工具调用和状态变化。

### 1.4.5 Debugging with LangSmith：观察复杂行为

LangGraph 本身关注编排运行，而 LangSmith 提供可观察性、调试和评估能力。对于复杂 Agent，trace 不只是日志，而是理解执行路径、状态变化和运行指标的基础。

文档建议启用 LangSmith tracing，并配置 API key。这样可以把请求执行过程记录下来，用于调试 Agent 行为、评估输出质量，并进一步接入 LangSmith Engine 做问题检测和修复建议。

### 1.4.6 Production-ready deployment：面向有状态长任务部署

Agent 部署比普通无状态 API 更难，因为它可能需要保存执行状态、恢复任务、处理并发、展示流式结果，还要支持人工介入。LangGraph 生态把 deployment 作为生产能力的一部分，目标是让这类有状态长流程可以更可靠地运行和扩展。

### 本章小结

LangGraph 的核心能力可以归纳为一句话：它把 Agent 从一次性的模型调用，推进到可持久化、可恢复、可观察、可人工介入、可部署的运行系统。

## 1.5 什么时候应该选择 LangGraph

### 1.5.1 适合使用 LangGraph 的场景

LangGraph 适合那些需要明确控制和生产可靠性的 Agent 系统。典型场景包括：

- 多步骤任务编排：任务需要经过多个节点、分支和状态更新。
- 长时间运行的 Agent：执行可能跨越较长时间，不能依赖一次请求完成。
- 需要恢复的工作流：失败后要从中断点继续，而不是重跑全部逻辑。
- 需要 human-in-the-loop：执行中需要人工审批、纠偏或状态修改。
- 需要观察复杂路径：需要追踪 Agent 每一步做了什么、为什么这么做。
- 需要自定义架构：通用预构建 agent loop 无法满足业务流程。

### 1.5.2 不一定需要 LangGraph 的场景

如果你的需求只是一次模型调用、简单问答、普通 RAG，或非常标准的 tool-calling loop，直接使用更高层框架可能更合适。LangGraph 的价值来自控制力，但控制力也意味着你要承担更多架构设计责任。

因此，选择 LangGraph 前可以问自己三个问题：

1. 我的 Agent 是否需要保存和恢复状态？
2. 我的流程是否需要明确的节点、边和中间状态？
3. 我是否需要在运行过程中观察、暂停、修改或继续执行？

如果答案经常是“是”，LangGraph 就值得纳入架构。如果答案基本是“否”，更高层的 LangChain agents 可能更省力。

### 本章小结

LangGraph 不是所有 LLM 应用的默认起点，而是复杂 Agent 系统的底层支架。它适合需要控制、状态、恢复和可观察性的场景；对于简单应用，过早引入可能增加设计成本。

## 1.6 从 overview 延伸出的学习路线

### 1.6.1 推荐的阅读顺序

根据 overview 页面透露的结构，后续学习可以按下面顺序展开：

1. Install 与 Quickstart：先跑通最小图。
2. Thinking in LangGraph：建立 graph mindset。
3. Workflows + agents：理解 workflow 与 agent 的关系。
4. Persistence、Checkpointers、Stores：掌握状态持久化。
5. Interrupts 与 Human-in-the-loop：学习中断与人工介入。
6. Streaming 与 Event streaming：理解运行过程如何外显。
7. Memory：区分短期工作记忆和长期记忆。
8. Subgraphs：学习复杂系统拆分。
9. Test、Backward compatibility、Deployment：进入生产工程实践。
10. LangSmith Observability：建立调试和评估闭环。

### 1.6.2 学习时应带着的问题

学习 LangGraph 时，不要只记 API。更有效的问题是：

- 这个节点负责什么状态变更？
- 这条边代表固定流程还是条件分支？
- 中断后需要保存哪些状态才能恢复？
- 哪些动作必须 human-in-the-loop？
- trace 中应该能看到哪些关键事件？
- 这个 Agent 的长期记忆和短期工作记忆如何分离？

这些问题能把学习从“会写示例代码”推进到“能设计可靠 Agent 系统”。

### 本章小结

LangGraph 的学习路线应围绕运行时能力展开。先理解 graph，再理解状态持久化、人工介入、流式输出、记忆、子图和部署。这样学到的不是零散 API，而是一套 Agent 工程方法。

## 1.7 本章脉络回顾

LangGraph overview 传达的核心思想是：复杂 Agent 需要的不只是模型能力，还需要运行时能力。Agent 一旦进入真实任务，就会面对状态、失败恢复、人工介入、调试观察和部署扩展等问题。LangGraph 通过 graph、state、node、edge 这些基础抽象，让开发者可以显式设计 Agent 的执行结构；再通过 persistence、streaming、human-in-the-loop、memory 和 LangSmith 生态，把这个结构推向生产环境。

如果用一句工程化语言概括：LangGraph 是把 Agent 从“会调用工具的 LLM 程序”变成“有状态、可恢复、可观察的执行系统”的底层运行时。

## 术语表

| 术语 | 解释 |
| --- | --- |
| Agent | 能根据目标、上下文和工具反馈进行多步行动的 LLM 应用形态。 |
| Orchestration runtime | 负责编排执行流程、状态流转、恢复、流式输出和运行控制的底层系统。 |
| StateGraph | LangGraph 中以状态为中心定义执行图的核心抽象。 |
| Node | 执行图中的步骤，可以是模型调用、工具调用或业务逻辑。 |
| Edge | 节点之间的流转关系。 |
| Persistence | 将运行状态保存下来，使任务可以跨失败或跨时间继续。 |
| Human-in-the-loop | 允许人在 Agent 执行过程中检查、修改或批准状态与动作。 |
| Memory | Agent 保存和使用上下文的能力，包括短期工作记忆与长期记忆。 |
| Streaming | 在执行过程中持续输出事件、状态或结果，而不是只返回最终答案。 |
| LangSmith | LangChain 生态中的 tracing、evaluation、deployment 和 observability 平台。 |
| Deep Agents | 构建在 LangGraph 之上的 agent harness，提供 planning、subagents、filesystem tools 和 context management 等能力。 |

## 参考资料

- LangChain Docs: [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview)

