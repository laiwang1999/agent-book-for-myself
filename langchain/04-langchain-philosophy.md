# 第 4 章 LangChain Philosophy：从 Chain 到 Agent 的产品演进

## 导读

这一章对应 LangChain 官方文档中的 Philosophy 页面。它不是一个 API 教程，而是解释 LangChain 为什么存在、为什么经历多次架构变化，以及为什么今天的 LangChain 把重点放在 `create_agent`、标准模型接口、tools、LangGraph 和 LangSmith 上。

读这页的价值不在于记住每个版本号，而在于理解 LangChain 的方向变化：早期 LangChain 以 LLM abstraction 和 Chains 为核心；随着模型 API、tool calling、agent reliability 和生产需求的发展，LangChain 逐步把复杂编排下沉给 LangGraph，把高层入口收束为基于 LangGraph 的 agent abstraction，并通过 LangSmith 解决可观测性和评估问题。

本章会把 Philosophy 页面整理成一条清晰主线：LangChain 的核心信念、当前两个核心重点、历史演进，以及这些变化对开发者选型的影响。

## 4.1 本章要解决的问题

Philosophy 页面主要回答这些问题：

| 问题 | 本章回答 |
| --- | --- |
| LangChain 为什么存在？ | 让开发者容易开始构建 LLM 应用，同时保持灵活和生产可用。 |
| LangChain 对 LLM 应用的核心判断是什么？ | LLM 很重要，结合外部数据和计算更有价值，未来应用会越来越 agentic。 |
| 当前 LangChain 的两个重点是什么？ | 标准化模型输入输出；让模型更容易编排复杂流程并使用外部数据和计算。 |
| 为什么 LangGraph 变重要？ | 高层 chain/agent 抽象不够控制复杂生产流程，需要低层 orchestration layer。 |
| 为什么 LangSmith 出现？ | Agent 可靠性问题需要 observability 和 evals，而不只是代码封装。 |
| Deep Agents 与 LangChain 如何分工？ | Deep Agents 更开箱即用，LangChain 给开发者最大控制权。 |

如果前面几章是“怎么安装、怎么跑通”，本章回答的是“为什么框架长成今天这样”。

## 4.2 LangChain 的核心信念

官方页面列出 LangChain 的几条核心信念。本章把它们整理成三层。

第一，LLM 是重要的新技术。它们不仅能生成文本，还能理解指令、处理上下文、调用工具，并逐步成为应用中的决策组件。

第二，LLM 与外部数据和计算结合时更有价值。单独的模型只能基于训练知识和输入上下文工作；一旦接入检索、数据库、工具、文件、API 和业务系统，它就能参与更真实的工作流。

第三，未来应用会越来越 agentic。这里的 agentic 不只是“聊天机器人”，而是应用开始具备自主规划、调用工具、维护上下文、处理多步骤任务和在不确定环境中调整路径的能力。

但页面也强调一个现实判断：这个转型仍处在早期阶段。构建原型很容易，构建足够可靠、能进生产的 Agent 仍然很难。这也是 LangChain、LangGraph、LangSmith 和 Deep Agents 分化出来的背景。

## 4.3 当前定位：容易上手，同时生产可用

页面开头说，LangChain exists to be the easiest place to start building with LLMs, while also being flexible and production-ready。

这句话包含一个张力：

| 目标 | 含义 |
| --- | --- |
| Easy to start | 新项目可以快速创建 agent、接入模型、定义工具、跑通 demo。 |
| Flexible | 开发者可以控制模型、tools、middleware、prompt、memory、runtime 行为。 |
| Production-ready | 框架要支持可观测性、稳定性、迁移、持久化、评估和可靠执行。 |

很多框架只能满足其中一部分。太高层的框架容易上手，但当业务复杂后无法精细控制；太底层的框架控制力强，但起步成本高。LangChain 当前的设计是：高层使用 `create_agent` 快速开始，复杂编排交给 LangGraph，调试和评估交给 LangSmith，完整默认能力可以选择 Deep Agents。

## 4.4 两个核心重点之一：用最好的模型，避免 Provider Lock-in

Philosophy 页面明确写到第一个重点：让开发者能够使用最好的模型。

问题在于，不同模型 provider 暴露的 API 并不一致：

- 参数名称不同。
- message 格式不同。
- tool calling 表达不同。
- streaming 机制不同。
- reasoning blocks、citations、server-side tool calls 等输出类型不同。
- 多模态输入格式不同。

LangChain 的一个核心工作就是标准化这些模型输入输出，让开发者可以更容易切换到最新、最强或最适合当前任务的模型，而不是被某个 provider 的 API 形状锁住。

这并不意味着所有 provider 差异都会消失。标准化接口降低的是迁移成本，不是替开发者隐藏所有模型能力差异。工程上仍要理解具体 provider 的限制、计费、rate limit、tool calling 能力和输出格式。

## 4.5 两个核心重点之二：让模型编排复杂流程

第二个重点是：让模型更容易 orchestrate complex flows，也就是与外部数据和计算交互。

早期 LLM 应用可能只是一次输入、一次生成。但 Agent 应用通常需要：

- 根据上下文决定是否调用工具。
- 从数据库、检索系统或文件中读取外部数据。
- 调用 API 完成外部动作。
- 解析非结构化数据。
- 根据工具结果继续推理。
- 处理多步骤任务。
- 在失败时重试或改路径。

LangChain 在这里的关键抽象是 tools。工具让 LLM 不只是生成文本，而是能够动态选择外部能力。结合 message format、model interface、middleware 和 LangGraph runtime，LangChain agent 可以组织更复杂的模型-工具循环。

因此，LangChain 的目标不是把所有流程都变成 prompt，而是让模型在合适的位置做决策，同时把确定性数据处理和外部动作交给工具或 workflow。

## 4.6 开发者的选择：LangChain 或 Deep Agents

页面明确指出，今天开发者可以选择不同方式构建 agents：

| 选择 | 特点 | 适合场景 |
| --- | --- | --- |
| LangChain | 最大灵活性和控制权。 | 自定义 agent architecture、工具策略、middleware、memory、运行时行为。 |
| Deep Agents | 类似灵活性，但内置更有主见的 planning、filesystem tools、subagents、context management。 | 研究、编码、长任务等需要更完整默认能力的 autonomous agent。 |

二者都构建在 LangGraph 之上。这一点很重要：无论你选择更轻的 LangChain agent，还是更重的 Deep Agent，它们都继承 LangGraph 的底层运行时能力。

工程选型时可以这样判断：

- 你需要从最小 agent 开始，完全控制工具和行为：选 LangChain。
- 你需要长任务、文件系统、规划、子代理和上下文管理：优先看 Deep Agents。
- 你需要显式状态机、复杂路由、精确 checkpoint 和可视化 workflow：下探 LangGraph。

## 4.7 历史演进总览

LangChain 的历史可以理解为一条从“链式 LLM 应用”到“Agent runtime ecosystem”的演进。

| 时间 | 事件 | 意义 |
| --- | --- | --- |
| 2022-10-24 | v0.0.1 发布。 | LangChain 以 Python 包形式启动，核心是 LLM abstractions 和 Chains。 |
| 2022-12 | 加入通用 agents。 | 基于 ReAct，使用 LLM 生成代表 tool call 的 JSON，再解析执行。 |
| 2023-01 | OpenAI 发布 Chat Completion API。 | 模型输入输出从 string 变成 message list，LangChain 跟随更新。 |
| 2023-01 | 发布 JavaScript 版本。 | Agent 应用需要面向应用开发者，JS 生态变重要。 |
| 2023-02 | LangChain Inc. 成立。 | 围绕开源项目成立公司，目标是让 intelligent agents ubiquitous。 |
| 2023-03 | OpenAI function calling 发布。 | Tool calling 从解析 JSON 转向模型 API 原生支持。 |
| 2023-06 | LangSmith 发布。 | 为 agent reliability 提供 observability 和 evals。 |
| 2024-01 | LangChain v0.1.0。 | 行业从原型走向生产，LangChain 更重视稳定性。 |
| 2024-02 | LangGraph 发布。 | 补上低层 orchestration layer。 |
| 2024-06 | 超过 700 integrations。 | 集成从核心包拆出，形成独立包或 `langchain-community`。 |
| 2024-10 | LangGraph 成为复杂 AI 应用首选方式。 | 旧 chains 和 agents 多数被标记为 deprecated，迁移到 LangGraph。 |
| 2025-04 | 模型 API 更加多模态。 | message format 需要支持文件、图片、视频等复杂内容。 |
| 2025-10-20 | LangChain v1.0.0。 | chains 和 agents 重构为一个基于 LangGraph 的高层 agent abstraction，并标准化 message content format。 |
| 2026-03-15 | Deep Agents 发布。 | 在 LangGraph 上提供 batteries-included agent harness。 |

这条历史说明 LangChain 的变化不是随意改名，而是跟随模型 API、agent 需求和生产可靠性问题一起演进。

## 4.8 早期 LangChain：LLM Abstractions 与 Chains

LangChain 的名字来自 Language 和 Chains。最早的核心组件是：

- LLM abstractions。
- Chains，也就是预先定义的一串计算步骤。

典型 chain 是 RAG：先 retrieval，再 generation。这个模型很适合早期 LLM 应用，因为很多需求确实可以拆成固定步骤：

```text
用户问题 -> 检索文档 -> 构造 prompt -> LLM 生成答案
```

但随着应用变复杂，固定 chain 的局限出现了：

- 不同任务需要动态选择工具。
- 工具调用结果会影响下一步路径。
- 有些流程需要循环、重试和人工审核。
- 多步骤任务需要持久状态。
- 生产环境需要可观测和评估。

这些问题推动 LangChain 从 chain-first 逐步转向 agent-first 和 graph-first。

## 4.9 ReAct Agent：从固定流程到 Reasoning and Acting

2022 年 12 月，LangChain 加入通用 agents，基于 ReAct 思路。ReAct 代表 Reasoning and Acting，即模型在推理过程中决定执行哪些动作。

早期实现中，LLM 会生成 JSON 表示 tool call，LangChain 再解析 JSON 来决定调用哪个工具。这是一个重要转折：流程不再完全由开发者预先写死，模型开始参与运行时决策。

但这种方式也有问题：

- JSON 可能格式错误。
- 模型可能生成不存在的工具名。
- 参数可能不符合 schema。
- 解析失败需要复杂兜底。
- 可靠性难以保证。

后来模型 provider 原生支持 function calling / tool calling 后，这类问题有所缓解。LangChain 也从“解析模型写出的 JSON”转向使用 provider API 原生 tool calling 能力。

## 4.10 Message API：从字符串到消息列表

2023 年 1 月，OpenAI 发布 Chat Completion API。之前的模型更像 string-in、string-out；Chat Completion API 把输入变成 message list，输出也变成 message。

这个变化对框架影响很大。Agent 不再只是拼接一段 prompt，而是需要管理多种消息角色：

- system。
- user。
- assistant。
- tool。

后续模型 API 又继续扩展出 reasoning blocks、citations、server-side tool calls、多模态 content blocks 等更复杂形式。LangChain 因此把标准 message content format 作为 v1.0 的重要变化之一。

工程上，这提醒我们：message 不是 prompt 字符串的轻微包装，而是 Agent 状态、工具调用和模型行为的基本载体。

## 4.11 LangSmith：可靠性问题需要 Observability 与 Evals

2023 年 6 月，LangSmith 发布，定位是 observability 和 evals。这个事件说明 LangChain 团队认识到：构建可靠 Agent 的问题不能只靠更好的封装解决。

Agent 失败常常不是传统异常，而是行为偏差：

- 工具选择错误。
- 参数构造错误。
- 模型忽略约束。
- 检索结果不相关。
- 多轮状态污染。
- 延迟或成本失控。
- 输出看似合理但无法验证。

这些问题需要 trace 和 evaluation。LangSmith 提供的不是“另一个 agent API”，而是观察和评估运行行为的工具。它与 LangChain 和 LangGraph 的关系类似于：代码定义流程，LangSmith 帮你看流程实际怎样运行。

## 4.12 LangGraph：低层 Orchestration Layer 的出现

2024 年 2 月，LangGraph 发布。Philosophy 页面指出，原始 LangChain 有两个重点：LLM abstractions 和 high-level interfaces，但缺少一个低层 orchestration layer，让开发者精确控制 agent 流程。

LangGraph 补上的能力包括：

- streaming。
- durable execution。
- short-term memory。
- human-in-the-loop。
- 更精确的状态与流程控制。

这也是为什么前面 LangGraph 章节要讲 StateGraph、Functional API、Pregel、checkpoint 和 interrupts。复杂 Agent 不只是“模型循环”，它需要一个能处理状态、并行、恢复、分支和人工介入的运行时。

LangGraph 成为复杂 AI 应用的首选方式后，LangChain 中许多旧 chains 和 agents 被标记为 deprecated，并提供迁移指南。这是一次明确的职责重分配：LangChain 保留高层 agent 入口，LangGraph 承担底层编排。

## 4.13 Integrations 拆包：生态规模带来的必然选择

到 2024 年 6 月，LangChain 已有超过 700 个 integrations。如此多集成不可能全部长期塞在核心包里，否则会带来：

- 依赖过重。
- 版本冲突。
- 安装变慢。
- 安全审计困难。
- 核心包发布被外部 SDK 牵制。

因此，集成被拆出核心包：核心 integrations 进入独立 standalone packages，其他进入 `langchain-community`。

这解释了第 2 章安装时的一个关键点：安装 `langchain` 不等于安装所有 provider 或工具。你需要按需安装 `langchain-openai`、`langchain-anthropic` 或其他 integration package。

工程上，这是成熟生态的正常演化。核心包应保持小而稳定，集成包按 provider 和社区节奏演进。

## 4.14 v1.0：一个基于 LangGraph 的 Agent Abstraction

2025 年 10 月 20 日，LangChain v1.0 发布，带来两个大变化。

第一，`langchain` 中所有 chains 和 agents 被彻底重构，只保留一个高层 abstraction：基于 LangGraph 的 agent abstraction。也就是我们前面看到的 `create_agent` 路线。

第二，标准化 message content format。随着模型输出从简单字符串演化到 reasoning blocks、citations、server-side tool calls 等复杂结构，LangChain 需要统一表达这些内容，避免每个 provider 都向业务代码暴露不同格式。

对于还在使用旧 chains/agents 且暂时不想升级的用户，可以使用 `langchain-classic`。但 Philosophy 页面也明确暗示：推荐升级到新的 LangChain。

这对开发者的含义是：不要再把旧版 chain 抽象当作长期学习重点。新项目应围绕 `create_agent`、model interfaces、tools、middleware、message format 和 LangGraph runtime 学习。

## 4.15 Deep Agents：Batteries-included 的 Agent Harness

2026 年 3 月 15 日，Deep Agents 作为开源 agent harness 发布，同样构建在 LangGraph 之上。

它补上的是 LangChain agents 中需要开发者自己组装的高级能力：

- built-in planning tools。
- virtual filesystem。
- pluggable filesystem backends。
- sandboxes。
- subagent spawning。
- context isolation。
- 更适合 research 和 coding 等长任务。

因此，Deep Agents 不是 LangChain 的反面，而是更有主见的上层选择。LangChain 提供 flexible building blocks，Deep Agents 提供 batteries-included option。

官方建议可以概括为：

| 需求 | 选择 |
| --- | --- |
| 需要完全控制 agent architecture | LangChain。 |
| 需要 predefined tools 和更 autonomous 的 agent | Deep Agents。 |
| 需要底层 workflow 控制 | LangGraph。 |

## 4.16 对开发者的实际启示

Philosophy 页面看似在讲历史，实际对今天写代码有很强的指导意义。

第一，新项目应优先从当前抽象开始，而不是旧 chains。当前主线是 `create_agent`，底层是 LangGraph。

第二，模型 provider 变化很快，标准接口很重要，但 provider 差异仍要被认真处理。不要因为有统一接口就忽略工具调用、多模态、streaming 和输出格式的差异。

第三，Agent 进入生产的难点不是“能不能跑”，而是可靠性。要从一开始就考虑 tracing、evals、工具权限、幂等、人工审核、memory 和错误恢复。

第四，复杂性应该放在正确层次：高层快速构建用 LangChain；长任务默认能力用 Deep Agents；状态机和 orchestration 用 LangGraph；可观测性和评估用 LangSmith。

第五，LangChain 的历史说明框架抽象会随模型 API 演进。学习时要关注当前 docs 和版本，不要依赖早期教程中的旧 API。

## 4.17 本章在整组资料中的位置

第 1 章介绍 LangChain overview，第 2 章处理安装，第 3 章跑通 quickstart。本章解释这些设计背后的原因。

理解 Philosophy 后，后续章节会更容易串起来：

- Agents 不是凭空出现，而是旧 chains/agents 演化后的统一高层 abstraction。
- Models 章节重要，是因为 LangChain 的核心重点之一是标准化 provider 差异。
- Tools 章节重要，是因为 LangChain 的第二个重点是让模型编排外部数据和计算。
- Memory、streaming、HITL、runtime 等能力重要，是因为复杂 Agent 需要 LangGraph 提供可靠编排。
- Observability 重要，是因为 Agent 生产化的核心难题是可靠性。

## 本章小结

LangChain 的 philosophy 可以概括为：让开发者容易开始构建 LLM 应用，同时保持灵活和生产可用。它相信 LLM 很重要，LLM 结合外部数据和计算更有价值，未来应用会越来越 agentic；但同时也承认，构建可靠生产 Agent 仍然很难。

LangChain 的历史从 LLM abstractions 和 Chains 开始，经过 ReAct agents、Chat Completion message API、function calling、LangSmith、LangGraph、integration 拆包、多模态 message format，最终在 v1.0 收束为基于 LangGraph 的单一高层 agent abstraction。Deep Agents 则在 LangGraph 上提供更开箱即用的长任务 agent harness。理解这条演进线，才能理解为什么今天的 LangChain 学习重点是 `create_agent`、models、tools、messages、middleware、LangGraph runtime 和 LangSmith observability。

## 参考资料

- LangChain Docs: [Philosophy](https://docs.langchain.com/oss/python/langchain/philosophy)
- LangChain Docs: [LangChain overview](https://docs.langchain.com/oss/python/langchain/overview)
- LangChain Docs: [Agents](https://docs.langchain.com/oss/python/langchain/agents)
- LangChain Docs: [Models](https://docs.langchain.com/oss/python/langchain/models)
- LangChain Docs: [Tools](https://docs.langchain.com/oss/python/langchain/tools)
- LangChain Docs: [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview)
- LangChain Docs: [Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview)
- LangSmith Docs: [LangSmith](https://docs.smith.langchain.com/)
