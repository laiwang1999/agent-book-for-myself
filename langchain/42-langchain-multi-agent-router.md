# 第 42 章 Router：先分类，再把任务分发给专门 Agent

## 导读

这一章对应 LangChain 官方文档中的 Multi-agent / Router 页面。前几章已经讲过 Subagents、Handoffs 和 Skills。Router 与它们都有关，但它的核心更直接：先用一个 routing step 对输入进行分类，然后把任务发给一个或多个专门 Agent，最后把结果合成为一个统一回答。

Router 模式适合 distinct verticals，也就是彼此边界清楚的知识领域或数据源。例如一个问题可能需要查询 GitHub、Notion 和 Slack；或者一个用户请求可能只属于 billing、support、sales 中的某一类。Router 的价值在于把“判断该找谁”从主 Agent 的推理过程中抽出来，变成显式、可观测、可测试的分类与分发步骤。

本章会围绕三个问题展开：什么时候该用 Router，如何用 `Command` 路由到单个 Agent，如何用 `Send` 并行 fan-out 到多个 Agent，以及 stateless router 和 stateful router 的边界在哪里。

## 42.1 本章要解决的问题

在多领域系统里，用户请求常常不是直接交给一个 Agent 就能处理。比如：

- “这个功能为什么报错？”可能需要查询 GitHub issue、Notion 设计文档和 Slack 讨论。
- “我想了解企业版价格”应该交给 sales agent，而不是 support agent。
- “帮我比较这三种技术方案”可能需要多个专家并行研究，再合成结果。

如果让一个主 Agent 动态决定所有分派逻辑，它可能会变成 Subagents 模式。但有些系统不需要完整 supervisor。它们只需要一个更简单的前置步骤：判断输入属于哪些类别，然后把任务交给对应处理器。

Router 要解决的就是这个问题：把分类和分发显式化。

显式路由有几个好处：

- 可以用规则、模型或混合方式实现分类。
- 可以把路由结果记录下来，方便调试。
- 可以并行调用多个专业 Agent 或数据源。
- 可以把不同垂直领域的上下文隔离开。
- 可以让后续合成步骤只处理相关结果。

但 Router 也有代价：每次请求通常都需要一次路由判断；如果要跨多轮保留上下文，还需要额外的状态设计。

## 42.2 Router 的核心特征

LangChain 文档把 Router 的关键特征总结为三点：

| 特征 | 含义 | 工程影响 |
| --- | --- | --- |
| Router decomposes the query | Router 会拆解或分类用户请求 | 路由是显式步骤，不是隐藏在专家 Agent 内部 |
| Zero or more specialized agents are invoked in parallel | 可以调用零个、一个或多个专家 Agent | 适合多源检索、并行分析和 fan-out |
| Results are synthesized into a coherent response | 多个结果需要合成 | 必须设计聚合与冲突处理 |

这三点说明 Router 不只是“选择一个 Agent”。它也可以把一个请求拆成多个子查询，分发给多个 Agent，再把结果合并。

可以把 Router 架构理解成四段：

```mermaid
flowchart LR
    A["用户输入"] --> B["Router 分类或拆解"]
    B -->|Command| C["单个专门 Agent"]
    B -->|Send fan-out| D["多个专门 Agent 并行"]
    C --> E["结果合成"]
    D --> E
    E --> F["统一回答"]
```

这里最重要的设计点是：Router 只负责“应该去哪儿”，不应该承担所有业务处理。专门 Agent 负责领域任务，synthesizer 负责把结果整理成用户能读懂的答案。

## 42.3 什么时候使用 Router

Router 适合下面这些场景：

- 输入类别清晰，例如 billing、support、sales、engineering。
- 不同领域需要不同 Agent 或不同知识库。
- 一个请求可能需要多个来源并行查询。
- 你希望路由逻辑可测试、可替换、可观测。
- 你不需要一个长期维护多轮对话的 supervisor。
- 你想把路由和处理解耦。

不适合 Router 的情况也很明确：

- 用户需要在某个专家中持续多轮对话，这更像 Handoffs。
- 主 Agent 需要根据上下文动态编排多个专家，这更像 Subagents。
- 只是按需加载一段专业说明，这更像 Skills。
- 流程有强状态和业务分支，需要 Custom workflow。

一个实用判断是：如果你能在任务开始时较清楚地判断该找谁，Router 很合适；如果必须边聊边判断、边执行边调整，Router 可能太薄。

## 42.4 基本实现：用 Command 路由到单个 Agent

当一个请求只应该交给一个专门 Agent 时，可以使用 LangGraph 的 `Command`。

```python
from langgraph.types import Command

def classify_query(query: str) -> str:
    """Use LLM to classify query and determine the appropriate agent."""
    # Classification logic here
    ...

def route_query(state: State) -> Command:
    """Route to the appropriate agent based on query classification."""
    active_agent = classify_query(state["query"])

    # Route to the selected agent
    return Command(goto=active_agent)
```

这里有两个组件。

第一是 `classify_query`。它可以是规则，也可以是 LLM 调用，也可以是规则加模型的混合。比如关键词命中 `invoice`、`payment`、`refund` 时优先进入 billing agent；无法规则判断时再调用 LLM 分类。

第二是 `Command(goto=active_agent)`。它告诉 graph 下一步跳到哪个节点。这个节点通常是一个专门 Agent 或一个专门处理流程。

单路由适合互斥类别：

| 用户请求 | 路由结果 |
| --- | --- |
| “我的账单为什么多扣了？” | billing_agent |
| “这个 API 一直 500” | support_agent |
| “企业版怎么报价？” | sales_agent |

如果类别不是互斥的，一个请求可能需要多个来源，就应该考虑 `Send` 并行 fan-out。

## 42.5 并行实现：用 Send fan-out 到多个 Agent

当一个请求需要多个 Agent 同时处理时，可以使用 `Send` 返回多个分发目标。

```python
from typing import TypedDict
from langgraph.types import Send

class ClassificationResult(TypedDict):
    query: str
    agent: str

def classify_query(query: str) -> list[ClassificationResult]:
    """Use LLM to classify query and determine which agents to invoke."""
    # Classification logic here
    ...

def route_query(state: State):
    """Route to relevant agents based on query classification."""
    classifications = classify_query(state["query"])

    # Fan out to selected agents in parallel
    return [
        Send(c["agent"], {"query": c["query"]})
        for c in classifications
    ]
```

这里的 `classify_query` 不再返回一个 agent，而是返回多个 `{query, agent}`。Router 可以把原始问题拆成多个子查询，再把每个子查询发给对应 Agent。

例如用户问：“请比较 GitHub issue、Notion 设计文档和 Slack 讨论里关于这个功能的结论。” Router 可以生成：

| 子查询 | 目标 Agent |
| --- | --- |
| 查询 GitHub issue 中的 bug 讨论 | github_agent |
| 查询 Notion 设计文档中的原始方案 | notion_agent |
| 查询 Slack 里最近的团队讨论 | slack_agent |

这些 Agent 可以并行执行。完成后，系统需要一个 synthesizer 把结果合成：哪些信息一致，哪些有冲突，哪个来源最新，哪些结论需要标注不确定性。

## 42.6 结果合成：Router 不能只做分发

Router 架构常见错误是只设计了路由，没有设计合成。多个 Agent 返回结果后，如果直接拼接给用户，输出通常会重复、冲突或缺乏结论。

一个好的合成步骤应该做几件事：

- 去重：多个来源重复表达同一事实时合并。
- 冲突处理：不同来源不一致时标注来源和可能原因。
- 排序：按用户问题的重要性组织，而不是按 Agent 返回顺序。
- 置信度：区分明确事实、推断和缺失信息。
- 引用来源：保留每个结论来自哪个 Agent 或数据源。
- 补充空白：如果某个来源没有结果，说明缺失而不是假装完整。

因此，Router 架构至少包含三类节点：router、specialized agents、synthesizer。没有 synthesizer 的 router 只是 fan-out，不是完整回答系统。

## 42.7 Stateless Router：每次请求独立分类

LangChain 文档区分 stateless router 和 stateful router。Stateless router 最简单：每个请求独立路由，不记住上一次调用。

这适合：

- 搜索式任务；
- 单轮问答；
- 分类明确且不依赖对话历史；
- 工具型查询，例如“搜索这些文档源”；
- 作为另一个 conversational agent 的工具。

Stateless router 的优点是简单、可并行、容易测试。每次输入相同，路由结果应该相对稳定。它不需要管理多轮历史，也不需要决定哪些历史消息传给哪个 Agent。

缺点是多轮体验弱。用户第二轮说“那 Slack 里还有人补充吗？” 如果 router 没有历史，它就不知道“那”指前一轮的哪个功能或话题。要解决这个问题，要么由外层 conversational agent 补全 query，要么让 router 自己变成 stateful。

## 42.8 Stateful Router：跨轮次保留上下文的复杂性

Stateful router 会跨请求维护对话历史。它可以根据前文理解代词、省略和延续问题。但文档明确提醒：stateful routers 需要自定义 history management，而且一旦跨多个 Agent 和并行调用，历史管理会变复杂。

复杂性主要来自三个问题。

第一，路由历史应该保存什么？保存用户原始输入、路由分类、每个 Agent 的完整结果，还是只保存合成后的回答？

第二，给下游 Agent 传什么历史？如果把所有历史都传给每个 Agent，会造成 token 膨胀和上下文污染；如果只传当前 query，下游可能缺信息。

第三，不同 Agent 的语气、prompt 和假设不同。如果 router 在多轮中不断切换 Agent，用户可能感到对话不连贯。今天是 sales 风格，下一轮又像 support 风格，体验会断裂。

因此，LangChain 文档建议：如果需要清晰的多轮语义，考虑 Handoffs 或 Subagents，它们对多轮 conversation-aware orchestration 有更明确的语义。

## 42.9 Tool Wrapper：让对话 Agent 调用 Stateless Router

文档推荐的一个简单 stateful 方案是 tool wrapper：不要让 router 自己管理对话历史，而是把 stateless router 包装成一个 tool，交给一个 conversational agent 使用。

```python
from langchain.tools import tool

@tool
def search_docs(query: str) -> str:
    """Search across multiple documentation sources."""
    result = workflow.invoke({"query": query})
    return result["final_answer"]

conversational_agent = create_agent(
    model,
    tools=[search_docs],
    prompt="You are a helpful assistant. Use search_docs to answer questions."
)
```

这套结构把责任分开：

| 组件 | 责任 |
| --- | --- |
| Conversational agent | 维护用户多轮上下文，理解省略和追问 |
| `search_docs` tool | 把明确 query 交给 router workflow |
| Stateless router workflow | 分类、并行查询、合成结果 |

这样做的好处是 router 保持简单，history 由外层 Agent 管理。用户第二轮追问时，conversational agent 可以把“那 Slack 呢？”改写成完整查询，再调用 `search_docs`。

这是很多实际系统更稳的架构：外层负责对话，内层负责检索和路由。

## 42.10 Full Persistence：让 Router 自己维护历史

如果确实需要 router 自己维护历史，就要使用 persistence 存储消息历史，并在路由到 Agent 时选择性地把历史放进上下文。

这是一种 context engineering 的控制点。你可以决定：

- Router 自己的分类历史是否进入下游 Agent；
- 上一次 synthesize 的结果是否作为摘要传入；
- 某个 Agent 是否只看到与自己相关的历史；
- 多个并行 Agent 的结果是否进入全局历史；
- 用户下一轮提问如何与上轮结果绑定。

Full persistence 更灵活，也更容易出错。它适合真正需要 router 本身成为一个长期状态ful workflow 的系统，例如持续多轮调查、跨多个知识源逐步收集证据、或者需要长期保持 route-level memory 的研究助手。

但如果只是普通多轮聊天，优先考虑 tool wrapper。让 router 管理全部对话历史，通常比看起来更难。

## 42.11 Router 与 Subagents 的区别

文档特别比较了 Router 与 Subagents。两者都能把任务分派给多个 Agent，但路由决策发生的位置不同。

| 对比项 | Router | Subagents |
| --- | --- | --- |
| 路由方式 | 专门 routing step 先分类输入 | 主 supervisor Agent 在对话中动态决定 |
| 是否维护对话历史 | 通常不维护，除非 stateful | 主 Agent 维护上下文 |
| 是否多轮编排 | 默认不是 | 是，适合复杂多步工作 |
| 适合分类 | 输入类别清晰，可规则化 | 任务演化复杂，需要动态判断 |
| 并行 | `Send` 很适合 fan-out | 主 Agent 也可并行调用 subagents |
| 语义 | preprocessing step | conversation-aware orchestration |

如果你有清晰输入类别，想做确定性或轻量分类，用 Router。如果你需要一个主 Agent 根据持续变化的上下文灵活决定下一步，用 Subagents。

这个区别看似细，但会影响整个系统可维护性。Router 的优势是简单、清晰、可测试；Subagents 的优势是灵活、有上下文、能做多步协调。

## 42.12 Router 与 Handoffs 的区别

Router 与 Handoffs 也容易混淆。二者都可能把请求交给不同 Agent，但状态语义不同。

Router 常常是每次请求开始时重新分类。它回答的是“这个输入应该由谁处理”。Handoffs 则维护当前活跃阶段或活跃 Agent，回答的是“现在谁在和用户对话，是否要转交给另一个阶段”。

| 对比项 | Router | Handoffs |
| --- | --- | --- |
| 状态 | 默认 stateless | 依赖持久 state |
| 用户体验 | 每轮可能重新分类 | 当前 Agent/阶段可跨轮次保留 |
| 适合 | 多源查询、输入分类、并行 fan-out | 连续对话、阶段切换、直接交互 |
| 风险 | 多轮上下文不连贯 | 消息配对和状态路由复杂 |

如果用户问“帮我查 GitHub 和 Slack 里关于这个问题的信息”，用 Router 很自然。如果用户从销售流程转到技术支持，并希望之后都由技术支持继续处理，用 Handoffs 更自然。

## 42.13 路由分类的工程设计

Router 的质量取决于分类质量。分类做错，后面再强的专家 Agent 也会处理错误输入。

分类可以用三种方式实现：

| 方法 | 适合情况 | 优点 | 风险 |
| --- | --- | --- | --- |
| 规则分类 | 类别清晰、关键词稳定 | 快、便宜、可解释 | 覆盖不足 |
| LLM 分类 | 输入多样、语义复杂 | 灵活 | 成本和不确定性 |
| 混合分类 | 规则覆盖高置信场景，LLM 处理模糊场景 | 平衡成本与准确性 | 实现更复杂 |

对于生产系统，建议让分类输出结构化结果，而不是自由文本。例如返回：

```json
[
  {
    "agent": "github_agent",
    "query": "Find related issues about authentication timeout",
    "reason": "The user asks about a runtime error likely tracked in issues"
  }
]
```

结构化输出能让后续系统校验 agent 名称是否有效、query 是否为空、是否超过允许 fan-out 数量，以及是否需要 fallback。

## 42.14 Fan-out 的边界：并行不是越多越好

Router 支持零个、一个或多个 Agent 并行调用，但 fan-out 不是越多越好。每多调用一个 Agent，就增加一次模型调用、工具调用、延迟、成本和错误处理分支。

应控制 fan-out：

- 设置最大并行 Agent 数。
- 对低置信分类使用 fallback 或澄清问题。
- 对明显无关来源不要调用。
- 对高成本数据源设置阈值。
- 在合成阶段标注哪些来源未查询。

并行调用适合“多个来源都可能有独立证据”的任务，不适合“总有一个正确部门处理”的任务。后者应使用单路由。

## 42.15 实现检查表

设计 Router 架构时，可以按下面顺序检查。

| 检查项 | 推荐判断 |
| --- | --- |
| 是否适合 Router | 输入类别清晰，或需要多源并行查询 |
| 类别是否互斥 | 互斥用 `Command`，多来源用 `Send` |
| 分类方法是什么 | 规则、LLM 或混合 |
| 分类输出是否结构化 | 至少包含 agent、query、reason |
| Agent 名称是否可校验 | 避免 LLM 输出不存在的目标 |
| 是否需要结果合成 | 多 Agent 返回必须有 synthesizer |
| 是否需要跨轮上下文 | 默认 stateless；需要多轮时优先 tool wrapper |
| 是否要 full persistence | 只有 router 本身必须保留历史时才做 |
| Fan-out 是否受控 | 限制并行数量和高成本来源 |
| 错误如何处理 | 某个 Agent 失败时合成结果要说明缺失 |
| 是否可观测 | 记录分类、分发目标、每路结果和最终合成 |

Router 的好处来自清晰边界。它应该让系统知道“为什么这个请求去了这些 Agent”，而不是把路由变成又一个不可解释的黑箱。

## 本章小结

Router 是一种先分类、再分发的 multi-agent 模式。它适合 distinct verticals、清晰输入类别、多源并行查询和结果合成场景。通过 `Command`，Router 可以把请求路由到单个专门 Agent；通过 `Send`，Router 可以把请求 fan-out 到多个 Agent 并行处理。

本章最重要的判断有三点。第一，Router 是 preprocessing step，不是完整 supervisor；如果需要多轮、动态、conversation-aware 编排，Subagents 往往更合适。第二，Router 默认 stateless，跨轮对话最好由外层 conversational agent 维护，再把 stateless router 包装成 tool。第三，Router 的系统质量取决于分类输出和结果合成：分类要结构化、可校验，合成要处理去重、冲突、缺失和来源。

读完这一章后，读者应该能判断什么时候使用 Router，如何选择 `Command` 或 `Send`，以及如何在 stateless、tool wrapper 和 full persistence 之间做工程取舍。

## 参考资料

- LangChain Docs: Router  
  https://docs.langchain.com/oss/python/langchain/multi-agent/router
- LangChain Docs: Multi-agent  
  https://docs.langchain.com/oss/python/langchain/multi-agent
- LangChain Docs: Subagents  
  https://docs.langchain.com/oss/python/langchain/multi-agent/subagents
- LangChain Docs: Handoffs  
  https://docs.langchain.com/oss/python/langchain/multi-agent/handoffs
- LangGraph Docs: Command  
  https://docs.langchain.com/oss/python/langgraph/use-graph-api
- LangGraph Docs: Send  
  https://docs.langchain.com/oss/python/langgraph/graph-api
