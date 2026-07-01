# 第 43 章 Custom Workflow：用 LangGraph 显式编排复杂 Agent 流程

## 导读

这一章对应 LangChain 官方文档中的 Multi-agent / Custom workflow 页面。前几章分别讲了 Subagents、Handoffs、Skills 和 Router，它们都是常见的多 Agent 或多能力组织模式。但真实工程里，总会出现标准模式不够贴合的场景：流程有严格阶段、需要确定性规则、要并行处理、要循环重试，或者某个节点本身就是一个完整 Agent。

Custom workflow 的核心是使用 LangGraph 定义自己的执行图。你可以完全控制 graph structure：顺序步骤、条件分支、循环、并行执行，以及每个节点的数据输入输出。每个节点可以是普通函数、一次 LLM 调用，也可以是一个带 tools 的 LangChain agent。

因此，Custom workflow 不是另一个“Agent 类型”，而是一种工程组织方式：把 agentic behavior 放进可控的图结构里，让确定性逻辑和模型推理各做自己擅长的部分。

## 43.1 本章要解决的问题

标准多 Agent 模式各有适用边界。Subagents 适合主 Agent 委托专家；Handoffs 适合阶段切换；Skills 适合按需加载能力；Router 适合先分类再分发。但如果你的流程既有固定步骤，又有模型判断，还需要工具调用、检索、并行和合成，单一模式可能不够。

例如，一个知识库问答系统可能需要：

1. 先把用户问题改写成适合检索的查询。
2. 用向量检索从知识库取回文档。
3. 把检索内容交给 Agent 推理。
4. Agent 在必要时调用实时新闻工具补充信息。
5. 最后生成回答。

这里并不是所有步骤都应该交给 Agent。查询改写可以是一次结构化 LLM 调用；检索是确定性向量搜索；最终回答可以用 Agent，因为它需要在上下文和工具之间做判断。Custom workflow 允许你把这些步骤明确拆开，而不是让一个 Agent 在一个大 prompt 里自己完成所有事情。

## 43.2 Custom Workflow 的关键特征

LangChain 文档把 Custom workflow 的关键特征概括为四点：

| 特征 | 含义 | 工程价值 |
| --- | --- | --- |
| Complete control over graph structure | 完全控制节点和边 | 流程可解释、可测试、可审计 |
| Mix deterministic logic with agentic behavior | 确定性代码与 Agent 推理混合 | 不把所有判断都交给模型 |
| Support sequential, conditional, loops, parallel | 支持顺序、条件、循环和并行 | 能表达真实业务流程 |
| Embed other patterns as nodes | 可以把其他模式作为节点嵌入 | Router、Subagents、Agent 都能组合 |

这些特征说明，Custom workflow 更接近生产系统里的 workflow engine。区别在于，它允许某些节点是 LLM 或 Agent，而不是纯代码。

可以把它理解为：

```mermaid
flowchart LR
    A["START"] --> B["确定性预处理"]
    B --> C{"条件分支"}
    C -->|需要检索| D["Retrieve 节点"]
    C -->|无需检索| E["Agent 节点"]
    D --> E
    E --> F{"是否需要补充信息"}
    F -->|是| G["Tool/Agent 节点"]
    G --> E
    F -->|否| H["END"]
```

这样的图比一个巨大的 Agent prompt 更透明。你可以看到每个阶段做什么，状态如何流动，哪里使用模型，哪里使用确定性代码。

## 43.3 什么时候使用 Custom Workflow

Custom workflow 适合这些情况：

- 标准模式无法表达你的流程。
- 需要把确定性逻辑和 Agent 行为混在一起。
- 任务有多阶段处理，例如预处理、检索、推理、审核、合成。
- 路由逻辑复杂，不能只用简单 Router。
- 需要条件分支、循环、重试、并行或回退。
- 需要把 Subagents、Router、Skills 或普通 Agent 组合在一个流程里。
- 需要明确 state schema 和可观测执行路径。

不适合 Custom workflow 的情况：

- 只有一个简单 Agent 调用。
- 只是想把一个工具交给模型使用。
- 流程还不稳定，过早建图会限制迭代。
- 团队还没有能力维护显式状态和节点边界。

一个实用判断是：当你开始在 prompt 里写“先做 A，再根据 B 的结果决定 C，如果失败就 D，最后 E”时，很可能应该考虑把流程显式写成 LangGraph workflow。

## 43.4 基本实现：在 LangGraph 节点中调用 LangChain Agent

官方文档给出的核心 insight 是：你可以在任何 LangGraph node 中直接调用 LangChain agent。

```python
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END

agent = create_agent(model="openai:gpt-5.5", tools=[...])

def agent_node(state: State) -> dict:
    """A LangGraph node that invokes a LangChain agent."""
    result = agent.invoke({
        "messages": [{"role": "user", "content": state["query"]}]
    })
    return {"answer": result["messages"][-1].content}

workflow = (
    StateGraph(State)
    .add_node("agent", agent_node)
    .add_edge(START, "agent")
    .add_edge("agent", END)
    .compile()
)
```

这个示例很短，但它说明了 Custom workflow 的核心组合方式：

- LangGraph 负责流程、状态和节点连接。
- LangChain agent 负责某个节点内部的模型推理和工具调用。
- 节点通过返回 dict 更新 graph state。

这与把 Agent 当成整个应用不同。这里的 Agent 只是 workflow 的一个节点，它只负责某一步。

## 43.5 State：Custom Workflow 的数据脊柱

Custom workflow 的关键是 state。每个节点读取 state 中自己需要的字段，再返回要更新的字段。这样，流程中的信息不必全部塞进 messages，而可以结构化存放。

例如 RAG pipeline 中的 state 可以包含：

```python
class State(TypedDict):
    question: str
    rewritten_query: str
    documents: list[str]
    answer: str
```

这四个字段分别对应不同阶段：

| 字段 | 由谁写入 | 被谁读取 |
| --- | --- | --- |
| `question` | 用户输入 | rewrite、agent |
| `rewritten_query` | rewrite 节点 | retrieve 节点 |
| `documents` | retrieve 节点 | agent 节点 |
| `answer` | agent 节点 | 最终输出 |

结构化 state 的好处是清晰。检索节点不需要知道对话历史；Agent 节点不需要重新推断检索 query；最终结果也不用从一长串 messages 里解析。

在复杂系统里，state schema 就是 workflow contract。节点之间通过它协作，而不是通过隐式自然语言传递所有信息。

## 43.6 RAG Pipeline 示例：三类节点协作

官方文档用 WNBA stats assistant 作为示例，展示一个自定义 RAG workflow。这个流程包含三类节点。

| 节点类型 | 示例节点 | 作用 |
| --- | --- | --- |
| Model node | Rewrite | 用结构化输出把用户问题改写成更适合检索的 query |
| Deterministic node | Retrieve | 执行向量相似度搜索，不调用 LLM |
| Agent node | Agent | 基于检索上下文回答，并可调用工具补充最新新闻 |

这个拆分很有代表性。它没有让 Agent 自己一边改写 query、一边检索、一边决定是否查新闻，而是把确定性流程显式化：

1. `rewrite_query` 用模型把问题改写成检索查询。
2. `retrieve` 用 retriever 获取相关文档。
3. `call_agent` 把文档拼成 context，再让 Agent 基于上下文回答。

这类设计的好处是每一步都可替换。你可以单独评估 query rewrite 的质量，单独优化 retriever，单独调试 Agent 回答。

## 43.7 Model Node：结构化输出让中间结果可控

RAG 示例中的 rewrite 节点使用 `with_structured_output`，让模型返回符合 `RewrittenQuery` schema 的结果。

```python
class RewrittenQuery(BaseModel):
    query: str

def rewrite_query(state: State) -> dict:
    response = model.with_structured_output(RewrittenQuery).invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": state["question"]}
    ])
    return {"rewritten_query": response.query}
```

这体现了一个重要工程原则：中间节点输出应尽量结构化。不要让模型自由写一段解释，再由下游节点解析自然语言。对于 workflow，节点之间传递的是数据，不是散文。

结构化输出适合：

- 查询改写；
- 路由分类；
- 信息抽取；
- 风险评分；
- 决策标签；
- 任务拆解。

当一个节点的输出会被程序读取，优先用 schema 约束它。

## 43.8 Deterministic Node：确定性逻辑不要交给模型

示例中的 retrieve 节点不调用 LLM。它读取 `rewritten_query`，调用 retriever，返回文档列表。

```python
def retrieve(state: State) -> dict:
    docs = retriever.invoke(state["rewritten_query"])
    return {"documents": [doc.page_content for doc in docs]}
```

这是 Custom workflow 的另一个重要原则：确定性逻辑应该用代码完成。向量检索、权限过滤、数据库查询、格式转换、排序、去重、阈值判断，都不需要让模型“想办法”完成。

模型擅长语义理解、生成、归纳和不确定推理；代码擅长稳定执行、校验和状态更新。Custom workflow 的价值正是把两者放在正确位置。

## 43.9 Agent Node：把推理和工具使用放在需要的位置

RAG 示例中的最后一步是 Agent node。它把检索到的文档拼成 context，把原始问题一起交给 LangChain agent。这个 agent 还可以使用 `get_latest_news` 工具查询最新消息。

```python
def call_agent(state: State) -> dict:
    context = "\n\n".join(state["documents"])
    prompt = f"Context:\n{context}\n\n Question: {state['question']}"
    response = agent.invoke({"messages": [{"role": "user", "content": prompt}]})
    return {"answer": response["messages"][-1].content_blocks}
```

这里 Agent 的职责是基于上下文生成回答，并在必要时调用工具补充信息。它不负责检索本身，也不负责改写 query。这种职责边界让 Agent 更专注，减少“一个 Agent 管全部”的混乱。

但也要注意上下文注入方式。示例中直接把文档拼入 prompt，适合教学和小规模场景。生产系统中可能需要：

- 控制文档数量和长度；
- 保留来源 metadata；
- 标注检索置信度；
- 对文档做去重和排序；
- 避免把不可信内容直接提升为系统指令；
- 在回答中保留引用。

## 43.10 Custom Workflow 与 Router 的关系

官方文档指出，Router pattern 本身就是 custom workflow 的一个例子。上一章讲的 Router，可以理解为一个特定形态的 LangGraph workflow：先分类，再 fan-out，再 synthesize。

Custom workflow 比 Router 更一般。Router 的重点是分发；Custom workflow 可以表达更多结构：

| 结构 | Router 是否覆盖 | Custom workflow 是否覆盖 |
| --- | --- | --- |
| 单次分类后分发 | 是 | 是 |
| 多阶段预处理 | 部分 | 是 |
| 条件分支 | 部分 | 是 |
| 循环重试 | 否 | 是 |
| 人工审核 | 需要额外组合 | 是 |
| 多模式嵌套 | 部分 | 是 |
| 复杂 state schema | 需要自定义 | 是 |

因此，Router 可以作为 Custom workflow 的一个节点或子图；Subagents、Handoffs 和 Skills 也可以嵌入其中。Custom workflow 是把这些模式组合起来的底层编排方式。

## 43.11 与 Standard Patterns 的关系

Custom workflow 不是要替代前面所有模式，而是在它们不够用时提供更底层的编排能力。

| 模式 | 适合情况 | 何时升级到 Custom workflow |
| --- | --- | --- |
| Skills | 按需加载 prompt 和资源 | 需要状态化工具切换、流程约束或多阶段处理 |
| Subagents | 主 Agent 委托专家执行 | 需要显式节点、并行、重试、状态检查 |
| Handoffs | 阶段或活跃 Agent 切换 | 需要复杂 graph 路由、多个子流程 |
| Router | 分类后分发 | 需要前后处理、循环、人工审核、复杂合成 |

一个成熟系统常常不是“选择一种模式”，而是在 LangGraph 中组合多种模式。例如：

- Rewrite 节点：结构化 LLM 调用。
- Router 节点：决定查询哪些数据源。
- Subagent 节点：执行领域研究。
- Deterministic 节点：合并、去重、过滤。
- HITL 节点：审核高风险动作。
- Final Agent 节点：生成最终回答。

这就是 Custom workflow 的意义：它提供一个可以承载复杂组合的骨架。

## 43.12 设计 Custom Workflow 的常见误区

第一个误区是过度建图。不是所有任务都需要 LangGraph。一个简单问答 Agent 如果没有明确阶段和状态，硬拆成很多节点只会增加维护成本。

第二个误区是把所有节点都做成 Agent。Custom workflow 的价值恰恰在于混合确定性逻辑和 agentic behavior。能用代码稳定完成的事情，不要交给 LLM。

第三个误区是 state schema 太松。节点之间如果都通过 `messages` 或自由文本传递信息，就失去了 workflow 的结构优势。关键中间结果应有明确字段。

第四个误区是缺少错误路径。生产 workflow 需要考虑检索为空、模型结构化输出失败、工具超时、Agent 返回不完整、人工审核拒绝等情况。

第五个误区是没有观测。Custom workflow 的优势之一是可观测，如果没有 trace、日志和节点级指标，就无法利用这个优势。

## 43.13 实现检查表

设计 Custom workflow 时，可以按下面顺序检查。

| 检查项 | 推荐判断 |
| --- | --- |
| 是否需要自定义流程 | 标准模式不够，或需要多阶段/分支/循环/并行 |
| State schema 是否清楚 | 每个关键中间结果有结构化字段 |
| 哪些节点是确定性的 | 检索、过滤、排序、校验、格式转换优先用代码 |
| 哪些节点需要 LLM | 查询改写、分类、抽取、总结、生成 |
| 哪些节点需要 Agent | 需要工具调用和多步推理时才用 Agent |
| 是否需要嵌入其他模式 | Router、Subagents、Handoffs、Skills 都可作为节点组合 |
| 边条件是否明确 | 条件分支要有可测试逻辑 |
| 是否有错误处理 | 为空、失败、超时、拒绝都要有路径 |
| 是否需要持久化 | 多轮、长任务、interrupt 或恢复都需要 checkpointer |
| 是否可观测 | 用 LangSmith 或日志记录每个节点输入输出 |
| 是否可测试 | 节点级测试和端到端测试都要有 |

Custom workflow 的目标是把复杂性摆到明面上，而不是让模型在隐式 prompt 中承担所有流程控制。好的 workflow 会让团队能清楚回答：每一步为什么存在、输入是什么、输出是什么、失败时怎么走。

## 本章小结

Custom workflow 是用 LangGraph 显式编排复杂 Agent 流程的模式。它允许开发者完全控制 graph structure，把顺序步骤、条件分支、循环、并行执行、确定性代码、LLM 调用和完整 LangChain agent 组合在同一个流程中。

本章最重要的判断有三点。第一，当标准模式无法表达业务流程，或者需要混合确定性逻辑和 Agent 行为时，Custom workflow 才真正有价值。第二，StateGraph 的 state schema 是工作流的数据脊柱，应通过结构化字段传递中间结果。第三，Agent 应只放在需要多步推理和工具调用的位置；检索、过滤、格式转换和校验等确定性任务应由普通代码节点完成。

读完这一章后，读者应该能判断什么时候从 Skills、Subagents、Handoffs 或 Router 升级到 Custom workflow，也能用 LangGraph 把 model node、deterministic node 和 agent node 组织成清晰、可测试、可观测的生产级流程。

## 参考资料

- LangChain Docs: Custom workflow  
  https://docs.langchain.com/oss/python/langchain/multi-agent/custom-workflow
- LangChain Docs: Router  
  https://docs.langchain.com/oss/python/langchain/multi-agent/router
- LangChain Docs: Multi-agent  
  https://docs.langchain.com/oss/python/langchain/multi-agent
- LangGraph Docs: Overview  
  https://docs.langchain.com/oss/python/langgraph/overview
- LangGraph Docs: Graph API  
  https://docs.langchain.com/oss/python/langgraph/graph-api
- LangChain Docs: Retrieval  
  https://docs.langchain.com/oss/python/langchain/retrieval
