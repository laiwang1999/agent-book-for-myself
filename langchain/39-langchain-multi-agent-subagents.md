# 第 39 章 Subagents：用主 Agent 统一调度专门 Agent

## 导读

这一章对应 LangChain 官方文档中的 Multi-agent / Subagents 页面。上一章讲 Multi-agent 的总览，比较了 Subagents、Handoffs、Skills、Router 和 Custom workflow 五种模式。本章聚焦其中最常用的一种：Subagents，也就是由一个中心主 Agent，通常也叫 supervisor，负责把任务分派给多个专门 Agent。

Subagents 模式的核心机制很简单：主 Agent 不直接把所有领域知识和工具都放进自己的上下文，而是把每个专门 Agent 包装成一个 tool。主 Agent 根据用户请求决定调用哪个 subagent、传入什么任务描述、如何使用返回结果。Subagent 执行时拥有干净的上下文窗口，完成后只把结果返回给主 Agent。

因此，Subagents 的本质不是“多个 Agent 互相聊天”，而是“主 Agent 把复杂工作委托给隔离上下文中的专家”。它适合多个领域能力并存、需要集中控制、希望减少主对话上下文膨胀的系统。

## 39.1 本章要解决的问题

单 Agent 在能力变多后最容易出现两个问题：上下文变长，工具变多。上下文变长会增加成本和噪音，工具变多会增加模型选择工具的难度。Subagents 模式试图用一个折中结构解决这两个问题。

主 Agent 只保留全局对话、任务理解和编排职责；每个 subagent 只负责一个相对独立的领域，例如 research、writing、calendar、email、CRM、database。这样，主 Agent 不必在每次调用时加载所有领域上下文，subagent 也不必知道完整对话历史。

这带来一个重要效果：context isolation。每次 subagent 调用都在相对干净的上下文窗口里进行，复杂子任务不会污染主 Agent 的长期对话。Subagent 完成任务后，主 Agent 只需要看到最终结果或压缩后的摘要。

但这也带来新的设计问题：

- 主 Agent 怎样知道什么时候调用哪个 subagent？
- Subagent 应该接收简单 query，还是接收完整对话历史？
- Subagent 返回最终文本就够了，还是需要把状态也传回来？
- 子任务应该同步等待，还是后台执行？
- Subagent 是否需要自己的持久状态？
- 当 subagent 内部需要人工确认时，interrupt 如何工作？

本章围绕这些问题展开。

## 39.2 Subagents 的关键特征

LangChain 文档把 Subagents 模式描述为一个中心主 Agent 调度多个 subagents。它有几个关键特征。

| 特征 | 含义 | 工程影响 |
| --- | --- | --- |
| Centralized control | 所有路由都经过主 Agent | 主 Agent 保留全局控制权和最终响应权 |
| No direct user interaction | Subagent 默认不直接与用户对话 | 用户看到的是主 Agent 的统一输出 |
| Subagents via tools | Subagent 被包装成 LangChain tool | 主 Agent 用工具调用机制委托任务 |
| Parallel execution | 主 Agent 可以在一轮里调用多个 subagents | 适合多个独立子任务并行处理 |
| Stateless by default | Subagent 默认不记住过去交互 | 记忆由主 Agent 维护，subagent 调用保持隔离 |

这里的 stateless 很重要。Subagent 通常不维护跨调用对话历史；每次被调用时，主 Agent 给它一个任务，它完成后返回结果。这不是缺陷，而是设计目标：让每次子任务在干净上下文中执行。

如果确实需要 subagent 跨调用保留自己的历史，也可以通过 checkpointing 进入 continuations mode，但这应该是显式选择，而不是默认假设。

## 39.3 Supervisor 与 Router 的区别

Subagents 模式中的主 Agent 常被称为 supervisor。它和 Router 很容易混淆，但职责不同。

| 对比项 | Supervisor / Subagents | Router |
| --- | --- | --- |
| 本质 | 一个完整 Agent | 通常是一次分类或分发步骤 |
| 是否维护对话上下文 | 是，主 Agent 维护多轮上下文 | 通常不维护，除非额外包装 |
| 调用时机 | 在推理过程中动态决定调用谁 | 通常在任务开始时先分类 |
| 结果处理 | 主 Agent 继续编排、合成、追问 | 结果通常交给下游流程处理 |
| 适合场景 | 多轮任务、动态委托、集中控制 | 输入分类清晰、批量分发、并行处理 |

一个实用判断是：如果系统需要一个长期存在的协调者，它能理解用户多轮上下文，并在任务执行中不断决定调用哪个专家，那么这是 supervisor。如果只是把输入分类到某个处理器或一组处理器，这更像 router。

## 39.4 什么时候使用 Subagents

Subagents 适合这些情况：

- 系统有多个 distinct domains，例如 calendar、email、CRM、database、research、writer。
- 子任务不需要直接与用户对话，只需要把结果返回给主 Agent。
- 你希望主 Agent 保持集中 workflow control。
- 子任务上下文很大，不希望污染主对话。
- 不同团队需要独立开发和维护不同能力。
- 多个子任务可以在同一轮中并行执行。

如果系统只是有少量普通 tools，一个单 Agent 往往更简单。不要因为有两个工具就拆 subagent。Subagents 的价值来自领域隔离和上下文隔离，而不是来自“把函数换成 Agent”。

文档也提醒：如果 subagent 内部确实需要用户输入，可以在 subagent 内部使用 LangGraph interrupts。这样主 Agent 仍然是编排者，但 subagent 可以在执行到某个步骤时暂停，向用户收集澄清或审批信息。

## 39.5 基本实现：把 subagent 包装成 tool

Subagents 的最小实现，就是创建一个 subagent，然后用 `@tool` 包装一个函数，让主 Agent 能调用它。

```python
from langchain.tools import tool
from langchain.agents import create_agent

subagent = create_agent(model="google_genai:gemini-3.5-flash", tools=[...])

@tool("research", description="Research a topic and return findings")
def call_research_agent(query: str):
    result = subagent.invoke({"messages": [{"role": "user", "content": query}]})
    return result["messages"][-1].content

main_agent = create_agent(
    model="google_genai:gemini-3.5-flash",
    tools=[call_research_agent],
)
```

这里有三个边界要看清楚。

第一，主 Agent 看到的是一个 tool，名字是 `research`，描述是“Research a topic and return findings”。因此，工具名和描述就是主 Agent 决定是否调用 subagent 的主要依据。

第二，subagent 看到的是一个新的 user message，而不是主对话中的全部上下文。默认情况下，它只根据传入 query 工作。

第三，主 Agent 最终只拿到 subagent 最后一条消息的 content。Subagent 在内部做了多少推理、调用了多少工具，主 Agent 默认并不知道，除非你主动把这些信息格式化返回。

这三个点对应后面的 context engineering：spec、input、output。

## 39.6 同步执行与后台执行

Subagent 执行可以是同步的，也可以是后台的。这里的 async 不是指 Python 的 `async/await`，而是指主 Agent 是否等待 subagent 完成。

| 模式 | 主 Agent 行为 | 适合场景 | 代价 |
| --- | --- | --- | --- |
| Synchronous | 等待 subagent 完成后继续 | 主 Agent 下一步依赖结果 | 实现简单，但用户要等待 |
| Asynchronous | 启动后台任务后继续对话 | 子任务独立、用户不应等待 | 实现复杂，需要 job 管理 |

同步是默认模式。它适合数据获取、分析、汇总这类“没有结果就无法继续”的任务。例如主 Agent 要写一份报告，必须先等待 research subagent 返回资料。

后台执行适合长任务或独立任务。例如用户让系统“后台分析这个代码库，完成后通知我”。主 Agent 可以启动任务，返回 job ID，然后继续与用户对话。

后台模式通常需要三个工具：

| 工具 | 作用 |
| --- | --- |
| Start job | 启动后台任务，返回 job ID |
| Check status | 查询任务状态，例如 pending、running、completed、failed |
| Get result | 获取完成后的结果 |

后台任务完成后，应用层还需要通知用户。文档给出的思路是：显示一个通知，用户点击后向 Agent 发送类似“Check job_123 and summarize the results”的消息。这说明后台 subagent 不只是 Agent 代码问题，还涉及应用 UI、任务队列、持久化和通知机制。

## 39.7 Tool per agent：每个 subagent 一个工具

最直接的模式是 tool per agent：每个 subagent 包装成一个独立 tool。比如 `research_agent` 对应 `research` tool，`writer_agent` 对应 `write` tool，`reviewer_agent` 对应 `review` tool。

这种方式的优势是控制细。每个 tool 都可以有自己的名称、描述、参数 schema、输入转换、输出格式化、错误处理和权限策略。主 Agent 也能通过工具描述明确知道各 subagent 的能力边界。

它适合：

- subagent 数量较少；
- 每个 subagent 的输入输出差异明显；
- 需要为不同 subagent 做细粒度 context engineering；
- 希望工具 schema 明确表达不同领域参数。

代价是配置量会变多。每新增一个 subagent，都要新增工具包装函数，并把它注册给主 Agent。如果团队多、agent 多、注册频繁，这种方式会逐渐变重。

## 39.8 Single dispatch tool：用一个 task 工具调度多个 subagents

另一种模式是 single dispatch tool。主 Agent 只看到一个参数化工具，例如 `task(agent_name, description)`。它通过 `agent_name` 选择要调用的 subagent，通过 `description` 传入任务。

```python
SUBAGENTS = {
    "research": research_agent,
    "writer": writer_agent,
}

@tool
def task(agent_name: str, description: str) -> str:
    """Launch an ephemeral subagent for a task."""
    agent = SUBAGENTS[agent_name]
    result = agent.invoke({
        "messages": [{"role": "user", "content": description}]
    })
    return result["messages"][-1].content
```

这种方式适合 agent registry 规模变大、不同团队独立开发 subagent、希望用约定减少配置的场景。

它的优点是组合简单：主 Agent 永远调用同一个 `task` 工具，只是选择不同 `agent_name`。添加新 subagent 时，可以只更新 registry 或发现机制，不一定修改主 Agent 的工具列表。

它的代价是输入输出更统一，个性化空间更少。所有 subagent 都通过同一个工具入口，主 Agent 的选择依赖 `agent_name` 和描述信息。如果不同 subagent 有非常不同的参数 schema，single dispatch 就会显得粗糙。

一个很关键的理解是：single dispatch 的 subagent 可以拥有与主 Agent 相同的能力。此时调用 subagent 的目的不一定是获得不同工具，而是获得 context isolation：让复杂、多步骤任务在隔离上下文中完成，只把简洁结果返回主线程。

## 39.9 Subagent specs：让主 Agent 知道该调用谁

Subagent specs 是主 Agent 对 subagent 的认知入口。它通常由 name 和 description 组成。

| 元素 | 作用 | 建议 |
| --- | --- | --- |
| Name | 主 Agent 如何引用 subagent | 清晰、动作导向，例如 `research_agent`、`code_reviewer` |
| Description | 主 Agent 知道这个 subagent 能做什么 | 明确任务类型、适用边界和何时使用 |

工具描述不是文档装饰，而是路由信号。描述太宽，主 Agent 会过度调用；描述太窄，主 Agent 可能漏调用；描述含糊，主 Agent 可能选错。

对于 single dispatch tool，还需要告诉主 Agent 有哪些 subagents 可用。文档给了三种方式。

| 方法 | 适合情况 | 取舍 |
| --- | --- | --- |
| System prompt enumeration | 少量固定 subagents，通常少于 10 个 | 简单，但 registry 变化时要改 prompt |
| Enum constraint | 少量固定 subagents，需要类型安全 | 明确且可校验，但变更要改代码 |
| Tool-based discovery | 大量或动态 subagents | 可扩展、节省 prompt，但实现更复杂 |

如果 agent registry 很小，直接写进 system prompt 是最简单的做法。如果希望参数校验更强，可以用 enum 限制 `agent_name`。如果 subagent 很多，或者由不同团队动态注册，就应该提供 `list_agents` 或 `search_agents` 这样的发现工具，让主 Agent 按需查询。

这也是 progressive disclosure 的一个应用：不要把所有 subagent 说明一次性塞进上下文，而是在需要时再发现和加载。

## 39.10 Subagent inputs：给子 Agent 刚好够用的上下文

Subagent 输入决定了它能否完成任务。最简单的输入是 query：主 Agent 给 subagent 一段任务描述，subagent 自己完成。但很多真实任务需要更多上下文，例如完整消息历史、先前工具结果、用户偏好、权限信息、任务元数据或业务状态。

LangChain 文档示例中，包装 subagent 的 tool 可以通过 `ToolRuntime` 访问主 Agent state，然后把 state 中需要的内容转成 subagent 输入。

这体现了一个重要原则：不要默认把全部主对话历史传给 subagent。应该根据 subagent 任务构造最小充分输入。

可以按下面方式选择输入范围：

| 输入策略 | 适合场景 | 风险 |
| --- | --- | --- |
| Query only | 子任务独立，主 Agent 已经提炼清楚需求 | 信息可能不足 |
| Query + selected messages | 需要少量上下文，例如用户偏好或最近约束 | 需要正确筛选 |
| Full conversation history | 子任务高度依赖完整对话 | 上下文膨胀，隐私和噪音增加 |
| Query + state keys | 需要结构化业务状态 | state schema 要在主 Agent 和 subagent 中对齐 |
| Query + prior results | 子任务依赖上游结果 | 要明确来源和可信度 |

这里的关键不是技术上能不能传，而是 subagent 应该知道什么。Subagent 的价值来自隔离，如果你把所有上下文都传过去，就会削弱这种隔离。

## 39.11 Subagent outputs：主 Agent 只能使用你返回的东西

Subagent 输出是另一个常见失败点。Subagent 可能在内部做了很多工具调用和推理，但如果最终消息没有包含关键结果，主 Agent 默认看不到这些过程。文档明确提醒：要告诉 subagent 最终应该返回什么。

有两种处理方式。

第一种是 prompt subagent：在 subagent 的 system prompt 中明确要求最终回答包含结论、证据、限制、后续建议等。适合大多数文本型结果。

第二种是 format in code：包装工具拿到 subagent 结果后，在代码中提取或补充结构化信息，再返回给主 Agent。必要时可以用 LangGraph `Command` 更新主 Agent state，同时插入对应 `ToolMessage`。

例如，当 subagent 产出不仅是文本结论，还包含结构化状态时，可以返回 `Command(update={...})`，把状态键传回主 Agent。

输出设计应回答三个问题：

1. 主 Agent 下一步需要什么信息？
2. 哪些细节应该压缩，哪些必须保留？
3. 结果是否应该只作为 tool message，还是还要更新 state？

一个好的 subagent 输出不只是“完成了”。它应该包含足够让主 Agent 继续编排的结果、置信度、失败点和必要引用。

## 39.12 Checkpointing 与状态检查

默认情况下，subagents 使用 inherited checkpointer mode。每次调用从 fresh state 开始，支持 interrupts，并且可以安全并行运行。这与 subagent 默认 stateless 的设计一致。

如果希望 subagent 跨调用维护自己的持久对话历史，可以用 `checkpointer=True` 编译它，也就是 continuations mode。这适合确实需要 subagent 记住自己历史的场景，但会削弱“每次调用干净隔离”的默认优势。

文档还指出一个重要限制：因为 subagents 是在 tool functions 内部被调用的，LangGraph 无法静态发现这些 subgraphs。因此，使用 `get_state` with subgraphs 时，不会返回这些 subagent state。

如果你需要读取嵌套图状态，例如在 interrupt 期间检查 subagent 内部状态，应该在自定义 graph 的 node function 中调用 subagent，而不是把它藏在 tool function 里。这样 LangGraph 才能更明确地管理 subgraph persistence 和状态可见性。

可以把状态选择总结为：

| 需求 | 推荐方式 |
| --- | --- |
| 每次子任务独立执行 | 默认 inherited checkpointer mode |
| Subagent 内部支持 interrupt，但不跨调用保留历史 | 默认模式即可 |
| Subagent 需要长期记住自己的对话 | `checkpointer=True` continuations mode |
| 需要外部检查嵌套状态 | 用自定义 LangGraph node 调用 subagent |

## 39.13 用户交互：subagent 不是直接聊天对象，但可以 interrupt

Subagents 默认不直接与用户对话。用户与主 Agent 对话，主 Agent 调用 subagent，subagent 返回结果。这保证了统一入口和集中控制。

但这不意味着 subagent 永远不能向用户要信息。文档指出，可以在 subagent 内部使用 interrupts，暂停执行并收集用户输入。例如，一个 calendar subagent 在创建会议前发现缺少时间，或者一个 database subagent 在执行高风险查询前需要确认。

这里要区分两种交互：

| 交互类型 | 控制权 | 适合模式 |
| --- | --- | --- |
| 用户长期与专家 Agent 对话 | 活跃 Agent 切换 | Handoffs |
| Subagent 执行中临时需要澄清或审批 | 主 Agent 仍是编排者 | Subagents + interrupts |

如果用户会在接下来多轮持续与某个专家交流，Handoffs 更自然。如果只是子任务中途需要一次确认，Subagents 内部 interrupt 更合适。

## 39.14 实现检查表

设计 Subagents 系统时，可以按下面顺序检查。

| 检查项 | 推荐判断 |
| --- | --- |
| 是否需要 subagent | 如果只是少量 tools，先用单 Agent |
| 主 Agent 职责是否清楚 | 主 Agent 负责理解、路由、合成和最终响应 |
| Subagent 边界是否清楚 | 每个 subagent 有明确领域、工具和输出 |
| 选择 tool-per-agent 还是 single dispatch | 少量差异化用前者，大量标准化用后者 |
| 工具描述是否可路由 | name 和 description 要明确何时使用 |
| 输入是否最小充分 | 不要默认传完整对话历史 |
| 输出是否可继续编排 | 明确返回结论、证据、失败点和必要状态 |
| 是否需要后台执行 | 长任务用 job 模式，不要阻塞主对话 |
| 是否需要 subagent 持久状态 | 默认 stateless，只有明确需要时才开启 |
| 是否需要状态检查 | 需要嵌套 state inspection 时考虑自定义 graph |
| 是否需要用户输入 | 临时澄清用 interrupt，长期专家对话用 handoff |

Subagents 的成功不取决于 Agent 数量，而取决于边界是否合理。主 Agent 应该像一个清醒的协调者：知道该问谁、问什么、如何解释结果、何时停止继续委托。Subagent 则应该像一个专门执行者：上下文小、职责清、输出可用。

## 本章小结

Subagents 是一种集中控制的 multi-agent 模式。主 Agent 作为 supervisor 维护全局对话和编排权，把专门 Agent 包装成 tools 来调用。Subagent 默认 stateless，不直接与用户对话，每次调用在隔离上下文中完成任务，再把结果交回主 Agent。

本章最重要的工程判断有四点。第一，Subagents 适合 distinct domains、集中 workflow control 和 context isolation，不适合少量简单工具场景。第二，实现上可以选择 tool per agent 或 single dispatch tool，前者灵活，后者更适合规模化和团队分工。第三，context engineering 要覆盖 specs、inputs 和 outputs：主 Agent 要知道调用谁，subagent 要拿到刚好够用的上下文，返回结果要能支持主 Agent 继续决策。第四，checkpointing 和 state inspection 有明确边界：默认模式保持干净状态，持久 subagent 和嵌套状态检查需要显式设计。

读完这一章后，读者应该能把一个复杂 Agent 系统拆成主 Agent 与多个专门 subagents，并知道如何在工具包装、上下文传递、结果返回、后台任务和状态持久化之间做取舍。

## 参考资料

- LangChain Docs: Subagents  
  https://docs.langchain.com/oss/python/langchain/multi-agent/subagents
- LangChain Docs: Multi-agent  
  https://docs.langchain.com/oss/python/langchain/multi-agent
- LangChain Docs: Context engineering  
  https://docs.langchain.com/oss/python/langchain/context-engineering
- LangGraph Docs: Subgraph persistence  
  https://docs.langchain.com/oss/python/langgraph/use-subgraphs
- LangGraph Docs: Interrupts  
  https://docs.langchain.com/oss/python/langgraph/interrupts
