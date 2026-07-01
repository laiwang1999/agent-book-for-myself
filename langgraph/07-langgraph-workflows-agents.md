# 第 7 章 Workflows 与 Agents：从固定路径到动态决策

## 导读

这一章对应 LangGraph 官方文档中的 Workflows and agents 页面。前一章讲的是如何用 LangGraph 思维拆解业务流程，本章则进一步总结常见的 workflow 和 agent 模式：什么时候用固定路径，什么时候用动态决策，什么时候并行，什么时候循环优化，什么时候让模型自己选择工具。

官方文档开头给出一个很关键的区分：workflows 有预先确定的代码路径，并按特定顺序运行；agents 更动态，可以定义自己的过程和工具使用方式。这个区分会贯穿整章，也是设计 LangGraph 系统时最重要的架构判断之一。

## 7.1 本章要解决的问题

在构建 LLM 应用时，开发者经常把所有复杂流程都称为 Agent。但从工程角度看，并不是所有多步 LLM 系统都应该设计成动态 Agent。

本章要解决的问题是：

| 问题 | 回答 |
| --- | --- |
| Workflow 和 Agent 有什么区别 | Workflow 路径更固定，Agent 路径更动态。 |
| 常见 workflow 模式有哪些 | Prompt chaining、parallelization、routing、orchestrator-worker、evaluator-optimizer。 |
| LangGraph 为什么适合这些模式 | 它提供 graph、state、conditional edges、parallel branches、`Send`、tool nodes 等能力。 |
| 什么时候使用 Agent | 当问题和解决路径不可预测，需要模型自主选择工具和过程时。 |
| 工具执行如何在 LangGraph 中表达 | 可以手写 tool node，也可以使用预构建 `ToolNode`。 |

这一章可以理解为 LangGraph 模式库。它不是只教一个例子，而是帮助读者建立选择模式的判断框架。

## 7.2 Workflow 与 Agent 的核心差异

官方文档对二者的区分很直接：

- Workflows：代码路径预先确定，系统按设计好的顺序运行。
- Agents：更动态，由模型决定流程、工具使用和解决路径。

这个差异可以用表格表示：

| 维度 | Workflow | Agent |
| --- | --- | --- |
| 路径 | 预先设计，较固定 | 运行时动态决定 |
| 控制权 | 开发者主导 | 模型拥有更多决策权 |
| 适合任务 | 可拆解、可验证、步骤明确 | 问题开放、路径不确定、需要探索 |
| 可预测性 | 更高 | 更低 |
| 调试难度 | 相对较低 | 相对较高 |
| 常见风险 | 设计过死，覆盖不了异常路径 | 自主性过高，可能走偏或循环 |

工程上，一个可靠的原则是：能用 workflow 清楚表达的，不要急着交给 Agent；只有当流程本身无法预先定义，或者需要模型在运行中自主选择策略时，再提高模型的自治程度。

## 7.3 LLM 增强能力：结构化输出、工具调用与记忆

Workflows 和 agents 都建立在 LLM 之上，但真正让 LLM 进入系统编排的，是各种 augmentations。官方文档提到的典型增强包括：

- Tool calling：让模型请求外部工具执行动作。
- Structured outputs：让模型按 schema 返回结构化结果。
- Short-term memory：让模型在多步流程中保留上下文。

这些能力分别服务不同目的：

| 能力 | 主要作用 |
| --- | --- |
| Structured outputs | 让模型输出可被程序稳定解析的数据，例如 routing decision。 |
| Tool calling | 让模型调用外部函数、API、数据库或业务系统。 |
| Short-term memory | 让多步流程能看到之前的输入、结果和中间状态。 |

在 LangGraph 中，这些能力通常会和 state、node、edge 结合起来。模型不是孤立调用，而是作为 graph 中的一个节点，读取 state，产出结构化决策、工具调用或下一步内容。

## 7.4 模式一：Prompt Chaining

Prompt chaining 是最基础的 workflow 模式之一。它的特点是：每一次 LLM 调用处理上一次调用的输出，任务被拆成几个较小、可验证的步骤。

官方文档举的例子包括：

- 翻译文档。
- 检查生成内容的一致性。
- 先生成内容，再改进，再最终润色。

在 LangGraph 中，prompt chaining 很适合用线性图或带一个条件判断的图表达：

```mermaid
flowchart LR
  A["Generate"] --> B{"Check"}
  B -->|"Fail"| C["Improve"]
  C --> D["Polish"]
  D --> E([END])
  B -->|"Pass"| E
```

Prompt chaining 的适用条件是：任务可以拆成明确阶段，并且每一阶段的输出能被下一阶段使用。

它的优点是控制清晰、容易调试、每一步都可以单独评估。缺点是路径较固定，如果任务本身高度开放，过度链式拆分可能变得僵硬。

## 7.5 模式二：Parallelization

Parallelization 指让多个 LLM 调用同时处理任务。它通常有两种用途：

- 把独立子任务拆开并行执行，提高速度。
- 对同一任务从多个角度生成或评估，提高结果信心。

官方示例中，三个并行节点分别生成 joke、story 和 poem，最后由 aggregator 汇总输出。

这个模式可以表示为：

```mermaid
flowchart TD
  START([START]) --> A["LLM Call 1"]
  START --> B["LLM Call 2"]
  START --> C["LLM Call 3"]
  A --> D["Aggregator"]
  B --> D
  C --> D
  D --> END([END])
```

Parallelization 的关键前提是子任务之间相互独立。如果任务之间有依赖关系，就不应该并行。例如“先检索资料，再基于资料总结”不能盲目并行；但“分别从准确性、格式、引用质量三个角度评估文档”就适合并行。

工程上，parallelization 还要求 state 的合并策略清楚。多个节点同时写入同一个字段时，需要知道是覆盖、追加还是聚合。在 LangGraph 中，可以用 reducer 机制处理这种并行写入问题。

## 7.6 模式三：Routing

Routing workflow 会先处理输入，然后把它路由到特定任务。它适合复杂任务中的分流场景，例如产品问题先分类为 pricing、refunds、returns，再进入对应处理流程。

官方示例用结构化输出让模型返回 `"poem"`、`"story"` 或 `"joke"`，再通过 conditional edge 路由到对应节点。

这个模式可以表示为：

```mermaid
flowchart TD
  START([START]) --> R["Router LLM\nstructured output"]
  R -->|"story"| A["Story Flow"]
  R -->|"joke"| B["Joke Flow"]
  R -->|"poem"| C["Poem Flow"]
  A --> END([END])
  B --> END
  C --> END
```

Routing 的重点是把“判断”与“执行”分开。router 节点只负责判断下一步，具体处理由专门节点完成。

这种模式特别适合：

- 客服问题分流。
- 文档处理按类型选择不同 pipeline。
- 输入意图识别后进入不同业务流程。
- 根据风险等级决定是否人工审核。

为了让 routing 稳定，建议使用 structured outputs，而不是让模型返回自由文本后再用字符串匹配解析。

## 7.7 模式四：Orchestrator-Worker

Orchestrator-worker 模式用于子任务无法完全预先定义的场景。orchestrator 负责拆解任务、分配给 worker，并汇总 worker 输出。

官方文档给的典型场景是生成报告：orchestrator 先规划报告 sections，然后为每个 section 创建 worker，worker 分别撰写内容，最后 synthesizer 汇总成最终报告。

这个模式可以表示为：

```mermaid
flowchart TD
  START([START]) --> O["Orchestrator\nplan subtasks"]
  O --> W1["Worker 1"]
  O --> W2["Worker 2"]
  O --> W3["Worker N"]
  W1 --> S["Synthesizer"]
  W2 --> S
  W3 --> S
  S --> END([END])
```

LangGraph 中的 `Send` API 支持动态创建 worker，并把特定输入发送给每个 worker。每个 worker 可以有自己的 state，所有 worker 输出写入共享 state key，供 orchestrator graph 汇总。

这个模式比普通 parallelization 更灵活。Parallelization 的分支通常在代码里预先定义，而 orchestrator-worker 的 worker 数量和任务内容可以由运行时规划结果决定。

适合使用 orchestrator-worker 的场景包括：

- 写报告并动态规划章节。
- 修改多个未知数量的文件。
- 分析一批动态发现的对象。
- 对复杂任务先生成计划，再把计划拆给多个执行单元。

## 7.8 模式五：Evaluator-Optimizer

Evaluator-optimizer 模式由两个角色组成：generator 先生成结果，evaluator 判断是否达标。如果不达标，evaluator 提供反馈，generator 根据反馈重新生成。这个循环持续到结果被接受。

官方文档举的例子是翻译和笑话优化。翻译任务可能没有一次就完美匹配的结果，因此需要评估语义是否一致，再根据反馈迭代。

这个模式可以表示为：

```mermaid
flowchart TD
  START([START]) --> G["Generator"]
  G --> E["Evaluator"]
  E -->|"Accepted"| END([END])
  E -->|"Rejected + Feedback"| G
```

Evaluator-optimizer 的关键是有明确的成功标准。如果没有可判断的评价标准，这个循环可能变成无意义的反复生成。

适合使用这个模式的场景包括：

- 需要质量门槛的内容生成。
- 翻译、摘要、代码解释等需要反复修正的任务。
- 安全性、格式、完整性检查。
- 需要 human-in-the-loop 或自动 evaluator 共同评估的任务。

工程上要给这个模式设置最大迭代次数、失败退出策略和可观察日志，否则容易陷入循环。

## 7.9 Agents：当路径不可预测时

官方文档把 agents 定义为通常由 LLM 使用 tools 来执行动作的系统。它们运行在连续反馈循环中，适合问题和解决路径都不确定的场景。

Agent 比 workflow 有更多 autonomy。模型可以决定：

- 是否需要调用工具。
- 调用哪个工具。
- 工具调用参数是什么。
- 看完工具结果后下一步做什么。
- 什么时候停止并回答用户。

但 autonomy 不代表完全放任。开发者仍然需要定义可用工具集、行为指南、系统提示、状态结构、结束条件和错误处理策略。

一个典型 tool-calling Agent 循环是：

```mermaid
flowchart TD
  START([START]) --> L["LLM"]
  L -->|"tool call"| T["Tool Node"]
  T --> L
  L -->|"final answer"| END([END])
```

这与 Quickstart 章节中的 calculator agent 是同一个核心模式。区别在于，这一页把 Agent 放在更大的模式谱系中，让读者看到：Agent 是 workflow 之外的动态决策模式，而不是所有 LLM 应用的默认形态。

## 7.10 ToolNode：工具执行的预构建节点

官方文档介绍了 `ToolNode`。它是 LangGraph 中用于执行工具的预构建节点，能处理并行工具执行、错误处理和 state injection。

当你需要细粒度控制 graph 如何执行工具时，`ToolNode` 是一个重要基础组件。它常用于许多 LangGraph agent patterns。

手写 tool node 适合学习，因为能看清工具调用如何从模型消息中取出、如何执行、如何写回 `ToolMessage`。但在生产或复杂系统中，`ToolNode` 可以减少重复实现，并统一处理一些常见细节。

可以这样选择：

| 方式 | 适合场景 |
| --- | --- |
| 手写 tool node | 学习机制、定制极强、想完全控制工具执行细节。 |
| `ToolNode` | 常规工具执行、需要并行工具调用、需要内置错误处理和 state injection。 |

## 7.11 工具访问 graph state 与 context

文档最后讨论了一个细节：被 `ToolNode` 执行的工具，默认接收模型生成的参数。如果工具还需要访问 graph-side data，也就是模型没有直接生成但 graph 中已有的数据，就需要通过运行时注入机制读取 state 或 context。

在 Python 中，可以通过注入的 `ToolRuntime` 参数读取：

- 当前 graph state，例如 `user_id`。
- run-scoped context，例如 `organization_id`。

这个能力对真实业务系统很重要。很多工具调用不能只依赖模型参数。例如查询用户信息时，模型不应该随便生成 `user_id`；这个值应该来自可信的 graph state 或运行上下文。

因此，工具设计要区分两类输入：

| 输入来源 | 示例 | 信任程度 |
| --- | --- | --- |
| 模型生成参数 | 搜索关键词、计算表达式、回复草稿 | 需要校验 |
| graph state / context | 用户 ID、组织 ID、权限范围、会话配置 | 更可信，但仍需权限控制 |

如果手动调用 `ToolNode`，还要注意传入完整 state。只传 `{"messages": state["messages"]}` 时，工具只能看到 messages；如果工具需要自定义字段，就应该传入完整 state。

## 7.12 如何选择合适模式

这一页的价值不只是列模式，而是提供了一个选择框架。

可以按下面顺序判断：

1. 任务是否有固定步骤？如果有，优先 workflow。
2. 每步是否依赖前一步输出？如果依赖，用 prompt chaining。
3. 子任务是否彼此独立？如果独立，用 parallelization。
4. 是否需要先判断类型再进入不同流程？如果需要，用 routing。
5. 子任务数量或内容是否运行时才知道？如果是，用 orchestrator-worker。
6. 是否有明确评价标准且需要迭代优化？如果是，用 evaluator-optimizer。
7. 解决路径是否无法预先定义，需要模型自主选择工具？如果是，用 agent。

这个判断顺序体现了一个工程原则：先用更可控的 workflow，只有当固定流程表达不了问题时，再引入更高自治度的 agent。

## 7.13 本章在整组资料中的位置

Thinking in LangGraph 章节讲的是如何把一个真实业务流程拆成 graph。本章则补充了常见 graph 模式库。二者结合起来，读者可以从两个角度设计系统：

- 从具体业务出发，拆节点、设计 state、连接 graph。
- 从已知模式出发，选择 prompt chaining、parallelization、routing、orchestrator-worker、evaluator-optimizer 或 agent loop。

后续学习 persistence、streaming、interrupts、memory 和 subgraphs 时，这些模式都会反复出现。比如 evaluator-optimizer 需要状态保存和循环控制；orchestrator-worker 需要动态 worker 和并行写入；agent loop 需要 tool execution 和结束条件；human-in-the-loop 可以插入 workflow 或 agent 中。

## 本章小结

Workflows and agents 页面展示了 LangGraph 中最常见的多步 LLM 系统模式。Workflow 适合路径明确、步骤可控的任务；Agent 适合路径动态、需要模型自主选择工具的任务。Prompt chaining、parallelization、routing、orchestrator-worker 和 evaluator-optimizer 分别解决不同类型的流程组织问题，而 tool-calling Agent 则把模型放入连续反馈循环中。

设计时应先问任务是否能被固定 workflow 清楚表达，再决定是否引入 Agent。LangGraph 的价值在于，它既能表达可控工作流，也能承载动态 Agent，并通过 persistence、streaming、debugging 和 deployment 能力把这些模式推向工程实践。

## 参考资料

- LangChain Docs: [Workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents)
- LangChain Docs: [Quickstart](https://docs.langchain.com/oss/python/langgraph/quickstart)
- LangChain Docs: [Thinking in LangGraph](https://docs.langchain.com/oss/python/langgraph/thinking-in-langgraph)
- LangGraph Reference: [ToolNode](https://reference.langchain.com/python/langgraph/prebuilt/#langgraph.prebuilt.tool_node.ToolNode)
- LangChain Docs: [Tool calling](https://docs.langchain.com/oss/python/langchain/tools)
