# 第 38 章 Multi-agent：什么时候需要多个 Agent，以及如何选择模式

## 导读

这一章对应 LangChain 官方文档中的 Multi-agent 总览页。前一章讲 Human-in-the-loop，关注“高风险工具调用是否要先让人审批”。本章进入另一个高级设计问题：一个复杂任务到底应该交给一个强大的 Agent，还是拆成多个专门 Agent 协作完成？

LangChain 文档一开始就给出一个重要提醒：不是每个复杂任务都需要 multi-agent。很多情况下，一个单 Agent 只要有合适的动态工具、prompt 和 context engineering，就能完成类似效果。Multi-agent 的价值不在“听起来更先进”，而在它能解决上下文管理、分布式开发、并行执行和流程约束等具体工程问题。

本章会把官方页面中的五种模式整理成一个工程选择框架：Subagents、Handoffs、Skills、Router 和 Custom workflow。读者应重点理解每种模式如何控制上下文、谁负责路由、能否并行、是否保留状态，以及它在延迟、成本和可维护性上的代价。

## 38.1 本章要解决的问题

当一个 Agent 需要处理越来越多领域时，系统通常会出现三类问题。

第一类是上下文膨胀。模型需要看到大量系统提示、业务规则、工具说明、领域文档和历史消息。上下文越大，成本越高，延迟越长，模型也越容易在无关信息中做错选择。

第二类是工具选择困难。一个 Agent 如果拥有几十个甚至上百个 tools，模型不仅要解决用户任务，还要判断应该调用哪个工具、什么时候调用、如何组合工具。工具越多，错误调用、漏调用和参数混淆的概率越高。

第三类是团队边界不清。真实企业系统里，不同团队可能维护不同能力：支付、搜索、客服、代码分析、数据查询、合规审核。如果所有能力都写进一个 Agent，团队之间就很难独立开发、测试和发布。

Multi-agent 不是自动解决这些问题的银弹。它本质上是把能力拆成多个组件，并设计这些组件之间的路由、上下文、状态和结果合成方式。拆得好，系统更清晰；拆得不好，系统会多出额外 LLM 调用、额外延迟、更多状态同步问题，以及更难调试的跨 Agent 行为。

## 38.2 为什么需要 Multi-agent

LangChain 文档把开发者想要 multi-agent 的动机归纳为三个方向：context management、distributed development 和 parallelization。

| 动机 | 解决的问题 | 工程含义 |
| --- | --- | --- |
| Context management | 不把所有知识一次性塞进同一个上下文窗口 | 每个 Agent 或能力只看到与自己任务相关的信息 |
| Distributed development | 不同团队独立维护能力 | 组件边界更清晰，可以独立演进 |
| Parallelization | 多个子任务并发执行 | 降低复杂任务总耗时 |

这三点背后的共同主题是 context engineering。Multi-agent 设计的核心不是“有几个 Agent”，而是“每个 Agent 应该看到什么信息、拥有哪些工具、承担什么职责、把什么结果交回系统”。

如果上下文无限、延迟为零、成本不重要，那么完全可以把所有知识和工具都给一个模型。但现实系统里，上下文窗口、模型调用次数、token 成本、工具数量和错误恢复都会成为约束。因此，Multi-agent 设计本质上是在这些约束下重新分配工作。

## 38.3 先判断：真的需要 Multi-agent 吗

在引入多个 Agent 之前，应该先问几个问题。

1. 单 Agent 是否只是 prompt 太长？如果是，动态 system prompt、middleware、retrieval 或 skills 可能已经足够。
2. 单 Agent 是否拥有太多工具？如果是，可以先考虑动态工具选择或工具分组，不一定要拆 Agent。
3. 任务是否天然可以并行？如果没有并行空间，多 Agent 只会增加顺序调用成本。
4. 不同能力是否需要独立团队维护？如果没有，拆分可能只是增加抽象。
5. 用户是否需要与不同 Agent 直接互动？如果需要，handoffs 可能更合适；如果不需要，subagents 或 router 可能更简单。
6. 系统是否需要强顺序约束？如果某些能力必须在条件满足后才解锁，就需要把状态和路由设计清楚。

一个保守的工程原则是：先让单 Agent 做到可控，再在明确瓶颈处拆分。Multi-agent 应该是对复杂性的治理，而不是复杂性的来源。

## 38.4 五种主要模式总览

LangChain 文档列出五种主要 multi-agent 模式。它们不是互斥选项，实际系统可以组合使用。

| 模式 | 工作方式 | 最适合的场景 |
| --- | --- | --- |
| Subagents | 主 Agent 把子 Agent 当作工具调用，所有路由由主 Agent 控制 | 需要集中控制、上下文隔离、可组合专家能力 |
| Handoffs | Agent 之间通过工具调用转移控制权，当前活跃 Agent 会变化 | 用户需要与不同专家 Agent 直接对话 |
| Skills | 单 Agent 保持控制，只按需加载专门 prompt 和知识 | 简单聚焦任务、重复请求、轻量上下文切换 |
| Router | 先由路由步骤分类输入，再分发给一个或多个专门 Agent | 多领域任务、可并行处理、入口分类清晰 |
| Custom workflow | 用 LangGraph 自定义执行流，混合确定性逻辑和 Agent 行为 | 需要严格流程、复杂状态和业务编排 |

这些模式最大的区别不是命名，而是控制权在哪一层：

- Subagents：主 Agent 控制路由，子 Agent 像工具。
- Handoffs：当前 Agent 可以把控制权交给另一个 Agent。
- Skills：仍然是一个 Agent，只是按需加载能力上下文。
- Router：路由器先决定任务归属，再让专门 Agent 工作。
- Custom workflow：图结构和业务逻辑显式控制执行路径。

## 38.5 Subagents：集中控制与上下文隔离

Subagents 模式中，主 Agent 负责理解用户请求，并决定什么时候调用哪个子 Agent。子 Agent 对主 Agent 来说像一个工具：输入任务，返回结果。用户通常不直接和子 Agent 对话。

这种模式的优势是集中控制。主 Agent 保留全局上下文和最终响应权，子 Agent 只处理自己的专业领域。这能减少每个子 Agent 看到的无关信息，让不同领域的 prompt、tools 和知识保持隔离。

例如，一个技术调研 Agent 可以把 Python、JavaScript、Rust 三个领域分别交给三个子 Agent 并行研究，然后由主 Agent 汇总对比。这时每个子 Agent 只需要看到自己语言相关的上下文，不需要加载全部三种语言的文档。

Subagents 的代价是额外模型调用。对于单次简单任务，它通常比 Handoffs、Skills 或 Router 多一次调用，因为结果需要返回主 Agent，再由主 Agent生成最终响应。这个额外成本换来的是更强的集中控制和上下文隔离。

适合使用 Subagents 的情况：

- 子任务之间可以并行执行。
- 各领域上下文很大，不适合全部塞进一个 Agent。
- 需要主 Agent 统一合成结果。
- 子 Agent 不需要直接与用户持续对话。
- 不同团队可以独立维护不同子 Agent。

## 38.6 Handoffs：把对话控制权交给更合适的 Agent

Handoffs 模式中，Agent 可以通过工具调用把控制权交给另一个 Agent。与 Subagents 不同，Handoffs 的重点不是“主 Agent 调用子 Agent 并收回结果”，而是“当前活跃 Agent 会切换”。

这适合用户需要与不同专家直接对话的场景。例如，用户先与通用助手对话，然后进入咖啡订购场景。完成 handoff 后，咖啡 Agent 成为当前活跃 Agent。用户第二次说“再买一杯”时，不需要重新路由，咖啡 Agent 可以直接处理。

因此，Handoffs 对重复请求很高效。官方性能对比中，第二轮重复请求因为状态已经指向咖啡 Agent，可以少一次 handoff 调用。

Handoffs 的限制也明显：它更偏顺序执行。对于“同时比较 Python、JavaScript 和 Rust”这种多领域并行任务，Handoffs 不适合同时咨询多个 Agent，因为控制权通常在一个活跃 Agent 手里流转。文档中的性能对比也指出，多领域场景下 Handoffs 会产生更多调用和更多 token。

适合使用 Handoffs 的情况：

- 用户需要与不同专家直接互动。
- 对话有明显阶段切换。
- 当前 Agent 状态应在后续轮次继续生效。
- 任务更像连续服务，而不是一次性并行研究。

## 38.7 Skills：一个 Agent 按需加载专业上下文

Skills 模式并不一定意味着多个 Agent。它的核心是：单 Agent 仍然保持控制，但可以按需加载专门 prompt、知识和说明。

这适合简单、聚焦、可重复的任务。比如用户请求“买咖啡”，Agent 可以加载咖啡订购 skill，上下文中出现相关规则和工具说明，然后完成任务。下一轮用户说“再买一杯”，如果 skill 内容仍在对话历史中，就不需要重新加载。

Skills 的优势是模型调用少，控制流简单，对重复请求友好。它的代价是上下文会累积。对于多领域任务，如果一次加载多个大型 skill 文档，后续每次模型调用都要处理所有这些 token。官方多领域对比中，Skills 调用次数少，但总 token 更高。

适合使用 Skills 的情况：

- 任务聚焦，领域切换不频繁。
- 专门知识可以作为文本上下文加载。
- 不需要并行执行多个专家。
- 想保持单 Agent 控制流，避免复杂路由。

Skills 是很多系统从单 Agent 走向多能力系统的中间形态。它比 Subagents 和 Router 更简单，但需要严格管理上下文累积。

## 38.8 Router：先分类，再分发给专家

Router 模式中，系统先执行一个路由步骤，判断用户请求应该交给哪个 Agent，或交给哪些 Agent。之后，专门 Agent 执行任务，最后系统可以合成结果。

Router 的好处是入口清晰。它适合多领域任务，尤其是可以并行分发的任务。例如用户要求比较三种编程语言，Router 可以识别需要 Python、JavaScript、Rust 三个领域 Agent 同时参与，然后并发调用它们，再把结果合成。

Router 的代价是每次请求都需要路由判断。官方重复请求示例中，Router 是 stateless 的，第二轮仍然需要一次 LLM routing call，因此不像 Handoffs 和 Skills 那样自动复用上一轮状态。不过文档也指出，可以通过把 Router 包装进 stateful agent 的工具中来优化。

适合使用 Router 的情况：

- 用户请求可以被清晰分类。
- 多个专家可以并行处理。
- 不希望一个主 Agent 自己决定复杂路由。
- 需要显式、可观测的任务分派过程。

Router 与 Subagents 看起来相似，但控制权不同。Subagents 由主 Agent 在推理过程中决定调用谁；Router 通常把路由作为一个显式前置步骤。前者更灵活，后者更可控。

## 38.9 Custom workflow：用 LangGraph 显式编排

当任务流程有明确阶段、状态转换、条件分支、并发节点或人工审核时，Custom workflow 往往比纯 multi-agent 模式更稳。LangChain 文档建议使用 LangGraph 构建自定义工作流，把确定性逻辑和 agentic behavior 混合起来。

Custom workflow 的特点是显式。你可以把 Router、Subagents、Handoffs、Skills 都作为图中的节点或工具组合起来，同时用确定性代码控制哪些节点可以执行、什么时候并发、什么时候进入人工审核、什么时候结束。

适合使用 Custom workflow 的情况：

- 流程有强业务约束。
- 状态转换比自然语言推理更重要。
- 需要并行、重试、回滚或人工审批。
- 需要把多个模式组合在一起。
- 需要可测试、可观测、可审计的执行路径。

Custom workflow 的代价是设计成本更高。你需要定义 state schema、节点职责、边条件、错误恢复和持久化策略。但对于生产系统，这些显式结构通常比“让模型自己协调一切”更可靠。

## 38.10 模式选择：从四个维度判断

官方文档用几个维度比较模式：distributed development、parallelization、multi-hop 和 direct user interaction。可以把它们转成更工程化的问题。

| 判断维度 | 应该问的问题 | 更偏向的模式 |
| --- | --- | --- |
| 分布式开发 | 不同能力是否由不同团队维护？ | Subagents、Skills、Custom workflow |
| 并行执行 | 子任务是否能同时完成？ | Subagents、Router、Custom workflow |
| 多跳调用 | 一个任务是否需要连续调用多个专家？ | Subagents、Handoffs、Custom workflow |
| 用户直连 | 用户是否需要与某个专家持续对话？ | Handoffs |
| 上下文隔离 | 每个领域是否有大量专有上下文？ | Subagents、Router |
| 简单聚焦任务 | 是否只是按需加载一段能力说明？ | Skills |
| 严格流程 | 是否有不可违反的业务顺序？ | Custom workflow |

一个实用选择顺序是：

1. 如果只是按需加载知识，优先 Skills。
2. 如果用户要进入某个专家对话并持续交互，选择 Handoffs。
3. 如果任务可分类且可并行，选择 Router。
4. 如果需要主 Agent 统一控制多个专家，选择 Subagents。
5. 如果流程有强状态和业务约束，选择 Custom workflow。

这些不是互斥规则。例如，一个 Subagents 架构中的某个子 Agent 可以使用 Skills 加载上下文；一个 Custom workflow 中可以先 Router，再并行调用多个 Subagents；Handoffs 中也可以在某个阶段调用工具或子流程。

## 38.11 性能对比：模型调用次数与 token 成本

Multi-agent 模式的成本不能只看“有几个 Agent”，而要看模型调用次数和处理的 token 总量。官方文档给了三个场景：one-shot request、repeat request 和 multi-domain。

### 38.11.1 单次请求：Subagents 多一次集中控制成本

对于“Buy coffee”这样的单次任务，Handoffs、Skills 和 Router 通常需要 3 次模型调用，而 Subagents 需要 4 次。原因是 Subagents 要让主 Agent 调用子 Agent，子 Agent 执行动作并返回，再由主 Agent 输出最终结果。

这说明 Subagents 的集中控制不是免费的。它适合需要汇总和隔离的任务；如果只是单次、单领域、目标明确的简单请求，Subagents 可能过度设计。

### 38.11.2 重复请求：有状态模式更省调用

对于“Buy coffee”后用户又说“Buy coffee again”的重复请求，Handoffs 和 Skills 的表现更好。Handoffs 中，咖啡 Agent 已经是当前活跃 Agent；Skills 中，咖啡 skill 的上下文已经在对话历史里。因此第二轮通常只需要 2 次调用，总调用数为 5。

Subagents 每轮仍然重复完整流程，两轮共 8 次调用。Router 因为每次请求都要重新路由，两轮通常为 6 次调用。

这里的启示是：如果用户会在同一领域连续操作，有状态模式更合适；如果每次都需要重新隔离执行，Subagents 的成本更稳定但更高。

### 38.11.3 多领域任务：并行与上下文隔离更重要

对于“比较 Python、JavaScript 和 Rust 做 Web 开发”这种多领域任务，每个领域都有大量文档上下文。官方对比显示，Subagents 和 Router 在这类场景更高效：它们可以并行执行，并让每个专家只处理自己的上下文。

Skills 虽然模型调用次数少，但因为多个 skill 文档会累积到上下文中，总 token 更高。Handoffs 因为顺序切换，不擅长同时研究多个领域，也会因为不断增长的对话历史增加 token 开销。

这说明多 Agent 系统的效率不是“调用越少越好”。如果少调用意味着每次调用都塞入大量无关上下文，总成本和错误率可能更高。

## 38.12 设计 Multi-agent 系统的常见误区

第一个误区是把 multi-agent 当成默认架构。复杂任务不等于多个 Agent。很多问题可以通过更好的 prompt、tools、retrieval、middleware 和 context management 解决。

第二个误区是只按领域拆分，不按上下文和控制权拆分。比如“销售 Agent”“客服 Agent”“运营 Agent”听起来清晰，但如果它们都需要看到同一批长上下文、调用同一批工具、产生同样输出，拆分价值就有限。

第三个误区是忽略成本。每个 Agent 通常意味着一次或多次 LLM 调用。顺序调用会增加延迟，并行调用会增加瞬时成本和错误处理复杂度。

第四个误区是没有明确结果合成层。多个专家各自给出答案后，谁负责冲突解决、去重、排序和最终表达？如果没有明确合成者，最终输出会变成拼接。

第五个误区是让状态隐式漂移。Handoffs、Skills 和 Custom workflow 都可能保留状态。状态带来效率，也带来错误延续。设计时必须明确：哪些状态跨轮次保留，哪些上下文应该隔离，哪些结果应该写入 memory 或 store。

## 38.13 与 Deep Agents 的关系

LangChain 文档提到，如果需要内置的 multi-agent 支持，可以使用 Deep Agents。Deep Agents 是构建在 LangChain 之上的更高层 harness，包含 subagents、skills、planning、virtual filesystem 和 context management。

这说明 LangChain 本身提供的是底层构件和模式说明；Deep Agents 则把多 Agent 所需的常见能力封装成更完整的工作台。

工程上可以这样理解：

| 选择 | 适合情况 |
| --- | --- |
| LangChain 原生模式 | 需要灵活控制 Agent、tools、middleware、LangGraph 工作流 |
| Deep Agents | 需要开箱即用的 subagents、skills、planning 和文件系统式上下文管理 |
| 直接 LangGraph | 需要强流程编排、持久化、复杂状态和自定义执行图 |

如果你还在探索架构，先用 LangChain 模式理解控制权和上下文边界；如果要快速搭建复杂研究或编码类 Agent，可以评估 Deep Agents；如果系统已有严格业务流程，LangGraph 更适合成为底层执行骨架。

## 38.14 实现检查表

在设计 multi-agent 系统前，可以按下面的顺序检查。

| 检查项 | 推荐判断 |
| --- | --- |
| 是否必须拆 Agent | 先确认单 Agent 加动态工具、prompt、retrieval 是否不够 |
| 拆分依据是什么 | 按上下文、工具、团队边界、并行性或用户交互拆，而不是按名字拆 |
| 谁负责路由 | 主 Agent、handoff 状态、router 节点，还是 LangGraph workflow |
| 谁负责结果合成 | 主 Agent、聚合节点，还是最终响应 Agent |
| 是否需要并行 | 可并行任务优先 Subagents、Router 或 Custom workflow |
| 是否需要持续对话状态 | 需要则考虑 Handoffs 或 Skills |
| 是否需要上下文隔离 | 大型领域上下文优先 Subagents 或 Router |
| 成本是否可接受 | 估算模型调用次数和 token 总量 |
| 是否可观测 | 用 LangSmith trace 完整查看跨 Agent 协作路径 |
| 是否可测试 | 每个 Agent、router、合成节点应能独立测试 |

Multi-agent 的设计目标不是让系统显得复杂，而是让复杂任务在正确边界内变得可控。一个好的 multi-agent 系统应该让每个组件的职责更清楚、上下文更小、工具选择更准确、并行路径更有效，而不是只增加 Agent 数量。

## 本章小结

Multi-agent 系统用于协调多个专门组件完成复杂工作，但它不是所有复杂任务的默认答案。LangChain 文档强调，很多任务可以由一个拥有动态工具和良好 context engineering 的单 Agent 完成。只有当上下文管理、分布式开发、并行执行或用户直连专家等需求明确出现时，Multi-agent 才真正有价值。

本章整理了五种主要模式：Subagents 适合集中控制和上下文隔离；Handoffs 适合用户与不同专家连续互动；Skills 适合单 Agent 按需加载专门知识；Router 适合清晰分类和并行分发；Custom workflow 适合用 LangGraph 显式编排复杂流程。

真正的选择标准不是“哪个模式更高级”，而是控制权、上下文、状态、并行性和成本之间的权衡。读完本章后，读者应该能在设计 Agent 系统时先判断是否需要多 Agent，再选择合适的协作模式，并估算它对延迟、token 成本和可维护性的影响。

## 参考资料

- LangChain Docs: Multi-agent  
  https://docs.langchain.com/oss/python/langchain/multi-agent
- LangChain Docs: Context engineering  
  https://docs.langchain.com/oss/python/langchain/context-engineering
- LangChain Docs: Deep Agents  
  https://docs.langchain.com/oss/python/deepagents/overview
- LangGraph Documentation  
  https://docs.langchain.com/oss/python/langgraph/overview
