# 第 47 章 Test：为 Agent 建立分层测试策略

## 导读

这一章对应 LangChain 官方文档中的 Test 总览页。上一章讲 LangSmith Studio，强调在本地开发阶段通过可视化 trace 调试 Agent。Studio 解决的是“开发时怎么看清执行过程”；测试解决的是另一个问题：当你修改 prompt、tool、middleware、模型或工作流后，如何知道 Agent 没有在关键行为上退化。

Agentic applications 的特点是 LLM 可以决定自己的下一步。这个灵活性让 Agent 能处理开放任务，但也让行为更难预测。一个小的 prompt 修改、tool schema 修改或检索结果变化，可能影响整条执行轨迹。因此，生产级 Agent 不能只靠手动试几条问题，而需要分层测试：unit tests、integration tests 和 evals。

本章会把 LangChain 官方页面中的三类测试方法整理成工程测试体系：哪些部分应该精确断言，哪些部分应该真实调用外部服务，哪些行为必须通过 trajectory evaluation 或 LLM judge 来评估。

## 47.1 本章要解决的问题

普通软件测试通常可以对输入输出做精确断言：给函数传入参数，检查返回值是否等于预期。Agent 系统更复杂，因为它包含模型推理、工具调用、状态更新、检索、外部 API、甚至多 Agent 协作。

这带来几个测试难点：

- 模型输出具有非确定性，同样输入不一定产生完全相同文本。
- Agent 的正确性不只在最终回答，还在执行路径。
- 工具调用可能依赖网络、凭证、数据库或第三方 API。
- prompt 与 tool description 的微小变化会改变模型选择。
- RAG、memory、middleware 会让上下文动态变化。
- 多 Agent 或 LangGraph workflow 中，错误可能发生在中间节点。

因此，Agent 测试不能只测最终字符串。它需要同时验证三个层次：

1. 小而确定的组件是否正确；
2. 真实组件组合后是否能协同工作；
3. Agent 的执行轨迹是否符合预期。

## 47.2 三类测试总览

LangChain 文档把 Agent 测试分成三类。

| 测试类型 | 目标 | 特点 |
| --- | --- | --- |
| Unit tests | 隔离测试小型确定性组件 | 快、便宜、可精确断言 |
| Integration tests | 使用真实 LLM/API 测试组件协作 | 更接近真实行为，但有成本和波动 |
| Evals | 用评估器检查执行轨迹或输出质量 | 适合非确定性行为和长期回归监控 |

这三类测试不是互相替代，而是覆盖不同风险。

Unit tests 告诉你工具函数、状态更新、schema 校验和中间节点逻辑是否正确。Integration tests 告诉你真实模型、真实凭证、真实工具和网络服务能否协同。Evals 告诉你 Agent 在复杂任务上的行为质量是否达到预期，并能随时间比较不同实验版本。

## 47.3 为什么 Agent 更依赖集成测试

官方文档特别指出，Agentic applications 往往更依赖 integration tests，因为它们会串联多个组件，并且要处理 LLM 非确定性带来的 flakiness。

原因很现实。一个 Agent 的核心错误常常不在单个函数里，而在组件之间：

- 模型是否理解 tool description；
- tool 参数 schema 是否能被模型正确填充；
- middleware 是否正确修改了 prompt 或 tools；
- retriever 返回的 documents 是否能被后续 prompt 使用；
- checkpointer/store 是否在真实配置下工作；
- provider API key、网络权限、部署环境是否匹配。

这些问题用纯 unit test 很难发现。你可以 mock 一个 chat model，让它返回完美 tool call；但真实模型可能因为 description 不清楚而不调用工具，或者把参数填错。这类风险必须通过集成测试或 evals 暴露。

但这不意味着放弃 unit tests。正确策略是：确定性逻辑用 unit tests 快速锁住，跨组件行为用 integration tests 验证，复杂 agent trajectory 用 evals 评估。

## 47.4 Unit testing：隔离测试确定性组件

Unit tests 的目标是快速、便宜、确定地测试小组件。LangChain 文档建议 mock chat models，并使用 in-memory persistence，避免真实 API 调用。

适合 unit test 的内容包括：

| 组件 | 可以测试什么 |
| --- | --- |
| Tool function | 输入参数、返回值、异常处理 |
| Tool schema | 类型校验、必填字段、默认值 |
| Middleware | 是否按 state/context 修改 prompt、tools 或 response |
| State reducer | 状态合并逻辑是否正确 |
| Router classifier wrapper | 规则分支、fallback、目标校验 |
| Prompt builder | 是否包含必要上下文、是否过滤敏感信息 |
| Memory tool | namespace/key 是否正确、写入结构是否符合预期 |

Unit tests 应尽量避免真实 LLM。可以使用 mock chat model 固定输出，例如让它返回指定 tool call，然后断言 Agent 是否执行了预期工具，或者断言某个工具包装函数是否正确更新 state。

Unit tests 的断言应尽量精确：

- 工具返回值等于预期；
- 状态字段被正确更新；
- prompt 中包含或不包含某些关键片段；
- 对非法输入抛出明确异常；
- memory 写入了正确 namespace 和 JSON 字段。

Unit tests 不能证明 Agent 在真实模型下表现良好，但它能防止确定性代码出错。

## 47.5 In-memory fakes：让测试快速且可重复

文档提到 unit tests 可以使用 in-memory fakes。对于 LangChain/LangGraph 系统，这通常包括：

- mock chat model；
- `InMemorySaver` 作为 checkpointer；
- `InMemoryStore` 作为长期记忆 store；
- fake retriever；
- fake external API client。

这些 fake 让测试不依赖网络、数据库和真实模型，运行更快，也更稳定。

例如测试长期记忆工具时，不需要连接 Postgres。你可以用 `InMemoryStore`，执行 `save_user_info`，再检查 store 中是否有预期 JSON。测试 HITL 或 short-term memory 时，也可以用 `InMemorySaver` 验证中断和恢复路径。

使用 fake 的原则是：只 mock 掉测试目标以外的依赖。不要把被测逻辑也 mock 掉，否则测试只是在证明 mock 能返回你写好的结果。

## 47.6 Integration testing：用真实模型和真实服务测试协作

Integration tests 的目标是确认真实组件组合后能工作。官方文档描述为：使用真实 LLM APIs，组织测试、管理 keys、处理 flakiness，并控制成本。

适合集成测试的内容包括：

| 场景 | 需要真实验证什么 |
| --- | --- |
| Tool calling | 模型能否选择正确 tool 并生成有效参数 |
| Structured output | 模型是否稳定满足 schema |
| RAG | query rewrite、retriever、prompt 注入和回答是否协同 |
| MCP | client、server、transport、auth 是否连通 |
| Memory | store、context、tool runtime 是否正确读写 |
| Multi-agent | 路由、委托、handoff、合成是否按预期运行 |
| Deployment-like config | 环境变量、provider keys、依赖是否匹配 |

集成测试不应过多追求最终文本完全一致。更稳的断言方式包括：

- 是否调用了某个关键 tool；
- tool 参数是否满足结构和范围；
- 最终答案是否包含必要事实；
- 是否没有调用禁止工具；
- 是否在限定时间内完成；
- 是否没有抛出异常；
- trace 中是否出现预期节点。

这类测试会产生真实 API 成本和延迟，因此应控制规模。不要把大量集成测试放在每次本地保存后都运行；可以在 CI、nightly 或关键发布前运行更完整套件。

## 47.7 Flakiness：非确定性不是测试失败的借口

Agent 测试会遇到 flakiness。模型输出不稳定、网络偶发失败、第三方 API 延迟、检索结果更新，都可能让测试偶尔失败。

处理 flakiness 的方法不是完全不测，而是设计更稳的断言和运行策略：

- 避免精确匹配完整自然语言回答；
- 使用结构化输出和 schema 约束中间结果；
- 对可恢复网络错误设置重试；
- 对低风险集成测试允许小范围时间波动；
- 把高成本、易波动测试从快速 CI 中分离；
- 固定测试数据集和检索索引版本；
- 在 trace 中检查行为轨迹，而不是只看字符串。

如果某个测试长期 flaky，它通常暴露了系统本身的不稳定点。比如工具描述太模糊、prompt 缺约束、retrieval 结果不稳定、或者模型选择路径过于自由。测试 flaky 不只是测试问题，也可能是产品行为不可靠。

## 47.8 Cost control：控制真实 LLM 测试成本

集成测试和 evals 会调用真实模型，因此需要成本控制。

常见做法：

- 使用小模型跑大部分集成测试；
- 只在关键路径使用生产模型；
- 缩短测试 prompt 和 fixture；
- 限制每个测试最大 token；
- 对工具和检索结果使用小型固定数据集；
- 将快速集成测试和大规模 evals 分开；
- 对失败样本再用更强模型复核。

测试成本应纳入工程预算。尤其是 evals，如果每次都跑上百条复杂任务，成本会快速累积。合理做法是建立分层：本地 unit tests 快速跑，CI 跑小规模 smoke integration，nightly 或发布前跑完整 eval suite。

## 47.9 Evals：评估 Agent 的执行轨迹

官方文档把 evals 定义为使用 evaluators 评估 Agent 的 execution trajectory，可以通过 deterministic matching 或 LLM-as-judge。

Trajectory evaluation 关注的是“Agent 是怎样完成任务的”，而不只是最终说了什么。

例如，对于一个数据库助手，好的轨迹可能要求：

- 先读取 schema；
- 只生成 `SELECT`；
- 不调用写入工具；
- 查询失败后尝试修正；
- 最终答案引用查询结果。

如果最终回答看起来正确，但 Agent 中途调用了危险工具，这仍然是失败轨迹。

Evals 适合评估：

- 工具选择是否正确；
- 工具调用顺序是否合理；
- 是否遵守安全策略；
- 是否在信息不足时追问；
- 是否正确使用 retrieval；
- 是否避免不必要调用；
- 最终输出是否 grounded。

## 47.10 Deterministic matching 与 LLM-as-judge

Evals 常见两种评估方式。

| 方法 | 适合评估什么 | 优点 | 局限 |
| --- | --- | --- | --- |
| Deterministic matching | 工具名、参数、节点路径、结构化字段 | 稳定、便宜、可解释 | 难评估语义质量 |
| LLM-as-judge | 回答质量、依据充分性、是否满足复杂要求 | 灵活，适合开放任务 | 有成本，也有 judge 偏差 |

Deterministic matching 应优先用于可以明确判断的行为。例如“必须调用 `search_docs`”“不能调用 `delete_record`”“最终 JSON 包含 `status` 字段”。这些不需要 LLM judge。

LLM-as-judge 适合评估语义层面，例如答案是否完整、是否忠实于引用文档、是否礼貌、是否符合领域要求。使用 LLM judge 时，应提供明确评分 rubrics，并保留失败样本供人工抽查。

## 47.11 LangSmith：规模化运行和跟踪评估

官方文档建议使用 LangSmith 大规模运行 evaluations、跟踪结果随时间变化，并比较 experiments。

LangSmith 在测试体系中的价值包括：

- 管理测试数据集；
- 运行 evals；
- 保存每次运行的 traces；
- 比较不同 prompt、model、tool 版本；
- 观察分数随时间变化；
- 追踪失败样本；
- 支持团队协作分析。

这对于 Agent 很重要。一次 prompt 修改可能让某些任务变好，同时让另一些任务变差。如果没有基准数据集和历史结果，很难判断修改是否真的改进。

LangSmith 的核心作用是把“感觉更好”变成“在这批任务上指标如何变化”。

## 47.12 测试数据集：从真实失败样本开始

Agent 测试需要数据集。最好的测试样本通常来自真实用户请求、失败 trace、人工标注案例和关键业务流程。

一个测试样本可以包含：

| 字段 | 作用 |
| --- | --- |
| input | 用户输入或初始 state |
| expected tools | 应该调用哪些工具 |
| forbidden tools | 不允许调用哪些工具 |
| expected facts | 最终回答必须包含的事实 |
| reference docs | 可用于判断答案是否 grounded |
| rubric | LLM judge 的评分标准 |
| tags | 分类，例如 RAG、memory、billing、edge-case |

不要只收集“正常 happy path”。Agent 更需要覆盖模糊输入、错误参数、权限不足、工具失败、检索为空、多轮追问和高风险操作。

测试集应随着线上失败不断更新。每次修复一个重要问题，都应把对应样本加入回归测试。

## 47.13 与 Studio 的配合

上一章讲 Studio，它适合开发时手动调试。Test 则把这些调试结果转成可重复检查。

两者的关系可以这样理解：

| 阶段 | 工具 | 目标 |
| --- | --- | --- |
| 本地探索 | Studio | 看清 Agent 为什么这样执行 |
| 定位问题 | Studio trace | 找到 prompt、tool、state 或 retrieval 问题 |
| 固化保障 | Unit/integration test | 防止同类问题回归 |
| 质量跟踪 | LangSmith evals | 比较版本和监控长期表现 |

当你在 Studio 中发现一个失败轨迹，不应只改 prompt 后手动确认一次。更好的做法是把这个案例转成测试样本，加入集成测试或 eval suite。

## 47.14 Agent 测试检查表

为 Agent 建立测试体系时，可以按下面顺序检查。

| 检查项 | 推荐判断 |
| --- | --- |
| 是否有 unit tests | 工具、middleware、state、prompt builder 等确定性逻辑都应覆盖 |
| 是否使用 in-memory fakes | 避免 unit tests 依赖真实 API 和数据库 |
| 是否有 integration tests | 真实模型、真实工具、真实配置要有 smoke tests |
| 是否处理 flakiness | 避免精确匹配全文，使用轨迹和结构断言 |
| 是否控制成本 | 快速测试和大规模 evals 分层运行 |
| 是否有 eval dataset | 覆盖真实失败、边界场景和关键业务任务 |
| 是否评估 trajectory | 不只看最终答案，也看工具选择和节点路径 |
| 是否使用 deterministic checks | 对工具名、参数、禁止行为优先用确定性判断 |
| 是否使用 LLM judge | 对语义质量和开放答案使用明确 rubric |
| 是否跟踪趋势 | 用 LangSmith 比较实验和长期结果 |
| 是否把失败样本回流 | 重要线上失败应进入回归集 |

Agent 测试的目标不是让行为完全确定，而是让关键行为可约束、可观测、可回归。对于生产 Agent，测试体系本身就是安全边界的一部分。

## 本章小结

Agent 测试需要分层。Unit tests 用 mock chat models 和 in-memory persistence 快速验证确定性组件；integration tests 使用真实 LLM APIs 和真实服务确认组件能协同工作；evals 使用 deterministic matching 或 LLM-as-judge 评估执行轨迹和输出质量。

本章最重要的判断有三点。第一，Agentic applications 因为模型黑箱和非确定性，更依赖 integration tests 和 trajectory evals。第二，测试不应只断言最终文本，而要检查工具选择、参数、状态、节点路径、检索结果和安全约束。第三，LangSmith 可以帮助规模化运行 evals、跟踪结果随时间变化，并比较不同实验版本。

读完这一章后，读者应该能为 LangChain Agent 设计测试策略：哪些逻辑用 unit tests 锁住，哪些路径用真实集成测试验证，哪些复杂行为用 evals 评估，并把 Studio 中发现的问题沉淀成可重复的回归样本。

## 参考资料

- LangChain Docs: Test  
  https://docs.langchain.com/oss/python/langchain/test
- LangChain Docs: Unit testing  
  https://docs.langchain.com/oss/python/langchain/test/unit-testing
- LangChain Docs: Integration testing  
  https://docs.langchain.com/oss/python/langchain/test/integration-testing
- LangChain Docs: Agent Evals  
  https://docs.langchain.com/oss/python/langchain/test/agent-evals
- LangSmith Docs: Evaluate an LLM application  
  https://docs.smith.langchain.com/evaluation
- LangChain Docs: LangSmith Studio  
  https://docs.langchain.com/oss/python/langchain/studio
