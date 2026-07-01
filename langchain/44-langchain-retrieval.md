# 第 44 章 Retrieval：让 Agent 在运行时取得外部知识

## 导读

这一章对应 LangChain 官方文档中的 Retrieval 页面。上一章讲 Custom workflow，说明如何用 LangGraph 把模型节点、确定性节点和 Agent 节点显式编排起来。本章进入这些工作流中最常见的一类能力：Retrieval，也就是在用户提问时从外部知识源取回相关内容，再把这些内容交给 LLM 或 Agent 使用。

LLM 有两个天然限制。第一，上下文窗口有限，不可能一次性读完整个公司文档库、数据库或代码仓库。第二，模型知识是静态的，它训练完成后不会自动知道最新文档、业务数据或内部系统状态。Retrieval 解决的正是这个问题：在 query time 获取相关外部知识。

当 retrieval 与 generation 结合起来，就形成 Retrieval-Augmented Generation，简称 RAG。RAG 的目标不是让模型“凭记忆回答”，而是让模型基于检索到的上下文生成更贴近具体业务和最新资料的答案。

## 44.1 本章要解决的问题

如果没有 retrieval，一个 Agent 通常只能依赖三类信息：系统 prompt、对话历史和模型训练时已有知识。这对简单问答足够，但对真实工程问题远远不够。

例如：

- 用户问的是公司内部文档、产品手册、CRM 记录或工单历史。
- 用户需要最新 API 行为，而模型训练数据可能已经过期。
- 用户的问题依赖大量文档，无法全部塞进上下文窗口。
- 系统需要引用来源，而不是给出没有出处的概括。
- Agent 需要在多个知识源之间查询和比较。

Retrieval 提供的是一种运行时知识注入机制。它先根据用户问题找到相关内容，再把这些内容作为 context 提供给模型。模型仍然负责理解、归纳和生成，但事实基础来自外部知识源。

这也是 Retrieval 与 Context Engineering 的关系：Retrieval 决定从外部拿什么；Context Engineering 决定这些内容如何进入模型、工具或 workflow。

## 44.2 Knowledge Base：先判断是否真的要重建知识库

LangChain 文档首先讨论 knowledge base。知识库可以是文档集合，也可以是结构化数据仓库，用于在检索时提供外部信息。

一个常见误区是，一提到 RAG 就立刻要“把所有数据做成向量库”。文档明确提醒：如果你已经有一个知识库，例如 SQL database、CRM、内部文档系统，就不一定需要重建它。

你可以有两种方式接入已有知识源：

| 接入方式 | 适合场景 |
| --- | --- |
| 作为 Agentic RAG 的 tool | Agent 需要自己决定何时查询、查询哪个系统 |
| 先查询后把结果作为 context 给 LLM | 流程清晰，检索总是回答前置步骤 |

只有当你需要从自有文档构建可搜索知识库时，才需要使用 document loaders、embedding models、vector stores 等组件重新建立检索系统。

这条原则很重要。RAG 不等于“必须向量化所有东西”。如果业务数据已经在数据库里，SQL 查询可能比向量检索更准确；如果文档系统已有搜索 API，直接封装为 tool 可能更实用。

## 44.3 从 Retrieval 到 RAG

Retrieval 本身只是“取回相关内容”。RAG 则是在 retrieval 的基础上，把取回内容用于生成回答。

可以把两者的关系拆开：

| 概念 | 关注点 | 输出 |
| --- | --- | --- |
| Retrieval | 找到与查询相关的信息 | documents、records、snippets |
| RAG | 基于检索信息生成回答 | grounded answer |

一个完整 RAG 系统通常还需要处理：

- 如何改写用户问题以提升检索质量；
- 如何切分文档；
- 如何选择 embedding model；
- 如何存储和搜索向量；
- 如何限制检索结果数量；
- 如何把文档塞进 prompt；
- 如何引用来源；
- 如何检测检索结果是否足够；
- 如何在结果不够时重试或追问。

因此，RAG 不是一个单独函数，而是一条系统链路。不同架构的差异，主要就在于 retrieval 和 generation 的控制关系。

## 44.4 Retrieval Pipeline：从数据到可检索内容

文档给出的典型 retrieval workflow 是模块化的。每个组件都可以替换，而不需要重写整个应用逻辑。

```mermaid
flowchart LR
    A["外部数据源"] --> B["Document Loaders"]
    B --> C["Text Splitters"]
    C --> D["Embedding Models"]
    D --> E["Vector Stores"]
    E --> F["Retrievers"]
    F --> G["LLM 或 Agent"]
```

这条流水线的关键是把原始数据变成模型可用的上下文。

| 组件 | 作用 | 常见工程问题 |
| --- | --- | --- |
| Document loaders | 从外部来源摄取数据，转成标准 Document | 权限、增量同步、格式解析 |
| Text splitters | 把大文档切成可检索 chunk | chunk 大小、重叠、语义边界 |
| Embedding models | 把文本转成向量 | 模型选择、语言支持、成本 |
| Vector stores | 存储并搜索 embedding | 索引、过滤、更新、延迟 |
| Retrievers | 根据 query 返回 documents | 排序、过滤、top-k、metadata |

模块化意味着你可以替换其中任意一环。例如从本地 PDF 换成 Notion 文档，只需要替换 loader；从一个向量库换成另一个向量库，只要 retriever 接口稳定，上层 RAG 逻辑不必大改。

## 44.5 Document Loaders：把外部数据变成 Document

Document loaders 负责从外部来源读取数据，并返回标准化 `Document` 对象。来源可以是 Google Drive、Slack、Notion、PDF、网页、数据库导出等。

在工程上，loader 不是简单读取文件。它还要处理来源鉴权、分页、速率限制、失败重试、内容清洗、metadata 保存等问题。

Metadata 尤其重要。一个文档 chunk 如果没有来源 URL、标题、更新时间、权限信息和所属空间，后续回答就很难引用来源，也难以做权限过滤。

一个好的 loader 产出的 Document 应至少保留：

- 正文内容；
- 来源标识；
- 标题或路径；
- 更新时间；
- 所属知识库或业务域；
- 权限或可见范围；
- 其他便于过滤的 metadata。

## 44.6 Text Splitters：切分不是机械截断

Text splitters 把大文档切成较小 chunk，使它们可以单独检索并放进模型上下文。这个步骤看似简单，但会直接影响检索质量。

如果 chunk 太大，检索结果包含太多无关内容，占用上下文；如果 chunk 太小，语义断裂，模型拿不到完整依据。重叠太少会丢上下文，重叠太多会增加存储和重复检索。

切分策略应考虑文档结构：

| 文档类型 | 更合适的切分依据 |
| --- | --- |
| Markdown 文档 | 标题层级、段落、代码块 |
| API 文档 | endpoint、参数说明、示例 |
| 合同或政策 | 条款、章节 |
| 代码 | 函数、类、模块 |
| 聊天记录 | 时间窗口、话题边界 |

好的切分不是按固定字符数一刀切，而是尽量保持语义单元完整。LangChain 的 text splitters 提供了可替换组件，但具体参数仍然需要根据数据测试。

## 44.7 Embedding Models 与 Vector Stores

Embedding model 会把文本变成向量，使语义相近的文本在向量空间中更接近。Vector store 则负责存储这些向量，并根据 query embedding 找到相似内容。

这套机制适合语义搜索。例如用户问“如何重置密码”，文档里可能写的是“账号恢复流程”。关键词不完全匹配，但 embedding 可以捕捉相近语义。

选择 embedding 和 vector store 时，需要考虑：

- 目标语言和领域是否支持；
- 向量维度和存储成本；
- 查询延迟；
- metadata filter 能力；
- 更新和删除是否方便；
- 是否支持 hybrid search；
- 部署方式和数据合规要求。

不要把 vector store 当成万能数据库。它擅长语义相似度检索，但对精确条件过滤、事务一致性、权限控制和聚合计算，传统数据库或专门搜索引擎可能更合适。

## 44.8 Retriever：统一的检索接口

Retriever 是一个接口：给定非结构化 query，返回 documents。它把底层搜索细节隐藏起来，让上层 RAG 链路不必关心使用的是向量库、全文搜索、数据库查询还是混合检索。

这对架构很重要。只要 retriever 接口稳定，RAG 系统就可以替换底层检索方式。

Retriever 设计应关注：

- query 输入是否需要预处理；
- 返回多少文档；
- 是否需要 metadata 过滤；
- 是否需要重新排序；
- 是否需要去重；
- 是否需要返回 score；
- 是否要保留来源信息。

很多 RAG 质量问题不是模型回答不好，而是 retriever 返回了错误、重复或不足的上下文。调试 RAG 时，应先看检索结果，再看模型输出。

## 44.9 三种 RAG 架构总览

LangChain 文档把 RAG 架构分成三类：2-step RAG、Agentic RAG 和 Hybrid RAG。

| 架构 | 控制方式 | 灵活性 | 延迟 | 典型场景 |
| --- | --- | --- | --- | --- |
| 2-step RAG | 先检索，再生成 | 低 | 快且可预测 | FAQ、文档问答、固定知识库机器人 |
| Agentic RAG | Agent 自己决定何时如何检索 | 高 | 可变 | 研究助手、多工具查询、多源探索 |
| Hybrid RAG | 固定流程 + 验证/修正步骤 | 中等 | 可变 | 领域问答、质量要求高的系统 |

选择哪种架构，不取决于名字，而取决于控制、灵活性和延迟之间的取舍。

如果检索总是回答的前置条件，2-step RAG 更简单；如果模型需要在推理中决定查哪个来源、查几次、用什么查询，Agentic RAG 更灵活；如果系统需要在检索和回答之间加入质量控制，Hybrid RAG 更稳。

## 44.10 2-step RAG：简单、快速、可预测

2-step RAG 的流程是固定的：先 retrieval，再 generation。每个问题都先检索相关文档，然后把文档作为上下文交给 LLM 生成回答。

```mermaid
flowchart LR
    A["用户问题"] --> B["Retrieve"]
    B --> C["把文档作为 Context"]
    C --> D["Generate Answer"]
```

它的优势是简单和可预测。通常只需要一次检索和一次 LLM 调用，延迟和成本更容易估算。对于 FAQ、内部文档问答、产品手册问答，这往往是最合适的起点。

但 2-step RAG 的限制也明显。它假设“一次检索足够”。如果用户问题模糊，检索结果不足，或者需要先查一个系统再根据结果查另一个系统，固定两步就不够灵活。

适合 2-step RAG 的情况：

- 每个问题通常都需要检索；
- 知识源单一或结构稳定；
- 用户问题相对直接；
- 需要低延迟和稳定成本；
- 系统不需要多步探索。

## 44.11 Agentic RAG：让 Agent 决定何时检索

Agentic RAG 把 retrieval 暴露成 Agent tool。Agent 在推理过程中决定是否检索、查询什么、检索哪个来源、是否需要再次检索。

文档中的最小例子是给 Agent 一个 `fetch_url` 工具。当 Agent 需要网页内容时，它调用工具获取文本，再基于结果回答。

这种方式的优势是灵活。对于研究助手、多源工具系统、文档动态查询，Agentic RAG 可以根据问题选择不同检索路径。

但它也更不可预测。Agent 可能不检索、检索错来源、重复检索，或者因为工具太多而增加延迟。延迟通常不再是固定的一次 LLM 调用，而取决于 Agent 推理和工具调用次数。

适合 Agentic RAG 的情况：

- 不确定是否需要检索；
- 有多个外部知识源或工具；
- 用户问题需要探索和多步推理；
- 检索路径依赖中间结果；
- 灵活性比固定延迟更重要。

工程上要特别注意工具约束。文档的扩展示例中，`fetch_documentation` 明确限制了 allowed domains，避免 Agent 任意抓取不可信 URL。这是 Agentic RAG 的安全要点：让 Agent 检索，但不要让它无边界检索。

## 44.12 Hybrid RAG：在灵活性和控制之间折中

Hybrid RAG 结合 2-step 和 Agentic RAG 的特点。它常常引入中间步骤，例如 query preprocessing、retrieval validation、answer validation。

典型流程可能是：

1. 改写或扩展用户查询；
2. 执行检索；
3. 判断检索结果是否相关且足够；
4. 如果不足，改写查询并重新检索；
5. 生成答案；
6. 检查答案是否与来源一致；
7. 必要时重新生成或修正。

这种架构适合质量要求更高、查询更模糊、领域知识更复杂的系统。例如医疗、法律、金融、工程支持、企业知识问答等场景，往往不能满足于“检索一次就回答”。

Hybrid RAG 的代价是实现复杂度和延迟。每增加一个验证步骤，就多一次模型调用或规则判断。它需要明确的 stop condition，否则可能陷入反复改写和重试。

## 44.13 RAG 与 Custom Workflow 的关系

上一章讲 Custom workflow，RAG 是它最典型的应用之一。2-step RAG 可以写成一个简单 workflow：retrieve 节点接 generate 节点。Hybrid RAG 则更明显需要 graph：query rewrite、retrieve、validate、revise、answer validation 都可以成为节点。

Agentic RAG 也可以放进 workflow。比如一个 Agent 节点在回答时拥有 `fetch_documentation` 工具；在它前面可以有 query rewrite 节点，在它后面可以有 answer validation 节点。

因此，RAG 架构不是孤立选择。它可以与前面章节结合：

| 章节概念 | 在 RAG 中的作用 |
| --- | --- |
| Tools | 把外部知识源包装成可调用检索工具 |
| Context Engineering | 决定检索结果如何进入模型上下文 |
| Router | 多知识源查询时决定查哪些来源 |
| Custom Workflow | 显式编排检索、验证和生成步骤 |
| Guardrails | 防止引用不可信来源或输出不符合约束 |
| HITL | 高风险答案发布前人工审核 |

在生产系统里，RAG 常常不是一个单独模块，而是一组工作流、工具、检索器和验证步骤的组合。

## 44.14 实现检查表

设计 Retrieval 或 RAG 系统时，可以按下面顺序检查。

| 检查项 | 推荐判断 |
| --- | --- |
| 是否已有知识库 | 已有 SQL、CRM、文档系统时不一定重建向量库 |
| 数据如何进入系统 | loader 要保留来源、权限、更新时间等 metadata |
| 文档如何切分 | 按语义结构切分，不只是固定字符数 |
| 用什么 embedding | 评估语言、领域、成本和延迟 |
| 用什么存储 | Vector store、全文搜索、数据库或混合检索 |
| Retriever 返回什么 | 文档内容、metadata、score、来源都要保留 |
| 选择哪种 RAG | 简单固定用 2-step，探索多源用 Agentic，高质量用 Hybrid |
| 是否需要 query rewrite | 模糊或口语化问题通常需要 |
| 是否验证检索结果 | 高风险领域需要判断是否相关和充分 |
| 是否限制工具边界 | Agentic RAG 要限制 domain、权限和数据源 |
| 是否引用来源 | 生产问答应保留 traceable citations |
| 如何观测质量 | 记录 query、retrieved docs、scores、最终答案 |

RAG 的质量不能只看最终回答。必须把检索输入、检索结果、上下文构造和生成输出都拿出来评估。很多失败都发生在 retrieval 阶段，而不是 generation 阶段。

## 本章小结

Retrieval 让 LLM 和 Agent 能在运行时取得外部知识，解决有限上下文和静态知识两个问题。它是 RAG 的基础：先取回相关内容，再让模型基于这些内容生成回答。

本章最重要的判断有三点。第一，构建 RAG 前要先判断是否已有可用知识库；不一定所有数据都要重新做成向量库。第二，retrieval pipeline 是模块化的，由 document loaders、text splitters、embedding models、vector stores 和 retrievers 组成，每一环都会影响最终质量。第三，RAG 架构有取舍：2-step RAG 简单快速，Agentic RAG 灵活但延迟可变，Hybrid RAG 增加验证与修正，适合质量要求更高的系统。

读完这一章后，读者应该能从工程角度设计 Retrieval/RAG 系统：知道如何构建或接入知识库，如何选择检索架构，如何把检索结果作为上下文提供给模型，以及如何避免把 RAG 简化成“向量库加一次 prompt”。

## 参考资料

- LangChain Docs: Retrieval  
  https://docs.langchain.com/oss/python/langchain/retrieval
- LangChain Tutorial: Semantic search  
  https://docs.langchain.com/oss/python/langchain/semantic-search
- LangChain Tutorial: Retrieval-Augmented Generation (RAG)  
  https://docs.langchain.com/oss/python/langchain/rag
- LangChain Tutorial: Agentic RAG with Self-Correction  
  https://docs.langchain.com/oss/python/langchain/agentic-rag
- LangChain Docs: Custom workflow  
  https://docs.langchain.com/oss/python/langchain/multi-agent/custom-workflow
