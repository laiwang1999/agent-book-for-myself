# 第 8 章 Persistence：让 Agent 拥有可恢复的短期状态与长期记忆

## 导读

这一章对应 LangGraph 官方文档中的 Persistence 页面。前面的章节已经说明 LangGraph 如何组织 workflow、agent、state、node 和 server。本章进入 LangGraph 的核心能力之一：persistence，也就是把有价值的信息保存到单次 graph run 之外。

Persistence 解决的是 Agent 工程中的一个基础问题：Agent 不能只活在一次函数调用里。它需要延续对话、从中断处恢复、处理失败、支持 human-in-the-loop，也可能需要跨多个 thread 记住用户偏好、事实或共享知识。LangGraph 用两套互补机制来处理这些需求：checkpointers 和 stores。

## 8.1 本章要解决的问题

当 Agent 从示例走向真实应用时，状态保存会变成系统设计问题。一个多步 Agent 可能在执行中遇到以下情况：

| 场景 | 为什么需要 persistence |
| --- | --- |
| 多轮对话 | 下一轮需要知道上一轮发生了什么。 |
| Human-in-the-loop | Agent 暂停后，需要在用户审核或补充信息后继续。 |
| 工具失败或服务重启 | 不能因为一次失败就丢掉整个执行上下文。 |
| Time travel | 开发者或用户需要回到某个历史状态检查或重放。 |
| 长期用户偏好 | 用户偏好、事实和共享知识需要跨 thread 保留。 |

LangGraph 的回答是：用 checkpointer 保存 thread 内的 graph state，用 store 保存 thread 外的应用级数据。

## 8.2 Persistence 的两套系统

官方文档把 LangGraph persistence 分成两类：

- Checkpointers：把某个 thread 的 graph state 保存为 checkpoints。
- Stores：把应用自定义数据保存在 graph state 之外。

这两者不是竞争关系，而是互补关系。大多数应用可以同时使用二者：checkpointer 负责当前 thread 的执行连续性，store 负责跨 thread 的长期信息。

可以用一张表概括：

| 维度 | Checkpointer | Store |
| --- | --- | --- |
| 保存内容 | Graph state snapshots | 应用自定义 key-value 数据 |
| 作用范围 | 单个 thread | 跨 threads |
| 记忆类型 | 短期、thread-scoped memory | 长期、cross-thread memory |
| 典型用途 | 对话连续性、human-in-the-loop、time travel、fault tolerance | 用户偏好、事实、共享知识 |
| 访问方式 | 在 graph config 中传入 `thread_id` | 从 nodes 或 application code 中读写 |

这张表是本章最重要的概念。很多持久化设计混乱，都是因为没有区分“当前执行线程的状态”和“跨执行线程的长期知识”。

## 8.3 Checkpointer：保存 thread 内的 graph state

Checkpointer 的职责是把 graph state 以 checkpoint 的形式保存下来。它适合处理短期、线程范围内的记忆。

这里的 thread 可以理解为一次持续交互或一个可恢复执行上下文。例如，一个客服 Agent 处理某个客户工单时，这个工单对应的对话、分类结果、检索结果、草稿和审核状态都属于同一个 thread 的 graph state。

Checkpointer 适合这些场景：

- 对话连续性：下一次调用需要继续同一个 thread。
- Human-in-the-loop：执行暂停后等待人类输入，再从保存状态恢复。
- Fault tolerance：失败后从 checkpoint 恢复，而不是从头执行。
- Time travel：查看历史 checkpoint，回到某个状态重新运行。

使用 checkpointer 时，一个关键参数是 `thread_id`。它告诉 LangGraph 当前调用属于哪个 thread。没有稳定的 `thread_id`，系统就无法知道应该恢复哪一条状态轨迹。

## 8.4 Store：保存跨 thread 的长期数据

Store 的职责不同。它不保存某次 graph 执行的 state snapshots，而是保存应用定义的长期数据。这些数据可以跨 thread 使用。

典型例子包括：

- 用户偏好，例如“用户喜欢中文回答”。
- 长期事实，例如“用户所在组织使用 PostgreSQL”。
- 共享知识，例如某个团队的配置、业务规则或已确认信息。
- 可复用资料，例如跨多个任务使用的摘要、标签或历史结论。

Store 更接近应用层记忆。它不应该被用来保存每一步 graph 执行状态；同样，checkpointer 也不应该被滥用来保存跨 thread 的长期用户资料。

工程上可以这样判断：

```text
如果数据只属于当前执行 thread，用 checkpointer。
如果数据应该跨 thread 复用，用 store。
```

## 8.5 Quickstart：同时使用 checkpointer 和 store

官方文档展示了一个最小示例：创建 `InMemorySaver` 和 `InMemoryStore`，然后在编译 graph 时传入：

```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

checkpointer = InMemorySaver()
store = InMemoryStore()

graph = builder.compile(checkpointer=checkpointer, store=store)
```

调用 graph 时，通过 config 传入 `thread_id`：

```python
result = graph.invoke(
    {"messages": [{"role": "user", "content": "Hi, my name is Bob."}]},
    {"configurable": {"thread_id": "thread-1"}},
)
```

这段代码展示了两个关键点：

1. Persistence 是 graph 编译和运行配置的一部分。
2. Thread-scoped persistence 需要通过 `thread_id` 关联调用。

如果下一次调用继续使用 `thread-1`，graph 就可以基于这个 thread 的历史状态继续执行。

## 8.6 Agent Server 会自动处理持久化基础设施

官方文档特别说明：使用 Agent Server 时，不需要手动实现或配置 checkpointers 与 stores。server 会在后台处理 persistence infrastructure。

这点要和本地 Python 对象运行区分开：

| 运行方式 | 持久化配置方式 |
| --- | --- |
| 直接在 Python 中编译 graph | 需要在 `builder.compile(...)` 中手动传入 checkpointer、store 或二者。 |
| 使用 Agent Server | Server 管理持久化基础设施，通常不需要手动配置。 |

这个差异非常重要。前面 Local server 章节已经提到，server 运行方式会管理一些运行时能力。如果把本地对象运行模式中的配置照搬到 server 模式，可能会造成重复配置或行为不一致。

## 8.7 常见问题一：`thread_id` 过长

官方文档提到，使用 `PostgresSaver` 或 `AsyncPostgresSaver` 时，`thread_id` 会存储在长度有限的数据库列中。如果 `thread_id` 超过列限制，就会出现数据库错误。

修复方式是保持 `thread_id` 小于 255 个字符。如果需要确定性 ID，可以使用 UUID 或 hash：

```python
import uuid

config = {"configurable": {"thread_id": str(uuid.uuid4())[:255]}}
```

这个问题的工程启示是：不要把完整用户输入、长 URL、复杂 JSON 或业务对象拼接成长 thread ID。Thread ID 应该稳定、短、可索引，并适合数据库字段。

## 8.8 常见问题二：`MemorySaver` 重启后数据丢失

`MemorySaver` 和 `InMemorySaver` 都把 checkpoints 存在 RAM 中。进程重启后，所有 checkpoints 都会丢失。

这不是 bug，而是 in-memory saver 的设计特性。它适合本地测试、示例和短暂实验，不适合生产持久化。

生产环境应使用持久化 checkpointer，例如：

- `PostgresSaver`：使用 PostgreSQL，支持异步场景。
- `SqliteSaver`：使用本地文件存储，更适合开发环境。

这也呼应了 Local server 章节中的提醒：in-memory mode 适合开发测试，不适合生产持久化方案。

## 8.9 常见问题三：Checkpoints 无限增长

长对话或长期运行的 Agent 会不断产生 checkpoints。如果不管理，它们会增加延迟和存储成本。

官方建议定期清理旧 checkpoints，或设置 retention policy。例如使用 `PostgresSaver` 时，可以创建表和索引，然后用定时任务删除超过 N 天的 checkpoint。

工程上要把 checkpoint 视为运行数据，而不是无限保留的审计日志。你需要根据业务需求决定：

- 保留多久。
- 是否按 thread 类型设置不同策略。
- 是否归档重要 checkpoint。
- 删除旧 checkpoint 是否影响 time travel 或调试能力。

这类策略应该在生产设计阶段明确，而不是等数据库膨胀后再临时处理。

## 8.10 常见问题四：父 graph 与 subgraph 的 state 可见性

官方文档指出，当 subgraph 更新 state 时，parent graph 可能不会立即看到变化。这是因为每个 subgraph 管理自己的 checkpoint namespace。

如果某些数据需要跨 graph 边界共享，可以考虑两种方式：

- 使用 Store 保存共享 state。
- 配置 subgraph 写入 parent checkpoint。

这体现了一个边界原则：graph state 不天然等于全局共享内存。Subgraph 有自己的状态和 checkpoint 命名空间，这有利于封装，但也要求开发者明确设计跨边界共享的数据。

如果数据属于全局用户偏好、共享事实或跨流程知识，通常更适合放入 store，而不是依赖 parent graph 直接读取 subgraph state。

## 8.11 Checkpointer 与 Store 的设计原则

为了避免持久化设计混乱，可以使用以下判断规则：

| 问题 | 选择 |
| --- | --- |
| 数据是否只服务于当前 thread 的恢复和连续性？ | Checkpointer |
| 数据是否需要跨 thread 复用？ | Store |
| 数据是否是 graph state 的快照？ | Checkpointer |
| 数据是否是应用定义的长期知识？ | Store |
| 数据是否需要被多个 graph 或 subgraph 共享？ | Store 更自然 |
| 数据是否需要支持 time travel？ | Checkpointer |

还可以进一步区分“执行状态”和“知识状态”：

- 执行状态：这个任务执行到哪里了，下一步该做什么，已经生成了哪些中间结果。
- 知识状态：系统对用户、组织、偏好、事实和共享资料知道什么。

前者属于 checkpointer，后者属于 store。

## 8.12 本章在整组资料中的位置

前面的 Thinking in LangGraph 章节强调，node 边界会影响恢复和调试；Workflows and agents 章节展示了多种循环、分支和并行模式。本章解释了这些能力背后的基础设施：如果没有 persistence，human-in-the-loop、fault tolerance、time travel 和长期记忆都很难成立。

后续学习 checkpointers、stores、fault tolerance、interrupts 和 memory 时，本章是概念入口。它帮助读者先建立清晰边界：

- Checkpointers 解决 thread 内状态保存。
- Stores 解决跨 thread 长期记忆。
- Agent Server 可以替你管理底层持久化基础设施。
- In-memory saver 只适合开发和测试，不适合生产。

## 本章小结

LangGraph 的 persistence 层让 Agent 能把有用信息保留到单次 graph run 之外。Checkpointers 保存 thread 的 graph state checkpoints，适合短期、线程范围内的记忆，例如对话连续性、human-in-the-loop、time travel 和 fault tolerance。Stores 保存 graph state 之外的应用自定义数据，适合长期、跨 thread 的记忆，例如用户偏好、事实和共享知识。

设计持久化时，最重要的是区分当前执行状态和长期应用记忆。前者用 checkpointer，后者用 store。这个边界清楚之后，LangGraph 的恢复、人工介入、错误处理和长期记忆能力才会变得可维护。

## 参考资料

- LangChain Docs: [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- LangChain Docs: [Checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers)
- LangChain Docs: [Stores](https://docs.langchain.com/oss/python/langgraph/stores)
- LangChain Docs: [Fault tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)
- LangChain Docs: [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- LangChain Docs: [Memory](https://docs.langchain.com/oss/python/langgraph/memory)
