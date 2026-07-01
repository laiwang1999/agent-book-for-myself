# 第 9 章 Checkpointers：LangGraph 状态恢复的底层机制

## 导读

这一章对应 LangGraph 官方文档中的 Checkpointers 页面。上一章 Persistence 已经说明了 checkpointer 和 store 的边界：checkpointer 负责保存 thread 内的 graph state，store 负责保存跨 thread 的长期应用数据。本章进一步深入 checkpointer 本身，解释 checkpoint 如何产生、如何读取、如何更新、如何支持 time travel、fault tolerance 和 human-in-the-loop。

可以把 checkpointer 理解为 LangGraph 的“执行状态账本”。每当 graph 运行到一个关键边界，它会保存当前 state、下一步要执行的节点、父 checkpoint、metadata 和 task 信息。正是这些 checkpoint，让 Agent 能够暂停、恢复、重放、分叉和调试。

## 9.1 本章要解决的问题

如果只把 checkpointer 理解成“把状态存起来”，会漏掉很多关键机制。真实工程中，开发者还需要理解：

| 问题 | 为什么重要 |
| --- | --- |
| checkpoint 什么时候产生 | 决定恢复和 time travel 的边界。 |
| thread_id 为什么必须稳定 | 决定状态能否被保存和恢复。 |
| StateSnapshot 里有什么 | 决定调试时能看到哪些信息。 |
| pending writes 解决什么问题 | 决定并行节点失败时哪些结果可以复用。 |
| durability mode 如何选择 | 决定性能和数据一致性的取舍。 |
| 不同 checkpointer 后端有什么区别 | 决定本地、实验、生产如何选型。 |
| 自定义 checkpointer 要满足什么契约 | 决定是否能正确支持 replay、history、delta channel 和 Agent Server。 |

本章的目标是让读者从“会启用 checkpointer”推进到“理解 checkpointer 如何支撑 LangGraph 的可靠执行”。

## 9.2 为什么需要 Checkpointers

官方文档明确说明，checkpointers 是多项 LangGraph 能力的基础：

| 能力 | Checkpointer 的作用 |
| --- | --- |
| Human-in-the-loop | 暂停后保存 graph state，让人类检查、修改、批准，然后恢复执行。 |
| Memory | 同一个 thread 的后续交互可以继承之前的状态。 |
| Time travel | 回看历史 checkpoint，重放过去步骤，或从某个 checkpoint 分叉探索新路径。 |
| Fault tolerance | 节点失败后，可以从最近成功的 super-step 恢复。 |
| Pending writes | 同一 super-step 中部分节点成功、部分节点失败时，成功节点的写入不会丢失。 |

这些能力有一个共同点：它们都要求系统不仅知道“最终结果”，还要知道“执行到哪里、状态是什么、下一步该做什么、哪些节点已经成功写入”。Checkpointer 保存的正是这些执行信息。

## 9.3 Thread：状态轨迹的主键

Thread 是 checkpointer 中最重要的定位维度。每个 checkpoint 都属于某个 thread。运行 graph 时，必须在 config 的 `configurable` 部分提供 `thread_id`：

```json
{"configurable": {"thread_id": "1"}}
```

`thread_id` 是 checkpointer 存储和读取 checkpoints 的主键。如果没有它，系统就无法判断当前调用应该接续哪一条状态轨迹，也无法在 interrupt 后恢复执行。

工程上，`thread_id` 应该满足几个要求：

- 稳定：同一个对话、工单、任务或用户流程应使用同一个 ID。
- 简短：数据库后端可能有字段长度限制。
- 可索引：生产后端需要高效按 thread 查询历史。
- 不包含敏感信息：不要直接把邮箱、原始输入或密钥拼进 ID。

Thread 可以理解为 Agent 的“运行上下文编号”。它不是用户 ID，也不一定是会话 ID，但它必须能唯一标识一条需要持久化和恢复的执行轨迹。

## 9.4 Checkpoint 与 StateSnapshot

Checkpoint 是 thread 在某个时间点的 graph state 快照。LangGraph 用 `StateSnapshot` 对象表示这个快照。

一个 `StateSnapshot` 包含多个字段：

| 字段 | 含义 |
| --- | --- |
| `values` | 当前 checkpoint 中各 state channel 的值。 |
| `next` | 下一步要执行的节点名称。空 tuple 表示 graph 已完成。 |
| `config` | 包含 `thread_id`、`checkpoint_ns` 和 `checkpoint_id`。 |
| `metadata` | 执行元数据，例如来源、节点写入和 step 编号。 |
| `created_at` | checkpoint 创建时间。 |
| `parent_config` | 上一个 checkpoint 的 config。第一个 checkpoint 没有父节点。 |
| `tasks` | 当前步骤要执行的 task 信息，包括 error、interrupts、subgraph state 等。 |

这些字段让 checkpoint 不只是“状态值”，而是一个可恢复的执行位置。比如：

- `values` 告诉你当时 state 是什么。
- `next` 告诉你恢复后应该执行什么。
- `parent_config` 让你沿着历史向前追踪。
- `metadata.writes` 告诉你哪个节点写入了哪些值。
- `tasks.interrupts` 告诉你哪里发生了 human-in-the-loop 暂停。

## 9.5 Super-step：checkpoint 的边界

LangGraph 会在每个 super-step 边界创建 checkpoint。Super-step 可以理解为 graph 的一个执行 tick：这一 tick 中被调度的节点会执行，可能是一个节点，也可能是多个并行节点。

例如一个顺序图：

```text
START -> A -> B -> END
```

执行后会产生多个 checkpoint：初始 checkpoint、输入后的 checkpoint、节点 A 执行后的 checkpoint、节点 B 执行后的 checkpoint。

Super-step 对 time travel 很重要，因为你只能从 checkpoint 恢复，也就是从 super-step 边界恢复。它也影响 node 粒度设计：节点越粗，恢复边界越粗；节点越细，恢复边界越细，但 graph 结构也会更复杂。

## 9.6 Pending Writes：并行失败时不重复成功工作

官方文档特别强调 pending writes。它解决的是并行或同一 super-step 中“部分节点成功、部分节点失败”的问题。

假设某个 super-step 中同时执行三个节点：

```text
A, B, C 并行执行
```

如果 A 和 B 成功，C 失败，系统不应该在恢复时重新执行 A 和 B。LangGraph 会把成功节点的输出写入 checkpointer 的 writes 存储中，作为 pending checkpoint writes。恢复时，这些成功写入可以复用，失败节点再重跑。

这对真实系统很关键。因为节点可能包含外部副作用或昂贵操作：

- 查询外部 API。
- 调用 LLM。
- 检索数据库。
- 创建临时结果。

Pending writes 让 fault tolerance 更细粒度，也避免并行任务中成功结果被失败节点拖累。

## 9.7 Checkpoint Namespace：父图与子图的边界

每个 checkpoint 都有 `checkpoint_ns`，用于标识它属于哪个 graph 或 subgraph。

常见形式包括：

| Namespace | 含义 |
| --- | --- |
| `""` | root graph，也就是父图。 |
| `node_name:uuid` | 某个作为节点运行的 subgraph。 |
| `outer_node:uuid|inner_node:uuid` | 嵌套 subgraph。 |

Checkpoint namespace 解决的是 subgraph 状态隔离问题。子图可以有自己的 checkpoint 轨迹，不会和父图混在一起。

这也解释了上一章 Persistence 中提到的问题：父 graph 不一定立刻能看到 subgraph 的所有 state 更新，因为它们处在不同 checkpoint namespace 中。需要共享的数据应该通过明确的 state 设计、store 或配置方式传递，而不是假设所有 graph 都共享同一个全局状态。

## 9.8 获取状态：`get_state`

要查看保存的 graph state，需要指定 thread。最常见的是获取某个 thread 的最新状态：

```python
config = {"configurable": {"thread_id": "1"}}
graph.get_state(config)
```

也可以指定 `checkpoint_id`，获取某个历史 checkpoint：

```python
config = {
    "configurable": {
        "thread_id": "1",
        "checkpoint_id": "..."
    }
}
graph.get_state(config)
```

这对调试非常有用。你可以查看某个运行结束后的最终 state，也可以定位到某个中间 checkpoint，看当时的 `values`、`next`、`metadata` 和 `tasks`。

## 9.9 获取历史：`get_state_history`

`get_state_history(config)` 可以获取某个 thread 的完整 checkpoint 历史。文档说明，返回的 checkpoints 按时间排序，最新的 snapshot 在最前面。

这让开发者可以做很多调试操作：

- 找到某个节点执行前的 checkpoint。
- 找到某个 step 编号对应的 checkpoint。
- 找到由 `update_state` 生成的 fork。
- 找到发生 interrupt 的 checkpoint。

这种历史能力是 time travel 和可观测性的基础。没有 checkpoint history，开发者只能看最终结果；有了 history，开发者可以沿着执行轨迹回看每一步。

## 9.10 Replay：从历史 checkpoint 重放

Replay 允许从某个历史 checkpoint 重新执行之后的步骤。调用 graph 时传入过去的 `checkpoint_id`，LangGraph 会跳过 checkpoint 之前已经保存的节点结果，并重新执行 checkpoint 之后的节点。

这个机制有两个重要含义：

1. Replay 之前的节点不会重跑，因为结果已经保存在 checkpoint 中。
2. Replay 之后的节点会重新执行，包括 LLM 调用、API 请求和 interrupts。

第二点尤其重要。如果 replay 后的节点包含外部副作用，开发者必须意识到它会再次触发。比如发送邮件、创建工单、发起扣款这类操作不应该在没有保护的情况下被随意 replay。

Replay 适合调试、比较不同路径、从历史状态分叉尝试新策略，但生产中必须配合幂等设计和副作用控制。

## 9.11 Update State：编辑状态并创建新 checkpoint

`update_state` 可以编辑 graph state。它不会修改原始 checkpoint，而是创建一个新的 checkpoint。

这点很重要：LangGraph 采用追加历史的方式保存修改，而不是直接覆盖过去。这样做有利于审计、调试和 time travel。

更新 state 时，新的 values 会经过 reducer 处理。如果某个 channel 定义了 reducer，例如消息列表使用 append 语义，那么 update 也会遵守这个 reducer，而不是简单覆盖。

`update_state` 还可以指定 `as_node`，影响系统把这次更新视为来自哪个节点，从而影响下一步执行节点。这让人工修正、调试分叉和中间状态编辑成为可控操作。

## 9.12 Durability Modes：性能与一致性的取舍

LangGraph 支持三种 durability mode，用于平衡性能和数据一致性：

| Mode | 行为 | 优点 | 风险 |
| --- | --- | --- | --- |
| `exit` | 只在 graph 退出时持久化 | 性能最好，适合长流程 | 中途进程崩溃时无法恢复中间状态。 |
| `async` | 下一步执行时异步持久化 | 性能和持久性平衡 | 进程崩溃时可能丢失尚未写入的 checkpoint。 |
| `sync` | 下一步开始前同步写入 checkpoint | 持久性最强 | 有性能开销。 |

选择时可以按风险判断：

- 本地实验或低风险任务：`async` 或 `exit` 可能足够。
- 需要 human-in-the-loop 或可恢复长任务：更倾向 `async` 或 `sync`。
- 涉及高价值外部动作、生产关键流程：更倾向 `sync`，并配合幂等设计。

Durability mode 不是越强越好。它是系统可靠性和吞吐性能之间的工程选择。

## 9.13 优化 checkpoint 存储：DeltaChannel

默认情况下，LangGraph 每个 super-step 会把每个 state channel 的完整值写入 checkpoint。对于长对话来说，消息列表会不断增长，checkpoint 存储也会快速膨胀。

`DeltaChannel` 的作用是只保存增量，而不是每一步保存完整累积值。它适合 append-heavy channels，例如不断追加 messages 的对话。

它的价值是减少存储体积，但也带来重建成本：读取某个状态时，系统可能需要回放祖先 checkpoint 的 writes 来重建当前值。

官方文档提示 `DeltaChannel` 需要 `langgraph>=1.2`，并且目前是 beta，API 可能变化。因此在生产中采用它时，应该明确版本锁定、测试覆盖和升级策略。

## 9.14 Checkpointer 库选型

LangGraph 的 checkpointer 实现以独立可安装库的形式提供。

常见选择包括：

| 库 | 后端 | 适合场景 |
| --- | --- | --- |
| `langgraph-checkpoint` | 基础接口与 in-memory 实现 | 实验和基础依赖，LangGraph 默认包含。 |
| `langgraph-checkpoint-sqlite` | SQLite | 本地工作流、实验、轻量开发。 |
| `langgraph-checkpoint-postgres` | PostgreSQL | 生产场景，LangSmith 也使用 Postgres 类后端。 |
| `langchain-azure-cosmosdb` | Azure Cosmos DB for NoSQL | Azure 生产环境，支持 sync 和 async。 |

选型时的基本原则：

- 不要用 in-memory saver 做生产持久化。
- 本地开发可以用 SQLite。
- 生产系统优先选择 Postgres 或云托管后端。
- 异步 graph 执行要使用对应 async checkpointer。

## 9.15 Serializer 与加密

Checkpointer 保存 state 时需要序列化 state channel values。默认 serializer 是 `JsonPlusSerializer`，它能处理 LangChain/LangGraph primitives、datetime、enum 等多种类型。

如果 state 中有默认 serializer 不支持的对象，例如某些 dataframe，可以启用 `pickle_fallback`。但这应该谨慎使用，因为 pickle 有安全和兼容性风险。更好的做法通常是把 state 设计为可 JSON/MsgPack 序列化的结构化数据。

Checkpointer 也支持加密持久化状态。可以通过 `EncryptedSerializer` 配置加密 serializer，并使用 `LANGGRAPH_AES_KEY` 环境变量提供 AES key。在 LangSmith 上，如果存在 `LANGGRAPH_AES_KEY`，会自动启用加密。

工程建议：

- State 中尽量保存结构化、可序列化、必要的数据。
- 不要把无关大对象塞进 state。
- 涉及敏感信息时启用加密，并管理好 key 生命周期。
- 避免依赖 pickle 作为长期存储格式。

## 9.16 自定义 Checkpointer 的契约

如果内置 checkpointer 不满足需求，可以实现自定义 checkpointer。官方文档说明，自定义实现需要遵守 `BaseCheckpointSaver` 契约。

核心方法包括：

| 方法 | 作用 |
| --- | --- |
| `put` / `aput` | 存储完整 checkpoint、metadata，并返回带 `checkpoint_id` 的 config。 |
| `put_writes` / `aput_writes` | 存储当前 super-step 中某个 task 的中间 writes。 |
| `get_tuple` / `aget_tuple` | 根据 thread、namespace、checkpoint_id 读取 checkpoint tuple。 |
| `list` / `alist` | 列出符合条件的 checkpoints，用于 state history。 |
| `delete_thread` / `adelete_thread` | 删除某个 thread 的 checkpoint 和 writes。 |

这里最容易出错的是 `get_tuple`。它必须同时支持：

- 没有 `checkpoint_id` 时返回 thread + namespace 下最新 checkpoint。
- 有 `checkpoint_id` 时返回指定 checkpoint。

指定 checkpoint ID 的读取对 time travel 和 delta channel 重建都很关键。如果实现只能扫描最新状态，或者按 ID 查找不可靠，很多高级能力会静默出错。

## 9.17 存储表与索引设计

官方文档建议把 checkpointer 存储拆成两类表：

- Checkpoints table：每个 super-step 一行，保存序列化的 graph state、metadata 和父 checkpoint。
- Writes table：每个节点输出一行，保存 task 在某个 checkpoint 下对 channel 的写入。

推荐的主键思路是：

```text
checkpoints: (thread_id, checkpoint_ns, checkpoint_id)
writes:      (thread_id, checkpoint_ns, checkpoint_id, task_id, task_path, idx)
```

这个设计支持两类关键查询：

- 根据 thread 和 namespace 获取最新 checkpoint。
- 根据 thread、namespace、checkpoint_id 直接读取指定 checkpoint。

`checkpoint_id` 通常是 ULID，可以按字典序排序，较大的值代表更新的 checkpoint。因此“获取最新”可以通过降序排序加 `LIMIT 1` 实现。

核心原则是：不要设计成只能扫描整个 thread 历史才能找到某个 checkpoint。Time travel、replay 和 delta channel 都依赖高效的指定 ID 查询。

## 9.18 本章在整组资料中的位置

Persistence 章节回答“为什么需要持久化”和“checkpointer 与 store 如何分工”。本章则回答“checkpointer 如何工作”。

理解 checkpointer 后，后续章节会更清晰：

- Fault tolerance 依赖 checkpoint 和 pending writes。
- Interrupts 依赖 checkpoint 保存暂停状态。
- Time travel 依赖 checkpoint history、replay 和 update_state。
- Memory 中的 thread-scoped memory 依赖 checkpointer。
- Subgraphs 依赖 checkpoint namespace 管理边界。
- Production deployment 需要选择合适 checkpointer 后端、durability mode、序列化和加密策略。

## 本章小结

Checkpointer 是 LangGraph 持久化执行状态的核心机制。它按 thread 保存 graph state，在 super-step 边界生成 checkpoints，并通过 StateSnapshot 描述 state values、next nodes、metadata、parent checkpoint 和 tasks。它支持 human-in-the-loop、memory、time travel、fault tolerance 和 pending writes。

工程上，使用 checkpointer 不只是传入一个 `InMemorySaver`。你需要理解 thread_id、checkpoint namespace、durability mode、checkpoint history、replay、update_state、后端选型、序列化、加密和自定义实现契约。只有这些边界清楚，LangGraph 的可恢复执行能力才会可靠。

## 参考资料

- LangChain Docs: [Checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers)
- LangChain Docs: [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- LangChain Docs: [Time travel](https://docs.langchain.com/oss/python/langgraph/time-travel)
- LangChain Docs: [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- LangChain Docs: [Fault tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)
- LangGraph Reference: [BaseCheckpointSaver](https://reference.langchain.com/python/langgraph/checkpoints/#langgraph.checkpoint.base.BaseCheckpointSaver)
