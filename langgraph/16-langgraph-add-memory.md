# 第 16 章 Memory：让 LangGraph Agent 跨交互保留上下文

## 导读

这一章对应 LangGraph 官方文档中的 Memory 页面。前面的章节已经讲过 persistence、checkpointers、stores、interrupts 和 time travel；这些能力解决的是“执行过程如何保存、恢复和回看”。本章转向 Agent 应用中更直接的产品问题：系统如何记住用户和对话。

在 LangGraph 中，memory 不是单一组件，而是两类能力的组合：

- Short-term memory：保存在 graph state 中，通常按 thread 组织，用于多轮对话。
- Long-term memory：保存在 store 中，通常按 user、tenant 或 application namespace 组织，用于跨 thread、跨 session 复用信息。

这两类 memory 看起来都在“记东西”，但工程语义完全不同。短期记忆回答“这一轮对话之前说过什么”；长期记忆回答“这个用户或应用长期需要保留什么事实”。

## 16.1 本章要解决的问题

AI 应用如果没有 memory，每一次调用都像第一次见到用户。用户刚说过名字，下一轮又问“我叫什么”；用户反复说明偏好，系统仍然不能沿用；一次长对话超过 context window 后，模型开始遗忘早期信息。

LangGraph 的 Memory 文档解决几类问题：

| 问题 | LangGraph 的机制 |
| --- | --- |
| 多轮对话如何记住历史消息 | 使用 checkpointer 保存 thread-level state。 |
| 不同会话如何共享用户资料 | 使用 store 保存 long-term memory。 |
| 生产环境如何持久化 memory | 使用 Postgres、MongoDB、Redis 等数据库后端。 |
| 长对话超过上下文窗口怎么办 | trim、delete 或 summarize messages。 |
| 如何按语义检索长期记忆 | 给 store 配置 embedding index 并使用 semantic search。 |
| 如何查看或清理保存的数据 | 使用 `get_state`、`get_state_history`、`delete_thread` 等接口。 |

因此，本章不是在介绍一个“记忆插件”，而是在解释 LangGraph 如何把 memory 拆成 state、checkpoint、store、context 和 retrieval 的组合。

## 16.2 两种 Memory：短期与长期

LangGraph 文档把 memory 分成两类：

| 类型 | 存储位置 | 作用范围 | 典型内容 |
| --- | --- | --- | --- |
| Short-term memory | Graph state，经 checkpointer 持久化 | 单个 thread | 对话消息、当前任务状态、临时中间结果 |
| Long-term memory | Store | 跨 thread / 跨 session | 用户偏好、用户资料、业务事实、应用级知识 |

短期记忆依赖 `thread_id`。同一个 `thread_id` 下的多次调用会共享同一条 conversation state；换一个 `thread_id`，就是另一条对话轨迹。

长期记忆依赖 namespace。常见 namespace 设计是：

```python
namespace = ("memories", user_id)
```

这意味着不同 thread 只要传入同一个 `user_id`，就可以读取同一组长期记忆。

## 16.3 Short-Term Memory：把消息放进 Thread State

Short-term memory 的最小实现是给 graph 编译时传入 checkpointer：

```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph

checkpointer = InMemorySaver()

builder = StateGraph(...)
graph = builder.compile(checkpointer=checkpointer)

graph.invoke(
    {"messages": [{"role": "user", "content": "hi! i am Bob"}]},
    {"configurable": {"thread_id": "1"}},
)
```

这里的关键点不是 `InMemorySaver`，而是 `thread_id`。Checkpointer 负责保存状态，`thread_id` 负责标识这条状态属于哪一次对话。

如果下一次调用继续使用：

```python
{"configurable": {"thread_id": "1"}}
```

graph 就能读取之前的 `messages`，模型也能基于历史消息回答“我叫什么”这类问题。

## 16.4 生产环境中的 Short-Term Memory

`InMemorySaver` 适合本地开发和测试，但不适合生产环境。进程重启后，内存数据会丢失；多实例部署时，不同进程也无法共享内存状态。

生产环境应该使用数据库支持的 checkpointer。官方文档列出几类实现：

| 后端 | 典型类 | 适合场景 |
| --- | --- | --- |
| Postgres | `PostgresSaver` / `AsyncPostgresSaver` | 关系型存储、事务语义、生产默认选择 |
| MongoDB | `MongoDBSaver` / `AsyncMongoDBSaver` | 已有 MongoDB 基础设施的应用 |
| Redis | `RedisSaver` / `AsyncRedisSaver` | 低延迟状态读写、已有 Redis 基础设施 |

Postgres 示例的基本结构是：

```python
from langgraph.checkpoint.postgres import PostgresSaver

DB_URI = "postgresql://postgres:postgres@localhost:5442/postgres?sslmode=disable"

with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    builder = StateGraph(...)
    graph = builder.compile(checkpointer=checkpointer)
```

很多数据库后端第一次使用前需要执行 `setup()`。在生产部署中，更稳妥的做法是把 schema migration 作为独立部署步骤，而不是每次应用启动时都尝试自动建表。

## 16.5 Subgraph 中的 Short-Term Memory

如果 graph 包含 subgraph，通常只需要在父 graph 编译时提供 checkpointer。LangGraph 会把 checkpointer 传播给子图。

结构可以理解为：

```python
subgraph = subgraph_builder.compile()

graph = parent_builder.compile(checkpointer=checkpointer)
```

父 graph 提供 checkpointer 后，子 graph 可以共享同一套持久化机制。这适合多数场景，因为外部调用者只需要管理一个 graph 的 thread state。

但如果你需要子图拥有更细粒度的 checkpoint 行为，例如子图内部 interrupt、子图内部 time travel、子图内部 stateful continuation，就需要显式配置 subgraph-specific checkpointing：

```python
subgraph = subgraph_builder.compile(checkpointer=True)
```

这和上一章 Time Travel 中的 subgraph 粒度是一致的：父图级 checkpoint 能保存“运行了这个子图”，而子图自己的 checkpointer 才能支持进入子图内部的状态历史。

## 16.6 Long-Term Memory：跨 Thread 保存用户或应用信息

Long-term memory 用 `store` 实现。它的目标不是保存当前 thread 的所有消息，而是保存可以跨会话复用的事实。

最小结构是：

```python
from langgraph.store.memory import InMemoryStore
from langgraph.graph import StateGraph

store = InMemoryStore()

builder = StateGraph(...)
graph = builder.compile(store=store)
```

这时 graph 拥有了长期存储能力，但节点还需要知道如何访问它。LangGraph 推荐通过 `Runtime` 对象在 node function 中访问 store。

```python
from langgraph.runtime import Runtime

async def call_model(state, runtime: Runtime[Context]):
    user_id = runtime.context.user_id
    namespace = (user_id, "memories")

    memories = await runtime.store.asearch(
        namespace,
        query=state["messages"][-1].content,
        limit=3,
    )
```

这里 `runtime.context.user_id` 是长期记忆分区的关键。没有稳定的 user identity，长期记忆很容易串用户或混上下文。

## 16.7 Context：把调用者身份传给 Runtime

长期记忆通常需要知道“当前请求属于谁”。LangGraph 的做法是定义 context schema，并在调用 graph 时传入 context。

示例结构：

```python
from dataclasses import dataclass

@dataclass
class Context:
    user_id: str

builder = StateGraph(MessagesState, context_schema=Context)
graph = builder.compile(store=store)

graph.invoke(
    {"messages": [{"role": "user", "content": "hi"}]},
    {"configurable": {"thread_id": "1"}},
    context=Context(user_id="1"),
)
```

这里要区分两个 ID：

| 标识 | 用途 |
| --- | --- |
| `thread_id` | 短期记忆的对话轨迹 ID。 |
| `user_id` | 长期记忆的用户身份 ID。 |

同一个用户可以有多个 thread；多个 thread 可以共享同一个 user-level long-term memory。反过来，同一个 thread 不应该被不同用户复用。

## 16.8 Store 的基本操作：Search 与 Put

在 node 中使用 store 时，通常有两个动作：

1. 搜索相关记忆，用于构造 prompt。
2. 写入新记忆，用于之后的会话。

异步形式：

```python
memories = await runtime.store.asearch(
    namespace,
    query=state["messages"][-1].content,
    limit=3,
)

await runtime.store.aput(
    namespace,
    str(uuid.uuid4()),
    {"data": "User prefers dark mode"},
)
```

同步形式则对应 `search` 和 `put`。

工程上要注意，写入长期记忆不应该等同于“把用户每句话都存下来”。长期记忆应该是经过筛选的稳定事实，例如：

- 用户偏好。
- 用户明确要求系统记住的信息。
- 业务身份或权限信息。
- 可复用的应用状态。
- 经过整理后的知识片段。

否则 long-term memory 会变成噪音库，检索出来的信息反而降低回答质量。

## 16.9 生产环境中的 Long-Term Memory

和 checkpointer 一样，`InMemoryStore` 只适合开发和测试。生产环境应该使用数据库支持的 store。

官方文档展示了几类 store：

| 后端 | 典型类 | 说明 |
| --- | --- | --- |
| Postgres | `PostgresStore` / `AsyncPostgresStore` | 适合和 Postgres checkpointer 一起部署。 |
| Redis | `RedisStore` / `AsyncRedisStore` | 适合低延迟检索和已有 Redis 设施。 |
| MongoDB | MongoDB store | 适合已有文档数据库体系。 |

在一个完整生产应用中，常见组合是同时使用 checkpointer 和 store：

```python
graph = builder.compile(
    checkpointer=checkpointer,
    store=store,
)
```

这表示：

- checkpointer 负责 thread-level short-term memory。
- store 负责 user-level 或 application-level long-term memory。

这两个组件可以使用同一个数据库，也可以使用不同数据库。关键是边界清楚：conversation state 不等于 user profile，checkpoint history 不等于长期知识库。

## 16.10 Semantic Search：让长期记忆可按语义检索

长期记忆如果只支持 key-value 读取，很难回答“当前用户这句话和哪些历史事实相关”。因此 LangGraph store 可以配置 semantic search，让 agent 按语义相似度检索 memory items。

官方文档的核心配置是：

```python
from langchain.embeddings import init_embeddings
from langgraph.store.memory import InMemoryStore

embeddings = init_embeddings("openai:text-embedding-3-small")

store = InMemoryStore(
    index={
        "embed": embeddings,
        "dims": 1536,
    }
)
```

之后可以写入记忆：

```python
store.put(("user_123", "memories"), "1", {"text": "I love pizza"})
store.put(("user_123", "memories"), "2", {"text": "I am a plumber"})
```

再用自然语言 query 搜索：

```python
items = store.search(
    ("user_123", "memories"),
    query="I'm hungry",
    limit=1,
)
```

在这个例子里，“I'm hungry”可能匹配到“用户喜欢 pizza”。这就是 semantic search 和普通 key lookup 的区别：它不是按字符串完全匹配，而是按语义相关性召回。

## 16.11 把 Memory 注入模型调用

长期记忆检索出来后，通常会被整理成 system message 或 prompt context。

典型流程是：

```mermaid
flowchart TD
  A["收到用户消息"] --> B["根据 user_id 选择 namespace"]
  B --> C["从 store 搜索相关 memories"]
  C --> D["拼接 system message"]
  D --> E["调用 chat model"]
  E --> F["必要时写入新 memory"]
```

代码形态可以是：

```python
memories = await runtime.store.asearch(
    ("user_123", "memories"),
    query=state["messages"][-1].content,
    limit=2,
)

memory_text = "\n".join(item.value["text"] for item in memories)

response = await model.ainvoke([
    {"role": "system", "content": f"You are a helpful assistant.\n{memory_text}"},
    *state["messages"],
])
```

工程上更建议把 memory context 明确标注出来，例如 `## Memories of user`，避免模型把长期记忆和当前用户输入混为一谈。

## 16.12 Manage Short-Term Memory：为什么需要裁剪

启用 short-term memory 后，所有历史消息都可能累积在 state 中。短期看这很方便，长期看会带来两个问题：

1. 消息数量不断增长，超过模型 context window。
2. 历史噪音过多，模型注意力被无关内容干扰。

官方文档给出几种常见策略：

| 策略 | 含义 | 适用场景 |
| --- | --- | --- |
| Trim messages | 在调用 LLM 前只保留最近或指定 token 范围内的消息 | 轻量对话、可牺牲早期细节 |
| Delete messages | 从 LangGraph state 中永久删除部分消息 | 想控制 state 大小或清理无效历史 |
| Summarize messages | 把早期消息压缩成 summary，再删除原始消息 | 长对话、早期信息仍有价值 |
| Manage checkpoints | 查看和管理 checkpointer 保存的历史 | 调试、合规、清理数据 |
| Custom strategies | 自定义过滤、分类、保留策略 | 复杂业务对话 |

这些策略的共同目标是：让 agent 保持足够上下文，同时不把全部历史原样塞进模型。

## 16.13 Trim Messages：调用模型前裁剪输入

Trim messages 的思路是在调用 LLM 前裁剪 message list。例如使用 LangChain 的 `trim_messages`：

```python
from langchain_core.messages.utils import (
    trim_messages,
    count_tokens_approximately,
)

def call_model(state: MessagesState):
    messages = trim_messages(
        state["messages"],
        strategy="last",
        token_counter=count_tokens_approximately,
        max_tokens=128,
        start_on="human",
        end_on=("human", "tool"),
    )
    response = model.invoke(messages)
    return {"messages": [response]}
```

这里的 `strategy="last"` 表示保留最近消息。`start_on` 和 `end_on` 用于保证裁剪后的消息序列仍符合模型 provider 的格式要求。

Trim 的特点是：它影响传给模型的输入，但不一定删除 checkpointer 中保存的完整 state。它适合作为“调用前输入过滤”。

## 16.14 Delete Messages：从 State 中永久删除

Delete messages 是更强的操作：它会从 graph state 中删除消息。

LangGraph 使用 `RemoveMessage` 表示删除操作。要让它工作，messages state key 需要使用支持 message 合并与删除的 reducer，例如 `MessagesState` 或 `add_messages`。

删除部分消息：

```python
from langchain.messages import RemoveMessage

def delete_messages(state):
    messages = state["messages"]
    if len(messages) > 2:
        return {"messages": [RemoveMessage(id=m.id) for m in messages[:2]]}
```

删除全部消息：

```python
from langgraph.graph.message import REMOVE_ALL_MESSAGES

def delete_messages(state):
    return {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)]}
```

删除消息时必须保持 message history 有效。例如一些 provider 要求消息以 `user` message 开头，或者要求带 tool calls 的 assistant message 后面必须跟对应的 tool result。随意删除可能让下一次模型调用失败。

## 16.15 Summarize Messages：把历史压缩成摘要

Trim 和 delete 的风险是丢信息。如果早期对话仍有价值，但原始消息太长，就可以把历史总结成 summary。

一种手写方式是扩展 `MessagesState`：

```python
from langgraph.graph import MessagesState

class State(MessagesState):
    summary: str
```

然后在 `summarize_conversation` 节点中：

1. 读取已有 summary。
2. 把新消息和旧 summary 一起交给模型。
3. 生成新的 summary。
4. 删除早期原始 messages，只保留最近几条。

文档还展示了基于 `langmem.short_term.SummarizationNode` 的方式。它把 summarization 封装为一个节点，并使用 private input state 隔离传给 `call_model` 的 summarized messages。

工程上，summary 不是“越短越好”。好的 summary 应保留：

- 用户身份和长期目标。
- 当前任务约束。
- 已经做出的决策。
- 未完成事项。
- 对后续回答有影响的偏好。

## 16.16 Checkpoint 管理：查看 Thread State

Memory 不只是写入，还要能观察和清理。官方文档展示了几类 checkpoint 管理操作。

查看当前 thread state：

```python
config = {
    "configurable": {
        "thread_id": "1",
        # "checkpoint_id": "..."
    }
}

graph.get_state(config)
```

如果不提供 `checkpoint_id`，通常返回最新 checkpoint；如果提供具体 `checkpoint_id`，可以查看特定历史点。

也可以直接通过 checkpointer API 查看底层 tuple：

```python
checkpointer.get_tuple(config)
```

`graph.get_state` 更接近应用开发者视角，返回 `StateSnapshot`；`checkpointer.get_tuple` 更接近持久化层视角，返回 checkpoint 数据、metadata、pending writes 等底层结构。

## 16.17 查看 Thread History

要查看一个 thread 的历史，可以使用：

```python
list(graph.get_state_history(config))
```

或底层 checkpointer：

```python
list(checkpointer.list(config))
```

这些历史记录包括：

| 字段 | 作用 |
| --- | --- |
| `values` | 当时的 graph state。 |
| `next` | 从该 checkpoint 继续时下一步节点。 |
| `config` | 包含 `thread_id`、`checkpoint_id` 等配置。 |
| `metadata` | 写入来源、step、父 checkpoint 等信息。 |
| `tasks` | 待执行或已记录的任务信息。 |
| `interrupts` | 该 checkpoint 相关的 interrupt 信息。 |

这和上一章 Time Travel 直接相关：history 不只是可观察，它也是 replay 和 fork 的入口。

## 16.18 删除 Thread 的所有 Checkpoints

如果需要清理某个 thread 的短期记忆，可以删除该 thread 的所有 checkpoints：

```python
thread_id = "1"
checkpointer.delete_thread(thread_id)
```

这会清理 checkpointer 中保存的 thread-level state。它不等于删除 long-term store 中的 user memory。

因此，删除数据时要分清：

| 删除对象 | 影响 |
| --- | --- |
| Checkpoints / thread | 删除某条对话轨迹的短期状态。 |
| Store namespace | 删除某个用户或应用的长期记忆。 |

在涉及隐私、合规或用户删除请求时，这个边界很关键。只删除 thread 不一定删除用户长期资料；只删除长期记忆也不一定删除历史对话 checkpoint。

## 16.19 Database Management：迁移与初始化

无论是 checkpointer 还是 store，只要使用数据库后端，通常都需要创建表、索引或其他 schema。官方文档说明，很多数据库实现会提供 `setup()` 方法执行所需迁移。

例如：

```python
store.setup()
checkpointer.setup()
```

但在生产系统中，不建议把迁移完全隐藏在业务请求路径里。更稳妥的方式是：

- 在部署流程中显式执行数据库迁移。
- 启动服务前确认 schema 版本。
- 避免多个服务实例同时执行 setup。
- 区分开发环境自动 setup 和生产环境受控 migration。
- 查阅具体 `BaseCheckpointSaver` 或 `BaseStore` 实现的文档，确认准确方法名和行为。

Memory 系统一旦进入生产，就不只是应用状态问题，也涉及数据生命周期、迁移、备份、权限和删除策略。

## 16.20 Memory 设计的工程判断

LangGraph 给了 short-term memory、long-term memory、semantic search、trim、delete、summarize 等工具，但真正困难的是选择边界。

可以用下面的判断表：

| 信息类型 | 推荐位置 | 原因 |
| --- | --- | --- |
| 当前对话消息 | Short-term memory | 只属于一个 thread。 |
| 当前任务中间状态 | Short-term memory | 和执行轨迹绑定，便于恢复和 time travel。 |
| 用户明确偏好 | Long-term memory | 应跨 thread 复用。 |
| 用户隐私敏感信息 | 谨慎进入 long-term store | 需要权限、删除和审计策略。 |
| 工具调用原始日志 | 通常不要直接作为 memory | 更适合 observability 或 audit log。 |
| 长对话早期内容 | Summary 或 selective memory | 原文太长，直接保留成本高。 |
| 可检索知识片段 | Long-term store + semantic search | 适合按当前输入召回。 |

一个可靠的 Agent memory 系统，通常不会把所有信息都塞进一个 messages list。它会把“对话轨迹”“用户资料”“长期知识”“审计日志”分开建模。

## 16.21 本章在整组资料中的位置

Memory 是 LangGraph 能力体系中的连接层。

- 它依赖 Persistence 和 Checkpointers 保存 thread-level state。
- 它依赖 Store 保存跨会话信息。
- 它和 Time Travel 共享 checkpoint history 的观察与回放能力。
- 它和 Streaming 共同支持多轮交互体验。
- 它和 Subgraphs 共同决定复杂 Agent 中状态如何跨模块传播。

学完本章后，读者应该能明确区分三个概念：

| 概念 | 不是同一个东西 |
| --- | --- |
| `messages` | 当前 thread 的对话状态，不等于长期记忆库。 |
| `checkpointer` | 保存执行状态，不等于用户资料数据库。 |
| `store` | 保存长期记忆，不等于完整执行历史。 |

这个区分会直接影响系统是否可维护、是否能扩展、是否满足隐私与合规要求。

## 本章小结

LangGraph 的 Memory 不是一个单点 API，而是一组围绕 state、checkpoint 和 store 构成的工程机制。Short-term memory 通过 checkpointer 和 `thread_id` 保存多轮对话状态；long-term memory 通过 store 和 namespace 保存跨会话的用户或应用信息；semantic search 让长期记忆可以按语义召回；trim、delete 和 summarize messages 则解决长对话超过 context window 的问题。

在生产环境中，memory 设计要特别注意边界：`thread_id` 管对话轨迹，`user_id` 或 namespace 管长期身份；checkpointer 管执行状态，store 管长期记忆；删除 thread 不等于删除用户长期资料。只有把这些边界建清楚，Agent 才能既“记得住”，又不会把状态、隐私和业务数据混成难以维护的一团。

## 参考资料

- LangChain Docs: [Memory](https://docs.langchain.com/oss/python/langgraph/add-memory)
- LangChain Docs: [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- LangChain Docs: [Checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers)
- LangChain Docs: [Stores](https://docs.langchain.com/oss/python/langgraph/stores)
- LangChain Docs: [Use time-travel](https://docs.langchain.com/oss/python/langgraph/use-time-travel)
- LangChain Docs: [Subgraphs](https://docs.langchain.com/oss/python/langgraph/subgraphs)
