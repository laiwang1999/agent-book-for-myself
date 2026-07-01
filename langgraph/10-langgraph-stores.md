# 第 10 章 Stores：跨 Thread 的长期记忆与应用级数据

## 导读

这一章对应 LangGraph 官方文档中的 Stores 页面。前两章分别讲了 persistence 的整体边界和 checkpointer 的底层机制：checkpointer 负责保存某个 thread 的 graph state，让 Agent 能恢复、重放、暂停和继续。本章聚焦另一类持久化能力：store。

Store 用来保存跨 thread 的长期记忆和应用级 key-value 数据。它不保存某次 graph 执行的完整 state，而是保存用户偏好、长期事实、累积知识、共享上下文等可以被多个 thread 复用的信息。理解 store 的关键，是把它和 checkpointer 严格区分开：checkpointer 是执行状态账本，store 是长期记忆仓库。

## 10.1 本章要解决的问题

当 Agent 从单次对话变成长期助手时，仅靠 thread 内 state 不够。用户可能在一个 thread 中告诉系统“我喜欢披萨”，然后在另一个 thread 中问“你还记得我的饮食偏好吗”。这类信息不能只保存在某个 thread 的 checkpoint 里，而应该进入跨 thread 的 store。

本章要解决的问题包括：

| 问题 | Store 的回答 |
| --- | --- |
| 如何跨 thread 保存用户记忆 | 使用 namespace + key + value 存储结构。 |
| 如何读取某个用户的记忆 | 使用 `search` 或 `get` 在 namespace 下查找。 |
| 如何枚举某个 namespace 下的全部数据 | 使用不带 query/filter 的 `search`，或使用 pagination。 |
| 如何按语义检索记忆 | 为 store 配置 embedding index，并用 natural language query 搜索。 |
| 如何在 LangGraph node 中使用 store | 通过 `Runtime` 自动注入的 `runtime.store` 访问。 |
| 如何自定义 store 后端 | 实现 `BaseStore` 的 async 方法和可选 sync 方法。 |

## 10.2 Store 与 Checkpointer 的分工

Store 和 checkpointer 都属于 LangGraph persistence 体系，但它们的职责完全不同。

| 维度 | Checkpointer | Store |
| --- | --- | --- |
| 保存对象 | Graph state snapshots | 任意应用级 key-value 数据 |
| 作用范围 | 单个 thread | 跨 threads |
| 主要用途 | 恢复执行、time travel、human-in-the-loop、fault tolerance | 长期记忆、用户偏好、事实、共享知识 |
| 典型访问方式 | 通过 `thread_id` 获取 state/history | 通过 namespace、key、search 访问 item |
| 数据形态 | StateSnapshot / checkpoint writes | Plain Python dict |

一个简单判断规则是：

```text
如果数据用于恢复当前流程，用 checkpointer。
如果数据要被未来其他 thread 使用，用 store。
```

例如，某个客服工单的当前草稿、审核状态和下一步节点属于 checkpointer；用户偏好、组织信息和长期事实属于 store。

## 10.3 Store 的基本模型：Namespace、Key、Value

Store 的基本数据模型是 namespace + key + value。

官方示例使用如下 namespace：

```python
user_id = "1"
namespace_for_memory = (user_id, "memories")
```

namespace 是一个字符串 tuple，可以有任意长度，不一定必须以用户为中心。它可以表示：

- `("user-1", "memories")`
- `("org-7", "policies")`
- `("project-3", "facts")`
- `("team-a", "shared", "preferences")`

在 namespace 下，每条 memory 有一个唯一 key，通常可以使用 UUID。Value 是一个 Python dict，例如：

```python
{
  "food_preference": "I like pizza"
}
```

保存时使用：

```python
store.put(namespace_for_memory, memory_id, memory)
```

读取时可以使用：

```python
memories = store.search(namespace_for_memory)
```

这套模型很简单，但足够灵活。开发者可以按用户、组织、项目、租户、知识类型等维度设计 namespace。

## 10.4 Item 的返回结构

Store 返回的每个 memory item 都有固定结构。官方文档示例中，转换为 dict 后包含：

| 字段 | 含义 |
| --- | --- |
| `value` | 这条 memory 的实际内容，是一个 dict。 |
| `key` | 这条 memory 在当前 namespace 下的唯一 key。 |
| `namespace` | memory 所属 namespace。转换为 JSON 时 tuple 可能显示为 list。 |
| `created_at` | 创建时间。 |
| `updated_at` | 更新时间。 |

这说明 store item 不只是 value，还包含定位和时间元数据。实际应用中，`created_at` 和 `updated_at` 很有价值：

- 可以按更新时间排序。
- 可以清理旧记忆。
- 可以判断某条记忆是否过期。
- 可以调试某条偏好何时写入。

## 10.5 列出 Namespace 下的数据

调用 `store.search(namespace_prefix, limit=...)` 时，如果不传 query 和 filter，它会返回 namespace prefix 下的 items。

这里有三个容易踩坑的行为。

首先，`namespace_prefix` 是前缀匹配，不是精确匹配。传入 `("alice",)` 时，可能返回：

- `("alice", "memories")`
- `("alice", "preferences")`
- `("alice", "projects")`

如果只想读取某一个具体 namespace，应该传完整 namespace，或者在客户端按 `item.namespace` 再过滤。

其次，结果超过 `limit` 会被截断，而且没有溢出信号。数据量大时应该使用 `offset` 分页。

最后，不同后端的默认排序不一定一样。文档说明 `PostgresStore` 和 `AsyncPostgresStore` 默认按 `updated_at` 降序返回，而 `InMemoryStore` 按插入顺序返回。不要把某个后端的默认顺序当成通用规则；如果顺序重要，应在客户端显式排序。

## 10.6 Namespace 发现与分页

当需要遍历大量数据时，可以使用分页：

```python
page_size = 50
offset = 0

while True:
    page = store.search(("alice", "memories"), limit=page_size, offset=offset)
    if not page:
        break
    offset += page_size
```

如果想发现有哪些 namespace，可以使用：

```python
store.list_namespaces(prefix=("alice",), max_depth=2)
```

这对多租户系统、用户记忆管理、后台清理任务都很重要。比如系统需要扫描所有用户的 memories，或按组织批量迁移 store 数据，就需要能够列出 namespace。

## 10.7 Semantic Search：按语义检索长期记忆

Store 不只支持简单查找，也支持 semantic search。要启用语义搜索，需要为 store 配置 embedding model、向量维度和需要嵌入的字段。

官方示例使用：

```python
store = InMemoryStore(
    index={
        "embed": init_embeddings("openai:text-embedding-3-small"),
        "dims": 1536,
        "fields": ["food_preference", "$"]
    }
)
```

这里的 `fields` 决定哪些字段会被嵌入。`"$"` 可以理解为对整个 value 进行索引，具体字段名则表示只嵌入某些字段。

搜索时可以用自然语言 query：

```python
memories = store.search(
    namespace_for_memory,
    query="What does the user like to eat?",
    limit=3
)
```

这让 memory 从“按 key 查找”升级为“按意义召回”。在真实 Agent 中，用户不会总是问“food_preference 是什么”，而是可能问“晚餐推荐吃什么”。Semantic search 能把这些自然语言问题映射到相关记忆。

## 10.8 控制哪些内容进入索引

写入 memory 时，也可以单独控制某条数据是否进入索引，或哪些字段进入索引。

例如只嵌入 `food_preference`：

```python
store.put(
    namespace_for_memory,
    str(uuid.uuid4()),
    {
        "food_preference": "I love Italian cuisine",
        "context": "Discussing dinner plans"
    },
    index=["food_preference"]
)
```

也可以完全不索引某条数据：

```python
store.put(
    namespace_for_memory,
    str(uuid.uuid4()),
    {"system_info": "Last updated: 2024-01-01"},
    index=False
)
```

这很重要，因为并不是所有 store 数据都应该进入语义搜索。比如系统更新时间、内部状态、权限配置、敏感字段，可能需要能按 key 读取，但不应该参与 embedding 和语义召回。

## 10.9 在 LangGraph 中使用 Store

Store 可以和 checkpointer 一起编译进 graph：

```python
graph = builder.compile(checkpointer=checkpointer, store=store)
```

运行 graph 时，仍然需要 `thread_id` 来启用 thread：

```python
config = {"configurable": {"thread_id": "1"}}
```

同时，可以通过 context 传入用户 ID：

```python
context=Context(user_id="1")
```

这展示了一个典型模式：

- `thread_id` 标识当前对话或执行轨迹，用于 checkpointer。
- `user_id` 标识长期记忆所属用户，用于 store namespace。

这两个 ID 不应该混淆。一个用户可以有多个 thread，但多个 thread 可以共享同一个 user namespace 下的 memories。

## 10.10 Runtime：在 Node 中访问 Store

在 LangGraph node 中，可以通过 `Runtime` 对象访问 store 和 context。只要在 node 函数签名中加入 `runtime: Runtime[Context]`，LangGraph 会自动注入它。

写入 memory 的典型流程是：

1. 从 `runtime.context.user_id` 获取用户 ID。
2. 构造 namespace，例如 `(user_id, "memories")`。
3. 分析当前对话，生成 memory。
4. 用 `runtime.store.aput(...)` 写入。

读取 memory 的典型流程是：

1. 从 state 中取最近用户消息。
2. 用最近消息作为 semantic query。
3. 调用 `runtime.store.asearch(namespace, query=..., limit=...)`。
4. 把召回的 memory 注入模型上下文。

这个模式说明 store 不只是外部数据库；它可以成为 Agent node 的运行时上下文来源。

## 10.11 跨 Thread 使用同一份记忆

官方文档展示了一个关键行为：如果创建新的 thread，但使用相同 `user_id`，仍然可以访问同一份 memories。

这正是 store 的核心价值。它让 memory 脱离某一次对话，变成用户或应用层的长期知识。

可以这样理解：

```text
thread_id = "1"  -> 当前对话 A 的 checkpoint
thread_id = "2"  -> 当前对话 B 的 checkpoint
user_id = "1"    -> 两个对话共享的长期 memory namespace
```

这也是为什么不要把长期用户资料塞进某个 thread 的 checkpoint。Checkpoint 跟 thread 绑定，而 store 可以跨 thread 复用。

## 10.12 Agent Server 与 Store 配置

官方文档说明，在本地 LangSmith Studio 或 hosted 环境中使用 LangGraph 时，base store 默认可用，不需要在 graph 编译时手动指定。

如果要启用 semantic search，则需要在 `langgraph.json` 中配置 store indexing，例如：

```json
{
  "store": {
    "index": {
      "embed": "openai:text-embeddings-3-small",
      "dims": 1536,
      "fields": ["$"]
    }
  }
}
```

这点和 checkpointer 类似：直接 Python 对象运行时，你可能需要手动传入 store；使用 Agent Server 时，基础存储由平台管理，但语义索引等能力仍然需要配置。

## 10.13 生产后端选择

文档明确说明：`InMemoryStore` 适合开发和测试，生产应使用持久化 store，例如：

- `PostgresStore`
- `MongoDBStore`
- `RedisStore`

这和 checkpointer 的选型原则一致：in-memory 实现适合示例和本地实验，但进程重启后数据会丢失，不适合作为生产长期记忆。

选择生产 store 时，需要考虑：

- 是否需要事务。
- 是否需要语义搜索。
- 是否需要 TTL 或过期策略。
- 是否需要多租户隔离。
- 是否需要高频读写。
- 是否需要后台批量扫描 namespace。

长期记忆一旦进入生产，就不只是技术组件，还会涉及隐私、数据保留、用户删除权、审计和安全边界。

## 10.14 自定义 Store 的基础契约

如果内置 store 后端不满足需求，可以实现自定义 store。官方文档要求继承 `BaseStore`，并实现五个 async 方法：

| 方法 | 作用 |
| --- | --- |
| `aput(namespace, key, value, index=None)` | 存储或覆盖一条 item。 |
| `aget(namespace, key)` | 按 key 获取一条 item，不存在时返回 `None`。 |
| `adelete(namespace, key)` | 删除一条 item。 |
| `asearch(namespace_prefix, query=None, filter=None, limit=10, offset=0)` | 在 namespace prefix 下搜索，可选语义 query。 |
| `alist_namespaces(prefix=None, suffix=None, max_depth=None, limit=100, offset=0)` | 列出匹配的 namespaces。 |

Sync 版本不是强制，但官方建议实现，以兼容同步 graph 执行。

这个契约和 checkpointer 不同。Store 不需要保存 checkpoint graph state，也不需要处理 super-step、writes 或 parent checkpoint。它只需要可靠地保存和检索应用级 item。

## 10.15 Namespace 设计原则

Namespace 是 store 设计中最重要的建模选择。官方文档要求 store 支持 prefix matching 和 exact key lookup。

一个合理 namespace 需要满足：

- 能表达数据所属范围，例如 user、org、project、tenant。
- 能表达数据类型，例如 memories、preferences、facts、policies。
- 不把敏感信息直接放入 namespace。
- 支持按前缀扫描。
- 不过度嵌套，避免查询复杂。

例如：

```text
("user-123", "memories")
("user-123", "preferences")
("org-456", "policies")
("project-789", "facts")
```

对于 SQL 后端，官方示例使用 `namespace TEXT[]`、`key TEXT`、`value JSONB`，并以 `(namespace, key)` 作为主键，同时为 namespace 建立 GIN 索引。这说明 namespace 不是纯业务命名，它会影响存储查询性能。

## 10.16 Serialization：只保存 JSON 可序列化数据

官方文档强调，store values 是普通 Python dict，不需要特殊 serializer。可以使用 `json.dumps` / `json.loads`，或数据库的 JSONB 列。

因此，不应该在 store 中保存不可 JSON 序列化的原始 Python 对象。比如数据库连接、模型对象、DataFrame 实例、文件句柄、回调函数，都不适合作为 store value。

建议保存：

- 字符串、数字、布尔值。
- list、dict 等结构化 JSON。
- 明确 schema 的长期事实。
- 可重建大型对象的引用 ID，而不是对象本身。

这能让 store 数据更容易迁移、索引、备份、搜索和审计。

## 10.17 Semantic Search 后端要求

如果自定义 store 支持 vector search，需要实现 `asearch` 的 query 参数：

- 当 `query` 不为空时，对 query 做 embedding。
- 按 cosine similarity 或后端支持的相似度度量排序。
- 返回的 item 中应包含 score 字段。

如果后端不支持 vector search，遇到 query 参数时应该抛出 `NotImplementedError`，而不是静默降级为普通搜索。静默降级会让上层 Agent 以为自己在做语义召回，实际只是列出 namespace 下的数据，可能导致错误上下文进入模型。

## 10.18 测试自定义 Store

官方文档说明，目前没有专门的 custom store conformance suite，建议以 `InMemoryStore` 作为参考实现来测试。

最基本的测试包括：

- `put` 后能 `get`。
- `delete` 后 `get` 返回 `None`。
- `search` 支持 prefix matching。
- `list_namespaces` 返回预期 namespace。
- pagination 的 `limit` 和 `offset` 正常。
- 如果支持 semantic search，query 返回相关结果和 score。
- 如果不支持 semantic search，query 抛出 `NotImplementedError`。

自定义 store 的风险不在于代码能不能存一条数据，而在于它是否严格符合 namespace、search、pagination 和 async/sync 语义。否则 graph 在本地运行正常，部署到生产后可能出现难以定位的记忆丢失或召回错误。

## 10.19 本章在整组资料中的位置

Persistence 章节先建立了 checkpointer 与 store 的边界；Checkpointers 章节深入 thread-scoped state 的保存机制；本章则完整展开 cross-thread memory 的使用方式。

后续学习 memory 章节时，store 会再次出现。Memory 不只是“把聊天历史塞进 prompt”，而是包括如何提取、保存、检索和使用长期记忆。Store 提供的 namespace、semantic search、Runtime 注入和跨 thread 访问，就是长期 memory 的基础设施。

## 本章小结

Store 是 LangGraph 中用于跨 thread 保存长期记忆和应用级数据的机制。它使用 namespace + key + value 模型，支持基础搜索、namespace 枚举、pagination 和 semantic search。与 checkpointer 不同，store 不保存 graph state snapshots，而保存用户偏好、长期事实、共享知识等可以跨 thread 复用的数据。

工程上，使用 store 的关键是设计好 namespace，区分 `thread_id` 和 `user_id`，只保存 JSON 可序列化数据，按需配置 semantic index，并在生产中使用持久化后端而不是 `InMemoryStore`。这样，Agent 才能真正拥有跨对话延续的长期记忆。

## 参考资料

- LangChain Docs: [Stores](https://docs.langchain.com/oss/python/langgraph/stores)
- LangChain Docs: [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- LangChain Docs: [Checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers)
- LangChain Docs: [Memory](https://docs.langchain.com/oss/python/langgraph/memory)
- LangGraph Reference: [BaseStore](https://reference.langchain.com/python/langgraph/store/#langgraph.store.base.BaseStore)
