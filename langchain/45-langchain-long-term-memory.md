# 第 45 章 Long-term Memory：跨会话保存和召回用户信息

## 导读

这一章对应 LangChain 官方文档中的 Long-term memory 页面。前面已经讲过 Short-term memory，它关注的是单个 thread 内的对话状态；上一章讲 Retrieval，它关注的是从外部知识库取回相关内容。Long-term memory 位于两者之间：它让 Agent 能在不同 conversations 和 sessions 之间保存并召回信息。

LangChain 的长期记忆建立在 LangGraph stores 之上。Store 会把数据保存为 JSON documents，并用 namespace 和 key 组织。Agent 创建时传入 store，工具执行时可以通过 `runtime.store` 读取或写入长期记忆。这样，一个用户在今天对 Agent 说“我喜欢简短直接的回答”，明天开启新对话时，Agent 仍然可以在工具中读到这个偏好。

本章重点不是泛泛讨论“记忆很重要”，而是讲清楚 LangChain 中长期记忆的工程边界：它与 short-term memory、retrieval、state 的区别是什么，数据如何存储，工具如何读写，生产环境为什么不应使用 `InMemoryStore`，以及 namespace/key 如何影响隔离和可检索性。

## 45.1 本章要解决的问题

没有长期记忆的 Agent，每次新会话都像第一次见到用户。它可以在当前 thread 里记住上下文，但 thread 结束后，偏好、身份信息、历史选择和个性化规则就消失了。

这会影响很多场景：

- 用户偏好：回答长度、语言、格式、常用工具。
- 用户资料：姓名、组织、角色、默认地区。
- 应用状态：用户常用项目、最近工作空间、业务配置。
- 个性化规则：某个用户不想看到某类解释，或总想要代码示例。
- 跨会话连续任务：上次保存的目标、计划或长期项目背景。

长期记忆要解决的是跨 thread、跨 session 的持久化问题。它不等同于聊天历史，也不等同于知识库检索。它更像一个按用户、组织或应用上下文组织的可读写存储层。

## 45.2 Long-term memory 与 Short-term memory 的区别

官方文档直接区分了长期记忆和短期记忆：short-term memory scoped to a single thread，long-term memory persists across threads。

可以整理成下面的对比：

| 对比项 | Short-term memory | Long-term memory |
| --- | --- | --- |
| 生命周期 | 单个 thread 内 | 跨 conversations 和 sessions |
| 常见内容 | 当前对话消息、临时状态、执行过程 | 用户偏好、长期资料、可复用事实 |
| 存储基础 | Checkpointer / graph state | LangGraph store |
| 访问方式 | Agent state、messages | `runtime.store`、store API |
| 典型用途 | 让当前对话连续 | 让未来对话记得重要信息 |

这个区别很重要。不要把所有聊天历史都塞进长期记忆。长期记忆应保存“未来仍然有价值”的信息，而不是当前对话的所有中间过程。

## 45.3 Long-term memory 与 Retrieval 的区别

Long-term memory 和 Retrieval 都可以在运行时提供外部上下文，但它们解决的问题不同。

| 对比项 | Long-term memory | Retrieval |
| --- | --- | --- |
| 主要对象 | 用户、组织、应用上下文相关记忆 | 文档、知识库、外部资料 |
| 数据规模 | 通常较小、结构化、个性化 | 可以很大、非结构化、领域知识 |
| 写入来源 | Agent 工具、用户交互、业务事件 | 文档 ingestion、数据库、搜索系统 |
| 查询方式 | namespace/key 精确读取或搜索 | retriever、向量搜索、全文搜索 |
| 典型问题 | “这个用户偏好什么？” | “文档里怎么说？” |

例如，“用户喜欢短回答”适合放进 long-term memory；“LangChain 如何配置 PostgresStore”适合放进知识库或文档检索。两者可以组合：Agent 先读取用户偏好，再从知识库检索资料，最后按用户偏好组织回答。

## 45.4 Store：长期记忆的底层结构

LangGraph store 把长期记忆保存为 JSON documents。每条数据由两个定位维度组织：namespace 和 key。

| 概念 | 类比 | 作用 |
| --- | --- | --- |
| namespace | 文件夹路径 | 对记忆分组，例如按用户、组织、应用场景 |
| key | 文件名 | 在 namespace 中定位具体一条记忆 |
| value | JSON 文档内容 | 真正保存的数据 |

官方文档示例中，namespace 可以是 `(user_id, application_context)`，key 可以是 `"a-memory"`。这允许同一个用户在不同应用场景下有不同记忆。

例如：

```python
namespace = ("user_123", "chitchat")
key = "preferences"
value = {
    "rules": [
        "User likes short, direct language",
        "User only speaks English & python",
    ]
}
```

这种结构支持层级组织，也支持在 namespace 内或跨 namespace 做搜索。设计 namespace 时，应该把隔离边界想清楚：一个用户不应该读到另一个用户的记忆；一个组织的私有记忆不应该泄漏到另一个组织。

## 45.5 InMemoryStore 与 PostgresStore

LangChain 文档给出两种常见 store：`InMemoryStore` 和 `PostgresStore`。

| Store | 适合场景 | 注意事项 |
| --- | --- | --- |
| `InMemoryStore` | 本地开发、测试、示例 | 数据保存在内存中，进程重启即丢失 |
| `PostgresStore` | 生产环境、持久化记忆 | 需要安装 `langgraph-checkpoint-postgres` 并调用 `store.setup()` |

创建 Agent 时，把 store 传给 `create_agent`：

```python
from langchain.agents import create_agent
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()

agent = create_agent(
    "claude-sonnet-4-6",
    tools=[],
    store=store,
)
```

生产环境不要依赖 `InMemoryStore`。它适合验证 API 和本地 demo，但不具备持久性、共享性和可靠恢复能力。生产应使用数据库支持的 store，例如 Postgres。

Postgres 初始化时通常需要：

```python
from langgraph.store.postgres import PostgresStore

DB_URI = "postgresql://postgres:postgres@localhost:5432/postgres?sslmode=disable"

with PostgresStore.from_conn_string(DB_URI) as store:
    store.setup()
    agent = create_agent(
        "claude-sonnet-4-6",
        tools=[],
        store=store,
    )
```

`store.setup()` 用于准备数据库结构。这个步骤在生产部署中应被纳入迁移或初始化流程，而不是每次业务请求随意执行。

## 45.6 Memory storage：put、get 与 search

Store 提供几个核心操作。

| 操作 | 作用 |
| --- | --- |
| `put(namespace, key, value)` | 写入或更新一条 JSON 记忆 |
| `get(namespace, key)` | 按 namespace 和 key 精确读取 |
| `search(namespace, filter=..., query=...)` | 在 namespace 内搜索记忆 |

官方示例中，先把偏好写入 store：

```python
store.put(
    namespace,
    "a-memory",
    {
        "rules": [
            "User likes short, direct language",
            "User only speaks English & python",
        ],
        "my-key": "my-value",
    },
)
```

然后可以精确读取：

```python
item = store.get(namespace, "a-memory")
```

也可以搜索：

```python
items = store.search(
    namespace,
    filter={"my-key": "my-value"},
    query="language preferences",
)
```

如果要使用向量相似度搜索，需要配置 index，例如给 `InMemoryStore` 或 `PostgresStore` 传入 `IndexConfig(embed=..., dims=...)`。这说明 store 不只是 key-value 存储，也可以支持基于 embedding 的记忆搜索。

## 45.7 Namespace 设计：长期记忆的权限边界

Namespace 不是随便起的字符串，它是长期记忆的组织和权限边界。

常见 namespace 设计：

| Namespace 示例 | 适合内容 |
| --- | --- |
| `("users", user_id)` | 某个用户的长期偏好 |
| `(org_id, "shared")` | 组织级共享规则 |
| `(user_id, "chitchat")` | 用户在闲聊场景下的偏好 |
| `(user_id, "coding")` | 用户在编码任务中的偏好 |
| `(tenant_id, app_id, user_id)` | 多租户应用中的用户记忆 |

设计时要回答三个问题：

1. 谁可以读这条记忆？
2. 这条记忆适用于哪个应用场景？
3. 它是否应该跨用户、跨组织或跨工作区共享？

如果 namespace 太粗，例如所有用户都写入 `("users",)` 并用 user ID 当 key，精确读取没问题，但搜索时要非常谨慎，避免跨用户搜索泄漏。对于多租户系统，最好把租户和用户维度放进 namespace，形成天然隔离。

## 45.8 在工具中读取长期记忆

工具可以通过 `ToolRuntime` 访问 store。官方示例中，先定义一个运行时 context，包含 `user_id`：

```python
from dataclasses import dataclass

@dataclass
class Context:
    user_id: str
```

然后在 tool 中读取：

```python
from langchain.tools import ToolRuntime, tool

@tool
def get_user_info(runtime: ToolRuntime[Context]) -> str:
    """Look up user info."""
    assert runtime.store is not None
    user_id = runtime.context.user_id
    user_info = runtime.store.get(("users",), user_id)
    return str(user_info.value) if user_info else "Unknown user"
```

这里有一个重要模式：`user_id` 不应该由模型随意提供，而应该通过 `context_schema` 从调用环境传入。也就是说，模型可以表达“我要查用户信息”，但具体查哪个用户，应由可信 runtime context 决定。

创建 Agent 时，要同时传入 `store` 和 `context_schema`：

```python
agent = create_agent(
    model="google_genai:gemini-3.5-flash",
    tools=[get_user_info],
    store=store,
    context_schema=Context,
)
```

运行时再传入 context：

```python
agent.invoke(
    {"messages": [{"role": "user", "content": "look up user information"}]},
    context=Context(user_id="user_123"),
)
```

这条路径把身份信息从 prompt 中移出来，放到 runtime 中，是更安全的设计。

## 45.9 在工具中写入长期记忆

工具也可以写入 store。官方示例定义了一个结构化 `UserInfo`，然后把用户信息写到对应 key。

```python
from typing_extensions import TypedDict

class UserInfo(TypedDict):
    name: str

@tool
def save_user_info(user_info: UserInfo, runtime: ToolRuntime[Context]) -> str:
    """Save user info."""
    assert runtime.store is not None
    store = runtime.store
    user_id = runtime.context.user_id
    store.put(("users",), user_id, dict(user_info))
    return "Successfully saved user info."
```

这里的 `TypedDict` 很重要。它约束模型调用工具时传入的数据结构，避免自由文本直接写入长期记忆。长期记忆越结构化，后续读取、更新、过滤和迁移就越容易。

写入长期记忆时，不应该把所有用户话语原样保存。应该提取稳定、有价值、可复用的信息。例如：

- “My name is John Smith” 可以写为 `{"name": "John Smith"}`。
- “以后回答短一点” 可以写为 `{"response_style": "short_direct"}`。
- “我在北京，默认用中文” 可以写为 `{"locale": "zh-CN", "city": "Beijing"}`。

长期记忆应是压缩后的事实或偏好，而不是原始聊天记录堆积。

## 45.10 Memory types：semantic、episodic、procedural

官方页面引用了 Memory conceptual guide，提到更深入的记忆类型，包括 semantic、episodic 和 procedural。虽然本页不展开，但在工程设计中很有用。

| 类型 | 含义 | 示例 |
| --- | --- | --- |
| Semantic memory | 稳定事实和偏好 | 用户姓名、语言偏好、常用项目 |
| Episodic memory | 过去事件或交互经历 | 上次用户选择了某个方案 |
| Procedural memory | 如何做事的规则 | 用户要求代码审查总按安全、性能、可维护性组织 |

不同记忆类型不一定放在同一个 namespace 或 key 中。Semantic memory 通常更适合结构化字段；episodic memory 可能需要时间戳和事件摘要；procedural memory 则更像规则列表。

如果不区分类型，长期记忆很容易变成杂乱 JSON。后续 Agent 读取时，不知道哪些是稳定事实，哪些只是一次性事件。

## 45.11 写入策略：不是所有信息都应该记住

长期记忆的难点不在能不能写，而在该不该写。错误记忆比没有记忆更危险，因为它会跨会话影响未来行为。

建议写入前考虑：

| 问题 | 判断 |
| --- | --- |
| 这条信息未来是否仍然有用？ | 一次性上下文不应写入 |
| 信息是否足够确定？ | 模糊推断不要当事实保存 |
| 是否需要用户同意？ | 敏感资料和偏好可能需要确认 |
| 是否会过期？ | 需要 TTL、更新时间或版本 |
| 是否可能被纠正？ | 需要支持覆盖和删除 |
| 是否属于正确用户/组织？ | namespace 必须准确 |

例如，用户说“今天我想要简短回答”不一定等于永久偏好；用户说“以后都用短回答”更适合写入长期记忆。Agent 应该区分临时要求和长期偏好。

## 45.12 长期记忆的安全与治理

长期记忆涉及用户数据，必须有明确安全边界。

关键治理点包括：

- 多租户隔离：namespace 中包含 tenant/user 维度。
- 权限控制：工具只能读写当前用户或授权范围内的记忆。
- 最小化存储：只保存必要信息，不保存无关聊天全文。
- 用户可见性：用户应能查看、修改或删除自己的长期记忆。
- 审计日志：记录谁在什么时候写入或修改记忆。
- 敏感信息策略：PII、密钥、健康、财务等信息要特别处理。
- 过期策略：不再可靠的信息应能失效。

Store API 提供了存储能力，但不会替你自动解决所有治理问题。生产系统需要在工具层、应用层和数据库层共同落实权限和审计。

## 45.13 与 Agent Runtime 的关系

长期记忆通常不是直接塞进模型上下文，而是通过工具读取。工具使用 `runtime.store` 和 `runtime.context`，把可信身份与存储访问结合起来。

这与前面 Runtime 章节形成闭环：

| Runtime 能力 | 在长期记忆中的作用 |
| --- | --- |
| `runtime.context` | 提供可信用户 ID、租户 ID、应用上下文 |
| `runtime.store` | 访问与 Agent 绑定的长期存储 |
| Tool schema | 约束模型可写入的数据结构 |
| Tool return | 把读取到的记忆以可控方式返回给模型 |

这样设计的好处是：模型不直接控制存储位置。它可以请求保存或读取信息，但真正的 namespace、key 和权限由工具代码决定。

## 45.14 实现检查表

设计 LangChain 长期记忆时，可以按下面顺序检查。

| 检查项 | 推荐判断 |
| --- | --- |
| 是否需要长期记忆 | 只有跨会话仍有价值的信息才保存 |
| 与短期记忆如何分工 | 当前对话状态放 thread，长期偏好放 store |
| Store 选型是什么 | 开发用 `InMemoryStore`，生产用 DB-backed store |
| Namespace 如何设计 | 包含 tenant/user/app/context 等隔离维度 |
| Key 如何设计 | 稳定、可覆盖、可迁移 |
| Value 是否结构化 | 使用 JSON 字段，不保存不必要原文 |
| 是否需要搜索 | 需要语义搜索时配置 `IndexConfig` 和 embedding |
| 谁能读写 | 通过 `runtime.context` 决定身份和权限 |
| 写入是否受约束 | 用 TypedDict/Pydantic schema 限制工具参数 |
| 是否可删除和纠正 | 用户应能修改错误记忆 |
| 是否有审计 | 高价值或敏感记忆应记录写入来源 |

长期记忆的目标不是让 Agent 记住一切，而是让它可靠地记住“未来仍然应该影响行为”的信息。少而准的记忆，比大量未经治理的聊天碎片更有价值。

## 本章小结

Long-term memory 让 LangChain Agent 能跨 conversations 和 sessions 保存并召回信息。它建立在 LangGraph stores 之上，用 namespace 和 key 组织 JSON documents。创建 Agent 时传入 store，工具执行时通过 `runtime.store` 读取和写入。

本章最重要的判断有三点。第一，长期记忆不同于 short-term memory：前者跨 thread 持久存在，后者只服务当前对话。第二，长期记忆也不同于 retrieval：前者通常保存用户或应用相关的个性化信息，后者面向大规模外部知识库。第三，长期记忆必须经过工程治理，包括 namespace 隔离、结构化写入、可信 runtime context、生产级 store、安全权限和删除纠错机制。

读完这一章后，读者应该能用 `InMemoryStore` 或 `PostgresStore` 为 Agent 添加长期记忆，也能判断哪些信息应该写入 store、如何组织 namespace/key，以及如何在工具中安全地读写用户记忆。

## 参考资料

- LangChain Docs: Long-term memory  
  https://docs.langchain.com/oss/python/langchain/long-term-memory
- LangChain Docs: Short-term memory  
  https://docs.langchain.com/oss/python/langchain/short-term-memory
- LangGraph Docs: Stores  
  https://docs.langchain.com/oss/python/langgraph/stores
- LangGraph Docs: Persistence  
  https://docs.langchain.com/oss/python/langgraph/persistence
- LangGraph Conceptual Guide: Memory  
  https://docs.langchain.com/oss/python/concepts/memory
