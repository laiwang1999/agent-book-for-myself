# 第 15 章 Memory：Deep Agent 的长期记忆与治理

## 导读

这一章对应 Deep Agents 官方文档中的 Memory 页面。前几章已经讨论了 context engineering、backends 和 permissions。本章聚焦一个更具体的问题：如何让 Deep Agent 跨 conversation 学习和积累，同时避免不同用户、不同组织、不同 Agent 之间的记忆污染？

Deep Agents 把 memory 做成 filesystem-backed memory。也就是说，Agent 通过文件读写来使用记忆；开发者通过 backend 决定这些文件存在哪里、谁可以访问、是否跨 thread 持久化、是否允许写入。短期记忆由 thread checkpoint 和 state 自动管理；本章讨论的是跨 conversation 持久存在的 long-term memory。

本章会把官方页面整理为一套长期记忆治理框架：先解释 memory 的工作方式，再比较 agent-scoped、user-scoped 和 organization-level memory，随后讲 episodic memory、background consolidation、只读与可写、并发写入和多 Agent 部署中的 namespace 设计。

## 15.1 本章要解决的问题

没有 memory 的 Agent，每个 conversation 都像第一次见用户。它无法记住偏好、项目背景、历史决策、常用工具和长期规则。但 memory 一旦引入，也会带来新的风险：

- 用户 A 的偏好是否会泄漏给用户 B？
- Agent 是否可以修改组织合规政策？
- 一个恶意用户能否通过 shared memory 注入长期指令？
- 多个 conversation 同时写同一份 memory 时如何处理冲突？
- 长期记忆应该在对话中立即写，还是后台整理？
- 过去完整对话如何检索，而不只是保存事实摘要？
- 多个 Agent 共用部署时，memory 是否需要按 assistant 隔离？

Memory 的工程问题从来不是“能不能存”，而是“存什么、存在哪里、谁能读、谁能写、何时更新、如何审计”。

## 15.2 Memory 如何工作

Deep Agents 的 memory 工作方式可以拆成三步。

第一步，指向 memory files。创建 Agent 时，通过 `memory=` 传入文件路径，例如 `/memories/AGENTS.md` 或 `/memories/preferences.md`。也可以通过 `skills=` 传入 procedural memory，也就是告诉 Agent 如何完成任务的可复用指令。

第二步，Agent 读取 memory。某些 memory 可以在启动时加载进 system prompt；某些能力，例如 skills，则采用 on-demand loading：启动时只读取 skill description，等任务匹配时才加载完整 `SKILL.md`。这种方式可以保持上下文精简。

第三步，Agent 可选地更新 memory。当 Agent 学到新信息时，可以使用内置 `edit_file` 工具更新 memory 文件。更新可以发生在对话进行中，也可以在后台 consolidation 中完成。写入后的内容会持久化，并在下一次 conversation 中可用。

这套机制的关键是 backend。路径只是虚拟文件系统中的路径，真正的存储与访问范围由 backend namespace 决定。

## 15.3 Short-term memory 与 long-term memory

官方文档明确区分 short-term memory 和 long-term memory。

| 类型 | 范围 | 机制 | 典型内容 |
| --- | --- | --- | --- |
| Short-term memory | 单个 thread | LangGraph state 和 checkpointer | conversation history、scratch files、当前任务中间状态 |
| Long-term memory | 跨 thread | StoreBackend、ContextHubBackend 或其他 backend | 用户偏好、Agent 经验、组织政策、长期知识 |

短期记忆让 Agent 在同一个 conversation 中延续上下文。它通常不需要开发者手动管理。长期记忆则让 Agent 在新的 conversation 中仍然记住信息，需要开发者明确配置路径、backend 和 namespace。

不要把两者混用。临时分析结果不应该写进长期 memory；长期规则也不应该只存在于某个 thread 的 scratch file 中。

## 15.4 Scoped memory：scope 决定谁共享记忆

Memory 最重要的设计维度是 scope。不同 scope 对应不同的 namespace。

| Scope | Namespace 示例 | 谁能看到 | 适合内容 |
| --- | --- | --- | --- |
| Agent-scoped | `(assistant_id,)` | 使用同一个 assistant 的所有用户 | Agent persona、共享经验、可进化 skills |
| User-scoped | `(user_id,)` | 单个用户 | 用户偏好、个人上下文、用户级 skills |
| Organization-level | `(org_id,)` | 组织内用户或 Agent | 合规规则、组织知识、品牌规范 |
| Agent + User | `(assistant_id, user_id)` | 某 Agent 下的某用户 | 多 Agent 部署中的用户记忆隔离 |

Scope 错误是 memory 系统中最严重的 bug 类型之一。一个 user-scoped memory 如果误做成 agent-scoped，用户偏好就可能跨用户泄漏。一个 organization policy 如果可写，就可能被 prompt injection 持久污染。

## 15.5 Agent-scoped memory：Agent 自己的持久身份

Agent-scoped memory 让同一个 Agent 在所有用户对话中共享同一份记忆。它适合构建 Agent 自己的长期身份，例如：

- 回答风格；
- 累积经验；
- 共享知识；
- 学到的工作方法；
- 可更新的 skills。

关键是 backend namespace。设置为 `(assistant_id,)` 时，同一 assistant 的所有 conversation 都读写同一份 memory：

```python
from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    memory=["/memories/AGENTS.md"],
    skills=["/skills/"],
    backend=CompositeBackend(
        default=StateBackend(),
        routes={
            "/memories/": StoreBackend(
                namespace=lambda rt: (rt.server_info.assistant_id,),
            ),
            "/skills/": StoreBackend(
                namespace=lambda rt: (rt.server_info.assistant_id,),
            ),
        },
    ),
)
```

`rt.server_info` 要求 `deepagents>=0.5.0`。旧版本可以从 config metadata 中读取 assistant ID。

Agent-scoped memory 的风险在于共享面大。所有用户都可能影响同一份记忆，因此应谨慎决定哪些路径可写。共享 rules、policies 和 skills 通常更适合应用代码写入，Agent 只读。

## 15.6 User-scoped memory：每个用户一份记忆

User-scoped memory 给每个用户独立 memory 文件。它适合保存：

- 用户偏好；
- 个人背景；
- 常用语言、框架、输出风格；
- 用户自己的长期任务上下文；
- 用户级 skills。

配置方式是把 namespace 设为 `(user_id,)`：

```python
from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    memory=["/memories/preferences.md"],
    skills=["/skills/"],
    backend=CompositeBackend(
        default=StateBackend(),
        routes={
            "/memories/": StoreBackend(
                namespace=lambda rt: (rt.server_info.user.identity,),
            ),
            "/skills/": StoreBackend(
                namespace=lambda rt: (rt.server_info.user.identity,),
            ),
        },
    ),
)
```

在 deployed 环境中，每个 authenticated request 都会解析到调用用户，因此 Alice 和 Bob 会看到各自的 preferences，不会互相泄漏。

对大多数面向终端用户的应用，user-scoped memory 应该是默认选择。只有当你非常明确需要共享时，才使用 agent-scoped 或 organization-level memory。

## 15.7 Organization-level memory：共享规则应默认只读

Organization-level memory 使用组织级 namespace，例如 `(org_id,)`，适合保存组织内所有用户和 Agent 都应遵守的信息：

- 合规政策；
- 品牌规范；
- 内部知识；
- 产品术语；
- 共享工作流；
- 安全边界。

示例：

```python
from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    memory=[
        "/memories/preferences.md",
        "/policies/compliance.md",
    ],
    backend=CompositeBackend(
        default=StateBackend(),
        routes={
            "/memories/": StoreBackend(
                namespace=lambda rt: (rt.server_info.user.identity,),
            ),
            "/policies/": StoreBackend(
                namespace=lambda rt: (rt.context.org_id,),
            ),
        },
    ),
)
```

组织级 memory 通常应该只读。原因很简单：只要一个用户能写入另一个用户或整个组织都会读取的 memory，就存在持久化 prompt injection 风险。组织策略、合规规则和共享知识最好由应用代码或后台管理系统写入，再通过 permissions 或 backend policy hooks 禁止 Agent 修改。

## 15.8 Memory 的信息类型：semantic、episodic、procedural

官方页面把 memory 的信息类型分成三类。

| 类型 | 含义 | Deep Agents 中的表现 |
| --- | --- | --- |
| Semantic memory | 事实、偏好、知识 | `AGENTS.md`、`preferences.md`、policy 文件 |
| Episodic memory | 过去经历、发生顺序和结果 | checkpointed thread history，可通过搜索工具检索 |
| Procedural memory | 如何执行任务的指令 | skills、工作流说明、工具使用方法 |

这三类不应混在同一个文件里。用户偏好适合 semantic memory；一次复杂 debug 的完整过程更像 episodic memory；“如何写周报”或“如何检索文档”则是 procedural memory，更适合作为 skill。

区分信息类型，有助于决定读取方式。Semantic memory 可以加载进 prompt；procedural memory 更适合按需加载；episodic memory 通常不应全部塞进 prompt，而应通过搜索工具检索相关 thread。

## 15.9 Episodic memory：让 Agent 搜索过去的对话

Episodic memory 保存过去经历：发生了什么、顺序如何、结果是什么。Deep Agents 已经通过 checkpointers 支持 conversation 持久化，每个 conversation 都是一个 checkpointed thread。

如果要让 Agent 检索过去对话，可以封装一个搜索工具：

```python
from langgraph_sdk import get_client
from langchain.tools import tool, ToolRuntime

client = get_client(url="<DEPLOYMENT_URL>")

@tool
async def search_past_conversations(query: str, runtime: ToolRuntime) -> str:
    """Search past conversations for relevant context."""
    user_id = runtime.server_info.user.identity
    threads = await client.threads.search(
        metadata={"user_id": user_id},
        limit=5,
    )

    results = []
    for thread in threads:
        history = await client.threads.get_history(thread_id=thread["thread_id"])
        results.append(history)
    return str(results)
```

这个工具的关键是：`user_id` 从 runtime context 或 server_info 中读取，而不是让模型作为参数传入。这样可以避免模型伪造 user ID 查询别人的历史。

Episodic memory 很适合复杂任务。例如 coding agent 可以搜索过去的 debug session，直接找到上次失败的根因和修复路径，而不是从头分析。

## 15.10 Background consolidation：把记忆整理放到对话之外

默认情况下，Agent 会在对话过程中写 memory，这被称为 hot path。优点是用户刚表达的偏好可以立即生效；缺点是增加对话延迟，并让主 Agent 同时承担完成任务和整理记忆两件事。

另一种方式是 background consolidation，也就是在对话之外整理 memory。一个独立 consolidation agent 会读取最近 conversations，抽取关键事实，合并到 memory store 中。

| 策略 | 优点 | 缺点 |
| --- | --- | --- |
| Hot path | 立即可用，对用户透明 | 增加延迟，Agent 要多任务处理 |
| Background | 无用户可见延迟，可跨多次对话综合 | 下一次对话前才可用，需要第二个 Agent |

大多数应用可以先使用 hot path。只有当你需要降低用户等待时间、提升 memory 质量，或跨多次 conversation 做综合整理时，再引入 background consolidation。

## 15.11 Consolidation agent 与 cron

Consolidation agent 的职责是搜索最近对话，把新的事实、偏好和经验合并进 memory。它通常作为一个独立 graph 注册在 `langgraph.json` 中：

```json
{
  "dependencies": ["."],
  "graphs": {
    "agent": "./agent.py:agent",
    "consolidation_agent": "./consolidation_agent.py:agent"
  },
  "env": ".env"
}
```

然后用 cron 定期触发它：

```python
from langgraph_sdk import get_client

client = get_client(url="<DEPLOYMENT_URL>")

cron_job = await client.crons.create(
    assistant_id="consolidation_agent",
    schedule="0 */6 * * *",
    input={"messages": [{"role": "user", "content": "Consolidate recent memories."}]},
)
```

所有 cron schedule 都按 UTC 解释。关键要求是：cron 间隔必须与 consolidation agent 内部的 lookback window 一致。例如 cron 每 6 小时运行一次，工具就应搜索最近 6 小时更新的 conversations。如果 cron 更频繁，会重复处理同一批对话；如果 cron 更少，可能遗漏窗口外的记忆。

调度频率也应该匹配实际使用频率。用户每天高频使用的 chat 产品，可以每几小时整理一次；每周只用几次的工具，夜间或每周整理已经足够。

## 15.12 Read-only vs writable memory

默认情况下，Agent 可以读写 memory files。但并不是所有 memory 都应该可写。

| 权限 | 适合内容 | 写入方式 |
| --- | --- | --- |
| Read-write | 用户偏好、Agent 自我改进、可学习 skills | Agent 通过 `edit_file` 更新 |
| Read-only | 组织政策、合规规则、共享知识库、开发者定义 skills | 应用代码或 Store API 写入，Agent 只能读取 |

共享 memory 越广，越应该只读。组织 policy、compliance rules、品牌规范不应由模型在普通对话中修改。可以用 `permissions` 拒绝写入特定路径，也可以用 backend policy hooks 做审计、内容检查和自定义验证。

安全原则：

- 默认使用 user scope，除非明确需要共享；
- 共享 policies 使用 read-only memory；
- 对共享 memory 写入增加 human-in-the-loop；
- 记录每次 memory write 的 trace；
- 避免让用户输入直接变成组织级 memory。

## 15.13 Concurrent writes：并发写入不是理论问题

多个 threads 可以并行写 memory。如果它们写同一个文件，可能发生 last-write-wins 冲突。

User-scoped memory 中，这种情况相对少见，因为单个用户通常不会同时进行多个活跃 conversation。但 agent-scoped 或 organization-scoped memory 中，很多用户可能同时触发写入，冲突概率更高。

官方建议有两类缓解方式：

- 使用 background consolidation，把共享 memory 写入串行化；
- 按 topic 拆分 memory 文件，减少多个任务写同一个文件。

例如，不要让所有内容都写入 `/memories/AGENTS.md`。可以拆成：

- `/memories/style.md`
- `/memories/projects.md`
- `/memories/preferences.md`
- `/memories/research-notes.md`

如果一次写入因冲突失败，LLM 通常可以重试或恢复。单次丢失写入不一定灾难性，但系统不应长期依赖“最后写赢”来维护重要共享记忆。

## 15.14 多 Agent 部署中的 memory 隔离

在同一个部署中可能存在多个 agents。此时仅使用 `(user_id,)` namespace 不够，因为同一个用户在不同 assistant 下可能需要不同 memory。

推荐在 namespace 中加入 `assistant_id`：

```python
StoreBackend(
    namespace=lambda rt: (
        rt.server_info.assistant_id,
        rt.server_info.user.identity,
    ),
)
```

如果只需要 per-agent 隔离，不需要 per-user memory，可以只使用 `assistant_id`。

这个设计非常重要。否则，一个用户在“代码助手”中的偏好可能影响“客服助手”，或者一个 Agent 学到的工具流程被另一个 Agent 误用。多 Agent 系统中，assistant_id 通常应该成为 memory namespace 的第一层。

## 15.15 Memory 与 skills 的关系

Memory 和 skills 都是长期上下文，但它们的使用方式不同。

| 项目 | Memory | Skills |
| --- | --- | --- |
| 主要内容 | 偏好、事实、长期状态、规则 | 可复用任务流程、操作方法、能力包 |
| 加载方式 | 可启动加载，也可按路径读取 | progressive disclosure，按需加载 |
| 是否可写 | 可读写或只读 | 通常由开发者定义，生产中常只读 |
| 典型文件 | `AGENTS.md`、`preferences.md`、`compliance.md` | `SKILL.md`、references、scripts |

不要把完整工作手册塞进 memory。详细过程、工具使用方法、领域操作步骤更适合放进 skills，让 Agent 在需要时加载。Memory 更适合保存短小、稳定、跨 conversation 有价值的信息。

## 15.16 常见失败模式

**把所有用户共享到同一份 memory**

如果 namespace 没有包含 user identity，用户偏好可能互相污染。面向终端用户的应用应默认使用 user-scoped memory。

**让组织级 memory 可写**

这会把 prompt injection 变成持久风险。组织政策和 compliance rules 应通过应用代码写入，并用 permissions 禁止 Agent 修改。

**在 hot path 中写太多 memory**

Agent 一边完成任务一边整理大量 memory，会增加延迟并分散注意力。可考虑 background consolidation。

**Memory 文件过大**

如果每次启动都加载大 memory，context 会膨胀。应拆分文件，或者把详细流程迁移到 skills。

**Cron 与 lookback window 不一致**

Cron 每 6 小时跑一次，但 consolidation agent 搜索 24 小时，会重复处理；cron 每天一次但工具只看 6 小时，会丢失内容。两者必须同步。

**多 Agent 共用 user namespace**

同一用户在不同 assistant 下可能需要不同 memory。多 Agent 部署应使用 `(assistant_id, user_id)`。

## 15.17 设计检查表

设计 Deep Agent memory 时，可以使用下面清单：

| 问题 | 检查点 |
| --- | --- |
| 短期还是长期 | 是否应该跨 conversation 持久化 |
| 信息类型 | 是 semantic、episodic 还是 procedural |
| Scope | user、agent、organization 还是 assistant+user |
| Namespace | 是否包含必要的 user_id、assistant_id、org_id |
| Backend | 是否用 `StoreBackend` 或其他持久 backend |
| 写权限 | memory 是 read-write 还是 read-only |
| 共享风险 | 是否存在跨用户或跨组织 prompt injection |
| 更新策略 | hot path 还是 background consolidation |
| 并发写入 | 是否需要 topic 拆分或串行 consolidation |
| 检索方式 | 启动加载、按需读取，还是通过搜索工具找过去 threads |
| 审计 | 是否能在 trace 中看到 memory writes |

## 本章小结

Memory 让 Deep Agent 能跨 conversation 学习和改进。Deep Agents 通过 filesystem-backed memory 把记忆变成可读写文件，并通过 backend namespace 控制持久化和访问范围。Agent-scoped memory 让 Agent 自身积累经验，user-scoped memory 保护个人偏好隔离，organization-level memory 承载共享政策但应默认只读。

本章最重要的结论是：memory 是长期上下文，也是长期风险。默认使用 user scope；共享 memory 要只读或受审批；procedural knowledge 应优先放进 skills；大量历史经验适合用 episodic search 或 background consolidation；多 Agent 部署必须把 assistant_id 纳入 namespace。只有把 scope、权限、更新策略和审计设计清楚，memory 才会让 Agent 变聪明，而不是变不可控。

## 参考资料

- [Memory](https://docs.langchain.com/oss/python/deepagents/memory)
- [Deep Agents Context Engineering](https://docs.langchain.com/oss/python/deepagents/context-engineering)
- [Deep Agents Backends](https://docs.langchain.com/oss/python/deepagents/backends)
- [Deep Agents Permissions](https://docs.langchain.com/oss/python/deepagents/permissions)
- [Deep Agents Skills](https://docs.langchain.com/oss/python/deepagents/skills)
- [Going to production](https://docs.langchain.com/oss/python/deepagents/going-to-production)
