# 第 10 章 Backends：Deep Agent 文件系统背后的存储与执行层

## 导读

这一章对应 Deep Agents 官方文档中的 Backends 页面。前几章已经说明 Deep Agent 会通过 `ls`、`read_file`、`write_file`、`edit_file`、`glob`、`grep`、`execute` 等工具读写文件、搜索内容和执行命令。本章要回答的是更底层的问题：这些文件到底存在哪里？这些工具调用到底由谁执行？不同路径能不能走不同存储？生产环境如何避免 Agent 直接碰到宿主机和密钥？

Deep Agents 把文件系统能力抽象成 pluggable backend。默认情况下，文件存在线程级的 LangGraph state 中；也可以把文件写到本地磁盘、LangGraph Store、LangSmith Context Hub、sandbox，或者自定义数据库和对象存储。通过 `CompositeBackend`，还可以把不同路径路由到不同 backend。

本章会把官方页面重组为一套后端选型与安全边界指南：先理解 backend 的作用，再逐一比较内置 backend，随后讲路径路由、namespace、多租户、permissions、自定义 backend 和迁移注意事项。

## 10.1 本章要解决的问题

Deep Agent 的文件系统不是一个装饰功能。它承担了很多关键职责：

- 保存中间计划、草稿和分析结果；
- 承载 context compression offload 后的大工具结果；
- 保存 conversation history 的文本记录；
- 作为 long-term memory 的存储路径；
- 让 subagent 与 supervisor 共享文件；
- 让 Agent 读取用户上传文件、生成报告或修改项目代码；
- 在 sandbox 场景中提供命令执行环境。

因此，backend 选择直接影响数据生命周期、隔离边界和安全风险。一个错误的 backend 配置，可能让 Agent 把内部数据写进项目目录，也可能让不同用户共享同一份 memory，甚至让生产 Web API 上的 Agent 直接读取宿主机 `.env` 文件。

## 10.2 Backend 是什么

Backend 是 Deep Agent 文件工具背后的实现层。Agent 看到的是统一的文件系统接口，实际执行则由 backend 决定。

内置文件工具包括：

- `ls`：列出目录；
- `read_file`：读取文件，支持分页，也能对图片等文件返回 multimodal content blocks；
- `write_file`：创建文件；
- `edit_file`：精确替换文件内容；
- `glob`：按模式查找文件；
- `grep`：搜索文件内容。

如果 backend 还支持 sandbox 或 shell 执行，则会提供 `execute` 工具。也就是说，backend 不只是“文件存储”，在某些情况下还决定 Agent 是否能运行命令。

可以把 backend 理解为 Deep Agent 的 I/O 层：

```mermaid
flowchart LR
    Agent["Deep Agent"] --> Tools["文件与执行工具"]
    Tools --> Backend["BackendProtocol"]
    Backend --> State["LangGraph State"]
    Backend --> Store["LangGraph Store"]
    Backend --> Disk["Local Filesystem"]
    Backend --> Hub["Context Hub"]
    Backend --> Sandbox["Sandbox"]
    Backend --> Custom["Custom Storage"]
```

## 10.3 Built-in backends 总览

官方文档提供了多种内置 backend。它们的差异主要体现在持久化范围、隔离性、是否支持跨 thread、是否访问本地磁盘、是否支持命令执行。

| Backend | 持久化范围 | 典型用途 | 主要风险 |
| --- | --- | --- | --- |
| `StateBackend` | 当前 thread，通过 checkpoint 持久化 | scratch space、中间文件、大工具结果 offload | 不跨 thread，共享给 supervisor 与 subagents |
| `FilesystemBackend` | 本地磁盘目录 | 本地开发、CI、挂载卷 | 可能读取 secrets，修改不可逆 |
| `LocalShellBackend` | 本地磁盘 + 宿主机 shell | 本地 coding assistant | 可执行任意命令，生产禁用 |
| `StoreBackend` | LangGraph Store，跨 thread | long-term memory、多租户持久化 | namespace 配错会跨用户泄漏 |
| `ContextHubBackend` | LangSmith Context Hub repo | LangSmith 原生持久化、带 commit history 的文件系统 | 需要 Hub repo 和 API key，冲突需处理 |
| `CompositeBackend` | 按路径路由到多个 backend | scratch + memory + project files 的组合 | 路由和默认 backend 设计错误会污染存储 |
| Sandbox backend | 隔离环境内文件系统和 `execute` | 生产代码执行、隔离 shell | 需要管理生命周期、资源、网络和密钥 |

生产系统通常不会只选一个 backend。更常见的模式是 `CompositeBackend`：默认用 `StateBackend` 保存临时内部数据，把 `/memories/` 路由到 `StoreBackend`，把 `/workspace/` 路由到 sandbox 或受限文件系统。

## 10.4 StateBackend：默认的 thread-scoped scratch space

如果创建 Agent 时没有指定 backend，Deep Agents 默认使用 `StateBackend()`：

```python
from deepagents import create_deep_agent
from deepagents.backends import StateBackend

agent = create_deep_agent(model="google_genai:gemini-3.5-flash")

agent2 = create_deep_agent(
    model="openai:gpt-5.5",
    backend=StateBackend(),
)
```

`StateBackend` 把文件存放在当前 thread 的 LangGraph agent state 中，并通过 checkpointer 在同一个 thread 的多轮交互之间持久化。它不跨 thread 共享。

它适合：

- Agent 的临时 scratch pad；
- 中间分析结果；
- context compression offload 的大工具结果；
- 不需要跨 conversation 的文件。

需要注意，`StateBackend` 在 supervisor agent 和 subagents 之间共享。Subagent 写入的文件会继续留在 LangGraph agent state 中，subagent 结束后 supervisor 和其他 subagents 仍可访问这些文件。这对协作有用，但也意味着 subagent 的副产物不会自动消失。

## 10.5 FilesystemBackend：真实磁盘访问必须谨慎

`FilesystemBackend` 会在配置的 `root_dir` 下读写真实文件：

```python
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    backend=FilesystemBackend(root_dir=".", virtual_mode=True),
)
```

它适合本地项目、CI sandbox 或挂载持久卷。它不适合 Web server、HTTP API 或多租户生产系统。在这些场景中，应优先使用 `StateBackend`、`StoreBackend` 或 sandbox backend。

主要风险包括：

- Agent 可能读取 `.env`、API keys、credentials 等 secrets；
- 如果 Agent 同时有网络工具，secrets 可能被外传；
- 文件修改是永久且不可逆的；
- 内部数据可能与项目文件混在一起。

官方文档强调，如果使用 `root_dir` 做路径边界，应始终设置 `virtual_mode=True`，这样可以启用路径归一化和限制，阻止 `..`、`~` 和 root 外绝对路径访问。默认 `virtual_mode=False` 即使设置了 `root_dir`，也不提供安全隔离。

更推荐的模式是把 `FilesystemBackend` 包在 `CompositeBackend` 中，只把明确路径路由到真实磁盘，让内部数据继续留在 ephemeral `StateBackend` 中：

```python
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend

backend = CompositeBackend(
    default=StateBackend(),
    routes={
        "/workspace/": FilesystemBackend(
            root_dir="/path/to/project",
            virtual_mode=True,
        ),
    },
)
```

这样 `/workspace/` 下面的读写才进入项目目录，`/large_tool_results/` 和 `/conversation_history/` 等内部路径仍保持在线程级 state 中。

## 10.6 LocalShellBackend：只适合受控开发环境

`LocalShellBackend` 扩展了 `FilesystemBackend`，额外提供 `execute` 工具，让 Agent 可以直接在宿主机上运行 shell 命令：

```python
from deepagents import create_deep_agent
from deepagents.backends import LocalShellBackend

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    backend=LocalShellBackend(
        root_dir=".",
        virtual_mode=True,
        env={"PATH": "/usr/bin:/bin"},
    ),
)
```

它适合本地 coding assistant、个人开发环境或严格控制的 CI/CD 流程。它不适合生产环境、多租户系统、处理不可信用户输入或执行不可信代码。

风险非常直接：

- 命令以当前用户权限直接运行；
- 可以读取宿主机可访问的任何文件；
- 命令可以消耗 CPU、内存、磁盘；
- 文件修改和命令执行不可逆；
- `virtual_mode=True` 对 shell 访问没有安全意义，因为命令仍可访问系统任意路径。

因此，生产中需要 shell 或代码执行时，应使用 sandbox backend，而不是 `LocalShellBackend`。

## 10.7 StoreBackend：跨 thread 的持久化存储

`StoreBackend` 把文件存放在 LangGraph `BaseStore` 中，可以跨 thread 持久化。它适合 long-term memory、跨 conversation 的用户资料、持久指令和部署平台中的 durable storage。

示例：

```python
from deepagents import create_deep_agent
from deepagents.backends import StoreBackend
from langgraph.store.memory import InMemoryStore

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    backend=StoreBackend(
        namespace=lambda rt: (rt.server_info.user.identity,),
    ),
    store=InMemoryStore(),
)
```

在 LangSmith Deployment 中，可以省略 `store` 参数，因为平台会自动 provision store。

`StoreBackend` 的关键不是“能持久化”，而是 namespace。Namespace 决定文件读写落到哪个隔离范围中。多用户部署中必须显式设置 namespace factory，否则可能把同一个 assistant 的所有用户共享到同一份存储。

常见 namespace 模式：

| 模式 | 示例 | 适合场景 |
| --- | --- | --- |
| Per-user | `(rt.server_info.user.identity,)` | 用户级 memory |
| Per-assistant | `(rt.server_info.assistant_id,)` | assistant 共享规则 |
| Per-thread | `(rt.execution_info.thread_id,)` | 单 conversation 隔离 |
| Per-user per-thread | `(user_id, thread_id)` | 用户内的会话级隔离 |

Namespace components 应只包含安全字符，例如字母、数字、连字符、下划线、点、`@`、`+`、冒号和波浪号。通配符会被拒绝，以避免 glob injection。

## 10.8 ContextHubBackend：用 LangSmith Hub 做文件系统

`ContextHubBackend` 把 Agent 的文件系统存放在 LangSmith Context Hub repo 中。它适合希望使用 LangSmith 原生持久化、repo 结构和 commit history 的工作流。

示例：

```python
from deepagents import create_deep_agent
from deepagents.backends import ContextHubBackend

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    backend=ContextHubBackend("my-agent"),
)
```

使用前需要设置 `LANGSMITH_API_KEY`。Repo identifier 可以是 `owner/name` 或 `name`。

Context Hub 的 repo 可以是独立 agent repo，也可以链接 skill repos。Agent repo 保存顶层说明和配置，例如 `AGENTS.md`、`tools.json`；skill repo 则保存可复用能力，例如 `SKILL.md` 和相关资料。传入 `ContextHubBackend("my-agent")` 后，agent repo 会挂载到文件系统根目录，linked skill repos 会出现在 `/skills/` 下。

行为特点包括：

- 首次使用时 lazy pull repo tree；
- 读操作来自内存缓存；
- 写入和编辑会作为 Hub commits 持久化；
- 使用 optimistic parent-commit 写入，如果其他写入者先推进 repo，可能需要重新 pull 并重试；
- `upload_files()` 只接受 UTF-8 text，非 UTF-8 文件会被拒绝。

它适合需要文件变更历史、LangSmith-native persistence 和技能 repo 复用的团队。

## 10.9 CompositeBackend：按路径路由不同存储

`CompositeBackend` 是最灵活的后端。它根据路径前缀把文件操作路由到不同 backend：

```python
from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend
from langgraph.store.memory import InMemoryStore

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    backend=CompositeBackend(
        default=StateBackend(),
        routes={
            "/memories/": StoreBackend(namespace=lambda _rt: ("memories",)),
        },
    ),
    store=InMemoryStore(),
)
```

这表示默认路径使用 `StateBackend`，而 `/memories/` 下的文件写入 `StoreBackend`。`ls`、`glob`、`grep` 会聚合不同 backend 的结果，并保留原始路径前缀。

官方文档说明，路径路由采用 longer prefix wins。例如 `"/memories/projects/"` 可以覆盖更宽泛的 `"/memories/"`。这使得你可以构建精细的文件系统布局：

| 路径 | Backend | 语义 |
| --- | --- | --- |
| `/` | `StateBackend` | 临时 scratch 与内部数据 |
| `/memories/` | `StoreBackend` | 跨 thread 用户记忆 |
| `/policies/` | `StoreBackend` | 组织规则，只读 |
| `/workspace/` | Sandbox 或 `FilesystemBackend` | 项目文件或执行工作区 |
| `/docs/` | Custom backend | 外部知识库 |

一个重要实践是：默认 backend 仍建议用 `StateBackend`。Deep Agents 会把 offloaded large tool results 和 conversation history 写入默认 backend。如果默认 backend 是真实磁盘或长期 store，这些内部数据就会被持久化到不一定合适的位置。

## 10.10 Route to different backends：路径是隔离边界

路径路由不仅是组织文件，更是隔离策略。例如：

```python
from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, FilesystemBackend

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    backend=CompositeBackend(
        default=StateBackend(),
        routes={
            "/memories/": FilesystemBackend(
                root_dir="/deepagents/myagent",
                virtual_mode=True,
            ),
        },
    ),
)
```

在这个配置中：

- `/workspace/plan.md` 会进入 `StateBackend`；
- `/memories/agent.md` 会进入 `/deepagents/myagent` 下的 `FilesystemBackend`；
- `ls`、`glob`、`grep` 仍会展示原始虚拟路径。

这说明 Deep Agent 看到的是一个统一的虚拟文件系统，但背后可以连接多个物理存储。工程上应明确路径语义，并把它写进 system prompt 或 memory 中，让 Agent 知道哪些路径用于 scratch，哪些路径用于 memory，哪些路径只读。

## 10.11 Custom backends：接入数据库、对象存储和远程文件系统

如果内置 backend 不够用，可以实现 `BackendProtocol`，把 Deep Agents 接到自己的存储系统中，例如 S3、MinIO、数据库、企业文档库、远程文件系统或内部知识平台。

Backend 需要实现以下方法：

| 方法 | 作用 |
| --- | --- |
| `ls(path)` | 列出目录和文件 |
| `read(file_path, offset, limit)` | 读取文件内容，支持分页 |
| `write(file_path, content)` | 创建或覆盖文件 |
| `edit(file_path, old_string, new_string, replace_all)` | 在现有文件中查找替换 |
| `glob(pattern, path)` | 返回匹配路径 |
| `grep(pattern, path, glob)` | 搜索文件内容 |

如果还要支持 shell 执行，则需要实现 `SandboxBackendProtocol`，额外提供 `execute` 方法。

一个重要协议要求是：失败时返回带 `error` 字段的结构化结果，而不是抛异常。这样模型可以看到错误并尝试恢复。例如文件不存在时，应返回 `ReadResult(error="Error: File '/x' not found")` 之类结果。

自定义 backend 的难点不在接口数量，而在语义一致性：分页、路径规范化、大小限制、并发写入、权限、错误信息和搜索结果都要稳定，否则模型会很难可靠使用。

## 10.12 Permissions：在 backend 调用前拦截文件访问

Deep Agents 提供 declarative permissions 来控制 Agent 可以读写哪些路径。Permissions 作用于 built-in filesystem tools，并且在 backend 被调用前评估。

示例：

```python
from deepagents import create_deep_agent, FilesystemPermission
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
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
    permissions=[
        FilesystemPermission(
            operations=["write"],
            paths=["/policies/**"],
            mode="deny",
        ),
    ],
)
```

这个例子表达了一个常见策略：用户可以拥有自己的 `/memories/`，但组织级 `/policies/` 不允许 Agent 写入。这样可以避免 Agent 通过 tool call 修改组织规则。

权限规则是 backend 安全边界的一部分，但不是全部。对企业级验证、审计、内容检查或限流，还可以在 backend 上增加 policy hooks。

## 10.13 Policy hooks：在后端层补充企业规则

除了 declarative permissions，还可以通过 subclass 或 wrapper 给 backend 添加自定义策略。例如，阻止写入某些路径前缀：

```python
from deepagents.backends.filesystem import FilesystemBackend
from deepagents.backends.protocol import EditResult, WriteResult

class GuardedBackend(FilesystemBackend):
    def __init__(self, *, deny_prefixes: list[str], **kwargs):
        super().__init__(**kwargs)
        self.deny_prefixes = [
            p if p.endswith("/") else p + "/"
            for p in deny_prefixes
        ]

    def write(self, file_path: str, content: str) -> WriteResult:
        if any(file_path.startswith(p) for p in self.deny_prefixes):
            return WriteResult(error=f"Writes are not allowed under {file_path}")
        return super().write(file_path, content)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        if any(file_path.startswith(p) for p in self.deny_prefixes):
            return EditResult(error=f"Edits are not allowed under {file_path}")
        return super().edit(file_path, old_string, new_string, replace_all)
```

也可以写一个 wrapper 包住任意 backend，统一做审计、限流、内容检查和写入策略。这样可以把企业规则集中在 I/O 层，而不是散落到每个工具或 prompt 中。

## 10.14 Backend factories 的迁移：从 callable 到实例

官方文档说明，backend factory pattern 从 `deepagents` 0.5.0 起已 deprecated。新代码应直接传入已经构造好的 backend instance，而不是传入 factory function。

迁移方式如下：

| 旧写法 | 新写法 |
| --- | --- |
| `backend=lambda rt: StateBackend(rt)` | `backend=StateBackend()` |
| `backend=lambda rt: StoreBackend(rt)` | `backend=StoreBackend()` |
| `backend=lambda rt: CompositeBackend(...)` | `backend=CompositeBackend(...)` |

示例：

```python
from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    backend=CompositeBackend(
        default=StateBackend(),
        routes={
            "/memories/": StoreBackend(
                namespace=lambda rt: (rt.server_info.user.identity,),
            ),
        },
    ),
)
```

旧 factory 形式仍可运行，但会发出 deprecation warning。建议尽早更新，避免后续 major version 迁移压力。

## 10.15 BackendContext 的迁移：namespace 不应来自 mutable state

在 `deepagents>=0.5.2` 中，namespace factory 接收 LangGraph `Runtime`，而不是旧的 `BackendContext` wrapper。TypeScript 中对应版本是 `deepagents>=1.9.1`。

旧写法：

```python
StoreBackend(
    namespace=lambda ctx: (ctx.runtime.context.user_id,),
)
```

新写法：

```python
StoreBackend(
    namespace=lambda rt: (rt.server_info.user.identity,),
)
```

官方文档特别强调，没有 `ctx.state` 的直接替代方案。Namespace 应该来自 run 生命周期内稳定、只读的信息，而不是 mutable agent state。原因很简单：state 会随步骤变化，如果 namespace 从 mutable state 推导，文件可能在同一次 run 的不同阶段写入不同 key，造成难以追踪的数据错位。

## 10.16 Protocol reference：自定义实现必须稳定、结构化

实现 backend 时，协议细节会直接影响 Agent 的可用性。几个关键要求：

- `ls` 返回条目至少包含 `path`，最好包含 `is_dir`、`size`、`modified_at`，并按 path 排序；
- `read` 支持 `offset` 和 `limit`，缺文件时返回结构化错误；
- `grep` 和 `glob` 不应抛异常，而应返回带 error 的结果；
- `write` 在冲突时返回 error，成功时设置 path；
- `edit` 默认要求 `old_string` 唯一，除非 `replace_all=True`；
- `FileData` 需要包含 `content` 和 `encoding`，encoding 可为 `"utf-8"` 或 `"base64"`。

这些看起来像接口细节，但对模型很重要。Agent 会根据返回值判断下一步。如果 backend 抛异常、返回不稳定字段或错误信息不可读，模型就很难恢复。

## 10.17 后端选型建议

可以用下面这张表做工程选型：

| 场景 | 推荐 backend |
| --- | --- |
| 本地快速验证 | 默认 `StateBackend` |
| 临时中间文件和工具结果 | `StateBackend` |
| 用户长期 memory | `StoreBackend` + per-user namespace |
| 组织级只读规则 | `StoreBackend` + org namespace + write deny |
| 本地项目文件编辑 | `CompositeBackend` + `FilesystemBackend(virtual_mode=True)` |
| 生产文件读写 | Sandbox backend 或受控 store |
| 生产 shell 执行 | Sandbox backend |
| LangSmith 原生文件版本管理 | `ContextHubBackend` |
| 多存储组合 | `CompositeBackend` |
| 企业文档库或对象存储 | Custom backend |

默认策略可以这样记：临时数据放 state，长期数据放 store，真实项目文件走受限路径，命令执行进 sandbox，多个范围用 composite 路由。

## 10.18 常见误区

第一个误区是把 `FilesystemBackend(root_dir=...)` 当成安全沙箱。只有 `virtual_mode=True` 才提供路径限制；即使如此，它也不能阻止所有宿主机风险，更不能在 shell 可用时提供安全性。

第二个误区是在生产中使用 `LocalShellBackend`。它直接在宿主机执行命令，适合受控开发环境，不适合 Web API、多租户系统或不可信输入。

第三个误区是不设置 `StoreBackend` namespace。默认共享范围可能导致同一 assistant 的不同用户读写同一份存储。

第四个误区是让默认 backend 指向真实磁盘或长期 store。Deep Agents 内部 offloaded results 和 conversation history 会写入默认 backend，可能污染项目目录或长期存储。

第五个误区是用 mutable state 推导 namespace。Namespace 应该来自稳定身份，例如 user、assistant、thread 或 org，而不是会随步骤变化的 agent state。

## 本章小结

Backends 是 Deep Agent 文件系统与执行工具背后的关键抽象。Agent 看到的是统一的虚拟文件系统，实际数据可以存在线程 state、本地磁盘、LangGraph Store、Context Hub、sandbox 或自定义存储中。不同 backend 决定了数据是否跨 thread、是否持久化、是否隔离、是否能执行命令，以及安全边界在哪里。

本章最重要的结论是：backend 不是部署细节，而是 Agent 的信息边界。生产系统应默认使用 `StateBackend` 承载临时数据，用 `StoreBackend` 和明确 namespace 承载长期 memory，用 `CompositeBackend` 管理路径路由，用 sandbox 承载命令执行，并用 permissions 与 policy hooks 约束危险路径和写入行为。

## 参考资料

- [Backends](https://docs.langchain.com/oss/python/deepagents/backends)
- [Deep Agents Context Engineering](https://docs.langchain.com/oss/python/deepagents/context-engineering)
- [Deep Agents Memory](https://docs.langchain.com/oss/python/deepagents/memory)
- [Deep Agents Sandboxes](https://docs.langchain.com/oss/python/deepagents/sandboxes)
- [Deep Agents Permissions](https://docs.langchain.com/oss/python/deepagents/permissions)
- [Going to production](https://docs.langchain.com/oss/python/deepagents/going-to-production)
