# 第 14 章 Permissions：Deep Agent 的文件系统访问控制

## 导读

这一章对应 Deep Agents 官方文档中的 Permissions 页面。前几章已经说明 Deep Agent 可以通过内置文件系统工具读取、搜索、写入和编辑文件，也可以通过 backends 把不同路径映射到不同存储。Permissions 解决的是另一个问题：即使 Agent 有文件工具，它到底能访问哪些路径，哪些操作应该被拒绝，哪些操作应该先暂停给人审批？

Deep Agents 提供声明式的 `FilesystemPermission` 规则，用于控制内置文件系统工具的读写范围。它不是通用权限系统，也不覆盖 custom tools、MCP tools 或 sandbox shell 命令。它的定位很明确：对 `ls`、`read_file`、`glob`、`grep`、`write_file`、`edit_file` 这些 built-in filesystem tools 做路径级 allow、deny 或 interrupt。

本章会把官方页面整理为一套文件系统访问控制指南：先说明适用边界，再讲规则结构、first-match-wins、审批模式、常见配置、subagent permissions、CompositeBackend 和 sandbox 的限制，最后给出工程落地检查表。

## 14.1 本章要解决的问题

Deep Agent 拥有文件系统能力后，必须回答几个基础安全问题：

- Agent 是否可以读取 `.env`、secrets、凭据文件？
- Agent 是否可以写入项目目录之外的路径？
- Agent 是否可以修改 memory 或 organization policy？
- Subagent 是否应该拥有与主 Agent 一样的读写权限？
- 如果某个路径敏感，应该直接拒绝，还是让人审批？
- 当 backend 是 sandbox 时，路径权限是否仍然可靠？

Permissions 的价值在于把这些约束从 prompt 中拿出来，放到工具执行前的规则层。Prompt 可以指导模型“不应该读取 secrets”，但 permission rules 可以在工具调用真正发生前拦截。

## 14.2 适用范围：只覆盖内置文件系统工具

官方文档强调，Permissions 只适用于 Deep Agents 的 built-in filesystem tools：

| Operation | 覆盖的工具 |
| --- | --- |
| `read` | `ls`、`read_file`、`glob`、`grep` |
| `write` | `write_file`、`edit_file` |

Permissions 不覆盖：

- custom tools；
- MCP tools；
- sandbox backends 中通过 `execute` 运行的任意 shell 命令；
- 自定义 backend 内部额外实现的业务访问逻辑；
- 外部 API、数据库或对象存储 SDK。

如果 custom tool 自己读取文件，`FilesystemPermission` 不会自动拦截它。此时需要在 custom tool 内部做权限校验，或在 backend policy hooks 中实现更底层的验证、审计、限流和内容检查。

这一点非常重要。Permissions 是文件工具权限，不是完整安全沙箱。

## 14.3 基础用法：传入 `permissions=`

Permissions 要求 `deepagents>=0.5.2`。使用方式是在 `create_deep_agent` 中传入 `FilesystemPermission` 列表。

例如，创建一个只读 Agent，拒绝所有写操作：

```python
from deepagents import FilesystemPermission, create_deep_agent

agent = create_deep_agent(
    model=model,
    backend=backend,
    permissions=[
        FilesystemPermission(
            operations=["write"],
            paths=["/**"],
            mode="deny",
        ),
    ],
)
```

这条规则会阻止 `write_file` 和 `edit_file` 对任何路径执行写入。读取操作没有匹配规则，因此默认允许。

这个默认行为很关键：如果没有任何规则匹配，操作会被允许。也就是说，Permissions 是 permissive default。想要构建严格边界时，通常要在最后加一条 broad deny 规则。

## 14.4 Rule structure：三段式规则

每条 `FilesystemPermission` 由三个字段组成：

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `operations` | `list["read" | "write"]` | 规则适用的操作类型 |
| `paths` | `list[str]` | 用 glob pattern 匹配路径 |
| `mode` | `"allow" | "deny" | "interrupt"` | 匹配后允许、拒绝或暂停审批 |

`paths` 支持：

- `**`：递归匹配；
- `{a,b}`：alternation；
- 普通路径前缀，例如 `/workspace/**`；
- 精确文件，例如 `/workspace/.env`。

例如：

```python
FilesystemPermission(
    operations=["read", "write"],
    paths=["/workspace/**"],
    mode="allow",
)
```

这条规则表示允许内置文件工具读取和写入 `/workspace/` 下的路径。

## 14.5 First-match-wins：规则顺序决定结果

Permissions 使用 first-match-wins 规则：按声明顺序检查，第一条同时匹配 operation 和 path 的规则决定结果。没有匹配规则时，默认 allow。

因此，具体规则必须放在宽泛规则之前。

正确写法：

```python
correct_permissions = [
    FilesystemPermission(
        operations=["read", "write"],
        paths=["/workspace/.env"],
        mode="deny",
    ),
    FilesystemPermission(
        operations=["read", "write"],
        paths=["/workspace/**"],
        mode="allow",
    ),
    FilesystemPermission(
        operations=["read", "write"],
        paths=["/**"],
        mode="deny",
    ),
]
```

错误写法：

```python
incorrect_permissions = [
    FilesystemPermission(
        operations=["read", "write"],
        paths=["/workspace/**"],
        mode="allow",
    ),
    FilesystemPermission(
        operations=["read", "write"],
        paths=["/workspace/.env"],
        mode="deny",
    ),
    FilesystemPermission(
        operations=["read", "write"],
        paths=["/**"],
        mode="deny",
    ),
]
```

第二段中，`/workspace/**` 已经先匹配 `.env`，因此后面的 deny 永远不会生效。这类错误很隐蔽，因为规则看起来都存在，但顺序让安全意图失效。

## 14.6 Allowlist 模式：只允许工作区

一个常见安全配置是把 Agent 隔离到 `/workspace/` 下，其他路径全部拒绝：

```python
agent = create_deep_agent(
    model=model,
    backend=backend,
    permissions=[
        FilesystemPermission(
            operations=["read", "write"],
            paths=["/workspace/**"],
            mode="allow",
        ),
        FilesystemPermission(
            operations=["read", "write"],
            paths=["/**"],
            mode="deny",
        ),
    ],
)
```

这种模式适合大多数项目文件操作场景。它表达的是：Agent 可以在工作区内行动，但不应该访问工作区外部。

注意，allowlist 模式依赖最后的 deny fallback。如果只写第一条 allow，那么工作区外路径因为没有规则匹配，会被默认允许。这是使用 permissive default 时最常见的错误。

## 14.7 保护特定文件：例如 `.env` 和 examples

有时 Agent 应该能访问大部分工作区，但不能读取或修改少量敏感路径。例如 `.env`、凭据文件、示例输出、受保护模板。

```python
agent = create_deep_agent(
    model=model,
    backend=backend,
    permissions=[
        FilesystemPermission(
            operations=["read", "write"],
            paths=["/workspace/.env", "/workspace/examples/**"],
            mode="deny",
        ),
        FilesystemPermission(
            operations=["read", "write"],
            paths=["/workspace/**"],
            mode="allow",
        ),
        FilesystemPermission(
            operations=["read", "write"],
            paths=["/**"],
            mode="deny",
        ),
    ],
)
```

这里 deny 规则必须放在 allow workspace 之前。这样 `.env` 会被先拒绝，其他 workspace 文件才进入 allow。

在生产项目中，建议至少考虑保护：

- `.env`、`.env.*`；
- credential files；
- private keys；
- secrets 目录；
- production 配置；
- billing、legal、policy 目录；
- 用户上传但未授权的文件。

## 14.8 Deny all access：最严格的基线

如果你希望从最小权限开始，可以拒绝所有读写：

```python
agent = create_deep_agent(
    model=model,
    backend=backend,
    permissions=[
        FilesystemPermission(
            operations=["read", "write"],
            paths=["/**"],
            mode="deny",
        ),
    ],
)
```

这个配置会让 Agent 的内置文件系统工具基本不可用。它适合：

- 只允许 Agent 调用少量 custom tools；
- 文件系统能力尚未安全评审；
- 需要先构建严格基线，再逐步开放路径；
- 子 Agent 只做语言分析，不应碰文件。

工程上，deny all 常作为 subagent 的默认安全策略，再按需添加更具体 allow。但由于 first-match-wins，如果要先 allow 某些路径，再 deny all，allow 规则必须放在 deny all 前面。

## 14.9 Interrupt mode：把敏感写入交给人工审批

`mode="interrupt"` 要求 `deepagents>=0.6.8`。它不会直接允许或拒绝，而是在匹配到工具调用时触发 human-in-the-loop interrupt。

```python
from deepagents import FilesystemPermission, create_deep_agent
from langgraph.checkpoint.memory import InMemorySaver

agent = create_deep_agent(
    model=model,
    permissions=[
        FilesystemPermission(
            operations=["write"],
            paths=["/secrets/**"],
            mode="interrupt",
        ),
    ],
    checkpointer=InMemorySaver(),
)
```

当 Agent 试图用 `write_file` 或 `edit_file` 写入 `/secrets/**` 时，系统会暂停执行，请求人工 approve、edit 或 reject。Interrupt mode 会自动接入 human-in-the-loop middleware，并与 `interrupt_on` 合并。因此处理方式与工具调用审批一致。

使用 interrupt mode 时要注意：

- 必须配置 checkpointer；
- 它适合高风险但不一定永远禁止的写操作；
- 审批界面应显示路径、操作类型和待写入内容摘要；
- 审批日志应记录 reviewer、时间和 decision。

## 14.10 Interrupt pattern：路径要锚定

官方文档特别提醒，interrupt pattern 应该用明确的 leading segment 锚定，例如：

- `/secrets/**`
- `/projects/*/secrets/**`

原因是 bulk tools，例如 `ls`、`glob`、`grep`，在搜索子树可能与 interrupt rule 的 anchored prefix 重叠时会触发 interrupt。如果 pattern 完全不锚定，例如 `/**/secrets`，系统会保守地过度触发。

这意味着敏感路径设计应该尽量结构化。不要让 secrets、policies、billing 文件散落在任意层级；应给它们明确路径前缀，方便权限和审批规则可靠匹配。

## 14.11 Read-only memory：长期记忆不一定可写

在 Deep Agent 中，memory 经常通过 backend 路由到 `/memories/`、`/policies/` 等路径。不是所有 memory 都应该让 Agent 写。

例如，用户级 memory 可以由 Agent 更新，但组织级 policy 应该只读：

```python
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend

agent = create_deep_agent(
    model=model,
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
            paths=["/memories/**", "/policies/**"],
            mode="deny",
        ),
    ],
)
```

这个例子同时拒绝写入 `/memories/` 和 `/policies/`。实际系统中可以更细，例如允许 Agent 写用户级 preference，但拒绝写 organization policy。

核心原则是：共享 memory 越多人读取，越应限制写入。否则一个用户或一次 prompt injection 可能把恶意指令写进长期 memory，影响后续所有用户。

## 14.12 Subagent permissions：默认继承，显式替换

Subagents 默认继承父 Agent 的 permissions。如果要给 subagent 不同权限，需要在 subagent spec 中设置 `permissions` 字段。这个字段会完全替换父 Agent 的规则，而不是与父规则合并。

例如，让 `auditor` 只读工作区：

```python
agent = create_deep_agent(
    model=model,
    backend=backend,
    permissions=[
        FilesystemPermission(
            operations=["read", "write"],
            paths=["/workspace/**"],
            mode="allow",
        ),
        FilesystemPermission(
            operations=["read", "write"],
            paths=["/**"],
            mode="deny",
        ),
    ],
    subagents=[
        {
            "name": "auditor",
            "description": "Read-only code reviewer",
            "system_prompt": "Review the code for issues.",
            "permissions": [
                FilesystemPermission(
                    operations=["write"],
                    paths=["/**"],
                    mode="deny",
                ),
                FilesystemPermission(
                    operations=["read"],
                    paths=["/workspace/**"],
                    mode="allow",
                ),
                FilesystemPermission(
                    operations=["read"],
                    paths=["/**"],
                    mode="deny",
                ),
            ],
        }
    ],
)
```

这里 `auditor` 不会继承父 Agent 的 allow write workspace。它只拥有自己声明的 read workspace 和 deny write。设计 subagent 权限时，要牢记：一旦设置，就要写完整规则集。

## 14.13 CompositeBackend 与 sandbox default 的限制

当使用 `CompositeBackend`，并且 default backend 是 sandbox 时，permission paths 必须限定在已知 route prefix 下。原因是 sandbox 支持通过 `execute` 任意运行 shell 命令，路径权限无法阻止 shell 访问文件系统。

例如：

```python
from deepagents.backends import CompositeBackend

composite = CompositeBackend(
    default=sandbox,
    routes={"/memories/": memories_backend},
)

agent = create_deep_agent(
    model=model,
    backend=composite,
    permissions=[
        FilesystemPermission(
            operations=["write"],
            paths=["/memories/**"],
            mode="deny",
        ),
    ],
)
```

这可以工作，因为 `/memories/**` 被明确路由到非 sandbox backend。

但下面这种会抛出 `NotImplementedError`：

```python
create_deep_agent(
    model=model,
    backend=composite,
    permissions=[
        FilesystemPermission(
            operations=["write"],
            paths=["/workspace/**"],
            mode="deny",
        ),
    ],
)
```

因为 `/workspace/**` 会落到 sandbox default，而 sandbox 中 shell 可绕过路径级文件工具限制。`/**` 这类覆盖 default 和 routes 的规则也会报错。

这说明：当 backend 具备任意命令执行能力时，路径 permission 不能被当成完整安全边界。需要 sandbox 级隔离、资源限制、网络策略和 secrets 管理。

## 14.14 Permissions 与 backend policy hooks 的分工

官方建议：当你需要 path-based allow/deny 规则时，使用 `permissions`；当你需要自定义验证逻辑时，使用 backend policy hooks。

| 需求 | 推荐机制 |
| --- | --- |
| 限制 built-in filesystem tools 读写路径 | `FilesystemPermission` |
| 写入前检查内容是否包含敏感信息 | backend policy hook |
| 审计每次文件访问 | backend wrapper 或 policy hook |
| 控制 custom tools 访问文件 | custom tool 内部校验或 backend hook |
| 控制 MCP tools | MCP server 或应用层权限 |
| 限制 shell 命令访问文件 | sandbox policy，不是 FilesystemPermission |

Permissions 是声明式且轻量的。Policy hooks 更灵活，但需要工程实现。生产系统通常两者结合：用 permissions 做清晰路径边界，用 hooks 做审计、内容检查和企业策略。

## 14.15 常见失败模式

**误以为 permissions 覆盖 custom tools**

如果 custom tool 自己打开文件，`FilesystemPermission` 不会拦截。解决方式是在 custom tool 内部检查路径，或让 custom tool 通过受控 backend 访问文件。

**没有 deny fallback**

只写 `/workspace/** allow`，工作区外路径因为没有匹配规则而默认允许。应添加最后一条 `/** deny`。

**规则顺序错误**

宽泛 allow 放在具体 deny 前面，导致敏感文件永远不会被拒绝。具体规则必须靠前。

**把 sandbox 当成普通文件 backend**

Sandbox 有 `execute`，路径级 permissions 无法阻止 shell 命令访问文件。需要在 sandbox 层做隔离。

**Subagent 权限替换不完整**

一旦给 subagent 设置 `permissions`，它会替换父规则。如果只写 deny write，没有写 read allow，读取行为可能因 fallback 规则缺失而过宽或过窄，取决于具体规则。

**Interrupt pattern 太宽**

使用 `/**/secrets` 这类未锚定 pattern，bulk search 工具可能过度触发审批。应使用 `/secrets/**` 或 `/projects/*/secrets/**` 这类前缀。

## 14.16 设计检查表

为 Deep Agent 设计 permissions 时，可以按下面清单检查：

| 问题 | 检查点 |
| --- | --- |
| 版本是否满足 | `deepagents>=0.5.2`，interrupt 需要 `>=0.6.8` |
| 工具范围是否清楚 | 是否只依赖内置 filesystem tools |
| 是否有 deny fallback | allowlist 模式是否最后拒绝 `/**` |
| 规则顺序是否正确 | 具体 deny 是否在宽泛 allow 之前 |
| 敏感文件是否覆盖 | `.env`、secrets、policies、billing 等路径是否保护 |
| memory 是否可写 | 用户 memory 与组织 policy 是否分开 |
| 是否需要 interrupt | 高风险写入是否暂停人工审批 |
| subagent 是否独立权限 | 自定义 permissions 是否完整替换父规则 |
| backend 是否含 sandbox | sandbox default 下路径规则是否只作用于 route prefix |
| custom/MCP tools 是否另行保护 | 是否在工具或 backend hook 中补充权限 |
| 是否有审计 | 文件访问和拒绝是否可追踪 |

## 本章小结

Permissions 为 Deep Agents 的内置文件系统工具提供声明式路径控制。通过 `FilesystemPermission`，你可以允许、拒绝或中断对特定路径的读写操作；通过 first-match-wins，可以构建从严格 allowlist 到精细 deny 的规则集；通过 interrupt mode，可以把敏感写入交给人工审批。

本章最重要的结论是：Permissions 是文件工具层的访问控制，不是完整安全沙箱。它不覆盖 custom tools、MCP tools 和 sandbox shell 命令。生产系统应把 permissions 与 backend policy hooks、sandbox 隔离、secrets 管理和审计系统结合起来，才能形成真正可靠的 Agent 文件访问边界。

## 参考资料

- [Permissions](https://docs.langchain.com/oss/python/deepagents/permissions)
- [Deep Agents Backends](https://docs.langchain.com/oss/python/deepagents/backends)
- [Human-in-the-loop](https://docs.langchain.com/oss/python/deepagents/human-in-the-loop)
- [Deep Agents Memory](https://docs.langchain.com/oss/python/deepagents/memory)
- [Deep Agents Subagents](https://docs.langchain.com/oss/python/deepagents/subagents)
- [Deep Agents Sandboxes](https://docs.langchain.com/oss/python/deepagents/sandboxes)
