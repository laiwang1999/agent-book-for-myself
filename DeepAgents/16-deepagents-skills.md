# 第 16 章 Skills：可复用能力包与渐进式上下文加载

## 导读

这一章对应 Deep Agents 官方文档中的 Skills 页面。前一章讨论了 memory：哪些长期信息应跨 conversation 保留。本章讨论另一类长期能力：skills。Skills 把领域知识、工作流、最佳实践、脚本、参考资料和模板打包成可复用目录，让 Agent 在需要时按需加载，而不是每次启动都把全部说明塞进 system prompt。

Skills 的核心机制是 progressive disclosure。Agent 启动时只看到每个 skill 的 `name` 和 `description`；当任务与某个 skill 匹配时，才读取完整 `SKILL.md`；如果 `SKILL.md` 指向 `scripts/`、`references/` 或 `assets/`，Agent 再按需读取或执行这些支持文件。这样既能保留专业能力，又能避免上下文膨胀。

本章会把官方页面整理为一套 skill 设计与治理指南：先解释目录结构和加载机制，再讲如何写有效 skill、如何组织资源、如何用 backend 远程加载、如何按用户或租户选择 skill、如何控制 skill 权限，以及如何让 skill 中的脚本进入 sandbox 执行。

## 16.1 本章要解决的问题

当 Agent 项目变复杂后，开发者经常反复给模型同一类指令：

- “处理 PDF 时要先抽取表格，再检查表单字段。”
- “做代码审查时要按安全、性能、可维护性分组。”
- “回答 LangGraph 问题时先读取文档索引，再选 2-4 个相关页面。”
- “生成报告时要遵循某个格式和术语表。”
- “执行数据转换时要运行固定脚本，而不是让模型临时写逻辑。”

如果这些说明每次都写进 prompt，会浪费 token，也难以维护。如果完全依赖模型记忆，又不稳定。Skills 的作用就是把重复、详细、可复用的能力沉淀为本地或远程文件包，让 Agent 在任务相关时自己发现和加载。

## 16.2 Skill 是什么

一个 skill 是一个目录，目录中必须包含 `SKILL.md`，也可以包含支持资源。

典型结构：

```text
skills/
  langgraph-docs/
    SKILL.md
    scripts/
    references/
    assets/
```

`SKILL.md` 由两部分组成：

1. YAML frontmatter：至少包含 `name` 和 `description`；
2. Markdown body：包含 Agent 激活该 skill 后应遵循的指令。

示例：

```text
---
name: langgraph-docs
description: Use this skill for requests related to LangGraph in order to fetch relevant documentation to provide accurate, up-to-date guidance.
---

Title: langgraph-docs

Overview:

This skill explains how to access LangGraph documentation to help answer questions and guide implementation.

Instructions:

1. Fetch the documentation index.
2. Select relevant documentation.
3. Fetch and synthesize the answer.
```

Deep Agent skills 遵循 Agent Skills specification。`name` 必须与父目录名匹配，并且应使用小写字母、数字和连字符。

## 16.3 Usage：把 skills 路径传给 Agent

创建 Agent 时，通过 `skills=` 传入 skill source paths：

```python
from deepagents import create_deep_agent
from deepagents.backends.filesystem import FilesystemBackend

backend = FilesystemBackend(root_dir="./my-project")

agent = create_deep_agent(
    model="anthropic:claude-sonnet-4-6",
    backend=backend,
    skills=["./my-project/skills/"],
)
```

`skills` 是 `list[str]`。路径必须使用 forward slashes，并且相对于 backend root。

几个关键规则：

- 如果省略 `skills`，不会加载任何 skill；
- 使用默认 `StateBackend` 时，需要在 `invoke(files={...})` 中提供 skill 文件，且要用 `create_file_data()` 格式化内容，不能直接传 raw string；
- 使用 `FilesystemBackend` 时，skills 从 `root_dir` 下的磁盘路径读取；
- 多个 skill source 中出现同名 skill 时，后面的 source 优先，last one wins。

Last one wins 很适合做分层覆盖。例如先加载全局基础 skills，再加载项目级 skills，让项目级版本覆盖通用版本。

## 16.4 Progressive disclosure：三层加载机制

Skills 的核心是 progressive disclosure。Agent 不会一开始就读取所有 skill 内容，而是分层加载。

| Level | 加载内容 | 何时加载 |
| --- | --- | --- |
| Level 1 | `SKILL.md` frontmatter 中的 name 和 description | Agent startup，每个已配置 skill 都加载 |
| Level 2 | 完整 `SKILL.md` body | 当 Agent 判断任务需要该 skill 时 |
| Level 3 | `scripts/`、`references/`、`assets/` 等支持文件 | 激活后，根据 `SKILL.md` 指令按需读取或执行 |

在 Deep Agents 中，`SkillsMiddleware` 负责前两层：

- Discovery：扫描配置的 skill paths，解析 frontmatter，把 name 和 description 注入 system prompt；
- Read：当 Agent 激活 skill 时，通过 `read_file` 读取完整 `SKILL.md`；
- Execute：激活后，Agent 按 `SKILL.md` 指令读取支持文件或运行脚本。

这解释了为什么 description 很重要。启动时，模型只看得到 description；如果 description 太模糊，Agent 可能不会激活正确 skill。

## 16.5 什么时候应该写 skill

当你发现自己反复给 Agent 同一套详细说明时，就应该考虑把它写成 skill。

Skills 特别适合：

| 类型 | 示例 |
| --- | --- |
| Step-by-step workflows | 发布流程、代码审查、论文检索、报告生成 |
| Domain-specific knowledge | 数据库查询规范、产品术语、法律或财务流程 |
| Instructions with executable code | API 客户端、数据转换脚本、校验工具 |
| Guidelines | 输出格式、风格指南、测试要求、guardrails |

不适合写成 skill 的内容：

- 每次 conversation 都必须加载的短规则，应放 memory；
- 简单一次性指令，不值得沉淀；
- 需要模型调用外部系统的程序动作，应优先做 tool；
- 大型原始知识库，应该做检索或参考文件，而不是塞进 `SKILL.md`。

## 16.6 写有效 skill：description 决定是否被激活

`description` 是 skill 发现阶段最重要的字段。它应该同时说明：

- skill 做什么；
- 什么时候使用；
- 用户可能使用哪些关键词触发；
- 它与相邻 skills 有什么区别。

好的 description：

```yaml
description: >-
  Extract text and tables from PDF files, fill PDF forms, and merge
  multiple PDFs. Use when working with PDF documents or when the user
  mentions PDFs, forms, or document extraction.
```

差的 description：

```yaml
description: Helps with PDFs.
```

后者太泛，模型无法可靠判断何时使用。如果多个 skills 的 description 重叠，Agent 可能激活错误 skill，或在多个 skill 之间犹豫。遇到重叠时，应区分边界，或者合并相关能力。

## 16.7 写有效 skill：保持 `SKILL.md` 聚焦

官方建议保持 frontmatter 简洁，`SKILL.md` body 控制在合理大小内。页面中给出的实践建议包括：body 尽量小于 5,000 tokens；Agent Skills specification 也建议 `SKILL.md` 不要超过 500 行。

当说明变长时，不要继续堆在 `SKILL.md` 中，而应把详细资料移到 `references/`：

```text
skills/
  data-pipeline/
    SKILL.md
    references/
      schema-reference.md
      error-codes.md
```

`SKILL.md` 应包含可执行指令，而不是百科全书。一个好的 `SKILL.md` 通常包括：

- 多步骤 workflow；
- 选择不同路径的决策条件；
- 成功输出示例；
- 需要处理的 edge cases；
- 何时读取哪个 reference；
- 何时运行哪个 script。

## 16.8 Supporting resources：scripts、references、assets

Skill 目录可以包含任意额外文件。Agent 不会在 discovery 或 activation 时自动读取这些文件，只有当 `SKILL.md` 指令要求时才会读取或执行。

官方定义了三个常见目录：

| 目录 | 用途 | 示例 |
| --- | --- | --- |
| `scripts/` | 可执行代码 | API client、数据转换、校验脚本 |
| `references/` | 按需阅读的补充文档 | schema、error codes、领域指南 |
| `assets/` | 静态资源 | 模板、图片、lookup table、配置样例 |

引用支持文件时，应使用相对 skill root 的路径，并说明文件内容与使用时机：

```markdown
For API details, see [the API patterns guide](references/api-patterns.md).

To extract tables from a PDF, run:

```text
scripts/extract.py
```
```

支持文件应保持一层引用，避免深层 reference chain。否则 Agent 需要多次读取才能找到关键资料，增加上下文和失败概率。

## 16.9 Backends 与远程 skill loading

Skills 可以存放在不同 backend 中：

| Backend | 适合场景 |
| --- | --- |
| `StateBackend` | 当前 thread 临时注入 skills，例如从 URL 加载示例 skill |
| `StoreBackend` | 跨 thread、跨用户或租户持久化 skill library |
| `FilesystemBackend` | 从磁盘项目目录读取 skills |

使用 `StateBackend` 时，需要通过 `invoke(files={...})` 把 skill 文件注入当前 state filesystem，并用 `create_file_data()` 包装内容。

使用 `StoreBackend` 时，可以把 skill 文件写入 LangGraph Store，例如 key 为 `/skills/langgraph-docs/SKILL.md`，value 包含 `content` 和 `encoding`。这种方式适合远程 skill library 或多租户 skill 管理。

使用 `FilesystemBackend` 时，skills 从本地磁盘读取，适合本地开发和项目内 skills。

需要注意：SDK 不会自动扫描 CLI 目录，例如 `~/.deepagents/...` 或 `~/.agents/...`。如果想模拟 CLI-style layering，需要显式把所有 source paths 按从低到高优先级传给 `skills`。

## 16.10 Runtime skill loading：按用户或请求选择 skill

当 skill 很多时，不应让所有用户或所有任务都看到同一套 skills。官方给出两种方式。

第一种是 dynamic skill lists。创建 Agent 前，根据用户角色、租户或请求类型构造 `skills` 数组：

```python
from deepagents import create_deep_agent

SKILLS_BY_ROLE = {
    "engineering": ["/skills/code-review/", "/skills/testing/", "/skills/deployment/"],
    "data": ["/skills/sql-analysis/", "/skills/visualization/", "/skills/data-pipeline/"],
    "support": ["/skills/ticket-triage/", "/skills/runbook/"],
}

def create_agent_for_user(user_role: str):
    return create_deep_agent(
        model="anthropic:claude-sonnet-4-6",
        skills=SKILLS_BY_ROLE.get(user_role, []),
    )
```

第二种是 namespaced skills。把 `/skills/` 路由到 `StoreBackend`，namespace 按 assistant、user 或 tenant 生成：

```python
from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend

agent = create_deep_agent(
    model="anthropic:claude-sonnet-4-6",
    skills=["/skills/"],
    backend=CompositeBackend(
        default=StateBackend(),
        routes={
            "/skills/": StoreBackend(
                namespace=lambda rt: (
                    rt.server_info.assistant_id,
                    rt.server_info.user.identity,
                ),
            ),
        },
    ),
)
```

Dynamic list 适合基于角色筛选路径；namespaced skills 适合每个用户或租户拥有完全独立的 skill library。

## 16.11 Skills for subagents：继承规则要明确

Subagent 的 skill 继承规则与工具、权限类似，但更容易被误解：

- General-purpose subagent 会自动继承主 Agent 的 skills；
- Custom subagents 不会继承主 Agent 的 skills；
- Custom subagent 必须在自己的定义中显式添加 `skills`；
- Skill state 完全隔离，主 Agent 已加载的 skill 对 subagent 不可见，subagent 加载的 skill 也不会回传给主 Agent。

示例：

```python
research_subagent = {
    "name": "researcher",
    "description": "Research assistant with specialized skills",
    "system_prompt": "You are a researcher.",
    "tools": [web_search],
    "skills": ["/skills/research/", "/skills/web-search/"],
}

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    skills=["/skills/main/"],
    subagents=[research_subagent],
)
```

这个配置中，主 Agent 和 general-purpose subagent 拿到 `/skills/main/`，而 researcher 只拿到自己的 research 和 web-search skills。

## 16.12 Skill permissions：可见性、写入和审批

生产系统通常需要控制三件事：

1. 每个用户可以看到哪些 skills；
2. Agent 是否可以修改 skill files；
3. 修改 skill files 是否需要人工审批。

可见性由 `skills` 参数和 backend routing 控制；访问权限由 filesystem permissions 控制；审批由 `interrupt_on` 或 `FilesystemPermission(mode="interrupt")` 控制。

共享 curated library 时，可以把 `/skills/` 路由到组织级 `StoreBackend`，再拒绝写入：

```python
from deepagents import FilesystemPermission, create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    backend=CompositeBackend(
        default=StateBackend(),
        routes={
            "/skills/": StoreBackend(
                namespace=lambda rt: ("curated-skills", rt.context.org_id),
            ),
        },
    ),
    skills=["/skills/"],
    permissions=[
        FilesystemPermission(
            operations=["write"],
            paths=["/skills/**"],
            mode="deny",
        ),
    ],
)
```

如果允许 Agent 修改 personal skills，但禁止改 shared skills，可以用路径拆分：

```python
agent = create_deep_agent(
    model="anthropic:claude-sonnet-4-6",
    backend=CompositeBackend(
        default=StateBackend(),
        routes={
            "/skills/shared/": StoreBackend(
                namespace=lambda rt: ("curated-skills", rt.context.org_id),
            ),
            "/skills/personal/": StoreBackend(
                namespace=lambda rt: (
                    "user-skills",
                    rt.server_info.user.identity,
                ),
            ),
        },
    ),
    skills=["/skills/shared/", "/skills/personal/"],
    permissions=[
        FilesystemPermission(
            operations=["write"],
            paths=["/skills/shared/**"],
            mode="deny",
        ),
    ],
)
```

如果写 skill 需要审批，把 write mode 改为 `interrupt`，并配置 checkpointer。

## 16.13 Execute code with skills：从被动说明到主动能力

没有代码执行时，skills 是被动的：Agent 阅读指令，然后用已有工具完成任务。加入 `scripts/` 后，skills 可以变成主动能力：Agent 运行经过测试的脚本，而不是每次临时生成逻辑。

适合放脚本的场景包括：

- 数据转换；
- API 集成；
- 合规检查；
- 文件解析；
- CLI 调用；
- 输出验证；
- 重复性工作流。

示例目录：

```text
skills/
  arxiv-search/
    SKILL.md
    scripts/
      search.py
```

`SKILL.md` 中应明确告诉 Agent 何时运行脚本：

```markdown
1. Run `scripts/search.py` with the user's query as an argument.
2. Parse the results and present them with title, authors, abstract summary, and link.
3. If the user asks for more detail on a specific paper, fetch the full abstract.
```

脚本应自包含，或清楚说明依赖；错误消息要可理解；边界情况要处理得稳定。

## 16.14 Sandbox scripts：skill 文件不一定在 sandbox 里

Agent 可以从任意 backend 读取 scripts，但要执行脚本，必须有 shell。只有 sandbox backends 提供隔离的执行环境。

这里有一个关键限制：如果 skill 文件存储在 sandbox 外部，例如 StoreBackend 或远程存储，它们不会自动出现在 sandbox 容器内部。Agent 需要先把 skill files 复制进 sandbox，才能运行脚本或访问资源。

官方建议用 custom middleware 做同步：

- `before_agent`：从 backend 读取 skill files，上传到 sandbox；
- `after_agent`：从 sandbox 下载更新或新增的 skill files，写回 backend。

这种模式适合需要执行 skill scripts 的生产 Agent。否则 Agent 可能能读取 `SKILL.md`，却在运行 `scripts/foo.py` 时找不到文件。

安全上还要注意：同步到 sandbox 的文件名必须检查，拒绝 `..`、`*`、`?` 等危险字符，避免路径穿越或 glob injection。

## 16.15 Skills、memory、tools 的区别

官方页面给出一个对比，可以整理如下：

| 项目 | Skills | Memory | Tools |
| --- | --- | --- | --- |
| 目的 | 按需加载的能力与工作流 | 启动时加载或长期持久的上下文 | Agent 可调用的程序动作 |
| 加载方式 | progressive disclosure，只在相关时读取 | 通常启动加载 | 每轮都可用 |
| 形式 | 命名目录中的 `SKILL.md` | `AGENTS.md` 或 memory files | 绑定到 Agent 的函数 |
| 分层 | user、project，last wins | user、project，combined | Agent 创建时定义 |
| 适用 | 任务特定、较大、可复用流程 | 始终相关的偏好和规则 | 需要程序化动作或访问外部系统 |

边界并不是绝对的。随着 Agent 使用，skills 也可以作为 progressive-disclosure memory：Agent 将新的操作流程沉淀为 skill，未来在相关任务中按需调用。

## 16.16 Troubleshooting：常见失败模式

**Skill 没有被激活**

通常是 description 太模糊，或多个 skill description 重叠。应让 description 写清做什么、何时用、匹配关键词，并减少重叠。也要确认 skill 路径确实传给了 `skills`。

**启动时看不到 skill**

检查路径是否使用 forward slashes，是否相对 backend root；使用 `StateBackend` 时是否在 `invoke(files={...})` 中传入 `create_file_data()`；检查 `SKILL.md` frontmatter 是否有效；确认文件没有超过 10 MB；检查 later source 是否覆盖了 earlier source。

**支持文件找不到**

Agent 不会自动发现 references、scripts、assets。必须在 `SKILL.md` 中引用它们，并说明何时使用。路径应相对 skill root，且文件确实存在。

**脚本无法运行**

Agent 能读取脚本不代表能执行。执行脚本需要 sandbox backend。若 skill 存在 sandbox 外，还需要同步到 sandbox。

**Subagent 访问不到 skill**

Custom subagents 不继承主 Agent skills。需要在 subagent 定义中显式配置 `skills`。General-purpose subagent 会自动继承。

## 16.17 设计检查表

设计 Deep Agent skills 时，可以用下面清单：

| 问题 | 检查点 |
| --- | --- |
| 是否适合 skill | 是否是重复、详细、可复用的工作流或领域能力 |
| frontmatter 是否清晰 | `name` 是否匹配目录，`description` 是否具体 |
| body 是否聚焦 | 是否避免把大参考资料塞进 `SKILL.md` |
| 支持文件是否按需 | scripts、references、assets 是否被明确引用 |
| skill 数量是否过多 | 相关能力是否应合并，避免 description 重叠 |
| backend 是否合适 | 本地磁盘、StateBackend、StoreBackend 是否匹配场景 |
| 多租户是否隔离 | 是否用 user、assistant、tenant namespace |
| shared skills 是否只读 | 是否通过 permissions 拒绝写 `/skills/shared/**` |
| personal skills 是否可写 | 是否路由到用户级 backend |
| 写入是否需要审批 | 是否使用 `mode="interrupt"` 或 `interrupt_on` |
| 脚本是否可执行 | 是否有 sandbox，是否同步 skill files 到 sandbox |
| subagent 是否配置 | custom subagent 是否显式声明自己的 skills |
| 是否可观测 | 是否用 trace 查看 discovery、`read_file` 和支持文件访问 |

## 本章小结

Skills 是 Deep Agents 中管理可复用能力的核心机制。它通过 progressive disclosure 把上下文分成三层：启动时只加载 name 和 description，任务相关时读取 `SKILL.md`，需要时再读取或执行 supporting resources。这样可以让 Agent 拥有大量领域能力，而不让 system prompt 被所有细节挤满。

本章最重要的结论是：skill 不是长 prompt 的另一个名字，而是有目录结构、发现机制、资源边界、权限策略和执行环境的能力包。好的 skill 依赖具体 description、聚焦的 `SKILL.md`、按需资源、清晰 backend、明确权限和可观测 trace。生产系统还需要区分 shared skills 与 personal skills，并在涉及写入或脚本执行时加入审批与 sandbox。

## 参考资料

- [Skills](https://docs.langchain.com/oss/python/deepagents/skills)
- [Agent Skills specification](https://agentskills.io)
- [LangChain Skills repository](https://github.com/langchain-ai/langchain-skills)
- [Deep Agents Memory](https://docs.langchain.com/oss/python/deepagents/memory)
- [Deep Agents Backends](https://docs.langchain.com/oss/python/deepagents/backends)
- [Deep Agents Permissions](https://docs.langchain.com/oss/python/deepagents/permissions)
- [Deep Agents Subagents](https://docs.langchain.com/oss/python/deepagents/subagents)
- [Deep Agents Sandboxes](https://docs.langchain.com/oss/python/deepagents/sandboxes)
