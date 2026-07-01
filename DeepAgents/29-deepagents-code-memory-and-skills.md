# 第 29 章 Memory and Skills：让 Deep Agents Code 记住项目并按需加载能力

## 导读

这一章对应 Deep Agents Code 文档中的 Memory and Skills 页面。上一章把 `dcode` 作为终端 coding agent 做了总览：它能读写文件、执行命令、调用 subagents、使用 MCP tools，并通过 goals、rubrics 和 approvals 管理工作过程。本章进一步解释 `dcode` 如何长期适应用户和项目：memory 与 skills。

在真实代码库中，Agent 不能每次都从零开始理解项目。它需要记住团队偏好、代码风格、架构约定、部署流程、测试习惯，也需要在特定任务中调用专门的工作流、参考文档和脚本。Deep Agents Code 用两套机制解决这个问题：memory 负责持续记忆，skills 负责按需加载的专业能力。

本章会围绕一个核心问题展开：哪些信息应该放进 memory，哪些信息应该写成 skill？然后再讲 `AGENTS.md`、自动 memory、全局与项目级记忆、skill 创建、community skills、skill discovery、会话中调用 skill，以及启动时直接使用 skill。

## 29.1 本章要解决的问题

开发者与 coding agent 长期协作时，会不断产生上下文：

- 这个项目用什么代码风格；
- API 字段命名是 `snake_case` 还是 `camelCase`；
- 测试应该怎么运行；
- 哪些目录不能随便改；
- code review 应该关注哪些风险；
- 生成报告或迁移脚本有固定流程；
- 团队有哪些项目专用规范；
- 用户希望 Agent 用什么沟通风格。

如果这些内容每次都靠用户重新说明，Agent 的使用成本会很高。如果全部塞进系统提示，又会导致上下文臃肿，且任务无关信息太多。Memory and Skills 的价值，就是把长期上下文分层：稳定、普遍的偏好进入 memory；任务型、可复用的专业流程进入 skill。

## 29.2 Memory 与 Skills 的核心区别

官方文档给出了两种主要定制方式：

| 机制 | 适合内容 | 加载方式 | 典型例子 |
| --- | --- | --- | --- |
| Memory | 一般 coding style、偏好、学到的项目约定 | 自动或按需读取，`AGENTS.md` 会在启动时加载 | 命名规范、沟通风格、项目架构摘要 |
| Skills | 可复用的任务能力、工作流、最佳实践、参考资料 | 启动时只读取 name/description，匹配任务后再读完整 `SKILL.md` | code review、web research、security audit、report writing |

两者不是绝对分离，而是一个连续谱。简单判断是：如果信息应该长期影响 Agent 的默认行为，放 memory；如果它是某类任务才需要的流程、工具或参考资料，写成 skill。

可以把关系理解为：

```mermaid
flowchart LR
    User["用户长期协作"] --> Memory["Memory<br/>长期偏好与项目知识"]
    User --> Skills["Skills<br/>按需任务能力"]
    Memory --> Agent["Deep Agents Code"]
    Skills --> Agent
    Agent --> Work["代码修改、审查、研究、报告"]
```

## 29.3 `/remember`：显式触发记忆与技能更新

Deep Agents Code 支持 `/remember` 命令，用来显式提示 Agent 从当前对话更新 memory 和 skills。

这条命令适合在以下时机使用：

- 用户刚刚解释了一条项目规范；
- Agent 做错后，用户给出了需要长期记住的反馈；
- 某个任务形成了可复用流程；
- 用户希望把当前上下文沉淀为后续会话可用的知识；
- 项目中出现了新的测试、部署或代码生成约定。

`/remember` 的价值在于把临时对话变成长期资产。否则，很多重要经验会停留在当前 thread 中，换一个会话后就丢失。

## 29.4 Automatic memory：自动记忆如何工作

随着用户使用 Agent，`dcode` 会将信息自动存入：

```text
~/.deepagents/<agent_name>/memories/
```

这些 memory 文件是 Markdown 文件，按主题组织，并使用描述性文件名。例如：

```text
~/.deepagents/backend-dev/memories/
├── api-conventions.md
├── database-schema.md
└── deployment-process.md
```

官方页面将自动 memory 概括为 memory-first protocol：

| 阶段 | 含义 |
| --- | --- |
| Research | 开始任务前搜索 memory，寻找相关上下文 |
| Response | 执行中不确定时检查 memory |
| Learning | 自动保存新信息，供未来会话使用 |

例如用户在 `backend-dev` agent 中说明：

```text
Our API uses snake_case and includes created_at/updated_at timestamps
```

未来再让 Agent 创建 `/users` endpoint 时，它可以自动应用这些约定，而不需要用户重复提醒。

## 29.5 `AGENTS.md`：启动时总是加载的上下文

`AGENTS.md` 是 Deep Agents Code 中最直接的持久上下文文件。它会在 session start 时加载，并追加到 system prompt 中。

官方文档区分两种 `AGENTS.md`：

| 类型 | 路径 | 加载条件 |
| --- | --- | --- |
| Global | `~/.deepagents/<agent_name>/AGENTS.md` | 每次使用该 agent 都加载 |
| Project | `.deepagents/AGENTS.md` | 在对应 git project root 中运行时加载 |

`AGENTS.md` 适合放那些应该一开始就影响 Agent 行为的规则。例如：

- 沟通风格；
- 全局代码偏好；
- 项目架构说明；
- 重要目录边界；
- 测试命令；
- 禁止修改的文件；
- PR 或 review 习惯。

因为它启动时总是加载，所以不要把大量低频参考资料全部塞进去。过长的 `AGENTS.md` 会占用上下文，也会让 Agent 在无关任务中受到噪声干扰。

## 29.6 Additional memory files：结构化项目知识

除了 `AGENTS.md`，也可以在 `.deepagents/` 下放更多结构化 memory 文件。但有一个重要规则：必须在 `AGENTS.md` 中引用这些额外文件，Agent 才会知道它们存在。

换句话说，额外 memory 文件不是默认启动时全部读取。它们更像可引用的项目知识库：

```text
.deepagents/
├── AGENTS.md
├── architecture.md
├── deployment.md
└── testing.md
```

`AGENTS.md` 可以写明：

```markdown
项目架构细节见 `.deepagents/architecture.md`。
部署流程见 `.deepagents/deployment.md`。
测试策略见 `.deepagents/testing.md`。
```

这样做的好处是：启动上下文保持简洁，但 Agent 在需要时可以读取更细的资料。

## 29.7 Global 与 Project `AGENTS.md` 的选择

官方文档给出了清晰边界。

Global `AGENTS.md` 适合：

- 用户个性和沟通风格；
- 跨项目通用的编码偏好；
- 通用格式要求；
- 通用工具使用习惯；
- 不随项目变化的方法论。

Project `AGENTS.md` 适合：

- 项目专用上下文；
- 架构和设计模式；
- 代码库特定 conventions；
- 测试策略；
- 部署流程；
- 团队规范；
- 项目结构说明。

一个实用原则是：如果这个规则换一个项目也成立，放 global；如果只对当前 repo 成立，放 project。

## 29.8 Skills：按需加载的专业能力

Skills 将 domain expertise 打包成可复用目录。它可以包含：

- 工作流说明；
- 最佳实践；
- 参考文档；
- 脚本；
- 模板；
- 示例；
- 特定任务的约束和检查清单。

Deep Agent skills 遵循 Agent Skills specification。每个 skill 的入口是 `SKILL.md`。启动时，Deep Agents Code 只读取每个 `SKILL.md` frontmatter 中的 name 和 description。只有当任务匹配 skill description 时，Agent 才读取完整 skill 文件并执行其中说明。

这种设计避免了一个常见问题：把所有技能说明全部塞进上下文。Skills 的核心价值是 progressive disclosure，也就是先发现，再按需加载。

## 29.9 创建 skill

可以用 `dcode skills create` 创建用户级 skill：

```bash
dcode skills create test-skill
```

也可以创建项目级 skill：

```bash
dcode skills create test-skill --project
```

生成结构通常是：

```text
skills/
└── test-skill
    └── SKILL.md
```

创建后，需要编辑 `SKILL.md`，写入 skill 的说明、适用场景和执行规则。也可以在 skill 目录中加入 scripts、references、templates 等支持资源。

用户级 skill 更适合个人长期复用；项目级 skill 更适合当前代码库或团队共享。

## 29.10 复制与安装 community skills

除了用命令创建，也可以直接复制已有 skill 到 agent 的技能目录：

```bash
mkdir -p ~/.deepagents/<agent_name>/skills
cp -r examples/skills/web-research ~/.deepagents/<agent_name>/skills/
```

还可以使用 Vercel 的 Skills CLI 安装 community Agent Skills：

```bash
npx skills add vercel-labs/agent-skills --skill web-design-guidelines -a deepagents -g -y
npx skills ls -a deepagents -g
```

官方说明中有一个重要细节：global installs 目标是默认 `agent` 目录，即：

```text
~/.deepagents/agent/skills/
```

如果你使用的是自定义 agent name，那么要么使用 project-level install，要么手动把 skill symlink 到：

```text
~/.deepagents/{your-agent}/skills/
```

这能避免“我明明安装了 skill，但当前 agent 发现不了”的问题。

## 29.11 Skill discovery 路径与优先级

Deep Agents Code 启动时会从多个目录加载 skills：

```text
~/.deepagents/<agent_name>/skills/
~/.agents/skills/
.deepagents/skills/
.agents/skills/
~/.claude/skills/          (experimental)
.claude/skills/            (experimental)
```

项目级 skills 的项目根目录通过包含 `.git` 的目录识别。

当存在重复 skill name 时，后加载、优先级更高的目录会覆盖较早目录中的同名 skill。这个机制让项目可以覆盖全局 skill，也允许用户在不同环境中使用同名但规则不同的 skill。

在工程上，建议避免随意重名。如果确实需要覆盖，应在项目 `AGENTS.md` 或文档中说明原因，否则 Agent 使用哪个 skill 可能不直观。

## 29.12 会话中调用 skill

在 interactive session 中，可以通过 slash command 直接调用 skill：

```text
/skill:code-review
/skill:code-review review the auth module
```

调用时，skill 的 `SKILL.md` instructions 会注入 prompt，并附带用户传入的参数。

这种方式适合用户明确知道要使用哪个 skill 的场景。例如：

- 对当前 patch 做 code review；
- 用固定模板写日报；
- 运行某个项目专用排查流程；
- 按安全审查 skill 检查认证模块。

直接调用 skill 的好处是减少触发歧义。即使任务描述没有完全匹配 description，用户也可以显式指定。

## 29.13 启动时调用 skill

`--skill` flag 可以在启动时立即调用 skill，支持 interactive 和 non-interactive 两种模式。

打开 TUI 并立即运行 skill：

```bash
dcode --skill code-review
```

启动时传入请求：

```bash
dcode --skill code-review -m "review the auth module"
```

通过 pipe 把内容交给 skill：

```bash
cat diff.txt | dcode --skill code-review
cat diff.txt | dcode --skill code-review -m "focus on security"
```

headless 运行 skill：

```bash
dcode --skill code-review -n "review this patch"
dcode --skill code-review -n "review this patch" -q
```

需要注意：`--skill` 与 `--quiet` 或 `--no-stream` 组合时，必须使用 `-n` non-interactive mode。

## 29.14 查看 skills

可以用以下命令列出或查看 skills：

```bash
dcode skills list
dcode skills list --project
dcode skills info test-skill
dcode skills info test-skill --project
```

这些命令适合排查 skill 是否被发现、是否在用户级还是项目级目录、frontmatter 是否正确、description 是否能触发任务匹配。

当某个 skill 没有按预期生效时，应优先检查：

- skill 是否在 discovery 路径中；
- 当前是否在 git project root 内；
- skill name 是否与其他目录重名；
- `SKILL.md` frontmatter 是否正确；
- description 是否足够明确；
- 是否需要 `/reload` 重新发现。

## 29.15 Memory 与 Skills 的选择指南

可以用下面的表来做决策：

| 问题 | 更适合 Memory | 更适合 Skill |
| --- | --- | --- |
| 是否长期影响默认行为 | 是 | 不一定 |
| 是否只在特定任务中需要 | 通常不是 | 是 |
| 是否包含较长参考资料 | 不建议直接放启动上下文 | 可以放 references |
| 是否需要脚本或模板 | 少见 | 常见 |
| 是否应该自动应用 | 是 | 视任务匹配而定 |
| 是否需要用户显式调用 | 通常不需要 | 可以 `/skill:<name>` |

典型 memory：

- “这个团队所有 API 都使用 snake_case。”
- “用户喜欢先给结论，再给证据。”
- “当前项目测试命令是 `uv run pytest`。”

典型 skill：

- “做安全 code review 时，按认证、权限、输入校验、日志泄露顺序检查。”
- “写周报时使用固定结构和语气。”
- “迁移数据库时必须先生成 schema diff，再写 rollback plan。”

## 29.16 常见失败模式

第一个失败模式是把所有知识都写进 `AGENTS.md`。这会导致启动上下文臃肿，任务无关信息干扰 Agent。更好的方式是：`AGENTS.md` 只放索引和高频规则，长文档放额外 memory 或 skill references。

第二个失败模式是把一次性偏好写成 skill。比如“回答用中文”是默认行为，更适合 memory；没有必要每次靠 skill 触发。

第三个失败模式是 skill description 写得太模糊。启动时只读取 name 和 description，如果 description 不能准确描述适用场景，Agent 很难正确发现它。

第四个失败模式是安装了 global skill，却使用自定义 agent name。global install 默认进入 `~/.deepagents/agent/skills/`，自定义 agent 不一定能发现。

第五个失败模式是项目额外 memory 文件没有在 `AGENTS.md` 中引用。这样 Agent 启动时不会知道这些文件存在。

## 29.17 与前面章节的关系

本章是第 28 章 Deep Agents Code 总览的深入展开。上一章提到 `dcode` 支持 memory 和 skills，本章解释它们的目录结构、加载机制和使用命令。

它也呼应第 15 章 Memory 与第 16 章 Skills：SDK 级别的 memory/skills 是底层能力，Deep Agents Code 则把这些能力产品化为 `AGENTS.md`、`.deepagents/`、`dcode skills` 命令和 `/skill:<name>` 工作流。

对于长期使用 coding agent 的团队来说，memory 和 skills 是从“每次重新解释”走向“持续协作”的关键。

## 本章小结

Deep Agents Code 用 memory 和 skills 解决长期上下文管理问题。Memory 适合保存持续影响行为的偏好、项目约定和 learned conventions；skills 适合保存按需加载的任务工作流、最佳实践、参考资料和脚本。

`AGENTS.md` 是启动时总是加载的核心记忆文件，分为 global 和 project 两类。额外 memory 文件需要在 `AGENTS.md` 中引用，Agent 才会知道它们存在。Skills 则通过 `SKILL.md` frontmatter 进行发现，任务匹配后再读取完整说明，也可以通过 `/skill:<name>` 或 `--skill` 显式调用。

读完本章后，读者应该理解：Memory 让 Agent 记住“我和这个项目是谁”，Skills 让 Agent 在需要时拿出“完成某类任务的方法”。两者结合，才能让 `dcode` 从一次性助手变成可持续演进的工程协作者。

## 参考资料

- https://docs.langchain.com/oss/python/deepagents/code/memory-and-skills
- https://docs.langchain.com/oss/python/deepagents/code/overview
- https://docs.langchain.com/oss/python/deepagents/memory
- https://docs.langchain.com/oss/python/deepagents/skills
- https://docs.langchain.com/oss/python/deepagents/skills#skills-memory-and-tools
- https://agents.md/
- https://agentskills.io/
- https://github.com/vercel-labs/skills
