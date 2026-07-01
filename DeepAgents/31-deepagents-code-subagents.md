# 第 31 章 Code Subagents：用 `AGENTS.md` 为 Deep Agents Code 定义专用子 Agent

## 导读

这一章对应 Deep Agents Code 文档中的 Use subagents in Deep Agents Code 页面。前面章节已经介绍了 Deep Agents SDK 中的 subagents，以及 `dcode` 作为终端 coding agent 的整体能力。本章聚焦 `dcode` 中更轻量的 subagent 定义方式：用目录里的 `AGENTS.md` 文件声明自定义同步 subagents。

在 Deep Agents Code 中，subagent 不是必须通过 Python 代码注册。你可以在项目或用户目录中创建一个 subagent 文件夹，并在其中放置带 YAML frontmatter 的 `AGENTS.md`。`dcode` 会发现这些 subagents，并在需要时把任务委派给它们。

本章会解释 subagent 文件路径、frontmatter 字段、system prompt 的来源、project 与 user subagents 的优先级、model override，以及这种配置方式与 SDK 直接定义 subagents 的差异。

## 31.1 本章要解决的问题

Coding agent 在复杂任务中经常需要拆分职责。主 Agent 可能负责任务协调，而某些子任务更适合交给专门角色：

- research subagent 负责搜索和整理资料；
- code review subagent 负责检查风险；
- test subagent 负责定位失败测试；
- documentation subagent 负责撰写说明；
- general-purpose subagent 负责低成本多步任务。

如果每次都要改 SDK 代码才能定义 subagent，配置成本会偏高。Deep Agents Code 提供的 `AGENTS.md` 文件方式，让用户可以像管理 memory、skills 一样管理 subagents。

## 31.2 当前限制：只支持 synchronous subagents

官方文档明确说明：Deep Agents Code 目前不支持 async subagents。

这意味着本章讨论的是 synchronous subagents，也就是主 Agent 通过 delegation 调用子 Agent，并等待它完成后再继续当前流程。它不涉及第 12 章讲过的 async subagents 生命周期、后台任务管理或异步状态检查。

这个限制在工程上很重要。如果你需要 `start_async_task`、`check_async_task`、`cancel_async_task` 这类异步任务能力，当前 `dcode` 的 `AGENTS.md` subagents 配置方式并不能提供。

## 31.3 文件路径：Project-level 与 User-level

每个 subagent 都位于自己的文件夹中，并包含一个 `AGENTS.md` 文件。

项目级路径：

```text
.deepagents/agents/{subagent-name}/AGENTS.md
```

用户级路径：

```text
~/.deepagents/{agent}/agents/{subagent-name}/AGENTS.md
```

两者的区别类似前面章节中的 project memory 与 user memory：

| 类型 | 适合内容 |
| --- | --- |
| Project-level subagent | 当前项目专用的任务角色，例如本仓库 code review、项目文档写作、特定测试流程 |
| User-level subagent | 用户跨项目通用的任务角色，例如通用 research、general-purpose、review assistant |

当 project subagent 与 user subagent 同名时，project subagent 会覆盖 user subagent。这让项目可以定义更具体的角色，覆盖用户全局默认版本。

## 31.4 `AGENTS.md` 文件格式

Subagent 的 `AGENTS.md` 由两部分组成：

- YAML frontmatter：声明 metadata；
- Markdown body：作为 subagent 的 `system_prompt`。

基本格式如下：

```markdown
---
name: researcher
description: Research topics on the web before writing content
model: anthropic:claude-haiku-4-5-20251001
---

You are a research assistant with access to web search.

Your process:
1. Search for relevant information
2. Summarize findings clearly
```

frontmatter 中的 `name` 和 `description` 是必需字段。`model` 是可选字段，用来覆盖主 Agent 的模型。

Markdown body 不只是说明文档，它会成为 subagent 的 `system_prompt`。因此，body 应该写成对子 Agent 的行为指令，而不是面向用户的介绍。

## 31.5 必需字段：`name` 与 `description`

`name` 是 subagent 的标识。它应该短、稳定、可读，例如：

```yaml
name: researcher
```

`description` 用来告诉主 Agent 什么时候应该调用这个 subagent。例如：

```yaml
description: Research topics on the web before writing content
```

description 的质量会直接影响 delegation。写得太泛，subagent 可能被过度调用；写得太窄，又可能在应该使用时没有触发。

好的 description 应该说明：

- subagent 擅长什么任务；
- 什么时候应该被调用；
- 与其他 subagents 的边界是什么。

## 31.6 可选字段：`model`

Deep Agents Code 的 subagent `AGENTS.md` 支持一个 SDK base spec 之外的可选字段：`model`。

```yaml
model: anthropic:claude-haiku-4-5-20251001
```

它使用 `provider:model-name` 格式，例如：

```text
anthropic:claude-opus-4-8
openai:gpt-5.5
```

如果省略 `model`，subagent 会继承 main agent 的模型。

这个字段的价值在于成本和能力分层。主 Agent 可以使用更强模型做复杂规划和最终判断，而简单的研究、总结、检索或多步整理任务可以委派给更便宜、更快的模型。

## 31.7 示例：低成本 general-purpose subagent

官方页面给出的示例是用更便宜、更快的模型覆盖 built-in general-purpose subagent：

```markdown
---
name: general-purpose
description: General-purpose agent for research and multi-step tasks
model: anthropic:claude-haiku-4-5-20251001
---

You are a general-purpose assistant. Complete the task efficiently and return a concise summary.
```

这里的关键点是 `name: general-purpose`。它会覆盖内置 general-purpose subagent，从而让所有被路由到 general-purpose 的 delegated tasks 使用更低成本模型。

这种方式适合：

- 子任务数量多；
- 子任务相对简单；
- 主 Agent 仍然负责最终整合；
- 需要控制模型成本；
- 可以接受子任务输出较简洁。

## 31.8 与 SDK subagents 的差异

通过 `AGENTS.md` 定义 subagent 很方便，但能力不等同于 SDK 里的完整 `SubAgent` 字典配置。

官方文档说明：除了 `name`、`description` 和可选 `model`，其他 `SubAgent` 字段目前不能通过 `AGENTS.md` frontmatter 配置。

| 字段或能力 | `AGENTS.md` 方式 | SDK 方式 |
| --- | --- | --- |
| `name` | 支持 | 支持 |
| `description` | 支持 | 支持 |
| `system_prompt` | Markdown body | 显式字段 |
| `model` override | 支持 | 可通过 SDK 配置 |
| `tools` | 不支持单独配置，继承主 Agent tools | 支持 |
| `middleware` | 不支持 | 支持 |
| `interrupt_on` | 不支持 | 支持 |
| `skills` | 不支持在 frontmatter 配置 | 支持 |

因此，如果你需要对子 Agent 的 tools、middleware、interrupts 或 skills 做精细控制，应使用 SDK 直接定义 subagents。`AGENTS.md` 方式更适合轻量配置角色、prompt 和模型。

## 31.9 继承主 Agent tools 的含义

`AGENTS.md` subagents 会继承 main agent 的 tools。这既方便，也需要谨慎。

方便之处在于：子 Agent 自动拥有与主 Agent 相同的文件读取、搜索、shell 或其他工具能力，不需要重复配置。

风险在于：你不能在这个配置层限制某个 subagent 只能使用部分 tools。例如，一个只负责文档总结的 subagent 可能仍然继承了文件编辑或 shell execution 工具。如果任务风险较高，应该结合 Deep Agents Code 的 approval 机制，或改用 SDK 进行更细粒度控制。

## 31.10 适合使用 `AGENTS.md` subagents 的场景

这种方式适合以下场景：

| 场景 | 原因 |
| --- | --- |
| 项目专用研究角色 | 可以放在 `.deepagents/agents/researcher/AGENTS.md`，随项目共享 |
| 成本优化 | 用 cheaper model 覆盖 general-purpose subagent |
| 轻量任务分工 | 不需要独立 tools，只需要不同 prompt |
| 团队规范沉淀 | 把 review、docs、migration 等角色作为项目文件管理 |
| 快速试验 | 不改 Python 代码即可调整 subagent prompt |

不适合的场景：

- 需要异步 subagents；
- 需要子 Agent 专属 tools；
- 需要独立 middleware；
- 需要复杂 interrupt policy；
- 需要按 subagent 配置 skills。

这些场景应回到 SDK 层实现。

## 31.11 编写 subagent prompt 的建议

因为 Markdown body 会成为 system prompt，所以应写得具体、可执行。一个好的 subagent prompt 应包含：

- 角色定位；
- 输入预期；
- 工作步骤；
- 输出格式；
- 不应该做什么；
- 与主 Agent 的协作边界。

例如 researcher subagent 可以明确：

- 先搜索，再筛选来源；
- 区分事实和推断；
- 返回简明摘要和关键链接；
- 不直接修改代码；
- 不做最终产品决策。

如果 prompt 只写“你是一个有用助手”，主 Agent 委派后获得的输出很可能过于泛化。

## 31.12 常见失败模式

第一个失败模式是 description 太模糊。比如 `description: helpful assistant` 几乎不能帮助主 Agent 判断什么时候调用它。

第二个失败模式是以为 `AGENTS.md` frontmatter 能配置所有 SDK subagent 字段。当前它只支持 `name`、`description` 和可选 `model`，其他能力需要 SDK。

第三个失败模式是忽略 project override。项目级 subagent 会覆盖同名用户级 subagent，如果输出不符合预期，应检查是否存在 `.deepagents/agents/{name}/AGENTS.md`。

第四个失败模式是把 async subagent 需求写进 `dcode` subagent 文件。官方明确说明当前 Deep Agents Code 不支持 async subagents。

第五个失败模式是用低成本模型处理高风险任务。成本优化适合简单委派，但安全审查、复杂重构或关键架构判断可能仍需要更强模型。

## 31.13 与前面章节的关系

本章是第 11 章 Subagents 在 Deep Agents Code 中的文件化配置方式。第 11 章讲的是 SDK 层 subagents；本章讲的是 `dcode` 用户如何通过目录和 `AGENTS.md` 声明子 Agent。

它也和第 29 章 Memory and Skills 形成同一套文件化扩展体系：

| 机制 | 文件位置 | 作用 |
| --- | --- | --- |
| Memory | `AGENTS.md`、`memories/` | 长期偏好和项目知识 |
| Skills | `skills/{name}/SKILL.md` | 按需任务能力 |
| Code subagents | `agents/{name}/AGENTS.md` | 可委派的专用 Agent 角色 |

三者结合后，`dcode` 可以既记住项目，又按需加载技能，还能把子任务交给专用角色。

## 本章小结

Deep Agents Code 允许用户用 `AGENTS.md` 文件定义同步 subagents。每个 subagent 位于独立目录，frontmatter 必须包含 `name` 和 `description`，可以选择 `model` 覆盖主 Agent 模型；Markdown body 会成为 subagent 的 `system_prompt`。

这种方式适合轻量角色配置、项目级任务分工和成本优化。它不能替代 SDK 中完整的 subagent 配置：tools、middleware、interrupt_on、skills 等字段目前不能通过 `AGENTS.md` frontmatter 设置，async subagents 也暂不可用。

读完本章后，读者应该理解：`dcode` 的 subagents 是一种文件化、可覆盖、可共享的委派机制。用好它的关键，是写清楚 description、prompt 和 model 边界，并知道何时需要回到 SDK 层获得更细控制。

## 参考资料

- https://docs.langchain.com/oss/python/deepagents/code/subagents
- https://docs.langchain.com/oss/python/deepagents/subagents
- https://docs.langchain.com/oss/python/deepagents/async-subagents
- https://docs.langchain.com/oss/python/deepagents/code/data-locations#subagents
- https://docs.langchain.com/oss/python/deepagents/code/memory-and-skills
