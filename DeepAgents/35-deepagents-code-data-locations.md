# 第 35 章 Data Locations：理解 Deep Agents Code 的数据放在哪里

## 导读

这一章对应 Deep Agents Code 文档中的 Data locations 页面。前面几章已经讨论了 Deep Agents Code 的配置、provider、skills、subagents、MCP tools 等能力。本章要回答一个更基础但很重要的问题：这些配置、会话、技能、子 Agent 和认证状态到底存在哪里。

对于个人使用者，这能帮助你备份、迁移、清理或排查本地状态。对于团队工程实践，这能帮助你判断哪些内容应该放在用户目录，哪些内容应该放进项目仓库，哪些内容不能随意删除。

Deep Agents Code 的数据位置可以概括为两条主线：`~/.deepagents/` 存放 Deep Agents Code 专属数据，`~/.agents/` 存放可被多个 AI CLI 工具共享的通用数据。除此之外，每个项目也可以在仓库根目录下提供项目级 instructions、skills 和 subagents。

## 35.1 本章要解决的问题

Agent 工具一旦进入真实工程环境，就不再只是一次性的命令行程序。它会保存 conversation checkpoints、命令历史、登录 token、用户自定义 instructions、skills、subagents，以及项目级约束。如果不了解这些数据的位置，常见问题会很难排查：

- 为什么某个 skill 在一个项目里生效，在另一个项目里不生效；
- 为什么修改了 `AGENTS.md` 后 Agent 行为发生变化；
- 为什么清理项目目录后，会话历史仍然存在；
- 为什么 project skill 覆盖了 user skill；
- 为什么删除某个状态文件会导致登录、历史或 MCP trust 丢失；
- 为什么 `.deepagents/` 和 `.agents/` 都能放 skills，但适用范围不同。

本章的核心目标不是记住所有路径，而是建立一套判断方法：看到一个 Deep Agents Code 行为时，能知道它可能来自 user-level、project-level、tool-agnostic，还是 Deep Agents-specific 的数据。

## 35.2 两个用户级根目录

Deep Agents Code 使用两个用户级目录：

| 目录 | 定位 | 典型内容 |
| --- | --- | --- |
| `~/.deepagents/` | Deep Agents Code 专属目录 | sessions、history、Deep Agents 专属 skills、subagents、agent instructions、认证状态 |
| `~/.agents/` | 工具无关的共享目录 | 可被不同 AI CLI 工具共享的 skills |

可以把 `~/.deepagents/` 理解为 Deep Agents Code 的“个人工作区”。它保存这个工具自己的运行状态和个性化配置。

而 `~/.agents/` 更像一个跨工具约定。如果某个 skill 不依赖 Deep Agents Code 的特殊能力，只是一组通用的 Agent 操作说明，那么放在 `~/.agents/skills/` 中更容易被其他兼容工具复用。

## 35.3 `~/.deepagents/` 的目录结构

用户级 Deep Agents Code 数据主要分为两层：`.state/` 和 `{agent}/`。

```text
~/.deepagents/
├── .state/
│   ├── sessions.db
│   ├── history.jsonl
│   ├── chatgpt-auth.json
│   └── ...
└── {agent}/
    ├── AGENTS.md
    ├── skills/
    │   └── {skill-name}/
    │       └── SKILL.md
    └── agents/
        └── {subagent-name}/
            └── AGENTS.md
```

其中 `.state/` 是机器级状态目录，通常由 Deep Agents Code 自动管理。用户不需要手工编辑它。`sessions.db` 保存 conversation checkpoints，`history.jsonl` 保存命令输入历史，`chatgpt-auth.json` 保存 `openai_codex` provider 使用的 ChatGPT OAuth token。

`{agent}/` 是按 agent profile 区分的个性化目录，默认 agent 名称通常是 `agent`。这个目录中的 `AGENTS.md` 会作为用户级 instructions 追加到基础 prompt 后面；`skills/` 存放用户级 skills；`agents/` 存放用户自定义 subagents。

## 35.4 项目级目录结构

项目级数据位于 git repo root。它用于把某个项目的规则、skills 和 subagents 固定在仓库中，让进入这个项目的 Agent 自动遵守项目上下文。

```text
{project}/
├── AGENTS.md
├── .deepagents/
│   ├── AGENTS.md
│   ├── skills/
│   │   └── {skill-name}/
│   │       └── SKILL.md
│   └── agents/
│       └── {subagent-name}/
│           └── AGENTS.md
└── .agents/
    └── skills/
        └── {skill-name}/
            └── SKILL.md
```

项目根目录的 `AGENTS.md` 是 root-level project instructions。`.deepagents/AGENTS.md` 是 Deep Agents Code 推荐的项目级 instructions 位置。两者如果同时存在，都会被加载。

项目级 skills 可以放在 `.deepagents/skills/` 或 `.agents/skills/`。前者适合 Deep Agents Code 专属规则，后者适合可跨工具复用的项目 skills。项目级 subagents 则放在 `.deepagents/agents/`。

## 35.5 主要数据类型与位置

下表把常见数据与存储位置放在一起看：

| 数据 | 位置 | 读写方式 | 工程含义 |
| --- | --- | --- | --- |
| Sessions | `~/.deepagents/.state/sessions.db` | R/W | SQLite checkpoint database，保存对话历史与检查点 |
| Input history | `~/.deepagents/.state/history.jsonl` | R/W | 命令输入历史，可用于上下方向键召回 |
| ChatGPT OAuth token | `~/.deepagents/.state/chatgpt-auth.json` | R/W | 支持 `openai_codex` provider，登录后创建并自动刷新 |
| Base instructions | package `default_agent_prompt.md` | R | 随 Deep Agents Code 升级而更新，用户不应直接改 |
| User customizations | `~/.deepagents/{agent}/AGENTS.md` | R/W | 追加到 base instructions 后面 |
| Project instructions | `.deepagents/AGENTS.md` 或 `AGENTS.md` | R | 项目级规则，进入项目后加载 |
| User skills | `~/.deepagents/{agent}/skills/` | R/W | Deep Agents Code 用户级 skills |
| Shared skills | `~/.agents/skills/` | R | 跨 AI CLI 工具共享的 skills |
| Project skills | `.deepagents/skills/` 或 `.agents/skills/` | R | 项目级 skills |
| Custom subagents | `~/.deepagents/{agent}/agents/` | R/W | 用户定义的 subagents |
| Project subagents | `.deepagents/agents/` | R | 项目定义的 subagents |

这里最容易误解的是 `R/W` 和 `R`。用户级状态和个性化内容通常可以由 Deep Agents Code 写入；项目级内容通常作为项目文件被读取，修改它们意味着修改仓库文件，应经过代码审查或团队约定。

## 35.6 Skills 的优先级

当多个位置存在同名 skill 时，Deep Agents Code 按优先级选择一个版本。优先级从低到高如下：

| 优先级 | 路径 | 含义 |
| --- | --- | --- |
| 1 | `~/.deepagents/{agent}/skills/` | 用户级 Deep Agents Code skill |
| 2 | `~/.agents/skills/` | 用户级 tool-agnostic skill |
| 3 | `.deepagents/skills/` | 项目级 Deep Agents Code skill |
| 4 | `.agents/skills/` | 项目级 tool-agnostic skill，最高优先级 |

这里的关键规则是：高优先级 wins completely，不做合并。如果用户级和项目级存在同名 skill，最终只使用优先级最高的那一个。

这意味着团队可以通过项目级 skill 覆盖个人习惯，确保进入项目后的行为一致。例如，一个仓库可以提供自己的代码审查规则、文档生成规则、测试流程规则。即使用户本地有同名 skill，项目级版本也会胜出。

## 35.7 Skill 路径安全检查

Deep Agents Code 加载 skill 时，会验证解析后的文件路径仍然位于允许的 skill roots 之内。如果 symlink 解析到所有 skill roots 之外，默认会被拒绝。

这个限制的目的很明确：skill 是可以影响 Agent 行为的本地指令，不应该通过符号链接悄悄指向不受信任的目录。

如果确实需要允许额外目录中的 symlink target，可以使用配置中的 `[skills].extra_allowed_dirs`。这属于高级配置，应当谨慎使用，并确保额外目录的权限和来源可信。

## 35.8 Subagents 的优先级

Subagents 的优先级比 skills 更简单。它只有 user-level 和 project-level 两层：

| 优先级 | 路径 | 含义 |
| --- | --- | --- |
| 1 | `~/.deepagents/{agent}/agents/` | 用户级 subagents |
| 2 | `.deepagents/agents/` | 项目级 subagents，最高优先级 |

每个 subagent 是一个 `AGENTS.md` 文件，包含 YAML frontmatter 和 markdown body。frontmatter 中可以声明 `name`、`description`，以及可选的 `model`。正文则作为这个 subagent 的 system prompt。

和 skills 一样，项目级 subagents 的优先级更高。这样项目可以定义自己的专用 Agent 角色，例如代码审查 Agent、测试 Agent、文档 Agent 或迁移 Agent。

## 35.9 Instructions 是追加而不是覆盖

Skills 和 subagents 遇到同名项时采用覆盖规则，但 instructions 不同。Deep Agents Code 会组合多个 instruction sources，而不是只选择一个。

加载顺序如下：

1. package base prompt，始终加载；
2. `~/.deepagents/{agent}/AGENTS.md`，追加；
3. `.deepagents/AGENTS.md`，追加；
4. project root 的 `AGENTS.md`，追加。

这意味着 instructions 更像一层层叠加的上下文。基础 prompt 提供通用行为，用户级 `AGENTS.md` 提供个人偏好，项目级 `.deepagents/AGENTS.md` 和根目录 `AGENTS.md` 提供项目规则。

工程上需要注意：追加并不等于没有冲突。如果用户级 instructions 和项目级 instructions 对同一行为提出不同要求，Agent 需要遵循更具体、更靠近当前任务的项目约束。为了减少冲突，项目级 instructions 应写得明确、可执行，并避免和用户级偏好争夺同一层面的风格控制。

## 35.10 `.deepagents` 与 `.agents` 的边界

`.deepagents/` 和 `.agents/` 看起来相似，但设计目标不同：

| 目录 | 目的 | 适用场景 |
| --- | --- | --- |
| `.deepagents/` | Deep Agents Code-specific | 使用 Deep Agents Code 专属能力、目录约定或工具行为 |
| `.agents/` | Tool-agnostic | 希望被不同 AI coding assistant 共享的通用 skills |

如果一个 skill 只描述通用流程，例如“阅读项目规范后再修改代码”“生成中文书稿章节”“提交前运行这些测试”，通常可以放在 `.agents/skills/`，因为它不依赖某个具体 CLI 的内部能力。

如果一个 skill 明确依赖 Deep Agents Code 的特定工具、状态目录、配置项或运行方式，那么放在 `.deepagents/skills/` 更合适。这样可以避免其他工具误读一个只适用于 Deep Agents Code 的 skill。

## 35.11 清理数据时要知道自己在删什么

文档给出了一组常见清理动作。它们看似都是 `rm` 命令，但影响范围完全不同：

| 需求 | 操作 | 影响 |
| --- | --- | --- |
| Reset all data | `rm -rf ~/.deepagents` | 删除 Deep Agents Code 的所有用户级数据 |
| Clear sessions only | `rm ~/.deepagents/.state/sessions.db*` | 删除 conversation history 和 checkpoints |
| Clear input history | `rm ~/.deepagents/.state/history.jsonl` | 删除命令输入历史 |
| Clear stored API keys | `rm ~/.deepagents/.state/auth.json` | 删除已存储 API keys |
| Clear MCP OAuth tokens | `rm -rf ~/.deepagents/.state/mcp-tokens` | 删除 MCP OAuth token |
| Clear MCP project trust | `rm ~/.deepagents/.state/mcp_trust.json` | 删除 MCP project trust 记录 |
| Re-run first-run onboarding | `rm ~/.deepagents/.state/onboarding_complete` | 重新触发首次使用引导 |
| Reset agent instructions | `dcode agents reset --agent {name}` | 重置指定 agent 的 instructions |
| Remove a skill | `rm -rf ~/.deepagents/{agent}/skills/{skill-name}` | 删除某个用户级 skill |

最危险的是删除 `sessions.db`。它保存会话历史和 checkpoints，一旦删除，如果没有备份，就无法恢复。清理 `~/.deepagents` 也会影响登录状态、历史、skills、subagents 和其他状态文件，应当只在明确需要完全重置时使用。

## 35.12 排查问题时的定位方法

理解 data locations 后，可以用一套固定顺序排查 Deep Agents Code 行为问题。

首先确认问题属于哪类数据。如果是 Agent 回答风格或项目规则，优先看 instructions。如果是某个能力是否可用，优先看 skills 或 subagents。如果是历史、登录、MCP trust，则看 `.state/`。

其次确认作用域。如果只在某个项目出现，多半来自 project-level `.deepagents/`、`.agents/` 或根目录 `AGENTS.md`。如果所有项目都出现，多半来自 user-level `~/.deepagents/` 或 `~/.agents/`。

然后确认优先级。skills 和 subagents 是覆盖关系；instructions 是追加关系。因此，同名 skill 不会合并，但多个 `AGENTS.md` 会共同影响 Agent。

最后确认安全边界。涉及 symlink、MCP trust、tokens、auth files 和 project config 时，要按本地执行权限和凭证暴露风险来处理，而不是只把它们当作普通文本配置。

## 35.13 与前面章节的关系

本章是前面多个 Deep Agents Code 章节的“文件系统地图”：

| 前面章节 | 本章提供的补充 |
| --- | --- |
| 第 29 章 Memory and Skills | 解释 user skills、shared skills、project skills 的具体存放位置与优先级 |
| 第 31 章 Subagents | 解释 user-level 和 project-level subagents 的目录与覆盖关系 |
| 第 33 章 Configuration | 补充配置之外的本地状态、instructions、skills、sessions 位置 |
| 第 34 章 MCP Tools | 解释 MCP OAuth tokens 与 project trust 的清理位置 |

换句话说，Data locations 不是一个孤立主题。它把 skills、subagents、instructions、sessions、auth 和 MCP trust 放回文件系统，让读者知道这些功能为什么会在当前项目中生效，以及如何排查它们。

## 本章小结

Deep Agents Code 的数据主要分布在 `~/.deepagents/`、`~/.agents/` 和项目根目录下的 `.deepagents/`、`.agents/`、`AGENTS.md` 中。`~/.deepagents/` 保存 Deep Agents Code 专属状态与个性化内容，`~/.agents/` 保存可跨工具共享的 skills，项目级目录则用于固定仓库内的 rules、skills 和 subagents。

Skills 和 subagents 遵循优先级覆盖规则，instructions 遵循多来源追加规则。清理数据时必须区分 sessions、history、auth、MCP tokens、MCP trust 和 skills，因为它们的恢复成本和影响范围不同。

读完本章后，读者应该能回答三个问题：某个 Deep Agents Code 行为来自哪里；同名 skill 或 subagent 谁会胜出；当需要清理或迁移数据时，应操作哪个目录，并避开哪些不可逆风险。

## 参考资料

- https://docs.langchain.com/oss/python/deepagents/code/data-locations
- https://docs.langchain.com/oss/python/deepagents/code/configuration
- https://docs.langchain.com/oss/python/deepagents/code/memory-and-skills
- https://docs.langchain.com/oss/python/deepagents/code/subagents
- https://docs.langchain.com/oss/python/deepagents/code/mcp-tools
