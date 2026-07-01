# 第 28 章 Deep Agents Code：基于 Deep Agents SDK 的终端 Coding Agent

## 导读

这一章对应 Deep Agents 官方文档中的 Deep Agents Code Overview 页面。前几章我们讨论了 Deep Agent 的 SDK 能力、前端 patterns、sandbox UI 和 ACP editor integration。本章进入一个更具体的产品：Deep Agents Code，命令名通常写作 `dcode`。

Deep Agents Code 是一个开源终端 coding agent，构建在 Deep Agents SDK 之上。它可以使用多种 tool-calling LLM，在会话中切换 provider 或 model；它有持久 memory、skills、human-in-the-loop approval、文件操作、shell 执行、web search、subagents、MCP tools、LangSmith tracing，以及面向自动化场景的 non-interactive mode。

本章不是把官方命令逐条翻译成清单，而是把 `dcode` 作为一个 Agent 工程产品来理解：它解决什么问题，内置哪些能力，如何约束危险操作，如何用 goal 和 rubric 定义完成标准，如何在交互式与非交互式场景中使用，以及如何用 LangSmith 观察它的执行。

## 28.1 本章要解决的问题

开发者使用 coding agent 时，通常面对的是完整项目，而不是孤立代码片段。Agent 需要读取文件、搜索上下文、编辑代码、执行测试、记住项目习惯、在危险操作前请求确认，并在长任务中管理上下文。

Deep Agents Code 要解决的是这些问题：

- 如何快速启动一个本地终端 coding agent；
- 如何接入不同模型 provider；
- 如何让 Agent 读写文件、执行命令、搜索网络；
- 如何用 approval 控制写文件、执行 shell 等敏感操作；
- 如何通过 memory 和 skills 复用项目知识；
- 如何用 subagents 分解复杂任务；
- 如何用 goals 和 rubrics 明确验收标准；
- 如何在 CI 或脚本中以 non-interactive mode 运行；
- 如何用 LangSmith 追踪模型调用、工具调用和决策过程。

理解 `dcode` 的关键，不是记住所有命令，而是理解它如何把 Deep Agents SDK 的能力组合成一个可直接使用的开发工具。

## 28.2 Deep Agents Code 的定位

`dcode` 可以理解为 Deep Agents SDK 的终端产品化实现。它不是一个新的 Agent 框架，而是把 Deep Agent 的 core capabilities 包装成可安装、可配置、可交互、可自动化的 CLI/TUI 工具。

| 层级 | 作用 |
| --- | --- |
| Deep Agents SDK | 提供 Agent、tools、subagents、memory、sandbox、streaming 等底层能力 |
| Deep Agents Code | 把这些能力组合成终端 coding agent |
| 用户项目 | 被 Agent 读取、修改、测试、总结的真实代码库 |
| LangSmith | 可选的 tracing、debugging 和观测层 |

因此，阅读本章时可以把 `dcode` 看成一套参考实现：它展示了 Deep Agent 如何在真实开发场景中处理工具权限、上下文压缩、技能系统、目标管理和非交互式执行。

## 28.3 快速开始

官方安装方式是通过脚本安装并启动：

```bash
curl -LsSf https://langch.in/dcode | bash
```

安装后，需要配置 provider credentials。Deep Agents Code 支持任何 tool-calling LLM，OpenAI、Anthropic 和 Google 开箱可用。可以在会话里使用 `/auth` 命令连接 provider。

如果需要 web search，还需要配置 Tavily。可以通过 `/auth` 添加 Tavily key，也可以设置 `TAVILY_API_KEY`。

选择模型有两种方式。可以在会话中运行 `/model` 打开交互式切换器，也可以启动时指定：

```bash
dcode --model anthropic:claude-opus-4-8
dcode --model openai:gpt-5.5
dcode --model fireworks:accounts/fireworks/models/deepseek-v4-pro
dcode --model baseten:moonshotai/Kimi-K2.7-Code
```

然后就可以直接给任务，例如：

```text
Create a Python script that prints "Hello, World!"
```

Agent 会理解请求，并在修改文件前提出 diff 和审批请求。必要时，它可以运行 shell 命令测试代码、查文档，或通过 web search 获取最新信息。

需要注意：官方说明 Deep Agents Code 不正式支持 Windows。Windows 用户可以尝试在 WSL 中运行。这一点对 Windows 工作流很重要，不能当作普通跨平台 CLI 直接假设可用。

## 28.4 内置能力总览

Deep Agents Code 的内置能力可以分为几类：

| 能力 | 作用 |
| --- | --- |
| File operations | 读取、写入、编辑项目文件 |
| Shell execution | 运行测试、构建、依赖管理、Git 等命令 |
| Remote sandboxes | 把工具执行放到远程 sandbox，而不是本地机器 |
| Web search | 通过 Tavily 搜索最新信息和文档 |
| Task planning | 将复杂任务拆成步骤并追踪进度 |
| Subagents | 将工作委派给 task-specific subagents |
| Memory | 跨会话记住项目约定和经验 |
| Context compaction | 压缩和 offload 旧消息，释放上下文窗口 |
| Human-in-the-loop | 对敏感工具操作要求用户批准 |
| Skills | 用自定义说明和专业知识扩展 Agent 能力 |
| MCP tools | 从 Model Context Protocol servers 加载外部工具 |
| Tracing | 将 Agent 操作记录到 LangSmith |

这些能力共同构成了一个完整 coding agent 的基础。`dcode` 不只是“会聊天的终端”，而是一个能感知项目、修改项目、运行验证、保留记忆并受权限约束的 Agent runtime。

## 28.5 内置工具与审批边界

官方页面列出了一组 built-in tools。可以按风险分为两类。

低风险或读取型工具：

| Tool | 作用 |
| --- | --- |
| `ls` | 列出文件和目录 |
| `read_file` | 读取文件内容，支持图片、音频、视频、PDF 等 multimodal blocks |
| `glob` | 按 pattern 查找文件 |
| `grep` | 在文件中搜索文本 |
| `ask_user` | 向用户提问 |
| `write_todos` | 创建和管理任务列表 |
| `get_current_thread_id` | 返回当前 thread ID |
| `get_rubric` | 查看当前 acceptance criteria 和 grading 状态 |
| `get_goal` | 查看当前 goal、状态、criteria 和备注 |
| `update_goal` | 标记 goal complete 或 blocked，并提供 evidence |

敏感或需要审批的工具：

| Tool | 风险来源 |
| --- | --- |
| `write_file` | 创建或覆盖文件 |
| `edit_file` | 修改已有文件 |
| `execute` | 执行本地或远程 sandbox shell 命令 |
| `web_search` | 访问外部网络信息 |
| `fetch_url` | 拉取网页内容 |
| `task` | 委派 subagents 并扩大执行范围 |
| `compact_conversation` | 对上下文进行 offload 和替换 |

默认情况下，潜在破坏性操作需要 human approval。用户可以通过 Shift+Tab 切换 auto-approve，也可以启动时使用：

```bash
dcode --auto-approve
dcode -y
```

这类开关应谨慎使用。对于真实项目，auto-approve 相当于降低了防线；如果 Agent 可以写文件和执行 shell，就必须对任务、目录和命令风险有清晰判断。

## 28.6 Goals 与 rubrics

Deep Agents Code 引入了两个很有工程价值的概念：goal 和 rubric。

goal 适合“我知道想要什么结果，但还没有写出完整验收标准”的场景。用户可以输入：

```text
/goal add OAuth refresh handling
```

TUI 会让 Agent 根据目标草拟 acceptance criteria，并展示给用户审核。用户可以接受、编辑，或拒绝并要求重新生成。接受后，goal 会成为 active goal，criteria 会成为当前 thread 的 sticky rubric，并提交给 Agent 执行。

rubric 适合“我已经知道验收标准”的场景：

```text
/rubric set tests pass; no unrelated files changed; help text is updated
/rubric next only change the auth callback; do not refactor unrelated code
/rubric file acceptance.md
```

两者的区别可以整理为：

| 概念 | 适合场景 | 生命周期 |
| --- | --- | --- |
| Goal | 目标明确，但 criteria 需要 Agent 协助生成 | 接受后成为 active goal |
| Sticky rubric | 明确的持续验收标准 | 影响后续多轮，直到清除 |
| Next-turn rubric | 只约束下一次任务 | 下一轮后失效 |
| `--rubric` | 非交互式任务已有标准 | 单次 headless run 使用 |

在 headless runs 中，Agent 不能暂停等待用户审核 goal，因此应使用 `--rubric` 直接提供已知验收标准：

```bash
dcode -n "implement OAuth refresh handling" --rubric "tests pass; no unrelated files changed"
dcode -n "implement OAuth refresh handling" --rubric @acceptance.md
```

## 28.7 命令行入口与启动参数

`dcode` 支持多种启动参数。常见用途包括指定 agent、指定模型、自动批准工具、启动前运行命令、非交互式执行等。

```bash
dcode --agent mybot
dcode --model anthropic:claude-opus-4-8
dcode -y
```

可以用 `--startup-cmd` 在第一个 prompt 前运行命令：

```bash
dcode --startup-cmd "git diff --stat" -n "Review these changes"
```

这里有一个容易踩坑的点：startup command 的输出会显示在 transcript 中供用户参考，但不会加入 Agent 的 message history。也就是说，后续任务并不会自动获得这段命令输出。若要把命令输出交给 Agent，应通过 stdin pipe：

```bash
git diff | dcode -n "Review these changes"
```

这个区别在 code review、CI 和自动化脚本中非常重要。如果你以为 `--startup-cmd` 的结果已经进入上下文，Agent 可能实际上并没有看到它。

## 28.8 配置文件与目录结构

Deep Agents Code 的配置集中在 `~/.deepagents/` 下。每个 agent 还有自己的子目录，默认 agent 名称为 `agent`。

| Path | 用途 |
| --- | --- |
| `~/.deepagents/config.toml` | 模型、agent 默认值、provider 参数、profile、theme、update settings |
| `~/.deepagents/.env` | 全局 API keys 和 secrets |
| `~/.deepagents/hooks.json` | lifecycle event hooks |
| `~/.deepagents/<agent_name>/` | 每个 agent 独立的 memory、skills 和 conversation threads |
| `.deepagents/` | 项目根目录下的项目级 memory 和 skills |

这意味着 `dcode` 同时有全局配置和项目级配置。全局配置适合保存默认 provider、个人偏好、通用 skills；项目级 `.deepagents/` 更适合保存仓库规则、项目记忆和本项目专用 skills。

## 28.9 交互模式

在 interactive mode 中，用户可以像聊天一样输入自然语言任务。Agent 会使用内置工具、skills 和 memory 协助完成工作。

常用 slash commands 包括：

| 命令 | 作用 |
| --- | --- |
| `/model` | 切换模型或打开模型选择器 |
| `/agents` | 在已配置 agents 之间切换 |
| `/auth` | 管理 provider 和服务 API keys |
| `/goal` | 生成和管理 goal |
| `/rubric` | 设置或查看验收标准 |
| `/remember` | 更新 memory 和 skills |
| `/skill:<name>` | 直接调用某个 skill |
| `/offload` 或 `/compact` | 压缩并 offload 上下文 |
| `/tokens` | 查看上下文 token 使用情况 |
| `/threads` | 浏览和恢复历史 threads |
| `/mcp` | 查看和管理 MCP servers |
| `/trace` | 打开当前 thread 的 LangSmith trace |
| `/help` | 查看帮助 |
| `/quit` | 退出 |

交互模式还支持 shell mode：输入 `!` 后可以执行 shell 命令，例如 `git status`、`npm test`、`ls -la`。这给用户提供了“人在终端里主导，Agent 在旁边协助”的工作方式。

## 28.10 非交互模式与 piping

非交互模式使用 `-n` 启动，适合脚本、CI、批处理或一次性任务：

```bash
dcode -n "Write a Python script that prints hello world"
```

每个非交互式运行都会启动一个新 thread，因此 conversation history 不会在多次 invocation 之间自动继承。但 file-based state，例如 memory、skills 和 configuration，会继续保留。

也可以通过 stdin pipe 输入上下文：

```bash
echo "Explain this code" | dcode
cat error.log | dcode -n "What's causing this error?"
git diff | dcode -n "Review these changes"
git diff | dcode --skill code-review -n "summarize changes"
```

当 pipe 与 `-n` 或 `-m` 组合时，piped content 会先进入上下文，flag 中的文本随后追加。

官方说明 piped input 最大为 10 MiB。对于大型日志、diff 或数据文件，应先裁剪重点内容，避免把噪声全部交给 Agent。

## 28.11 非交互模式的安全边界

非交互模式默认禁用 shell execution。要允许 shell，需要通过 `-S` 或 `--shell-allow-list` 明确开启：

```bash
dcode -n "Run the tests and fix failures" -S "pytest,git,make"
dcode -n "Build the project" -S recommended
dcode -n "Fix the build" -S all
```

`recommended` 代表使用 curated safe-command list；`all` 代表允许任意 shell 命令。官方明确提示要谨慎使用 `-S all`，因为这会允许 Agent 在没有 human confirmation 的情况下执行任意 shell 命令。

非交互模式还支持预算控制：

```bash
dcode -n "fix the failing tests" --max-turns 10
dcode -n "run the test suite and summarise failures" --timeout 120
dcode -n "refactor auth module" --timeout 300 --max-turns 20
```

`--max-turns` 限制 agentic turns，`--timeout` 限制 wall-clock time。触发预算时进程会以 code 124 退出，这对 CI 很有用，因为可以区分预算耗尽和普通失败。

## 28.12 Clean output 与自动化管道

非交互模式常用于管道输出，因此 `dcode` 提供了 clean output 和 no-stream 选项：

```bash
dcode -n "Generate a .gitignore for Python" -q > .gitignore
dcode -n "List dependencies" -q --no-stream | sort
```

`-q` 适合把结果交给其他命令或重定向到文件；`--no-stream` 会等待完整响应后再输出，避免流式内容干扰下游处理。

在 non-interactive mode 中，Agent 会被指示做合理假设并继续执行，而不是频繁问澄清问题。同时它会倾向使用非交互式命令变体，例如 `npm init -y` 或安装命令的 `-y` 选项。这种行为适合自动化，但也意味着任务说明和 rubric 应该写得更明确。

## 28.13 LangSmith tracing

Deep Agents Code 可以将 Agent operations、tool calls 和 decisions 记录到 LangSmith。可以把 tracing keys 放在 `~/.deepagents/.env` 中：

```bash
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=optional-project-name
```

也可以在项目目录 `.env` 中覆盖，或者通过 shell environment variables 临时设置。shell exports 优先级更高，适合临时测试。

一个重要细节是：Deep Agents Code 可能产生两类 traces：

| Trace 类型 | 来源 |
| --- | --- |
| Agent traces | `dcode` 自己的模型调用、工具调用、编排和 middleware |
| Shell-command traces | `dcode` 运行的 shell 命令内部产生的应用 trace |

如果你让 `dcode` 调试一个带 LangSmith tracing 的 LangGraph 测试，那么测试进程产生的是 app traces；`dcode` 自己的推理和工具调用是 agent traces。可以用 `DEEPAGENTS_CODE_LANGSMITH_PROJECT` 将 Deep Agents Code 自身 trace 发送到单独项目，再用应用的 `LANGSMITH_PROJECT` 管理 app traces。

还可以用 `DEEPAGENTS_CODE_LANGSMITH_REPLICA_PROJECTS` 将 agent traces 复制到第二个项目，适合个人项目和团队共享项目双写。

## 28.14 与前面章节的关系

Deep Agents Code 把前面许多章节变成了一个实际工具。

| 前面章节主题 | 在 `dcode` 中的体现 |
| --- | --- |
| Tools | 文件操作、shell、web search、MCP tools |
| Subagents | `task` tool 与 subagent delegation |
| Memory / Skills | 全局和项目级 memory、skills |
| Context engineering | context compaction 与 offloading |
| Human-in-the-loop | 写文件、执行 shell 等审批 |
| Sandboxes | remote sandboxes 与本地执行选择 |
| Rubric | goal、rubric、quality gate |
| Observability | LangSmith tracing |

因此，`dcode` 不只是文档中的一个 CLI 示例，而是 Deep Agents 系列能力的集合体。理解它有助于读者把 SDK 概念映射到真实开发工具。

## 28.15 常见误解

第一个误解是把 `dcode` 当成简单聊天机器人。它实际上是带工具、memory、skills、approval 和 tracing 的 coding agent。

第二个误解是认为 startup command 输出会进入 Agent 上下文。官方明确说明，`--startup-cmd` 输出只用于 transcript 展示，不会进入 message history；需要交给 Agent 的内容应通过 pipe 输入。

第三个误解是在 non-interactive mode 中忘记 shell 默认禁用。如果任务需要运行测试或构建，必须显式设置 `-S` 或 `--shell-allow-list`。

第四个误解是滥用 `-S all` 和 `-y`。这两个选项会显著降低人工审批边界，适合受控环境，不适合随便对真实项目开放。

第五个误解是忽略 Windows 限制。官方不正式支持 Windows，Windows 用户应优先考虑 WSL。

## 本章小结

Deep Agents Code 是基于 Deep Agents SDK 构建的终端 coding agent。它支持多模型 provider、文件操作、shell execution、web search、subagents、memory、skills、MCP tools、human approval、goals/rubrics、non-interactive runs 和 LangSmith tracing。

它的价值在于把 Deep Agent 的抽象能力变成可直接用于真实代码库的工具。交互模式适合开发者边看边协作；非交互模式适合脚本和 CI；goals 与 rubrics 帮助定义完成标准；approval 和 shell allowlist 控制风险；LangSmith tracing 支持调试和观测。

读完本章后，读者应该理解：`dcode` 是 Deep Agents 工程体系中的一个完整产品形态。学习它不是为了记命令，而是为了理解一个 coding agent 在真实开发环境中如何组织工具、权限、上下文、自动化和可观测性。

## 参考资料

- https://docs.langchain.com/oss/python/deepagents/code/overview
- https://docs.langchain.com/oss/python/deepagents/quickstart
- https://docs.langchain.com/oss/python/deepagents/code/providers
- https://docs.langchain.com/oss/python/deepagents/code/configuration
- https://docs.langchain.com/oss/python/deepagents/code/remote-sandboxes
- https://docs.langchain.com/oss/python/deepagents/code/subagents
- https://docs.langchain.com/oss/python/deepagents/code/memory-and-skills
- https://docs.langchain.com/oss/python/deepagents/code/mcp-tools
