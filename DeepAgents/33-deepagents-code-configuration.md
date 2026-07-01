# 第 33 章 Configuration：理解 Deep Agents Code 的配置系统

## 导读

这一章对应 Deep Agents Code 文档中的 Configuration 页面。前面几章已经分别讲了 `dcode` 的总览、memory/skills、remote sandboxes、subagents 和 model providers。本章把这些能力背后的配置系统串起来：配置文件在哪里，优先级是什么，凭证如何解析，`config.toml` 能控制什么，环境变量如何覆盖，hooks 如何接收生命周期事件。

Deep Agents Code 的配置不只是一个 `config.toml`。它同时包含 `.env`、`hooks.json`、`.mcp.json`、credential store、项目 `.env`、环境变量、`DEEPAGENTS_CODE_` 前缀、命令行 flags，以及 TUI 中的 `/auth`、`/model`、`/theme` 等交互命令。要稳定使用 `dcode`，必须理解这些配置来源如何组合。

本章不会逐字罗列所有字段，而是提供一条工程化学习路径：先掌握配置文件和 inspect 命令，再理解 credentials 和环境变量优先级，然后进入 `config.toml`、skills allowlist、themes、auto-update、managed deployments、external editor 和 hooks。

## 33.1 本章要解决的问题

当 `dcode` 行为不符合预期时，问题通常出在配置层：

- 为什么使用了这个模型，而不是我刚刚切换的模型；
- API key 到底来自 `/auth`、`.env` 还是 shell；
- 为什么 CI 中没有 provider credential；
- 为什么项目 `.env` 覆盖了全局 `.env`；
- 如何让 Deep Agents Code 使用自己的 key，不影响其他工具；
- 如何设置 provider params、base URL 或 compatible API；
- 为什么某个 skill symlink 被拒绝；
- 如何禁用 auto-update；
- 如何在任务完成、权限请求或 tool error 时触发外部脚本。

这些问题都需要理解配置解析顺序，而不是只改一个文件。

## 33.2 配置文件总览

Deep Agents Code 的主配置目录是：

```text
~/.deepagents/
```

主要配置文件包括：

| File | Format | Purpose |
| --- | --- | --- |
| `config.toml` | TOML | 模型默认值、provider 设置、constructor params、profile overrides、themes、update settings |
| `.env` | Dotenv | 全局 API keys、secrets 和环境变量 |
| `hooks.json` | JSON | 订阅 Deep Agents Code lifecycle events 的外部命令 |
| `.mcp.json` | JSON | 全局 MCP server 定义 |

此外，`~/.deepagents/.state/` 下的文件保存 per-machine 状态，由 Deep Agents Code 自动管理。用户通常不需要手动编辑。

## 33.3 Inspect configuration：先看实际生效值

官方页面首先推荐 `dcode config` 命令组。它可以在不启动 session 的情况下检查配置生效情况。

| Command | 作用 |
| --- | --- |
| `dcode config show` | 解析所有 options，显示 effective value 和来源 |
| `dcode config list` 或 `dcode config ls` | 列出所有可用 options、类型、默认值和可配置位置 |
| `dcode config get <key>` | 查看单个 option 的 effective value 和来源 |
| `dcode config path` | 显示 `config.toml`、project/global `.env`、`hooks.json`、state files 等路径 |

这些命令都支持 `--json`，适合脚本或 bug report。

在排查配置问题时，建议优先运行：

```bash
dcode config show
dcode config get interpreter.memory_limit_mb
dcode config path
```

需要注意：provider credentials 和其他 secrets 只会显示 configured / not configured，不会打印真实值。因此输出适合粘贴到 bug report。

## 33.4 配置来源优先级

对于一般配置项，Deep Agents Code 按以下顺序解析：

1. `DEEPAGENTS_CODE_` 前缀环境变量；
2. canonical env var；
3. `config.toml`；
4. built-in default。

这意味着环境变量通常比配置文件更高优先级，而 `DEEPAGENTS_CODE_` 前缀是最明确的 Deep Agents Code 专用覆盖方式。

可以把它理解为：

```mermaid
flowchart LR
    A["DEEPAGENTS_CODE_* env"] --> B["canonical env"]
    B --> C["config.toml"]
    C --> D["built-in default"]
```

这个优先级是排查问题的第一原则。如果你在 `config.toml` 改了某项却没生效，应检查 shell 或 `.env` 中是否有更高优先级的环境变量。

## 33.5 Provider credentials：`/auth`、`dcode auth` 与环境变量

Deep Agents Code 需要为使用的 model provider 配置 API key。官方推荐在 TUI 中使用：

```text
/auth
```

`/auth` 会列出已安装 provider 和 Tavily web-search key 等非模型服务。每一行会标记 credential 来源：

| Label | 含义 |
| --- | --- |
| `[stored]` | 通过 `/auth` 保存的 key |
| `[env: VARNAME]` | 来自某个环境变量 |
| `[missing]` | 没有 stored key，也没有环境变量 |

对于 CI/CD、远程机器或不能打开 TUI 的环境，可以使用 `dcode auth`：

```bash
echo "$ANTHROPIC_API_KEY" | dcode auth set anthropic
dcode auth set openai --from-env OPENAI_API_KEY
dcode auth list
dcode auth status anthropic
dcode auth remove anthropic
dcode auth path
```

`dcode auth set` 默认从 stdin 读取 key，避免 key 进入 shell history 或 argv。它也会拒绝在 interactive terminal 中直接等待输入，防止误用。

## 33.6 Key resolution order

Provider API key 有自己的解析顺序：

1. `DEEPAGENTS_CODE_` 前缀环境变量，例如 `DEEPAGENTS_CODE_OPENAI_API_KEY`；
2. App-stored key，也就是通过 `/auth` 或 `dcode auth` 保存的 key；
3. 普通 provider env var，例如 `OPENAI_API_KEY`。

因此，如果已经通过 `/auth` 存了 key，普通 `OPENAI_API_KEY` 不会覆盖它：

```bash
OPENAI_API_KEY=sk-xxxx dcode -n "..."
```

如果想临时覆盖 stored key，应使用：

```bash
DEEPAGENTS_CODE_OPENAI_API_KEY=sk-xxxx dcode -n "..."
```

这个设计解决了一个常见问题：用户机器上可能已有共享的 `OPENAI_API_KEY`，但希望 `dcode` 使用独立 key。`DEEPAGENTS_CODE_` 前缀就是明确的隔离机制。

## 33.7 Tavily web search

内置 `web_search` 工具使用 Tavily。没有 Tavily key 时，Deep Agents Code 会在启动时提示 “Web search disabled”。

配置方式有两种。

第一，通过 `/auth`：

```text
/auth
```

选择 Tavily 并粘贴 key。

第二，通过环境变量：

```bash
TAVILY_API_KEY=tvly-...
```

也可以写入：

```bash
~/.deepagents/.env
```

如果只想让 Deep Agents Code 使用该 key，而不影响其他工具，可以写：

```bash
DEEPAGENTS_CODE_TAVILY_API_KEY=tvly-...
```

已有 session 中改了 `.env` 后，可以运行 `/reload` 重新读取。

## 33.8 Dotenv loading order

Deep Agents Code 不只读取 shell exports，也会读取 dotenv 文件。

启动时加载顺序是：

1. 从当前目录向上查找最近的 project `.env`，第一个找到的生效；
2. 再读取 `~/.deepagents/.env` 作为全局 fallback；
3. shell 中已有的环境变量优先级仍然最高，不会被 `.env` 覆盖。

project `.env` 会覆盖 global `.env`，但不会覆盖 shell exports。

这带来一个安全提醒：在不可信项目目录中运行 `dcode` 是有风险的。恶意 `.env`、`Makefile` 或 build script 都可能影响 Agent 进程环境或它执行的命令。对于不可信 repo，应优先使用 remote sandbox。

## 33.9 `DEEPAGENTS_CODE_` 前缀

所有 Deep Agents Code 专用环境变量都使用 `DEEPAGENTS_CODE_` 前缀，例如：

```bash
DEEPAGENTS_CODE_AUTO_UPDATE
DEEPAGENTS_CODE_DEBUG
DEEPAGENTS_CODE_THEME
```

这个前缀还有一个通用覆盖作用：Deep Agents Code 会先检查 `DEEPAGENTS_CODE_{NAME}`，再回退到 `{NAME}`。

示例：

```bash
DEEPAGENTS_CODE_OPENAI_API_KEY=sk-cli-only
DEEPAGENTS_CODE_ANTHROPIC_API_KEY=
```

第二行将 Anthropic key 设为空，意味着 Deep Agents Code 可以忽略 shell 中已有的 `ANTHROPIC_API_KEY`。这适合多工具共享同一机器但需要隔离 `dcode` 行为的场景。

## 33.10 `config.toml` 的核心作用

`~/.deepagents/config.toml` 用于配置模型、provider、默认 agent、主题、更新策略和其他长期偏好。

常见范围包括：

- 默认模型与最近模型；
- 默认 agent 与最近 agent；
- provider 配置；
- model constructor params；
- retries；
- profile overrides；
- 添加模型到 `/model` switcher；
- custom base URL；
- compatible APIs；
- arbitrary providers；
- endpoints、keys 与 gateways。

它适合保存长期意图，而不是一次性临时覆盖。临时覆盖优先使用命令行 flag 或环境变量。

## 33.11 Default 与 recent

模型默认值配置：

```toml
[models]
default = "ollama:qwen3:4b"
recent = "google_genai:gemini-3.5-flash"
```

`default` 是用户有意设置的长期偏好，优先于 `recent`。`/model` 只会写入 `recent`，不会覆盖 `default`。

agent 默认值配置类似：

```toml
[agents]
default = "backend-dev"
recent = "frontend-dev"
```

`-a` 或 `--agent` 会覆盖两者；`-r` 或 `--resume` 会恢复 thread 原来的 agent，绕过 default/recent。

## 33.12 Provider configuration

Provider 配置位于：

```toml
[models.providers.<name>]
```

典型结构：

```toml
[models.providers.<name>]
display_name = "My Provider"
api_key_url = "https://provider.example/keys"
models = ["gpt-4o"]
api_key_env = "OPENAI_API_KEY"
base_url = "https://api.openai.com/v1"
class_path = "my_package.models:MyChatModel"
enabled = true

[models.providers.<name>.params]
temperature = 0
max_tokens = 4096

[models.providers.<name>.params."gpt-4o"]
temperature = 0.7
```

几个关键字段：

| 字段 | 作用 |
| --- | --- |
| `models` | 添加模型到交互式 `/model` switcher |
| `api_key_env` | 指定从哪个环境变量读取 API key |
| `base_url` | 自定义 provider endpoint |
| `class_path` | arbitrary provider 的 chat model class |
| `enabled` | 是否启用 provider |
| `params` | 传给 model constructor 的参数 |

`models` 中列出的模型会出现在 switcher 中，即使 bundled profile 中还没有该模型。这适合新模型刚发布、profile 还没更新的情况。

## 33.13 Model constructor params 与 retries

Model constructor params 可以控制 temperature、max tokens、reasoning effort、thinking budget、context size 等参数。

```toml
[models.providers.anthropic.params]
thinking = { type = "enabled", budget_tokens = 10000 }
max_tokens = 16000

[models.providers.openai.params]
reasoning = { effort = "high", summary = "auto" }
output_version = "responses/v1"
```

也可以对具体模型覆盖 provider-level 参数：

```toml
[models.providers.ollama.params."qwen3:4b"]
temperature = 0.5
```

对于重试次数，应优先使用：

```bash
--max-retries
```

或 top-level `[retries]` 配置，而不是混进 provider params。

## 33.14 Custom endpoints、compatible APIs 与 arbitrary providers

Configuration 页面还覆盖更高级的 provider 接入方式。

custom base URL 适合 provider 仍然是已知类型，但 endpoint 不同的场景。

compatible APIs 适合 OpenAI-compatible 或 Anthropic-compatible 服务。它们遵循类似接口，但 endpoint 和 key 可能不同。

arbitrary providers 则允许通过 `class_path` 指向任意 LangChain-compatible chat model class。这很强大，也意味着信任边界更高：配置中的 Python module 会被 import，module-level code 会执行。

因此，`class_path` 不应来自不可信项目或随意复制的配置。它相当于允许本机执行指定 Python 代码。

## 33.15 Skill directory allowlist

Deep Agents Code 会从标准 skill 目录发现 skills，但出于安全原因，对 symlink 或外部资源有 containment 限制。

如果团队把共享 skill assets 放在非标准位置，并通过标准 skill 目录中的 symlink 引用，可以把共享位置加入 allowlist：

```toml
[skills]
extra_allowed_dirs = [
    "~/shared-skills",
    "/opt/team-skills",
]
```

也可以用环境变量：

```bash
export DEEPAGENTS_CODE_EXTRA_SKILLS_DIRS="~/shared-skills:/opt/team-skills"
```

需要注意：这不会增加新的 skill discovery location。skills 仍然只从标准目录发现；allowlist 只是允许已发现的 skill 引用外部资源。

## 33.16 Themes

Deep Agents Code 支持通过 `/theme` 选择主题。所选主题会写入：

```toml
[ui]
theme = "langchain-dark"
```

也可以自定义主题：

```toml
[themes.my-solarized]
label = "My Solarized"
dark = true
primary = "#268BD2"
warning = "#B58900"
```

如果 theme name 有空格，需要 TOML quoting：

```toml
[themes."ocean breeze"]
label = "Ocean Breeze"
primary = "#0077B6"
background = "#CAF0F8"
```

还可以按 terminal 映射主题：

```toml
[ui.terminal_themes]
"Apple_Terminal" = "langchain-light"
"iTerm.app" = "langchain"
```

主题解析优先级是：

1. `DEEPAGENTS_CODE_THEME`；
2. `[ui.terminal_themes]` 当前 terminal 映射；
3. `[ui] theme`；
4. built-in default。

## 33.17 Auto-update 与卸载

Deep Agents Code 默认自动检查并安装更新。

关闭自动更新：

```toml
[update]
auto_update = false
```

或：

```bash
export DEEPAGENTS_CODE_AUTO_UPDATE=0
```

完全关闭更新检查：

```toml
[update]
check = false
```

或：

```bash
export DEEPAGENTS_CODE_NO_UPDATE_CHECK=1
```

手动更新可以使用 `/update`。

卸载二进制和隔离工具环境：

```bash
uv tool uninstall deepagents-code
```

该命令不会删除用户配置和 session data。若要删除全部数据：

```bash
rm -rf ~/.deepagents
```

## 33.18 Managed deployments

官方文档还面向企业或设备管理场景说明了 managed deployments。安装脚本支持 root 运行，适合 macOS MDM 工具，如 Kandji、Jamf 等。

可用环境变量包括：

| 变量 | 作用 |
| --- | --- |
| `DEEPAGENTS_CODE_VERSION` | 固定安装版本 |
| `DEEPAGENTS_CODE_PRERELEASE` | 预发布版本解析策略 |
| `DEEPAGENTS_CODE_EXTRAS` | 安装 extras，例如 `ollama,groq` |
| `DEEPAGENTS_CODE_PYTHON` | 指定 Python 版本 |
| `DEEPAGENTS_CODE_SKIP_OPTIONAL` | 跳过 optional tool checks |
| `DEEPAGENTS_CODE_VERBOSE` | 打印更详细安装日志 |
| `UV_BIN` | 指定 uv binary 路径 |

示例：

```bash
curl -LsSf https://langch.in/dcode | DEEPAGENTS_CODE_VERSION="0.1.16" bash
```

企业部署中，通常还会统一配置 auto-update 策略和 managed gateway，让所有用户的 model traffic 走受控入口。

## 33.19 External editor

Deep Agents Code 支持用外部编辑器撰写 prompt。按 `Ctrl+X` 或输入：

```text
/editor
```

它会按顺序检查：

1. `$VISUAL`；
2. `$EDITOR`；
3. 默认编辑器，macOS/Linux 为 `vi`，Windows 为 `notepad`。

GUI 编辑器如 VS Code、Cursor、Zed、Sublime Text、Windsurf 会自动附加 `--wait`，让 Deep Agents Code 等待用户关闭临时文件后再继续。

示例：

```bash
export VISUAL="code"
export EDITOR="nvim"
```

## 33.20 Hooks：生命周期事件外接系统

Hooks 让外部程序响应 Deep Agents Code 生命周期事件。配置文件是：

```text
~/.deepagents/hooks.json
```

基本示例：

```json
{
  "hooks": [
    {
      "command": ["bash", "-c", "cat >> ~/deepagents-events.log"],
      "events": ["session.start", "session.end"]
    }
  ]
}
```

每当匹配事件发生时，Deep Agents Code 会把 JSON payload 通过 stdin 传给 hook command。

可订阅事件包括：

| Event | 触发时机 |
| --- | --- |
| `session.start` | agent session 开始 |
| `session.end` | session 退出 |
| `user.prompt` | interactive mode 中用户提交消息 |
| `input.required` | Agent 需要 human input |
| `permission.request` | 工具调用需要用户批准 |
| `tool.error` | 工具调用出错 |
| `task.complete` | 当前任务完成 |
| `context.compact` | 即将压缩上下文 |

Hooks 的执行模型：

- 在 background thread 中运行；
- 多个匹配 hooks 并发调度；
- 每个命令 5 秒超时；
- fire-and-forget，不阻塞主流程；
- 首次事件分发时 lazy loading 配置；
- 默认不通过 shell 执行命令。

## 33.21 Hooks 的安全边界

Hooks 的信任模型类似 Git hooks 或 shell aliases。任何能写入 `~/.deepagents/hooks.json` 的人，都能让你的用户账户执行命令。

官方设计中有一些防护：

- payload 只通过 stdin JSON 传入，不拼进命令行参数；
- 默认 `shell=False`，避免 shell injection；
- malformed config 只产生日志 warning，不直接变成安全问题。

但核心原则仍然是：只添加可信来源的 hooks。Hook 拥有你用户账户的权限。

## 33.22 常见失败模式

第一个失败模式是只看 `config.toml`，忽略环境变量。很多配置会被 env 覆盖，尤其是 `DEEPAGENTS_CODE_` 前缀变量。

第二个失败模式是把 API key 放在错误层级。Provider key 应通过 `/auth`、`dcode auth` 或环境变量管理，不应混入 model params。

第三个失败模式是在不可信项目中运行 `dcode`。project `.env`、Makefile 和 build scripts 都可能影响运行环境。

第四个失败模式是以为 skill allowlist 会新增 discovery path。它只允许外部资源引用，不新增发现目录。

第五个失败模式是把 hook 当成低风险通知配置。实际上 hook 可以执行任意命令，应按代码执行权限对待。

第六个失败模式是忽略 `dcode config show/get/path`。排查配置时，应先看 effective value 和 source，再决定改哪里。

## 33.23 与前面章节的关系

本章是 Deep Agents Code 系列章节的配置枢纽。

| 前面章节 | 本章如何支撑 |
| --- | --- |
| 第 28 章 Code Overview | 解释 `dcode` 的配置文件和环境变量 |
| 第 29 章 Memory and Skills | 解释 skills allowlist 和 `.deepagents/` 项目配置 |
| 第 30 章 Remote Sandboxes | 依赖 env、extras、provider config 和 setup 相关变量 |
| 第 31 章 Code Subagents | 依赖 agent default/recent 和项目目录识别 |
| 第 32 章 Providers | 深入解释 credentials、provider params、base URL 和 arbitrary providers |

掌握本章后，读者应该能从“功能怎么用”进入“行为为什么这样解析”的层面。

## 本章小结

Deep Agents Code 的配置系统由 `~/.deepagents/config.toml`、`.env`、`hooks.json`、`.mcp.json`、credential store、环境变量、项目 `.env` 和交互命令共同组成。一般配置的解析顺序是 `DEEPAGENTS_CODE_` env、canonical env、`config.toml`、built-in default；provider key 还有 `/auth` stored key 参与解析。

工程上，排查配置问题应先使用 `dcode config show/get/path` 查看 effective value 和 source。长期偏好放 `config.toml`，密钥用 `/auth`、`dcode auth` 或环境变量，临时覆盖用命令行 flag 或 `DEEPAGENTS_CODE_` env。

读完本章后，读者应该理解：configuration 不是附属功能，而是 `dcode` 的治理层。它决定模型、凭证、安全边界、外部集成、UI 行为、更新策略和生命周期扩展。

## 参考资料

- https://docs.langchain.com/oss/python/deepagents/code/configuration
- https://docs.langchain.com/oss/python/deepagents/code/overview
- https://docs.langchain.com/oss/python/deepagents/code/providers
- https://docs.langchain.com/oss/python/deepagents/code/remote-sandboxes
- https://docs.langchain.com/oss/python/deepagents/code/memory-and-skills
- https://docs.langchain.com/oss/python/deepagents/code/mcp-tools
