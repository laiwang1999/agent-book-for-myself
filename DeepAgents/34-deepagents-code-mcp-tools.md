# 第 34 章 MCP Tools：让 Deep Agents Code 加载外部工具服务器

## 导读

这一章对应 Deep Agents Code 文档中的 MCP tools 页面。前面章节已经说明 `dcode` 自带文件、shell、web search、memory、skills、subagents 等能力。本章讨论如何通过 MCP，把外部服务器提供的工具加入 `dcode`。

MCP，全称 Model Context Protocol，是一种让 Agent 连接外部工具、资源和服务的协议。对于 Deep Agents Code 来说，MCP 的价值是：不修改 Agent 本身，就能把文件系统、API、数据库、文档服务、GitHub、Linear、LangSmith 等外部能力作为工具暴露给 Agent。

Deep Agents Code 会在启动时自动发现 `.mcp.json`，连接配置的 MCP servers，发现它们的 tools，并把这些工具与内置工具一起交给 Agent 使用。本章会围绕配置文件位置、server transport、tool filtering、OAuth login、server status、project-level trust、system prompt awareness 和 troubleshooting 展开。

## 34.1 本章要解决的问题

在真实工程场景中，coding agent 经常需要访问内置工具之外的系统：

- 从内部 API 查询数据；
- 读取公司文档；
- 访问数据库；
- 操作 GitHub 或 Linear；
- 调用 LangSmith 工具；
- 连接特定文件系统或云服务；
- 通过自定义 server 暴露团队专用能力。

如果每种能力都要写进 Agent 代码，扩展成本会很高。MCP tools 的目标是把这些能力放到外部 server 中，让 Deep Agents Code 通过标准协议发现和调用。

## 34.2 MCP 在 `dcode` 中的位置

MCP tools 是 `dcode` 的外部工具扩展层。它不替代模型 provider，也不替代 ACP。

| 机制 | 连接对象 | 作用 |
| --- | --- | --- |
| Model provider | `dcode` 与 LLM API | 提供推理模型 |
| MCP | `dcode` 与 external tool servers | 提供额外工具 |
| ACP | Editor 与 Agent server | 让编辑器使用 Agent |

在 `dcode` 中，MCP server 启动或连接后，其 tools 会被加入 Agent 可用工具集合。模型可以像调用内置工具一样调用这些 MCP tools。

```mermaid
flowchart LR
    DCode["Deep Agents Code"] --> LLM["Model provider"]
    DCode --> Builtin["Built-in tools"]
    DCode --> MCP1["MCP server: filesystem"]
    DCode --> MCP2["MCP server: GitHub"]
    DCode --> MCP3["MCP server: internal API"]
    MCP1 --> Tools["Discovered tools"]
    MCP2 --> Tools
    MCP3 --> Tools
```

## 34.3 Quickstart：添加 LangChain docs MCP server

官方 quickstart 用 LangChain documentation MCP server 做例子。

用户级配置文件：

```bash
mkdir -p ~/.deepagents
touch ~/.deepagents/.mcp.json
```

项目级配置文件：

```bash
touch .mcp.json
```

项目隐藏配置：

```bash
mkdir -p .deepagents
touch .deepagents/.mcp.json
```

然后加入 server：

```json
{
  "mcpServers": {
    "docs-langchain": {
      "type": "http",
      "url": "https://docs.langchain.com/mcp"
    }
  }
}
```

启动：

```bash
dcode
```

启动时，Deep Agents Code 会自动发现配置、连接 server、加载 tools，并显示类似：

```text
✓ Loaded 3 MCP tools
```

在交互式 session 中，可以运行：

```text
/mcp
```

查看每个 server 的状态、transport 和工具列表。

## 34.4 Auto-discovery 与配置优先级

Deep Agents Code 会自动搜索 `.mcp.json`，不需要额外 flag。

发现位置按低到高优先级如下：

| Priority | Location | Scope |
| --- | --- | --- |
| 1 | `~/.deepagents/.mcp.json` | 用户级，应用于所有项目 |
| 2 | `<project>/.deepagents/.mcp.json` | 项目级，隐藏在 `.deepagents` 子目录 |
| 3 | `<project>/.mcp.json` | 项目级，项目根目录，兼容 Claude Code |

项目根目录是最近的包含 `.git` 的父目录；如果找不到，则回退到当前工作目录。

多个配置文件会合并 `mcpServers`。如果同名 server 出现在多个文件中，高优先级配置会覆盖低优先级配置。这允许项目覆盖用户级 server，例如锁定同名 server 的不同版本或 URL。

## 34.5 Flags：显式配置与禁用

MCP 相关 flags：

| Flag | 行为 |
| --- | --- |
| `--mcp-config PATH` | 添加显式 config，作为最高优先级来源合并 |
| `--no-mcp` | 完全禁用 MCP，不加载任何 servers |

两个 flag 互斥。

如果项目根目录已有 Claude Code 使用的 `.mcp.json`，Deep Agents Code 会自动识别，无需重复配置。这使得同一份项目 MCP 配置可以被多个 Agent 工具复用。

## 34.6 Configuration format

`.mcp.json` 的顶层字段是 `mcpServers`。每个 key 是 server name，value 是该 server 的连接配置。

server name 必须匹配：

```text
[A-Za-z0-9_-]+
```

因为 server name 会用作 OAuth token 文件名的一部分，路径分隔符和 shell metacharacters 会在配置加载时被拒绝。

## 34.7 stdio servers

stdio 是默认 transport。Deep Agents Code 会把 stdio MCP server 作为子进程启动，通过 stdin/stdout 通信。

```json
{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
      "env": {}
    },
    "github": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-github"],
      "env": { "GITHUB_TOKEN": "your-token" }
    }
  }
}
```

stdio server 的关键字段：

| 字段 | 作用 |
| --- | --- |
| `command` | 要执行的可执行文件，必需 |
| `args` | command 参数 |
| `env` | 给子进程设置的环境变量 |

stdio servers 会在 tool calls 之间保持运行。这适合本地工具、项目工具或需要持续进程的 MCP server。

## 34.8 SSE 与 HTTP servers

远程 MCP server 可以使用 SSE 或 HTTP transport。

SSE 示例：

```json
{
  "mcpServers": {
    "remote-api": {
      "type": "sse",
      "url": "https://api.example.com/mcp",
      "headers": { "Authorization": "Bearer your-token" }
    }
  }
}
```

HTTP 示例类似：

```json
{
  "mcpServers": {
    "remote-api": {
      "type": "http",
      "url": "https://api.example.com/mcp",
      "headers": { "Authorization": "Bearer ${INTERNAL_API_TOKEN}" }
    }
  }
}
```

`type` 也可以写成 `transport`，用于兼容其他 MCP clients。HTTP 的 `streamable_http` 和 `streamable-http` 也被接受为别名。

## 34.9 Header environment variables

HTTP/SSE headers 支持 `${VAR}` 形式的环境变量替换：

```json
{
  "mcpServers": {
    "internal-api": {
      "type": "http",
      "url": "https://api.example.com/mcp",
      "headers": {
        "Authorization": "Bearer ${INTERNAL_API_TOKEN}"
      }
    }
  }
}
```

替换发生在 server activation 阶段，而不是 config load 阶段。一个变量未设置，只会导致依赖它的 server 失败，其他 servers 仍然可以启动。

这对安全和可用性都有意义：敏感 token 不必写进 `.mcp.json`；同时单个 server 的缺失 credential 不会拖垮整个 `dcode` 启动。

## 34.10 Multiple servers

可以配置任意数量的 MCP servers。所有 server 的 tools 会合并后提供给 Agent。

```json
{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/home/user/projects"]
    },
    "github": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-github"],
      "env": { "GITHUB_TOKEN": "ghp_..." }
    },
    "database": {
      "type": "sse",
      "url": "https://db-mcp.internal:8080/mcp",
      "headers": { "Authorization": "Bearer ..." }
    }
  }
}
```

多 server 场景中，server name 很重要。Deep Agents Code 会在 system prompt 中按 server name 和 transport type 列出 MCP servers 和 tools，帮助模型理解工具来源与故障域。

## 34.11 Tool filtering

每个 server 可以通过两种字段缩小暴露给 Agent 的 tools：

| 字段 | 作用 |
| --- | --- |
| `allowedTools` | 只保留列出的工具 |
| `disabledTools` | 移除列出的工具，保留其他工具 |

示例：

```json
{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
      "allowedTools": ["read_file", "list_directory"]
    },
    "github": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-github"],
      "disabledTools": ["delete_repository", "delete_*_branch"]
    }
  }
}
```

`allowedTools` 和 `disabledTools` 不能同时设置。二者也不能设置为空列表：空 `allowedTools` 会默默移除所有工具，空 `disabledTools` 是无意义 no-op，因此配置加载时会拒绝。

匹配规则支持 literal tool name，也支持 `fnmatch` 风格 glob。匹配会同时对 bare MCP tool name 和 server-prefixed form 生效。

未匹配到任何 loaded tool 的条目会记录 warning，而不是报错。这允许 MCP server 在版本更新后工具列表变化，而不直接破坏配置。

## 34.12 OAuth login

对于需要 OAuth 的远程 MCP servers，可以设置：

```json
{
  "mcpServers": {
    "linear": {
      "type": "http",
      "url": "https://mcp.linear.app/mcp",
      "auth": "oauth"
    }
  }
}
```

`auth: "oauth"` 不能和 `Authorization` header 同时使用，也不能用于 stdio server。

登录命令：

```bash
dcode mcp login linear
```

不同 server 可能走不同 OAuth 流程：

| Server 类型 | 登录方式 |
| --- | --- |
| Spec-compliant servers | Dynamic Client Registration + Authorization Code + PKCE |
| Slack | 使用 Slack public client，并可指定 team ID |
| GitHub Copilot API | RFC 8628 Device Authorization Grant |

也可以指定 config：

```bash
dcode mcp login linear --config ./mcp-config.json
```

## 34.13 OAuth token storage

OAuth tokens 会保存到：

```text
~/.deepagents/.state/mcp-tokens/<server>-<sha256-16(url)>.json
```

其中 `<sha256-16(url)>` 是 server URL 的 SHA-256 前 16 位。这样同名 server 指向不同 URL 时，会使用不同 token 文件，避免 dev/prod 互相覆盖。

安全属性：

- token directory mode 为 `0700`；
- token file mode 为 `0600`；
- 文件包含 access token、refresh token 和动态注册 client info；
- schema-versioned payload；
- 原子写入，先写临时文件再 rename。

如果 refresh 失败，例如 refresh token 过期或被撤销，Deep Agents Code 会把 server 标记为 `unauthenticated`，而不是让整个 Agent 崩溃。用户重新运行：

```bash
dcode mcp login <server>
```

即可恢复。

## 34.14 Server status

启动后，每个 configured server 会进入三种状态之一：

| Status | 含义 |
| --- | --- |
| `ok` | 已连接，tools 已加载并可用 |
| `unauthenticated` | 需要 OAuth login，或 refresh 失败 |
| `error` | pre-flight、discovery 或 transport setup 失败 |

单个 server 失败不会中止整个启动。Agent 会带着成功加载的 servers 继续运行。欢迎横幅会显示 unauthenticated 和 errored server 数量；`/mcp` 会展示每个 server 的状态、transport、tool list 和失败原因。

这是一种重要的故障隔离策略：外部工具系统不稳定时，Agent 不应因为一个 server 挂了就完全不可用。

## 34.15 Project-level trust

项目级 MCP configs 有安全风险：

- stdio server 可以执行本地命令；
- remote server 的 headers 可以插值本地 `${VAR}`；
- remote server 可能在 pre-flight 时访问 localhost 或 cloud metadata endpoint；
- 恶意项目可以试图通过 config exfiltrate secrets。

因此 Deep Agents Code 对 project-level entries 默认采用 default-deny。

行为如下：

| 模式 | 行为 |
| --- | --- |
| Interactive mode | 激活 project servers 前弹出 approval，显示 stdio command 和 remote URL |
| Non-interactive mode | 默认跳过 project servers |
| User-level config | 总是 trusted |
| `dcode mcp login` | 未 trusted 的 project config 会被跳过 |

跳过提示并信任项目：

```bash
dcode --trust-project-mcp
dcode -n "run tests" --trust-project-mcp
```

信任决策存储在：

```text
~/.deepagents/.state/mcp_trust.json
```

其中 key 是绝对 project root path，value 是 project-level config 内容拼接后的 SHA-256 digest。修改 `.mcp.json` 会让 fingerprint 失效，触发重新审批。

## 34.16 Project-level trust 的安全含义

一个 trusted stdio MCP server 拥有与你用户账户相同的权限。因此，批准前应检查命令本身，而不只是 server name。

对于 remote entries，也需要谨慎。虽然它们不是本地命令，但可以利用 headers 中的 `${VAR}` 读取本地环境变量，并把请求发往远程 server。

因此，项目级 MCP config 的信任模型应接近 Git hooks：只信任你愿意运行其脚本的 repository。

## 34.17 System prompt awareness

连接成功的 MCP servers 和 tools 会自动列入 Agent 的 system prompt，并按 server name 与 transport type 分组。

这样做有两个好处：

1. 模型知道哪些外部工具可用；
2. 模型能理解工具 provenance 和 failure domain。

例如，同样是读取文件，内置 `read_file`、filesystem MCP server 的 `read_file`、内部文档 MCP server 的 `search` 在来源和风险上都不同。system prompt 中的分组能帮助模型做更合理的工具选择。

## 34.18 Troubleshooting

官方页面列出了一些常见排查方向。

stdio server 启动失败时，先在 Deep Agents Code 外部运行同样命令：

```bash
npx -y @modelcontextprotocol/server-filesystem /tmp
```

常见原因：

- package 未安装；
- `npx` 不在 `PATH`；
- 必要环境变量缺失。

SSE/HTTP connection refused 时，检查 remote server 是否运行、URL 是否正确、headers 是否包含认证信息。

Tools 不出现时，先看启动输出。如果显示 `✓ Loaded 0 MCP tools`，说明 server 可能启动成功但没有 advertise tools，应查 server 自身日志。

`unauthenticated` 出现在 `/mcp` 中时，运行：

```bash
dcode mcp login <server>
```

`Invalid MCP config` 常见原因包括：

- server name 不匹配 `[A-Za-z0-9_-]+`；
- stdio server 上设置 `auth: oauth`；
- 同一 entry 同时设置 `command` 和 `url`；
- header value 不是 string；
- 同时设置 `allowedTools` 和 `disabledTools`。

`${VAR}` header 失败时，导出变量或写入 `~/.deepagents/.env`。需要更细日志时，可以设置：

```bash
DEEPAGENTS_CODE_DEBUG=1
```

## 34.19 常见失败模式

第一个失败模式是把 project `.mcp.json` 当作无害配置。它可能启动本地命令或读取环境变量，应按可执行代码看待。

第二个失败模式是同时设置 `allowedTools` 和 `disabledTools`。二者互斥，应选择白名单或黑名单策略。

第三个失败模式是在 stdio server 上配置 OAuth。OAuth 只适用于 HTTP/SSE remote server。

第四个失败模式是把 secrets 直接写进 headers。更好的方式是 `${VAR}` 插值，并把变量放在受控环境中。

第五个失败模式是忽略单 server 失败。`dcode` 仍会启动，但某些 tools 不可用，应通过 `/mcp` 检查状态。

## 34.20 与前面章节的关系

本章是第 33 章 Configuration 中 `.mcp.json` 的具体展开，也是第 28 章 Code Overview 中 MCP tools 能力的落地说明。

它也和第 27 章 ACP 形成边界对照：

| 机制 | 作用 |
| --- | --- |
| ACP | 让编辑器作为 client 使用 Agent |
| MCP | 让 Agent 使用外部 tool servers |

ACP 解决 agent-editor integration；MCP 解决 tool integration。两者可以同时出现在一个 coding workflow 中，但职责不同。

## 本章小结

MCP tools 让 Deep Agents Code 可以在不修改 Agent 本体的情况下接入外部工具服务器。通过用户级或项目级 `.mcp.json`，`dcode` 可以自动发现 stdio、SSE、HTTP MCP servers，加载它们的 tools，并把工具信息加入 system prompt。

工程上，MCP 配置的关键点包括 discovery precedence、transport 类型、header 环境变量、tool filtering、OAuth login、token storage、server status 和 project-level trust。尤其是项目级 trust：MCP config 可以执行命令或暴露环境变量，必须按可执行代码对待。

读完本章后，读者应该理解：MCP 是 Deep Agents Code 的外部工具扩展层。它强大但有安全边界，适合把团队 API、文档、数据库和平台工具以标准协议接入 Agent。

## 参考资料

- https://docs.langchain.com/oss/python/deepagents/code/mcp-tools
- https://docs.langchain.com/oss/python/deepagents/code/configuration
- https://docs.langchain.com/oss/python/deepagents/code/overview
- https://docs.langchain.com/oss/python/langchain/mcp
- https://modelcontextprotocol.io/
- https://docs.langchain.com/mcp
- https://docs.langchain.com/langsmith/langsmith-remote-mcp
