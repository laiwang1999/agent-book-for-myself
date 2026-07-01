# 第 27 章 Agent Client Protocol：把 Deep Agent 接入代码编辑器

## 导读

这一章对应 Deep Agents 官方文档中的 Agent Client Protocol 页面。前一章讨论的是 sandbox-backed coding agent 的 IDE-like 前端：我们自己构建文件树、diff viewer 和聊天面板。本章换一个角度：如果用户已经在 Zed、JetBrains IDE、VS Code 或 Neovim 中工作，能不能让这些编辑器直接接入我们自己的 Deep Agent？

Agent Client Protocol，简称 ACP，正是为这个场景设计的。它标准化 coding agent 与代码编辑器或 IDE 之间的通信方式。通过 ACP，开发者可以把自定义 Deep Agent 暴露为一个 editor 可启动、可通信的 agent server，让编辑器负责提供项目上下文，并接收 Agent 的 rich updates。

本章会把官方页面整理为一套协议集成指南：先解释 ACP 解决的问题，再说明它和 MCP 的边界，最后介绍 `deepagents-acp` 的最小接入方式、stdio server 的运行模型、Zed 配置、Toad 本地运行，以及适合落地时关注的工程点。

## 27.1 本章要解决的问题

当 coding agent 要进入真实开发流程时，用户不一定愿意离开自己的编辑器。一个成熟的开发者通常已经有自己的工程目录、Git 状态、快捷键、终端、调试器和插件生态。如果 Agent 只能运行在独立网页里，集成成本会比较高。

ACP 要解决的是这些问题：

- 编辑器如何启动一个外部 coding agent；
- 编辑器如何把项目上下文传给 Agent；
- Agent 如何把回复、进度和更新返回给编辑器；
- 自定义 Deep Agent 如何复用 editor-native 工作流；
- 同一个 Agent 如何适配多个 ACP-compatible clients；
- Agent-editor 协议与 tool-server 协议应该如何区分。

换句话说，ACP 让 Deep Agent 不只是一套网页应用后端，也可以成为编辑器里的外部 Agent 能力。

## 27.2 ACP 的定位

ACP 的全称是 Agent Client Protocol。它的核心定位是 agent-editor integrations，也就是 Agent 与代码编辑器或 IDE 之间的协议。

| 协议 | 连接对象 | 主要用途 |
| --- | --- | --- |
| ACP | Agent server 与 editor / IDE client | 让编辑器启动并使用 coding agent |
| MCP | Agent / model 与 external tool servers | 让 Agent 调用外部工具、资源和服务 |

这一区分非常重要。ACP 不是用来给 Agent 增加工具的，它解决的是“编辑器如何使用 Agent”。如果你的目标是让 Agent 调用外部 server 上的工具，应看 MCP；如果你的目标是让 Zed、JetBrains 或 VS Code 能启动并对话你的 Deep Agent，应看 ACP。

可以把关系理解为：

```mermaid
flowchart LR
    Editor["Code editor / IDE"] -->|ACP| AgentServer["Deep Agent ACP Server"]
    AgentServer --> Agent["Deep Agent"]
    Agent -->|optional MCP| ToolServer["External tool server"]
```

在这个结构中，ACP 位于编辑器和 Agent 之间；MCP 位于 Agent 和工具系统之间。两者可以同时存在，但职责不同。

## 27.3 安装 `deepagents-acp`

Deep Agents 提供了独立的 ACP integration package：`deepagents-acp`。可以使用 pip 或 uv 安装。

```bash
pip install deepagents-acp
```

或者：

```bash
uv add deepagents-acp
```

安装后，你可以把已有的 Deep Agent 包装成 ACP server。这个 server 通常不是由用户手动交互运行，而是由 ACP client，也就是代码编辑器，作为外部命令启动。

## 27.4 最小 ACP server

官方给出的最小示例是：创建 Deep Agent，传给 `AgentServerACP`，再使用 `run_agent(server)` 运行。

```python
import asyncio

from acp import run_agent
from deepagents import create_deep_agent
from langgraph.checkpoint.memory import MemorySaver

from deepagents_acp.server import AgentServerACP


async def main() -> None:
    agent = create_deep_agent(
        model="google_genai:gemini-3.5-flash",
        system_prompt="You are a helpful coding assistant",
        checkpointer=MemorySaver(),
    )

    server = AgentServerACP(agent)
    await run_agent(server)


if __name__ == "__main__":
    asyncio.run(main())
```

这段代码里的几个点需要读者注意。

第一，`create_deep_agent` 仍然是 Deep Agent 的核心入口。你可以像普通 Deep Agent 一样设置 custom prompt、tools、middleware 或 subagents。

第二，`AgentServerACP(agent)` 是协议适配层。它把 Deep Agent 包装成 ACP server，让 ACP client 能按协议与它通信。

第三，`run_agent(server)` 会以 stdio mode 运行。也就是说，它从 stdin 读取请求，从 stdout 写回响应。编辑器通过启动这个命令，并连接它的标准输入输出，完成协议通信。

## 27.5 stdio 模式意味着什么

stdio 模式看起来不像传统 Web API，但它非常适合编辑器插件启动本地工具。编辑器可以在用户工作区内启动一个进程，通过标准输入输出发送请求和接收事件，而不需要开发者手动配置 HTTP 端口。

这个模式带来几个工程含义：

| 方面 | 含义 |
| --- | --- |
| 启动方式 | 通常由编辑器配置中的 command 启动 |
| 通信通道 | stdin / stdout，而不是 HTTP |
| 日志处理 | 不要把非协议日志随意写到 stdout |
| 环境变量 | API key、模型配置通常由启动命令或 `.env` 提供 |
| 工作目录 | 需要明确 command 的执行目录或传入项目路径 |

尤其要注意 stdout。因为 stdout 是协议通道，调试日志最好写到 stderr 或文件中，避免污染协议消息。

## 27.6 自定义 Deep Agent 能力

ACP 只是外层协议，真正的能力仍来自 Deep Agent 本身。因此你可以在 `create_deep_agent` 中继续组合前面章节讲过的能力：

- custom system prompt；
- tools；
- middleware；
- subagents；
- memory；
- checkpointer；
- sandbox backend；
- permissions；
- skills。

例如，一个面向编辑器的 coding agent 通常会需要：

| 能力 | 作用 |
| --- | --- |
| filesystem tools | 读取和修改项目文件 |
| shell / execute | 运行测试、格式化、构建命令 |
| checkpointer | 保留会话状态 |
| permissions | 对写文件、执行命令等敏感操作进行控制 |
| subagents | 将研究、修改、测试、审查拆给不同 specialist |
| memory / skills | 复用项目规范和用户偏好 |

ACP 不会替你设计这些能力。它只是让这些能力能够被 editor client 调用。

## 27.7 可用客户端

官方页面列出了一些可运行 ACP agent server 的客户端：

| Client | 说明 |
| --- | --- |
| Zed | 支持 external agents，可通过 settings 注册 ACP server |
| JetBrains IDEs | JetBrains AI Assistant 支持 ACP |
| Visual Studio Code | 可通过 `vscode-acp` 接入 |
| Neovim | 可通过 ACP-compatible plugins 接入 |

这意味着同一个 Deep Agent 不一定要为每个编辑器重写一套集成。只要 client 支持 ACP，就可以用统一的 server 入口对接。

## 27.8 在 Zed 中注册 Deep Agents

官方文档提供了 Zed 的示例路径。首先克隆 `deepagents` 仓库并安装依赖：

```bash
git clone https://github.com/langchain-ai/deepagents.git
cd deepagents/libs/acp
uv sync --all-groups
chmod +x run_demo_agent.sh
```

然后复制环境变量示例，并配置模型凭证：

```bash
cp .env.example .env
```

示例中需要设置 `ANTHROPIC_API_KEY`。

接着，在 Zed 的 `settings.json` 中配置 ACP agent server command：

```json
{
  "agent_servers": {
    "DeepAgents": {
      "type": "custom",
      "command": "/your/absolute/path/to/deepagents/libs/acp/run_demo_agent.sh"
    }
  }
}
```

配置完成后，可以打开 Zed 的 Agents panel，并启动 Deep Agents thread。这里的关键不是 `run_demo_agent.sh` 本身，而是 Zed 通过 `command` 启动一个 ACP server 进程，然后与它通信。

## 27.9 使用 Toad 管理本地 ACP server

如果只是想把 ACP agent server 当作本地开发工具运行，官方页面提到可以使用 Toad 管理进程。

```bash
uv tool install -U batrachian-toad
```

然后运行：

```bash
toad acp "python path/to/your_server.py" .
```

或者：

```bash
toad acp "uv run python path/to/your_server.py" .
```

最后一个 `.` 通常表示当前项目目录。对 coding agent 来说，工作目录很重要，因为编辑器和 Agent 都需要理解“当前项目”是什么。

## 27.10 与 Sandbox UI 的关系

上一章的 sandbox frontend 是自己构建一个网页 IDE。本章的 ACP 是把 Agent 接进已有编辑器。两者不是互斥关系，而是面向不同产品形态。

| 方案 | 适合场景 | 优势 | 代价 |
| --- | --- | --- | --- |
| 自建 Sandbox UI | 产品化 coding workspace、网页应用、受控体验 | UI 完全可控，可深度定制 diff、文件树和审批 | 需要自己实现前端和文件 API |
| ACP editor integration | 用户已经在本地 IDE 中开发 | 利用现有编辑器上下文和工作流 | 受 ACP client 能力和配置方式约束 |

如果你的用户是开发者，并且已经在编辑器中工作，ACP 可以降低迁移成本。如果你的目标是构建一个浏览器中的 AI coding product，自建 sandbox UI 更容易统一体验。

## 27.11 工程注意点

第一，明确 stdout 的用途。ACP server 通过 stdio 通信，stdout 是协议输出，不适合随意打印调试日志。

第二，管理好环境变量。编辑器启动 agent server 时，可能不会继承你终端里的全部环境。API key、模型配置和项目路径需要在 command、`.env` 或启动脚本中明确处理。

第三，给命令使用绝对路径。Zed 示例中 command 使用绝对路径，这是为了避免编辑器进程工作目录不同导致找不到脚本。

第四，保留 checkpoint。编辑器会话通常不是一次性问答，`MemorySaver` 或更持久的 checkpointer 可以让 Agent 维持上下文。

第五，针对 coding agent 加权限控制。能被编辑器启动不等于可以不受限制地写文件或执行 shell。涉及文件修改、命令执行、网络访问时，仍然需要 permissions 和 guardrails。

## 27.12 常见误解

第一个误解是把 ACP 当作 MCP。ACP 面向 editor-client integration；MCP 面向 tool integration。两者可以配合，但不能互相替代。

第二个误解是以为接入 ACP 后就自动拥有代码能力。ACP 只是协议外壳，Agent 是否会读写文件、执行命令、理解项目结构，取决于你给 Deep Agent 配置了哪些 tools、sandbox 和上下文。

第三个误解是忽略 stdio 的日志约束。如果把普通日志写到 stdout，可能破坏协议通信。

第四个误解是只在单个编辑器里测试。ACP 的价值在于跨 client，但不同 client 的 UI 和上下文能力可能不同，生产前应至少验证目标编辑器的实际行为。

## 本章小结

ACP 让 Deep Agent 可以作为 editor-compatible coding agent 被 Zed、JetBrains、VS Code、Neovim 等客户端启动和使用。它解决的是 Agent 与编辑器之间的协议集成问题，而不是 Agent 调用外部工具的问题；后者属于 MCP 的职责范围。

通过 `deepagents-acp`，开发者可以把已有 Deep Agent 包装为 `AgentServerACP`，并用 `run_agent(server)` 在 stdio 模式下运行。编辑器通过配置 command 启动这个 server，再把项目上下文和用户请求交给 Agent。

读完本章后，读者应该理解：ACP 是把 Deep Agent 带进现有开发环境的一条路径。它适合 editor-native workflow，而自建 sandbox UI 更适合完整网页产品。真正的 Agent 能力仍然来自 Deep Agent 本身的 tools、memory、subagents、permissions 和 sandbox 设计。

## 参考资料

- https://docs.langchain.com/oss/python/deepagents/acp
- https://agentclientprotocol.com/get-started/introduction
- https://agentclientprotocol.com/get-started/clients
- https://docs.langchain.com/oss/python/langchain/mcp/
- https://github.com/langchain-ai/deepagents/blob/main/libs/acp/examples/demo_agent.py
- https://github.com/langchain-ai/deepagents/blob/main/libs/acp/run_demo_agent.sh
- https://zed.dev/docs/ai/external-agents
- https://github.com/batrachianai/toad
