# 第 17 章 Sandboxes：隔离执行环境与边界治理

## 导读

这一章对应 Deep Agents 官方文档中的 Sandboxes 页面。Deep Agent 可以生成代码、读写文件、运行 shell 命令、安装依赖、执行测试和访问网络。这些能力一旦放到生产系统中，就必须回答一个安全问题：这些代码和命令应该在哪里运行，如何防止它们接触宿主机文件、凭据和内部网络？

Sandbox 提供的就是这个边界。它把 Agent 的代码执行和文件操作放进隔离环境中。与 `StateBackend`、`FilesystemBackend`、`StoreBackend` 这类只暴露文件操作的 backend 不同，sandbox backend 还会给 Agent 提供 `execute` 工具，让 Agent 在隔离环境中运行任意 shell 命令。

本章会把官方页面整理为一套沙箱工程指南：先解释为什么需要 sandbox，再讲 provider、生命周期、thread-scoped 与 assistant-scoped、两种集成模式、`execute` 的实现方式、文件传输平面，以及 secrets 与网络外传风险。

## 17.1 本章要解决的问题

没有 sandbox 的 Agent，一旦拥有 shell，就可能直接接触宿主机：

- 读取本地 `.env`、私钥、数据库凭据；
- 修改项目文件或系统文件；
- 消耗宿主机 CPU、内存和磁盘；
- 访问内部网络；
- 把敏感内容通过 HTTP 或 DNS 外传；
- 安装不可信依赖并执行任意代码。

Sandbox 的目标不是让 Agent “更会写代码”，而是让它在可控边界内写代码、运行命令和处理文件。对 coding agent、data analysis agent、文件处理 agent 来说，sandbox 是生产化安全边界的一部分。

## 17.2 Sandbox backend 提供什么能力

配置 sandbox backend 后，Deep Agent 通常会获得：

- 标准文件系统工具：`ls`、`read_file`、`write_file`、`edit_file`、`glob`、`grep`；
- `execute` 工具：在 sandbox 内运行 shell 命令；
- 与宿主机隔离的文件系统和进程边界。

这意味着 Agent 的文件读写和命令执行都发生在 sandbox 环境里，而不是直接作用于运行应用的服务器。对于长任务，Agent 可以在 sandbox 中创建代码、安装包、运行测试、生成报告和保存 artifacts。

但 sandbox 不是万能防护。它保护宿主机不被直接访问，却不阻止 Agent 在 sandbox 内执行恶意命令，也不自动阻止网络外传。安全设计必须继续覆盖网络、secrets、输出审查和 human-in-the-loop。

## 17.3 适合使用 sandbox 的场景

Sandboxes 特别适合两类 Agent。

第一类是 coding agents。它们需要 clone repository、修改代码、运行测试、执行构建、使用 git，甚至运行 Docker-in-Docker。没有 sandbox，这些操作会直接影响宿主机。

第二类是 data analysis agents。它们需要上传数据文件、安装 `pandas`、`numpy` 等库，运行统计分析，生成图表、PowerPoint、CSV 或报告。Sandbox 可以让这些操作在隔离环境中完成。

也可以把适用场景概括为：

| 场景 | 为什么需要 sandbox |
| --- | --- |
| 执行用户提供代码 | 代码不可信 |
| 安装依赖 | 依赖可能有副作用 |
| 运行测试和构建 | 可能消耗大量资源 |
| 处理上传文件 | 文件可能包含恶意内容 |
| 生成 artifacts | 需要隔离工作目录 |
| 访问网络 | 需要限制和观测外部访问 |

如果 Agent 只是调用受控业务 API，不需要任意 shell，sandbox 不一定是第一选择。此时 host-side tools 可能更安全，因为凭据可以留在应用服务端。

## 17.4 可用 provider 与基本接入方式

Deep Agents 支持多个 sandbox provider。官方页面展示的 provider 包括：

- LangSmith；
- AgentCore；
- Daytona；
- E2B；
- Modal；
- NVIDIA OpenShell；
- Runloop；
- Vercel。

基本接入模式通常是：

1. 使用 provider SDK 创建 sandbox、devbox 或 interpreter；
2. 用对应 LangChain integration 包装成 Deep Agents backend；
3. 把 backend 传给 `create_deep_agent`；
4. Agent 执行任务；
5. 在 `finally` 中停止或删除 sandbox。

简化示例：

```python
from deepagents import create_deep_agent
from deepagents.backends import LangSmithSandbox
from langsmith.sandbox import SandboxClient

client = SandboxClient()
ls_sandbox = client.create_sandbox()
backend = LangSmithSandbox(sandbox=ls_sandbox)

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    system_prompt="You are a Python coding assistant with sandbox access.",
    backend=backend,
)

try:
    result = agent.invoke({
        "messages": [{
            "role": "user",
            "content": "Create a small Python package and run pytest",
        }]
    })
finally:
    client.delete_sandbox(ls_sandbox.name)
```

不同 provider 的生命周期 API 不同，有的是 `stop()`，有的是 `kill()`、`terminate()` 或 `shutdown()`。工程上必须把清理逻辑放进可靠路径，否则 sandbox 会持续消耗资源和成本。

## 17.5 Lifecycle：thread-scoped 与 assistant-scoped

Sandbox 生命周期通常有两种常见 scope。

| Scope | 含义 | 适合场景 | 风险 |
| --- | --- | --- | --- |
| Thread-scoped | 每个 conversation 一个 sandbox，同 thread 后续 turn 复用 | 用户任务隔离、数据分析、临时文件处理 | 创建频繁，需 TTL 清理 |
| Assistant-scoped | 同一 assistant 的所有 threads 共用一个 sandbox | coding assistant、需要保留 repo 和依赖缓存 | 状态累积，跨 conversation 污染风险更高 |

Thread-scoped 是更安全的默认选择。每个 conversation 有独立环境，用户上传文件和临时产物不会自然流到其他 conversation。缺点是每次新 thread 都可能要重新安装依赖或准备环境。

Assistant-scoped 适合需要复用环境的 Agent。例如代码助手可以保留 cloned repository、依赖缓存和构建产物，减少重复初始化成本。但它也会积累状态，必须配置 TTL、snapshot reset 或清理逻辑，防止磁盘和内存无界增长。

无论哪种 scope，都应该记录 thread 或 assistant 与 sandbox name 的映射，并在后续 run 中稳定解析到同一个 sandbox。

## 17.6 两种集成模式：Agent in sandbox 与 sandbox as tool

官方页面介绍了两种架构模式。

第一种是 Agent in sandbox。Agent 本身运行在 sandbox 内，外部应用通过网络与它通信。这种模式接近本地开发体验，Agent 与执行环境耦合紧密。但它有几个代价：

- API keys 往往需要进入 sandbox，安全风险更高；
- 更新 Agent 代码需要重新构建镜像；
- 需要额外 HTTP 或 WebSocket 通信层。

第二种是 Sandbox as tool。Agent 运行在应用服务器或本机上，只有需要执行代码或操作文件时，才通过 sandbox backend 调用远程 sandbox。官方示例主要采用这种模式。

它的优点是：

- Agent 代码可以快速更新，不需要重建 sandbox 镜像；
- Agent state 和执行环境分离；
- API keys 可以留在 sandbox 外；
- sandbox 崩溃不会丢失 Agent state；
- 可以并行使用多个 sandboxes；
- 通常按执行时间付费。

它的代价是每次执行调用都有网络延迟。

对大多数应用，`sandbox as tool` 是更清晰的默认选择。只有当 provider SDK 已经很好地处理 sandbox 内通信，或者你希望生产环境尽量复刻本地开发方式时，才优先考虑 `agent in sandbox`。

## 17.7 Isolation boundaries：sandbox 能保护什么，不能保护什么

Sandbox provider 通常能保护宿主机：

- Agent 不能读取宿主机本地文件；
- Agent 不能直接访问宿主机环境变量；
- Agent 不能干扰宿主机其他进程；
- 文件和 shell 操作限制在 sandbox 内。

但 sandbox 不自动解决两类风险。

第一是 context injection。攻击者如果控制了 Agent 输入的一部分，可以诱导 Agent 在 sandbox 内运行任意命令。Sandbox 隔离了宿主机，但 Agent 在 sandbox 内仍然拥有很大控制权。

第二是 network exfiltration。如果 sandbox 有网络访问，context-injected Agent 可以把 sandbox 内数据通过 HTTP 或 DNS 发送出去。某些 provider 支持阻断网络，例如 Modal 的 `blockNetwork` 选项，但这不是所有 provider 的默认行为。

因此，sandbox 是隔离边界，不是安全策略的全部。生产系统仍需要限制网络、管理 secrets、审查输出和监控异常行为。

## 17.8 `execute` 方法：sandbox backend 的核心

Sandbox backend 的核心方法是 `execute()`。它运行 shell 命令并返回输出。其他文件系统操作，例如 `read`、`write`、`edit`、`ls`、`glob`、`grep`，都可以由 `BaseSandbox` 基于 `execute()` 构造脚本实现。

这带来两个结果：

- 新 provider 只要实现 `execute()`，就能继承标准文件工具能力；
- `execute` 工具是否暴露给模型，取决于 backend 是否实现 `SandboxBackendProtocol`。

当 Agent 调用 `execute` 工具时，会传入命令字符串，并收到：

- combined stdout/stderr；
- exit code；
- 如果输出过大，返回 truncation notice。

如果命令输出很大，Deep Agents 会自动把结果保存到文件，并提示 Agent 使用 `read_file` 分段访问。这可以避免一次工具结果撑爆上下文窗口。

## 17.9 两个文件访问平面

在 sandbox 场景中，文件有两个访问平面，必须分清。

| 平面 | 调用者 | 用途 |
| --- | --- | --- |
| Agent filesystem tools | LLM/Agent 调用 `read_file`、`write_file`、`execute` 等 | Agent 在任务过程中读写和运行命令 |
| File transfer APIs | 应用代码调用 `upload_files()`、`download_files()` | 在 host 与 sandbox 边界之间移动文件 |

Agent filesystem tools 走的是 sandbox 内部命令执行路径。Agent 用它们创建代码、读取文件、运行测试。

File transfer APIs 是应用侧能力，用于任务前后跨边界传文件。它们不应该被混同为模型工具。典型用途包括：

- 任务开始前上传源代码、配置、数据文件；
- 预先上传依赖或脚本；
- 任务结束后下载生成的报告、图表、构建产物或修改后的代码。

## 17.10 Seeding sandbox：任务前上传文件

使用 `upload_files()` 可以在 Agent 运行前把文件放入 sandbox。官方示例中，路径通常是绝对路径，内容是 bytes：

```python
backend.upload_files([
    ("/src/index.py", b"print('Hello')\n"),
    ("/pyproject.toml", b"[project]\nname = 'my-app'\n"),
])
```

Seeding 适合：

- 上传用户文件；
- 上传项目代码；
- 上传配置模板；
- 上传 skill scripts；
- 上传数据集；
- 预填依赖锁文件。

这一步由应用控制，而不是由模型自己决定。对于用户上传文件，应在上传前做权限校验、文件大小限制、类型检查和恶意内容扫描。

## 17.11 Retrieving artifacts：任务后下载产物

Agent 完成任务后，应用可以通过 `download_files()` 下载 sandbox 中的结果：

```python
results = backend.download_files(["/src/index.py", "/output.txt"])
for result in results:
    if result.content is not None:
        print(f"{result.path}: {result.content.decode()}")
    else:
        print(f"Failed to download {result.path}: {result.error}")
```

常见 artifacts 包括：

- 修改后的源代码；
- 测试报告；
- 数据分析结果；
- 图表和图片；
- PDF、PPT、CSV；
- 构建产物；
- 日志文件。

下载结果应被视为不可信输入。即使它来自你的 Agent，也可能包含恶意内容、错误命令输出、伪造报告或 prompt injection 文本。应用在进一步执行、展示或存储这些 artifacts 前，应做必要校验。

## 17.12 Secrets：不要把密钥放进 sandbox

官方文档对 secrets 的建议很明确：不要把 API key、token、数据库凭据和其他 secrets 放进 sandbox。即使是短期、低权限凭据，只要 Agent 能访问它，context injection 攻击者就可能诱导 Agent 读取并外传。

如果 Agent 需要访问认证 API，有两个更安全的选择。

第一，把 secrets 留在 sandbox 外部的 host-side tools 中。Agent 调用工具名，工具在应用服务器中处理认证和外部 API 请求，模型永远看不到凭据。这是推荐方式。

第二，使用网络代理注入凭据。部分 sandbox provider 支持代理拦截 sandbox 的出站 HTTP 请求，并自动加上 Authorization header。Agent 只向普通 URL 发请求，不直接看到 secret。但这种方式还不是所有 provider 都支持。

如果必须把 secrets 注入 sandbox，官方建议同时采取以下措施：

- 对所有工具调用启用 human-in-the-loop；
- 阻断或严格限制 sandbox 网络访问；
- 使用最窄权限、最短生命周期的凭据；
- 监控 sandbox 网络流量；
- 接受这仍然是不安全 workaround 的事实。

## 17.13 Network exfiltration：网络是第二条边界

很多人以为 sandbox 已经隔离宿主机，就足够安全。实际上，如果 sandbox 可以访问公网，它仍然可以把 sandbox 内文件、用户数据或临时凭据发送出去。

网络策略应按任务需求配置：

| 任务类型 | 网络建议 |
| --- | --- |
| 纯代码测试 | 尽量关闭网络 |
| 需要安装依赖 | 只允许 package registry |
| 需要访问特定 API | 使用 allowlist 或 auth proxy |
| 不可信用户输入 | 默认禁止网络，必要时 HITL |
| 数据分析敏感文件 | 禁止外网或只允许受控服务 |

如果 provider 支持 block network 或 egress allowlist，应优先启用。没有网络控制时，应谨慎给 sandbox 放入任何敏感数据。

## 17.14 Observability：trace 中要看见命令和文件工具

LangSmith traces 可以显示 sandbox 内执行了哪些 shell 命令，以及 Agent 如何使用文件系统工具。这对调试和安全审计都很重要。

生产系统应至少记录：

- `execute` 命令；
- exit code；
- 输出摘要和是否被截断；
- 读写文件路径；
- 上传和下载 artifacts；
- sandbox provider 和 sandbox ID；
- thread ID 或 assistant ID；
- 网络访问异常；
- 人工审批记录。

如果 Agent 生成错误结果，trace 能帮助判断问题来自模型规划、命令失败、依赖安装失败、文件路径错误，还是 sandbox 资源限制。

## 17.15 General best practices

官方页面给出的安全建议可以整理为：

| 实践 | 说明 |
| --- | --- |
| 审查 sandbox 输出 | 不要把 sandbox 产物直接信任为安全内容 |
| 不需要网络时阻断网络 | 降低 exfiltration 风险 |
| 用 middleware 过滤敏感输出 | 对 tool outputs 做 redaction 或 blocking |
| 把 sandbox 产物视为不可信输入 | 进入应用前先校验 |
| 不把 secrets 放进 sandbox | 优先 host-side tools 或 auth proxy |
| 用 TTL 和 cleanup 管生命周期 | 防止资源和状态无界增长 |

这套原则背后的关键是：sandbox 降低的是宿主机暴露面，不是 Agent 行为风险。Agent 在 sandbox 内仍然可能被诱导执行危险动作。

## 17.16 设计检查表

设计 Deep Agent sandbox 能力时，可以用下面清单：

| 问题 | 检查点 |
| --- | --- |
| 是否真的需要 shell | 如果只需认证 API，host-side tool 是否更安全 |
| provider 是否合适 | 是否支持所需语言、依赖、网络、TTL、文件传输 |
| lifecycle scope | thread-scoped 还是 assistant-scoped |
| 清理机制 | 是否有 TTL、delete、stop、kill 或 shutdown |
| 集成模式 | agent in sandbox 还是 sandbox as tool |
| secrets 策略 | 是否避免 secrets 进入 sandbox |
| 网络策略 | 是否关闭网络或使用 allowlist/proxy |
| 文件传输 | 是否区分 Agent tools 与 upload/download APIs |
| 输出治理 | 是否审查 artifacts 和命令输出 |
| trace | 是否能关联 sandbox ID、thread ID、命令和文件访问 |
| HITL | 高风险命令或外发动作是否需要人工审批 |
| 权限 | filesystem permissions 是否只用于文件工具，不误当 shell 沙箱 |

## 本章小结

Sandboxes 让 Deep Agent 能在隔离环境中运行代码、操作文件和执行 shell 命令。它们作为 backend 暴露标准文件工具和 `execute` 工具，使 coding agent、data analysis agent 和文件处理 agent 可以在不直接接触宿主机的前提下完成复杂任务。

本章最重要的结论是：sandbox 是隔离执行边界，不是完整安全方案。它能保护宿主机文件和进程，但不能自动防止 context injection、网络外传或 sandbox 内数据泄漏。生产系统应优先采用 sandbox as tool 模式，把 secrets 留在 sandbox 外，按 thread 或 assistant 管理生命周期，明确文件传输平面，并用网络策略、HITL、middleware、trace 和输出审查补齐安全边界。

## 参考资料

- [Sandboxes](https://docs.langchain.com/oss/python/deepagents/sandboxes)
- [Deep Agents Backends](https://docs.langchain.com/oss/python/deepagents/backends)
- [Going to production](https://docs.langchain.com/oss/python/deepagents/going-to-production)
- [Deep Agents Permissions](https://docs.langchain.com/oss/python/deepagents/permissions)
- [Human-in-the-loop](https://docs.langchain.com/oss/python/deepagents/human-in-the-loop)
- [Deep Agents Skills](https://docs.langchain.com/oss/python/deepagents/skills)
- [LangSmith Sandboxes](https://docs.smith.langchain.com)
