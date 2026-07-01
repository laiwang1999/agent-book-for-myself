# 第 30 章 Remote Sandboxes：让 Deep Agents Code 在远程环境执行工具

## 导读

这一章对应 Deep Agents Code 文档中的 Use remote sandboxes 页面。前两章已经介绍了 `dcode` 的整体能力，以及 memory 和 skills 如何让它长期适应用户与项目。本章聚焦一个更底层但非常关键的问题：Agent 的工具到底在哪里执行？

默认情况下，终端 coding agent 很容易直接操作本地文件系统和本地 shell。这在个人项目中方便，但在安全、隔离、依赖环境、团队协作和云端自动化场景中会带来风险。Remote sandboxes 提供了另一种模式：`dcode` 的 LLM loop、memory 和 tool dispatch 仍然运行在用户机器上，但 `read_file`、`write_file`、`execute` 等工具调用会指向远程 sandbox，而不是本地文件系统。

官方页面把这种模式称为 sandbox as tool pattern。本章会从架构、provider、命令参数、工作目录、可插拔 provider、setup scripts 和安全边界几个角度，把远程 sandbox 在 Deep Agents Code 中的使用方式整理成工程指南。

## 30.1 本章要解决的问题

远程 sandbox 主要解决这些问题：

- 如何让 Agent 不直接修改本地文件系统；
- 如何把工具执行隔离在远程环境；
- 如何使用 LangSmith、AgentCore、Daytona、Modal、Runloop、Vercel 等 provider；
- 如何安装 provider extra 和设置凭证；
- 如何复用已有 sandbox；
- 如何使用 snapshot 或 setup script 初始化环境；
- 如何扩展第三方或内部 sandbox provider；
- 如何处理 secrets、prompt injection 和 human approval 风险。

本章的重点不是“怎么输入一个命令”，而是理解 remote sandbox 如何改变 `dcode` 的执行边界。

## 30.2 Sandbox as tool pattern

Deep Agents Code 使用 sandbox as tool pattern。这个模式可以分成两层：

| 层级 | 运行位置 | 负责内容 |
| --- | --- | --- |
| `dcode` process | 用户本机 | LLM loop、memory、skills、tool dispatch、TUI |
| Remote sandbox | provider 托管环境 | 文件读取、写入、编辑、shell 执行等工具操作 |

也就是说，用户仍然在本机运行 `dcode`，但 Agent 的工具调用不再作用于本地目录，而是作用于远程 sandbox。架构上可以理解为：

```mermaid
flowchart LR
    User["用户终端"] --> DCode["dcode process"]
    DCode --> LLM["LLM provider"]
    DCode --> Memory["local memory / skills"]
    DCode --> Provider["Sandbox provider"]
    Provider --> Sandbox["Remote sandbox"]
    Sandbox --> Files["sandbox filesystem"]
    Sandbox --> Shell["sandbox shell"]
```

这带来的直接好处是隔离：Agent 可以在远程环境中运行命令、安装依赖、修改文件，而不是直接影响用户机器。但这也带来一个新问题：远程环境默认没有你的项目文件。要让 Agent 工作，需要通过 setup script 或 provider 的 file transfer APIs 把文件放进 sandbox。

## 30.3 内置 sandbox providers

官方页面列出了 Deep Agents Code 当前支持的内置 provider：

| Provider | 说明 |
| --- | --- |
| LangSmith | 安装 `deepagents-code` 时默认包含，无需额外安装 |
| AgentCore | 通过 optional extra 安装 |
| Daytona | 通过 optional extra 安装 |
| Modal | 通过 optional extra 安装 |
| Runloop | 通过 optional extra 安装 |
| Vercel | 通过 optional extra 安装 |

每个 provider 都是可选依赖。可以在 `dcode` 会话中用 `/install` 安装，也可以从 shell 使用 `dcode --install` 安装。

例如安装 Daytona：

```text
/install daytona
```

或者：

```bash
dcode --install daytona
```

如果希望一次安装所有 sandbox provider 支持，可以使用：

```text
/install all-sandboxes
```

或者：

```bash
dcode --install all-sandboxes
```

## 30.4 Provider credentials

不同 provider 需要不同凭证。官方页面给出的凭证方式可以整理如下：

| Provider | 凭证方式 |
| --- | --- |
| LangSmith | `LANGSMITH_API_KEY` |
| AgentCore | `AWS_ACCESS_KEY_ID`、`AWS_SECRET_ACCESS_KEY`、`AWS_REGION`，临时凭证还需要 `AWS_SESSION_TOKEN` |
| Daytona | `DAYTONA_API_KEY` |
| Modal | 运行 `modal setup` |
| Runloop | `RUNLOOP_API_KEY` |
| Vercel | `VERCEL_TOKEN`、`VERCEL_PROJECT_ID`、`VERCEL_TEAM_ID`，在 Vercel 上运行时可自动使用 OIDC |

示例：

```bash
export LANGSMITH_API_KEY="your-key"
export DAYTONA_API_KEY="your-key"
export RUNLOOP_API_KEY="your-key"
```

对于 AgentCore：

```bash
export AWS_ACCESS_KEY_ID="your-key"
export AWS_SECRET_ACCESS_KEY="your-secret"
export AWS_REGION="us-west-2"
export AWS_SESSION_TOKEN="session-token"
```

对于 Vercel：

```bash
export VERCEL_TOKEN="your-token"
export VERCEL_PROJECT_ID="your-project-id"
export VERCEL_TEAM_ID="your-team-id"
```

凭证管理是 remote sandbox 的重要边界。不要把长期密钥随意写进远程环境；更推荐使用短期凭证、provider 原生身份机制，或在 setup script 中谨慎注入必要变量。

## 30.5 启动远程 sandbox

安装 provider 并配置凭证后，可以通过 `--sandbox` 指定执行环境：

```bash
dcode --sandbox langsmith
dcode --sandbox agentcore
dcode --sandbox daytona
dcode --sandbox modal
dcode --sandbox runloop
dcode --sandbox vercel
```

这时，`dcode` 本身仍在本机运行，但文件和 shell 工具会指向所选 provider 创建或连接的远程 sandbox。

如果配置文件中设置了 `[sandboxes].default`，可以只写：

```bash
dcode --sandbox
```

但官方提醒：因为 `--sandbox` 接受可选值，bare form 应放在命令行最后。否则后面的参数可能被解析为 `--sandbox` 的值。为了避免歧义，在脚本中最好显式写 provider name。

## 30.6 Sandbox flags

远程 sandbox 相关的关键 flags 包括：

| Flag | 作用 |
| --- | --- |
| `--sandbox TYPE` | 指定 provider，例如 `langsmith`、`daytona`、`modal` |
| `--sandbox-id ID` | 复用已有 sandbox，而不是创建新的 sandbox |
| `--sandbox-snapshot-name NAME` | 使用或创建 sandbox snapshot |
| `--sandbox-setup PATH` | sandbox 创建后运行 setup script |

几个常见例子：

```bash
dcode --sandbox langsmith
dcode --sandbox runloop --sandbox-id dbx_abc123
dcode --sandbox modal --sandbox-setup ./setup.sh
dcode --sandbox
```

`--sandbox-id` 适合复用已有环境，但只适用于支持 reattach 的 provider。使用后通常会跳过创建和清理流程，因此要清楚这个 sandbox 里已有的状态。

`--sandbox-snapshot-name` 适合把某个初始化状态固化下来，后续快速启动一致环境。官方页面提到 LangSmith 和 Runloop 支持 snapshot name，第三方 provider 也可以声明支持。

## 30.7 Provider 默认工作目录

每个 provider 在 sandbox 中都有默认 working directory。setup scripts 和 `execute` commands 默认会从该目录运行，除非你显式切换。

| Provider | Working directory |
| --- | --- |
| LangSmith | `/root` |
| AgentCore | `/tmp` |
| Daytona | `/home/daytona` |
| Modal | `/workspace` |
| Runloop | `/home/user` |
| Vercel | `/vercel/sandbox` |

这个表在排查问题时很重要。很多“找不到文件”或“依赖没有安装”的问题，其实是因为命令在错误目录下执行。写 setup script 时，应明确 `cd` 到项目目录，并把必要的目录切换写进 shell 初始化文件或脚本流程中。

## 30.8 Pluggable providers：不仅限于内置选项

Deep Agents Code 的 sandbox provider 发现来源有三类：

| 来源 | 说明 |
| --- | --- |
| Built-in providers | 官方内置的 LangSmith、AgentCore、Daytona、Modal、Runloop、Vercel |
| Third-party providers | 其他 Python package 通过 entry point 发布 |
| Config-declared providers | 用户在 `~/.deepagents/config.toml` 中声明 |

如果多个来源定义同名 provider，优先级是：

```text
config > third-party entry points > built-ins
```

这意味着用户可以用自己的 config 覆盖内置 provider，也可以通过安装第三方包扩展 `dcode --sandbox <name>`。

## 30.9 Third-party providers

第三方 package 可以通过 Python entry point 发布 sandbox provider。安装 package 后，provider 会自动出现在 `--sandbox` 可选项中，不需要额外 config。

例如官方页面提到 `langchain-e2b` package 发布了 `e2b` provider。使用方式是：

```bash
dcode --install langchain-e2b --package
export E2B_API_KEY="..."
dcode --sandbox e2b
```

如果传入的 sandbox name 没有安装或声明，Deep Agents Code 会列出可用 providers，并提示如何安装或配置缺失的 provider。这对排查 provider discovery 问题很有帮助。

## 30.10 发布 sandbox provider

如果要发布一个第三方 provider，需要实现 `SandboxProvider` subclass，并在 package 的 entry points 中注册。

核心结构如下：

```python
from deepagents_code.integrations.sandbox_provider import (
    SandboxInstallHint,
    SandboxProvider,
    SandboxProviderMetadata,
)


class AcmeProvider(SandboxProvider):
    @property
    def metadata(self) -> SandboxProviderMetadata:
        return SandboxProviderMetadata(
            name="acme",
            working_dir="/workspace",
            install=SandboxInstallHint(
                kind="package",
                name="acme-dcode-sandbox",
            ),
            supports_sandbox_id=True,
            supports_snapshot_name=False,
        )

    def get_or_create(self, *, sandbox_id=None, **kwargs):
        ...

    def delete(self, *, sandbox_id, **kwargs):
        ...
```

然后在 `pyproject.toml` 中注册：

```toml
[project.entry-points."deepagents_code.sandbox_providers"]
acme = "acme_sandbox.provider:AcmeProvider"
```

`metadata` 的价值在于让 Deep Agents Code 不实例化 provider，也能展示 working directory 和能力标志。如果省略，系统会使用通用默认值，例如 `/workspace` 和不支持 snapshot。

## 30.11 Config-declared providers

对于内部 provider 或本地 provider，如果不想发布 package，可以在 `~/.deepagents/config.toml` 中声明。

```toml
[sandboxes]
default = "acme"

[sandboxes.providers.acme]
class_path = "acme_sandbox.provider:AcmeProvider"
working_dir = "/workspace"
package = "acme-dcode-sandbox"
supports_sandbox_id = true
supports_snapshot_name = false

[sandboxes.providers.acme.params]
region = "us-east-1"
```

关键字段包括：

| 字段 | 作用 |
| --- | --- |
| `class_path` | provider class 的完整导入路径，格式为 `module.path:ClassName` |
| `working_dir` | sandbox 内默认工作目录 |
| `package` | 依赖缺失时建议安装的 package |
| `supports_sandbox_id` | 是否支持 `--sandbox-id` reattach |
| `supports_snapshot_name` | 是否支持 `--sandbox-snapshot-name` |
| `params` | 传给 `get_or_create()` 的额外参数 |

需要特别注意 `class_path` 的信任模型。Deep Agents Code 会 import 并运行该模块的 Python 代码，模块级代码会在 import 时执行。因此，只应在自己信任的 config 中配置该字段。

## 30.12 Setup scripts

远程 sandbox 创建后通常是空环境或基础环境。`--sandbox-setup` 可以在 sandbox 创建后运行 shell script，用于克隆仓库、安装依赖、配置环境变量等。

```bash
dcode --sandbox modal --sandbox-setup ./setup.sh
```

一个 setup script 可以像这样：

```bash
#!/bin/bash
set -e

git clone https://x-access-token:${GITHUB_TOKEN}@github.com/username/repo.git $HOME/workspace
cd $HOME/workspace

cat >> ~/.bashrc <<'EOF'
export GITHUB_TOKEN="${GITHUB_TOKEN}"
export OPENAI_API_KEY="${OPENAI_API_KEY}"
cd $HOME/workspace
EOF

source ~/.bashrc
```

Deep Agents Code 会使用本地环境变量展开 setup script 中的 `${VAR}` 引用。官方建议把 secrets 放在本地 `.env` 中，让 setup script 读取需要的变量。

这意味着 setup script 既强大也危险。它能把远程环境初始化成可工作项目，也可能把敏感变量持久写入远程环境。生产中应优先使用短期凭证，并控制脚本来源。

## 30.13 与本地执行的取舍

远程 sandbox 并不总是比本地执行更好。它改变的是风险和环境边界。

| 维度 | 本地执行 | 远程 sandbox |
| --- | --- | --- |
| 文件访问 | 直接访问本地项目 | 需要上传、克隆或同步项目 |
| 安全隔离 | 风险更高 | 更适合隔离执行 |
| 依赖环境 | 使用本机环境 | 需要 setup script 准备 |
| 速度 | 通常更直接 | 受网络和 provider 启动影响 |
| 复现性 | 依赖本机状态 | 可通过 snapshot 和 setup script 增强 |
| 团队共享 | 较弱 | 更适合统一环境 |

如果只是个人小任务，本地执行可能更简单。如果 Agent 需要运行不可信代码、安装依赖、处理外部输入，或团队希望统一执行环境，远程 sandbox 更合理。

## 30.14 安全边界

官方页面提醒：sandboxes 隔离的是代码执行环境，但 Agent 仍然可能受到 prompt injection 影响。也就是说，远程 sandbox 不是完整安全答案。

需要同时使用多层防线：

- human-in-the-loop approval；
- short-lived secrets；
- trusted setup scripts；
- 最小权限凭证；
- 限制可访问仓库和资源；
- 谨慎处理 untrusted inputs；
- 定期清理 sandbox；
- 避免把长期密钥写入远程文件。

远程 sandbox 的价值是把工具执行从本地机器移走，但它不会自动解决所有 Agent 安全问题。

## 30.15 常见失败模式

第一个失败模式是忘记把项目文件放进 sandbox。`dcode` 运行在本机，但工具操作指向远程环境；远程环境没有项目，Agent 就无法读写目标代码。

第二个失败模式是工作目录错误。不同 provider 默认目录不同，如果 setup script 没有明确 `cd` 到项目目录，后续命令可能在空目录执行。

第三个失败模式是裸 `--sandbox` 放在命令中间。由于它接受可选值，后续参数可能被误解析为 provider name。

第四个失败模式是把长期 secrets 写进 setup script 或 sandbox 文件。远程环境可能有生命周期、日志和快照机制，敏感信息应尽量短期化。

第五个失败模式是以为 sandbox 能防 prompt injection。隔离执行环境很重要，但 Agent 仍然可能被不可信内容诱导执行错误操作。

## 30.16 与前面章节的关系

本章延续第 17 章 Sandboxes 的底层概念，也和第 26 章 Frontend Sandbox 呼应。第 26 章关注如何为 coding agent 构建 IDE-like UI；本章关注 `dcode` 如何把工具执行转移到远程 sandbox provider。

它也补充第 28 章 Deep Agents Code 总览中的 “Remote sandboxes” 能力。理解本章后，读者应该能清楚区分：

- `dcode` process 在本地运行；
- LLM loop、memory、skills 和 dispatch 仍在本地；
- 文件和 shell 工具调用可以指向远程 sandbox；
- 项目文件需要通过 setup script 或 file transfer APIs 进入 sandbox。

## 本章小结

Remote sandboxes 让 Deep Agents Code 的工具执行从本地机器迁移到远程隔离环境。`dcode` 本身仍在用户本地运行，但 `read_file`、`write_file`、`edit_file`、`execute` 等工具会作用于远程 sandbox。这样可以降低本地风险，并为团队、云端和不可信代码执行提供更好的边界。

落地时，需要安装 provider extra、配置凭证、选择 `--sandbox` provider，并根据需要使用 `--sandbox-id`、`--sandbox-snapshot-name` 和 `--sandbox-setup`。更高级的场景可以通过 third-party entry point 或 `config.toml` 声明自定义 provider。

读完本章后，读者应该理解：remote sandbox 是执行边界设计，不只是一个启动参数。它要求同时考虑文件同步、工作目录、凭证、初始化脚本、provider 能力和安全防线。

## 参考资料

- https://docs.langchain.com/oss/python/deepagents/code/remote-sandboxes
- https://docs.langchain.com/oss/python/deepagents/code/overview
- https://docs.langchain.com/oss/python/deepagents/sandboxes
- https://docs.langchain.com/oss/python/deepagents/sandboxes#sandbox-as-tool-pattern
- https://docs.langchain.com/oss/python/deepagents/sandboxes#working-with-files
- https://docs.langchain.com/oss/python/deepagents/sandboxes#security-considerations
- https://docs.langchain.com/oss/python/deepagents/code/configuration
- https://docs.langchain.com/oss/python/integrations/sandboxes
