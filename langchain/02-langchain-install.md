# 第 2 章 Install LangChain：环境、核心包与 Provider 集成

## 导读

这一章对应 LangChain 官方文档中的 Install LangChain 页面。它是一个很短的安装页，但对工程实践很重要：LangChain 的核心包和 provider integration package 是分开的。安装 `langchain` 只能得到核心框架能力；如果要调用 OpenAI、Anthropic 或其他模型与服务，还需要安装对应的独立集成包。

本章不会把安装命令写成孤立步骤，而是解释一个 LangChain 项目在环境层面应该如何组织：Python 版本、核心包、模型 provider 包、集成包、LangSmith tracing，以及下一步进入 quickstart 前应确认的边界。

## 2.1 本章要解决的问题

Install 页面主要解决三个问题：

| 问题 | 官方页面给出的答案 |
| --- | --- |
| 如何安装 LangChain 核心包？ | `pip install -U langchain`。 |
| Python 版本要求是什么？ | 需要 Python 3.10+。 |
| 如何安装模型 provider 集成？ | 安装独立包，例如 `langchain-openai`、`langchain-anthropic`。 |

除此之外，页面还提醒读者：安装完成后进入 Quickstart，并建议设置 LangSmith tracing 来调试第一个 LangChain app。

## 2.2 安装核心包

官方安装命令如下：

```bash
pip install -U langchain
```

这个命令安装的是 LangChain 核心包。它提供 LangChain 的基础抽象和 agent harness，但不等于已经安装所有模型、向量数据库、工具和第三方服务集成。

官方页面也标注了 Python 版本要求：

```text
Requires Python 3.10+
```

工程上建议在项目开始时明确 Python 版本，例如：

```bash
python --version
```

如果团队多人协作，应把 Python 版本写入项目配置，例如 `pyproject.toml`、`.python-version`、Dockerfile 或 CI 配置。LangChain 生态更新较快，版本不一致会导致安装、类型、依赖解析和 runtime 行为都变得难以排查。

## 2.3 使用 `uv` 或 `pip` 的取舍

官方页面同时提供 pip 和 uv 两个安装选项。两者都可以完成安装，但工程习惯略有不同。

| 工具 | 适合场景 |
| --- | --- |
| `pip` | 最通用，任何 Python 环境基本都可用。 |
| `uv` | 更快，适合现代 Python 项目管理、锁定依赖和创建虚拟环境。 |

如果只是快速实验，`pip install -U langchain` 足够。如果是长期项目，建议使用虚拟环境和依赖锁定。典型做法是：

```bash
python -m venv .venv
```

Windows PowerShell 中激活：

```powershell
.\.venv\Scripts\Activate.ps1
```

然后再安装依赖：

```bash
pip install -U langchain
```

这样可以避免把 LangChain 和 provider 包安装到系统 Python 中，减少不同项目之间的依赖污染。

## 2.4 Provider 集成为什么要单独安装

官方页面特别说明：LangChain 提供数百个 LLM 和大量其他集成，但这些集成位于独立的 provider packages 中。

例如：

```bash
pip install -U langchain-openai
```

或：

```bash
pip install -U langchain-anthropic
```

这种拆分不是多余复杂度，而是 LangChain 生态的必要边界。

| 拆分原因 | 工程意义 |
| --- | --- |
| 减少核心包体积 | 不强迫所有用户安装所有 provider 的依赖。 |
| 降低依赖冲突 | 不同 provider SDK 的版本约束可以独立演进。 |
| 加快发布节奏 | 某个 provider 更新时，不必等待 LangChain 核心包发布。 |
| 明确应用依赖 | 项目用什么 provider，就显式安装什么 integration。 |

因此，看到 `ModuleNotFoundError: langchain_openai` 之类错误时，通常不是 LangChain 没装好，而是缺少对应 provider package。

## 2.5 一个最小 OpenAI 项目的安装组合

如果要运行使用 OpenAI 模型的 LangChain agent，最小安装组合通常是：

```bash
pip install -U langchain langchain-openai
```

然后配置 API key：

```powershell
$env:OPENAI_API_KEY="your-api-key"
```

或在 Bash 中：

```bash
export OPENAI_API_KEY="your-api-key"
```

如果项目使用 `.env` 文件，应配合合适的环境变量加载方式，避免把 key 写进源码或提交到版本库。

一个项目是否能正常运行，通常需要同时满足：

| 项目 | 检查点 |
| --- | --- |
| Python | 版本是 3.10+。 |
| Core package | 已安装 `langchain`。 |
| Provider package | 已安装对应集成包，例如 `langchain-openai`。 |
| API key | 环境变量或 secret manager 已配置。 |
| 网络 | 运行环境可以访问 provider API。 |
| Tracing | 可选但推荐配置 LangSmith。 |

## 2.6 一个最小 Anthropic 项目的安装组合

如果使用 Anthropic 模型，对应安装命令是：

```bash
pip install -U langchain langchain-anthropic
```

然后配置 Anthropic API key：

```powershell
$env:ANTHROPIC_API_KEY="your-api-key"
```

或在 Bash 中：

```bash
export ANTHROPIC_API_KEY="your-api-key"
```

LangChain 的统一接口可以减少 provider 切换时的应用代码改动，但并不消除所有差异。不同 provider 在模型命名、tool calling 支持、structured output、streaming、rate limit、错误类型和计费方式上仍然不同。因此，安装 provider package 之后，还应阅读对应 integration 文档，而不是只看 LangChain 核心文档。

## 2.7 不要一次性安装所有集成

初学时容易产生一个误解：既然 LangChain 有很多 integrations，是否应该一次性安装完整生态？通常不应该。

更稳妥的方式是按需安装：

| 需要什么能力 | 安装什么 |
| --- | --- |
| OpenAI 模型 | `langchain-openai` |
| Anthropic 模型 | `langchain-anthropic` |
| 某个向量数据库 | 对应 vector store integration |
| 某个搜索或工具服务 | 对应 tool integration |
| 只学习核心 agent | 先安装 `langchain` 和一个模型 provider |

按需安装有三个好处：

1. 依赖更少，环境更容易复现。
2. 安全边界更清楚，项目不会无意引入不需要的 SDK。
3. 出错时更容易定位是核心包问题、provider SDK 问题，还是集成包问题。

对于生产项目，依赖越明确，越容易审计、升级和回滚。

## 2.8 安装后应立即设置 LangSmith Tracing

Install 页面建议设置 LangSmith tracing 来调试第一个 LangChain app，并建议同时设置 LangSmith Engine，用于监控 traces、检测问题并提出修复建议。

这个建议很实际。Agent 应用的问题通常不是“代码直接报错”，而是：

- 模型选错工具。
- 工具参数不符合预期。
- prompt 中缺少关键上下文。
- 多轮对话中 message history 被污染。
- 某个 tool call 延迟过高。
- 某个 provider 响应不稳定。
- structured output 偶发解析失败。

这些问题需要 trace 才能看清。安装 LangChain 后尽早接入 LangSmith，可以让后续 quickstart、工具调用、middleware、memory 和 production debugging 都更顺。

典型环境变量包括：

```powershell
$env:LANGSMITH_TRACING="true"
$env:LANGSMITH_API_KEY="your-langsmith-api-key"
```

不同部署环境可能还需要设置 project name、endpoint 或 workspace 相关配置。具体值应以 LangSmith tracing quickstart 为准。

## 2.9 版本升级与可重复安装

官方命令使用 `-U`，表示 upgrade：

```bash
pip install -U langchain
```

这对快速跟随最新版文档很方便，但在生产项目中要谨慎。`-U` 可能升级到新的 minor 或 patch 版本，引入行为变化、依赖变化或 deprecation warning。

工程建议：

| 环境 | 依赖策略 |
| --- | --- |
| 学习实验 | 可以使用 `-U` 跟随最新版。 |
| 团队开发 | 使用 `requirements.txt`、`uv.lock` 或其他 lock file。 |
| CI/CD | 使用锁定版本，避免同一 commit 在不同时间构建出不同环境。 |
| 生产部署 | 先在 staging 验证，再升级生产依赖。 |

如果本书后续章节引用的 API 与本地安装版本不一致，首先检查 LangChain 和 integration package 的版本。文档更新很快，版本漂移是排查问题时最常见的来源之一。

## 2.10 安装后的最小验证

安装完成后，不要直接进入复杂 Agent。建议先做三个最小检查。

第一，确认包可以导入：

```bash
python -c "import langchain; print(langchain.__version__)"
```

第二，确认 provider package 可以导入。例如 OpenAI：

```bash
python -c "import langchain_openai; print('ok')"
```

第三，确认 API key 已存在：

```powershell
echo $env:OPENAI_API_KEY
```

这些检查很基础，但能快速区分三类问题：

| 失败位置 | 可能原因 |
| --- | --- |
| `import langchain` 失败 | 核心包未安装、虚拟环境未激活、Python 解释器不一致。 |
| `import langchain_openai` 失败 | provider integration package 未安装。 |
| API key 为空 | 环境变量未设置、shell 会话不一致、secret 未注入。 |

在 Windows 上尤其要注意：PowerShell、CMD、Git Bash、IDE terminal 可能使用不同的环境变量和 Python 解释器。出现“明明安装了但导入失败”时，先确认当前 shell 里运行的 `python` 是不是你安装依赖的那个解释器。

## 2.11 本章在整组资料中的位置

第 1 章解释了 LangChain 的当前定位：`create_agent` 是 minimal、highly configurable 的 agent harness，LangChain agents 构建在 LangGraph 之上。本章补上运行前的环境边界：安装核心包、安装 provider integration、确认 Python 版本、配置 API key 和 tracing。

接下来的 Quickstart 章节会真正创建并运行第一个 agent。如果本章的安装与验证没有处理好，Quickstart 中遇到的错误通常会被误判为代码问题；实际上它们往往只是依赖、provider package 或环境变量没有配置正确。

## 本章小结

安装 LangChain 的核心命令很简单：`pip install -U langchain`，并且需要 Python 3.10+。但工程上更重要的是理解包边界：`langchain` 是核心包，OpenAI、Anthropic 等 provider 集成需要单独安装，例如 `langchain-openai`、`langchain-anthropic`。

安装后应尽早配置 API key 和 LangSmith tracing，并通过最小导入检查确认当前 Python 环境、核心包、provider 包和环境变量都一致。对于学习环境，可以使用 `-U` 跟随最新版本；对于团队和生产项目，应锁定依赖，避免同一代码在不同时间安装出不同运行环境。

## 参考资料

- LangChain Docs: [Install LangChain](https://docs.langchain.com/oss/python/langchain/install)
- LangChain Docs: [LangChain overview](https://docs.langchain.com/oss/python/langchain/overview)
- LangChain Docs: [Quickstart](https://docs.langchain.com/oss/python/langchain/quickstart)
- LangChain Docs: [Integrations](https://docs.langchain.com/oss/python/integrations/providers/overview)
- LangSmith Docs: [Tracing quickstart](https://docs.smith.langchain.com/observability/how_to_guides/trace_with_langchain)
