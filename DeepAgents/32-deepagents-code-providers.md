# 第 32 章 Model Providers：为 Deep Agents Code 配置模型供应商

## 导读

这一章对应 Deep Agents Code 文档中的 Model providers 页面。前面章节已经介绍了 `dcode` 的整体能力、memory/skills、remote sandboxes 和 code subagents。本章聚焦一个基础但会影响所有体验的环节：模型从哪里来，如何切换，如何配置参数。

Deep Agents Code 支持任何与 LangChain chat model 兼容的 provider。只要模型支持 tool calling，原则上就可以作为 `dcode` 的底层模型。OpenAI、Anthropic 和 Gemini 默认包含；其他 provider 通常通过 optional extra 安装。任何暴露 OpenAI-compatible 或 Anthropic-compatible API 的服务，也可以通过 compatible APIs 或 arbitrary providers 接入。

本章会把官方页面整理为一套模型供应商管理指南：安装 provider packages、配置 credentials、理解 provider reference、使用 ChatGPT 登录的 `openai_codex`、模型 router、切换模型、open weights 模型路径、默认模型、model parameters，以及常见配置误区。

## 32.1 本章要解决的问题

一个 coding agent 的模型选择会直接影响成本、速度、工具调用稳定性、上下文能力和代码质量。用户通常会遇到这些问题：

- 当前 provider package 是否已安装；
- API key 应该放在哪里；
- 为什么 `/model` switcher 里看不到某个模型；
- 如何在会话中切换模型；
- 如何启动时指定模型；
- 如何用 ChatGPT subscription 使用 Codex models；
- 如何使用 OpenRouter、LiteLLM 等 model routers；
- 如何使用 Ollama、Groq、Fireworks、Baseten 等 open weights 路径；
- 如何设置默认模型；
- 如何传递 reasoning、thinking、temperature、context window 等模型参数。

这些问题都属于 provider management，而不仅是一个 `--model` 参数。

## 32.2 Provider 支持模型

Deep Agents Code 的 provider 能力建立在 LangChain chat model integrations 之上。官方页面强调：它支持任何 LangChain-compatible chat model provider，并且任何 OpenAI-compatible 或 Anthropic-compatible API 也可以通过相关配置工作。

这个设计有两个好处：

| 好处 | 含义 |
| --- | --- |
| Provider 选择广 | 可以接入 OpenAI、Anthropic、Google、AWS、Groq、Mistral、OpenRouter、Ollama 等 |
| 能力跟随 LangChain 生态 | 新 provider 或新模型可以通过对应 integration package 接入 |

但有一个前提：用于 `dcode` 的模型最好支持 tool calling。Coding agent 需要调用文件、shell、web search、task、MCP tools 等工具。如果模型不稳定或不支持工具调用，Agent 的可用性会明显下降。

## 32.3 Quickstart：安装 provider package

OpenAI、Anthropic 和 Gemini 默认包含。其他 provider 需要安装对应 LangChain integration package。Deep Agents Code 通过 optional extras 保持本体轻量。

在会话中安装：

```text
/install groq
```

从 shell 安装：

```bash
dcode --install groq
```

如果想查看可安装的 extras，可以运行没有参数的 `/install`。

也可以在初次安装 CLI 时预装 extras：

```bash
DEEPAGENTS_CODE_EXTRAS="baseten,groq" curl -LsSf https://langch.in/dcode | bash
```

如果 `dcode` 已经安装，则继续使用 `/install <extra>` 或 `dcode --install <extra>` 更合适。

## 32.4 配置 credentials

官方推荐用 `/auth` 管理 provider credentials：

```text
/auth
```

对于 non-interactive runs、CI/CD 或不能使用 TUI 的场景，可以用 shell 命令写入凭证，或设置 provider 的环境变量。

Deep Agents Code 支持使用 `DEEPAGENTS_CODE_` 前缀将 credential 限定在 `dcode` 内。例如：

```bash
export DEEPAGENTS_CODE_OPENAI_API_KEY="..."
```

它会在 Deep Agents Code 中优先于普通的：

```bash
export OPENAI_API_KEY="..."
```

这个机制的价值是隔离。你可以让 `dcode` 使用一套 key，而不影响其他工具、应用或 shell 中使用的默认 key。

## 32.5 Provider reference 的读法

官方页面列出了 provider、package、credential env var 和 model profiles 支持情况。表本身很长，读者不必背下来，应关注三列：

| 列 | 作用 |
| --- | --- |
| Provider | `--model provider:model` 中的 provider 名称或 provider 类型 |
| Package | 需要安装的 LangChain integration package |
| Credential env var | 需要设置的环境变量 |

常见 provider 示例：

| Provider | Package | Credential |
| --- | --- | --- |
| OpenAI | `langchain-openai` | `OPENAI_API_KEY` |
| Anthropic | `langchain-anthropic` | `ANTHROPIC_API_KEY` |
| Google Gemini API | `langchain-google-genai` | `GOOGLE_API_KEY` |
| AWS Bedrock | `langchain-aws` | `AWS_ACCESS_KEY_ID`、`AWS_SECRET_ACCESS_KEY` |
| Groq | `langchain-groq` | `GROQ_API_KEY` |
| Mistral AI | `langchain-mistralai` | `MISTRAL_API_KEY` |
| OpenRouter | `langchain-openrouter` | `OPENROUTER_API_KEY` |
| Ollama | `langchain-ollama` | 本地通常不需要 key；cloud 可用 `OLLAMA_API_KEY` |

如果 provider 不在官方表里，可以看 arbitrary providers 配置。只要能提供 LangChain-compatible chat model，就有机会接入。

## 32.6 Model profiles 的作用

官方表中有一列是 Model profiles。Model profiles 提供模型元数据，供交互式 `/model` switcher 使用。

这意味着：

- 有 model profile 的 provider，交互式 selector 更容易展示模型；
- 没出现在 switcher 里的模型，不代表不能用；
- 可以直接传 model name；
- 也可以通过 `config.toml` 把模型添加到 switcher。

因此，当用户发现 `/model` 里没有某个模型时，不应立刻判断不支持。优先尝试：

```text
/model provider:model-name
```

或：

```bash
dcode --model provider:model-name
```

## 32.7 Sign in with ChatGPT：`openai_codex`

`openai_codex` provider 允许用户用付费 ChatGPT subscription 使用 OpenAI Codex models，而不是配置 `OPENAI_API_KEY`。

它和普通 `openai` provider 是分开的：

| Provider | 凭证方式 | 示例 |
| --- | --- | --- |
| `openai` | API key | `/model openai:gpt-5.5` |
| `openai_codex` | ChatGPT browser sign-in | `/model openai_codex:gpt-5.5` |

使用方式：

1. 在会话中运行 `/auth`；
2. 选择 `openai_codex`；
3. 浏览器打开 ChatGPT sign-in 页面；
4. 登录后，Codex models 会出现在 `/model` switcher；
5. 也可以直接切换：

```text
/model openai_codex:gpt-5.5
```

如果在 SSH 环境下无法打开浏览器，Deep Agents Code 会显示 sign-in URL，用户可以复制到另一台设备浏览器中完成认证。

## 32.8 Model routers 与 proxies

OpenRouter 和 LiteLLM 这类 model routers 可以通过统一 endpoint 访问多个 provider 的模型。

官方建议使用专用 integration packages：

| Router | Package | 使用方式 |
| --- | --- | --- |
| OpenRouter | `langchain-openrouter` | `openrouter:<model>` |
| LiteLLM | `langchain-litellm` | `litellm:<model>` |

安装 OpenRouter：

```text
/install openrouter
```

或：

```bash
dcode --install openrouter
```

安装 LiteLLM：

```text
/install litellm
```

或：

```bash
dcode --install litellm
```

Router 的价值是统一模型入口，但也会引入额外路由层。排查问题时，要区分是 `dcode` 配置、LangChain integration、router 配置，还是底层模型 provider 出错。

## 32.9 切换模型

Deep Agents Code 支持三种切换模型方式。

第一，使用交互式 switcher：

```text
/model
```

第二，直接指定模型：

```text
/model gpt-5.5
/model openai:gpt-5.5
```

第三，启动时指定：

```bash
dcode --model openai:gpt-5.5
```

官方文档提醒：不是所有模型都会出现在 switcher 中。只要 provider 支持，仍然可以通过直接指定方式使用。模型名会传给 API request。

## 32.10 Model resolution order

Deep Agents Code 启动时按以下优先级解析模型：

1. `--model` flag，显式传入时总是最高优先级；
2. `~/.deepagents/config.toml` 中的 `[models].default`；
3. `~/.deepagents/config.toml` 中的 `[models].recent`，也就是上次通过 `/model` 切换到的模型；
4. environment auto-detection，按顺序检查 `OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`GOOGLE_API_KEY`、`GOOGLE_CLOUD_PROJECT`。

需要注意，启动 fallback 只检查这四类凭证。其他 provider，例如 Groq，即使已配置，也不会作为自动检测 fallback；但仍然可以通过 `--model`、`/model` 或 saved defaults 使用。

## 32.11 `/model` switcher 为什么不显示某个模型

交互式 `/model` selector 的模型列表来自已安装 provider packages 和 `config.toml` 中配置的模型。

一个模型出现通常需要满足：

- provider package 已安装；
- 模型来自 provider package、本地 provider 或 config；
- model profile 没有标记 text input 或 output 不支持。

还有一个容易误解的点：credential status 不影响模型是否显示。即使没有 credentials，模型仍可能出现在列表里；真正请求时才会返回 authentication error。

因此排查步骤应是：

1. 确认 provider extra 是否安装；
2. 直接尝试 `/model provider:model`；
3. 检查 credential；
4. 如果希望出现在 switcher 中，再添加到 config。

## 32.12 Open weights models

如果想使用 open weights model，官方页面给出两类路径：本地推理和云端托管。

本地推理最简单的方式是 Ollama：

```bash
ollama pull qwen3:4b
```

安装 Ollama extra：

```text
/install ollama
```

或：

```bash
dcode --install ollama
```

选择模型：

```bash
dcode --model ollama:qwen3:4b
```

云端 open weights 路径包括 Groq、Fireworks、Baseten、Together、OpenRouter、Hugging Face 等。

Groq 示例：

```bash
dcode --install groq
GROQ_API_KEY="your-api-key" dcode --model groq:openai/gpt-oss-120b
```

Fireworks 示例：

```bash
dcode --install fireworks
FIREWORKS_API_KEY="your-api-key" dcode --model fireworks:accounts/fireworks/models/deepseek-v4-pro
```

Baseten 示例：

```bash
dcode --install baseten
BASETEN_API_KEY="your-api-key" dcode --model baseten:moonshotai/Kimi-K2.7-Code
```

选择 open weights 模型时，要特别关注 tool calling 支持、上下文窗口、代码能力和延迟。不是所有 open weights 模型都适合 coding agent。

## 32.13 设置默认模型

可以为所有未来 CLI 启动设置持久默认模型。

方式包括：

| 方式 | 操作 |
| --- | --- |
| `/model` selector | 在目标模型上按 `Ctrl+S` pin 为 default，再按一次清除 |
| slash command | `/model --default provider:model` |
| config file | 在 `~/.deepagents/config.toml` 设置 `[models].default` |
| shell | `dcode --default-model provider:model` |

查看当前默认：

```bash
dcode --default-model
```

清除默认：

```bash
dcode --clear-default-model
```

或者：

```text
/model --default --clear
```

如果没有默认模型，Deep Agents Code 会使用最近一次使用的模型。

## 32.14 Model parameters

Model parameters 用来传递底层 chat-model constructor 接受的额外参数，例如：

- sampling controls；
- reasoning effort；
- thinking budgets；
- context window size；
- request timeout；
- provider 新发布的参数。

设置方式按优先级从高到低有三类。

第一，启动时一次性传入 `--model-params`：

```bash
dcode --model openai:gpt-5.5 --model-params '{"reasoning": {"effort": "high"}}'
```

Anthropic extended thinking 示例：

```bash
dcode --model anthropic:claude-opus-4-8 --model-params '{"thinking": {"type": "enabled", "budget_tokens": 10000}, "max_tokens": 16000}'
```

第二，会话中通过 `/model --model-params` 切换：

```text
/model --model-params '{"temperature": 0.7}' anthropic:claude-opus-4-8
/model --model-params '{"num_ctx": 16384}'
```

第三，在 `config.toml` 中持久配置：

```toml
[models.providers.anthropic.params]
thinking = { type = "enabled", budget_tokens = 10000 }
max_tokens = 16000

[models.providers.openai.params]
reasoning = { effort = "high", summary = "auto" }
output_version = "responses/v1"

[models.providers.ollama.params]
num_ctx = 16384
temperature = 0

[models.providers.ollama.params."qwen3:4b"]
temperature = 0.5
```

CLI flags 会覆盖 config-file params，且只对当前 session 生效。`config.toml` 中 per-model sub-table 会覆盖 provider-level keys。

## 32.15 Parameters 与 credentials 不要混用

官方页面明确提醒：不要把 credentials，例如 `api_key`，放进 `params`。应该使用环境变量或配置中的 credential 机制。

原因很简单：

- params 会被传给 model constructor 或上游 API；
- credentials 有专门的解析和优先级；
- 把 key 混进 params 容易泄露、复用困难，也不利于多环境管理。

如果需要指向某个环境变量，应使用 provider configuration 中的 `api_key_env`，而不是把具体 key 写进 params。

## 32.16 常见失败模式

第一个失败模式是安装了 `dcode`，但没有安装对应 provider extra。除了默认包含的 OpenAI、Anthropic 和 Gemini，其他 provider 通常需要 `/install` 或 `dcode --install`。

第二个失败模式是模型不在 switcher 中就以为不能用。很多模型可以直接用 `/model provider:model` 或 `--model provider:model`。

第三个失败模式是 credential 配错位置。CI/CD 和 headless 环境不能依赖 TUI `/auth`，应使用 `dcode auth set` 或环境变量。

第四个失败模式是混淆 `openai` 和 `openai_codex`。前者用 API key，后者用 ChatGPT subscription 登录。

第五个失败模式是把 API key 写入 `--model-params` 或 config params。凭证应该走 credential 机制。

第六个失败模式是选择不适合 tool calling 的模型。`dcode` 是 coding agent，模型需要稳定支持工具调用。

## 32.17 与前面章节的关系

本章补充第 28 章 Deep Agents Code 总览中的模型选择部分。第 28 章说明 `dcode` 可以切换 provider 和 model；本章解释如何安装 provider packages、配置 credentials、切换模型、设置默认和参数。

它也影响第 31 章 Code Subagents。Subagent `AGENTS.md` 可以通过 `model` 字段覆盖主 Agent 模型，而这个字段使用的正是本章的 `provider:model-name` 格式。

对于成本优化和能力分层，providers 是基础：主 Agent 可以使用强模型，general-purpose subagent 可以使用便宜模型，非交互式 CI 任务可以使用固定默认模型和参数。

## 本章小结

Deep Agents Code 通过 LangChain chat model integrations 支持广泛的 model providers。使用 provider 的基本流程是：安装对应 extra，配置 credential，选择模型，并根据需要设置 default model 和 model parameters。

模型解析有明确优先级：`--model` 最高，其次是 `[models].default`、`[models].recent`，最后是有限的 environment auto-detection。交互式 `/model` switcher 只是选择模型的一种方式；模型不在列表中时，仍可直接传 `provider:model`。

读完本章后，读者应该理解：provider 配置不是一次性环境变量问题，而是 Deep Agents Code 的模型治理层。它决定了 Agent 的成本、速度、工具调用能力、上下文预算和长期默认行为。

## 参考资料

- https://docs.langchain.com/oss/python/deepagents/code/providers
- https://docs.langchain.com/oss/python/deepagents/code/overview
- https://docs.langchain.com/oss/python/deepagents/code/configuration
- https://docs.langchain.com/oss/python/integrations/chat
- https://docs.langchain.com/oss/python/deepagents/code/configuration#compatible-apis
- https://docs.langchain.com/oss/python/deepagents/code/configuration#arbitrary-providers
- https://docs.langchain.com/oss/python/langchain/models#model-profiles
