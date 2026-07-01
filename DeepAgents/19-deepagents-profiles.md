# 第 19 章 Profiles：按模型打包 Harness 与 Provider 默认行为

## 导读

这一章对应 Deep Agents 官方文档中的 Profiles 页面。Profiles 是一个 beta 能力，用来把“某个 provider 或某个具体模型需要的默认行为”集中注册起来。它解决的是多模型系统中很常见的问题：不同模型并不只是在名称、价格和上下文窗口上不同，它们对 system prompt、工具描述、middleware、subagent、初始化参数和 credential 检查的要求也可能不同。

Deep Agents 中有两类 profile：HarnessProfile 和 ProviderProfile。HarnessProfile 调整 Agent harness 的行为，例如 prompt assembly、tool visibility、middleware stack 和 general-purpose subagent；ProviderProfile 调整 chat model 的构造参数，例如传给 `init_chat_model` 的 kwargs、构造前检查和动态初始化参数。

本章会把官方页面整理为一套 profile 设计指南：先区分 harness 与 provider，再讲注册 key、merge semantics、预配置模型的 lookup、配置文件、插件分发和工程使用边界。

## 19.1 本章要解决的问题

在简单 demo 中，模型通常只是一个字符串：

```python
model="openai:gpt-5.5"
```

但生产系统中，模型选择会影响更多行为：

- 某些模型不适合暴露 `execute` 工具；
- 某些模型需要更短或更明确的 tool description；
- 某些 provider 需要默认 `temperature=0`；
- 某些模型需要关闭 summarization middleware；
- 某些模型不适合自动添加 general-purpose subagent；
- 某些 provider 初始化前需要 credential 检查；
- 某些部署需要从环境变量或 runtime state 生成 headers。

如果把这些差异散落在每个 `create_deep_agent` 调用点，系统会很难维护。Profiles 的作用就是把这些默认行为按 provider 或 model key 注册起来，让模型一被选中，对应配置自动生效。

## 19.2 两类 profile：HarnessProfile 与 ProviderProfile

Profiles 分为两类，作用对象不同。

| Profile 类型 | 作用对象 | 典型配置 |
| --- | --- | --- |
| `HarnessProfile` | chat model 构造完成后的 Deep Agent harness | system prompt、tool descriptions、excluded tools、middleware、general-purpose subagent |
| `ProviderProfile` | chat model 如何被构造 | `init_kwargs`、`pre_init`、`init_kwargs_factory` |

这个分工非常重要。

如果你要改变模型外层的 Agent 行为，例如隐藏某些工具、禁用某个 middleware、给 system prompt 加后缀，应使用 `HarnessProfile`。

如果你要改变模型初始化参数，例如 temperature、reasoning effort、headers 或 credential check，应使用 `ProviderProfile`。

一个常见误区是用 ProviderProfile 处理 prompt 或工具问题。ProviderProfile 不影响 harness，它只影响模型构造。

## 19.3 HarnessProfile：调整 Deep Agent harness

`HarnessProfile` 描述在 chat model 构造完成之后，Deep Agents 应如何调整 prompt、工具、middleware 和默认 subagent。

示例：

```python
from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    register_harness_profile,
)

register_harness_profile(
    "openai:gpt-5.5",
    HarnessProfile(
        system_prompt_suffix="Respond in under 100 words.",
        excluded_tools={"execute"},
        excluded_middleware={"SummarizationMiddleware"},
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
    ),
)
```

这段代码表示：当选择 `openai:gpt-5.5` 时，Deep Agents 会追加 system prompt 后缀、隐藏 `execute` 工具、移除 `SummarizationMiddleware`，并禁用自动添加的 general-purpose subagent。

HarnessProfile 适合处理“模型在 Agent harness 中怎么工作”的问题，而不是模型自身如何构造。

## 19.4 HarnessProfile 字段总览

核心字段可以整理如下：

| 字段 | 作用 |
| --- | --- |
| `base_system_prompt` | 替换 Deep Agents 的 base system prompt |
| `system_prompt_suffix` | 追加到 assembled base prompt 后面 |
| `tool_description_overrides` | 按工具名覆盖工具描述 |
| `excluded_tools` | 从模型可见工具集中移除工具 |
| `excluded_middleware` | 从默认 middleware stack 中移除指定 middleware |
| `extra_middleware` | 向 profile 生效的 stack 追加 middleware |
| `general_purpose_subagent` | 禁用、改名或重新提示默认 general-purpose subagent |

`system_prompt_suffix` 会应用到 main agent、declarative subagents 和自动添加的 general-purpose subagent。用户在 `create_deep_agent(system_prompt=...)` 中传入的 prompt 总是位于 assembled prompt 的最前面；profile 的 suffix 总是位于最后。

Subagent 也会针对自己的 model 重新解析 profile。也就是说，主 Agent 和子 Agent 如果使用不同模型，可以套用不同 harness profile。

## 19.5 隐藏工具，不等于移除基础 middleware

官方文档特别提醒：不要把某些必需 middleware 放进 `excluded_middleware`。

以下 middleware 属于 required scaffolding：

- `FilesystemMiddleware`；
- `SubAgentMiddleware`；
- internal permission middleware。

把它们列入 `excluded_middleware` 会抛出 `ValueError`。如果只是想让模型看不到它们暴露的工具，应使用 `excluded_tools`，而不是移除 middleware。

例如，想隐藏 `execute` 或 `grep`：

```python
HarnessProfile(
    excluded_tools={"execute", "grep"},
)
```

如果要让 Agent 完全没有 `task` tool，正确做法是：

1. 设置 `general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)`；
2. 不通过 `subagents=` 传入任何同步 subagent。

这样 `SubAgentMiddleware` 不会被 attach，`task` tool 也不会出现。Async subagents 不受这个配置影响。

## 19.6 `excluded_middleware` 的两种写法

`excluded_middleware` 可以接受两类值。

第一类是 middleware class 或 public name 字符串。例如：

```python
excluded_middleware={"SummarizationMiddleware"}
```

字符串会匹配 `AgentMiddleware.name`。内置 middleware 通常可以用这种 public alias。

第二类是 import ref，例如：

```python
excluded_middleware={"my_pkg.middleware:TelemetryMiddleware"}
```

这种写法在配置文件中很有用，但风险也更高，因为 import ref 会在解析时导入 Python 代码。官方建议只在可信本地配置中使用。

## 19.7 Registration keys：provider-level 与 model-level

HarnessProfile 和 ProviderProfile 使用相同 key 格式：

| Key 类型 | 示例 | 作用 |
| --- | --- | --- |
| Provider-level | `"openai"` | 应用于该 provider 下所有模型 |
| Model-level | `"openai:gpt-5.5"` | 只应用于该具体模型 |

当 provider-level 和 model-level profile 同时存在时，会在 resolution 时合并。未设置的 model-level 字段从 provider-level 继承；model-level 明确设置的字段覆盖 provider-level。

重新注册同一个 key 时，不是替换，而是在已有 profile 上继续 merge。这个 additive registration 很适合 layered configuration：内置 profile、插件 profile、项目本地 profile 可以逐层叠加。

官方还强调：没有 wildcard key 匹配所有 provider。如果你想对所有 provider 都隐藏 `TodoListMiddleware`，必须对你使用的每个 provider 注册一次。真正的全局调整应放在 `create_deep_agent` 调用点，而不是 profile。

## 19.8 Merge semantics：字段如何合并

Profiles 的合并不是统一覆盖，而是按字段有不同规则。

| 字段 | 合并行为 |
| --- | --- |
| `base_system_prompt`、`system_prompt_suffix` | 新值设置时覆盖；未设置则继承 |
| `tool_description_overrides` | mapping 按 key 合并；同 key 新值胜出 |
| `excluded_tools`、`excluded_middleware` | set union |
| `extra_middleware` | 按 name 合并；新实例替换同名旧实例，新项追加 |
| `general_purpose_subagent` | field-wise merge，未设置字段继承 |
| Provider `init_kwargs` | dict 按 key 合并；同 key 新值胜出 |
| Provider `pre_init` | callable chain，旧的先运行，新的后运行 |
| Provider `init_kwargs_factory` | 每次 resolve model 时调用并合并输出 |

这套规则决定了 profile layering 的行为。例如，provider-level profile 隐藏了 `execute`，model-level profile 又隐藏了 `grep`，最终两个工具都会被隐藏，因为 `excluded_tools` 是 union。

## 19.9 预配置模型实例的 lookup 顺序

如果你传入的不是 `provider:model` 字符串，而是已经构造好的 chat model instance，Deep Agents 会尝试从该实例合成 canonical `provider:identifier` key，然后按顺序查找 harness profile：

1. 精确 `provider:identifier` match；
2. identifier-only match，仅当 identifier 自身包含 `:` 时；
3. provider-only fallback。

这说明 harness profile 不只对字符串模型有用，也能在一定程度上适配预配置模型实例。但 ProviderProfile 不同，它只在通过 `provider:model` 字符串创建模型时生效；如果模型已经构造完成，ProviderProfile 不会再参与初始化。

## 19.10 ProviderProfile：模型构造默认值

`ProviderProfile` 描述 Deep Agents 应如何构造 chat model。它只在 `create_deep_agent(model="provider:model")` 这类字符串模型路径中生效。

示例：

```python
from deepagents import ProviderProfile, register_provider_profile

register_provider_profile(
    "openai",
    ProviderProfile(init_kwargs={"temperature": 0}),
)
```

字段含义：

| 字段 | 作用 |
| --- | --- |
| `init_kwargs` | 静态初始化参数，转发给 `init_chat_model` |
| `pre_init` | 构造前执行的副作用，例如 credential validation |
| `init_kwargs_factory` | 每次构造时动态生成 kwargs，例如从环境变量读取 headers |

ProviderProfile 适合打包 provider integration。例如，一个企业内部 provider 可能需要默认 headers、token 检查和固定 temperature。把这些写进 profile，比在每个 Agent 调用点重复配置更清晰。

## 19.11 ProviderProfile 与 HarnessProfile 的组合

在多模型系统中，通常两类 profile 会一起使用。

例如，对某个 provider：

- ProviderProfile 设置 `temperature=0`、校验 API key；
- HarnessProfile 覆盖 system prompt、隐藏 `execute`、调整 tool description。

两者的执行顺序可以理解为：

1. ProviderProfile 参与模型构造；
2. chat model 创建完成；
3. HarnessProfile 调整 Deep Agent harness。

如果模型是手动通过 `init_chat_model` 创建后传入，则第 1 步已经完成，ProviderProfile 不再应用；HarnessProfile 仍可能根据实例信息解析生效。

## 19.12 从 YAML/JSON 加载 HarnessProfileConfig

对于配置文件驱动的项目，可以使用 `HarnessProfileConfig`。它是 `HarnessProfile` 的声明式子集，适合 YAML/JSON 保存。

示例 `openai.yaml`：

```yaml
base_system_prompt: You are helpful.
system_prompt_suffix: Respond briefly.
excluded_tools:
  - execute
  - grep
excluded_middleware:
  - SummarizationMiddleware
  - my_pkg.middleware:TelemetryMiddleware
general_purpose_subagent:
  enabled: false
```

加载方式：

```python
import yaml
from deepagents import HarnessProfileConfig, register_harness_profile

with open("openai.yaml") as f:
    register_harness_profile(
        "openai",
        HarnessProfileConfig.from_dict(yaml.safe_load(f)),
    )
```

`register_harness_profile` 同时接受 `HarnessProfile` 和 `HarnessProfileConfig`，因此配置文件调用者不需要手动转换。

配置文件适合保存 prompt text、tool-description overrides、excluded tools/middleware 和 general-purpose subagent 设置。运行时对象，例如 middleware 实例、factory 或非序列化 class，不适合放进配置文件。

## 19.13 从 runtime profile 导出配置

`HarnessProfileConfig.from_harness_profile(...)` 可以把 runtime profile 导出为声明式配置，但只在使用可序列化特性时可行。

限制包括：

- `excluded_middleware` 中的 class 如果有 public alias，可以序列化为 alias；
- 否则会序列化为 `module:Class` import ref；
- `extra_middleware` 非空时不能序列化；
- 在 `__main__` 或函数作用域内声明的 middleware class 不能序列化；
- 不可序列化时会抛出 `ValueError`。

这提醒我们：如果希望 profile 能进 YAML/JSON，设计时就应使用声明式字段，避免 runtime-only 对象。

## 19.14 通过插件分发 profile

可分发 profile 可以通过 `importlib.metadata` entry points 自动注册。这样使用者安装插件包后，不需要手动调用 `register_*_profile`。

`pyproject.toml` 示例：

```toml
[project.entry-points."deepagents.harness_profiles"]
my_provider = "my_pkg.profiles:register_harness"

[project.entry-points."deepagents.provider_profiles"]
my_provider = "my_pkg.profiles:register_provider"
```

目标函数是零参数 callable，导入 `deepagents.profiles` 时会执行注册：

```python
from deepagents import (
    HarnessProfile,
    ProviderProfile,
    register_harness_profile,
    register_provider_profile,
)

def register_harness() -> None:
    register_harness_profile(
        "my_provider",
        HarnessProfile(
            system_prompt_suffix="Batch independent tool calls in parallel."
        ),
    )

def register_provider() -> None:
    register_provider_profile(
        "my_provider",
        ProviderProfile(init_kwargs={"temperature": 0}),
    )
```

Profile 加载顺序是：

1. built-ins；
2. entry-point plugins；
3. 用户代码中的直接 `register_*_profile` 调用。

所有路径都通过同一套 additive registration，因此后注册的配置会叠加在先注册配置之上。

## 19.15 使用边界：多数调用者不需要 profiles

官方文档明确指出，大多数调用者不需要 profiles。只有在你确实要把 provider 或 model 默认行为打包时，才应该使用它。

适合使用 profiles 的场景：

- 你维护一个 provider integration；
- 同一个 provider 下多个 Agent 都需要相同初始化参数；
- 某个模型总是需要隐藏或重写某些工具；
- 某个模型需要禁用某个 middleware；
- 你要把 profile 作为插件发给其他项目；
- 你希望 YAML/JSON 管理模型级 harness 调整。

不适合使用 profiles 的场景：

- 只是单个 Agent 的一次性配置；
- 所有模型都应该应用的全局规则；
- 与业务逻辑强相关的工具选择；
- 需要根据用户请求动态变化的行为。

这些情况应直接在 `create_deep_agent` 调用点、middleware 或 runtime context 中处理。

## 19.16 常见误区

**把 ProviderProfile 当成 harness 配置**

ProviderProfile 只影响模型构造，不影响 system prompt、tools、middleware 或 subagent。

**试图用 wildcard profile 覆盖所有模型**

没有全局 wildcard key。要么按 provider 注册，要么把全局逻辑放到 `create_deep_agent` 调用点。

**用 `excluded_middleware` 移除 required scaffolding**

`FilesystemMiddleware`、`SubAgentMiddleware` 和 internal permission middleware 不能通过 profile 移除。要隐藏工具，使用 `excluded_tools`。

**误以为重新注册会替换 profile**

同 key 重新注册是 merge，不是 replace。如果要理解最终配置，必须考虑 built-ins、plugins 和用户注册的叠加顺序。

**把不可信 import ref 放进配置文件**

`module:Class` import ref 会导入 Python 代码。只应在可信配置中使用。

## 19.17 设计检查表

设计 Deep Agents profiles 时，可以使用下面清单：

| 问题 | 检查点 |
| --- | --- |
| 是否真的需要 profile | 是否是 provider/model 级默认行为，而不是单次配置 |
| 类型是否正确 | harness 行为用 HarnessProfile，模型构造用 ProviderProfile |
| key 是否合适 | provider-level 还是 model-level |
| merge 是否可预期 | 是否理解 set union、mapping merge 和 new value wins |
| 是否影响 subagent | 子 Agent 是否会按自己的 model 重新解析 profile |
| middleware 是否安全 | 是否避免移除 required scaffolding |
| 配置是否可序列化 | YAML/JSON 是否只使用 HarnessProfileConfig 支持字段 |
| 插件顺序是否明确 | built-ins、entry points、用户注册是否可能叠加 |
| 是否有回退路径 | profile 出问题时是否能在调用点覆盖 |
| 是否有测试 | 不同 model key 是否覆盖到预期 profile |

## 本章小结

Profiles 是 Deep Agents 用来打包 provider/model 默认行为的机制。HarnessProfile 调整 Agent harness：prompt、tools、middleware 和 general-purpose subagent；ProviderProfile 调整模型构造：初始化参数、构造前检查和动态 kwargs。两者都按 provider-level 或 model-level key 注册，并在解析时合并。

本章最重要的结论是：profiles 应用于模型选择带来的系统性差异，而不是替代普通 Agent 配置。全局行为放在 `create_deep_agent` 调用点，运行时行为放 middleware 或 context，provider/model 默认行为才放 profile。使用 profiles 时，要特别理解 merge semantics、required middleware 限制、配置文件导入风险和插件加载顺序。

## 参考资料

- [Profiles](https://docs.langchain.com/oss/python/deepagents/profiles)
- [Models](https://docs.langchain.com/oss/python/deepagents/models)
- [Customization](https://docs.langchain.com/oss/python/deepagents/customization)
- [Subagents](https://docs.langchain.com/oss/python/deepagents/subagents)
- [Context engineering](https://docs.langchain.com/oss/python/deepagents/context-engineering)
