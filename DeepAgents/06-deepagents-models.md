# 第 6 章 Models：Deep Agent 的模型选择与治理

## 导读

这一章对应 Deep Agents 官方文档中的 Models 页面。它回答的是 Deep Agent 最基础但也最容易被低估的问题：应该如何为 Deep Agent 选择模型、配置模型参数，并在运行时切换模型？

Deep Agent 与普通聊天应用不同。它不仅生成文本，还要调用工具、读写文件、检索资料、维护 memory、与用户多轮对话，并在复杂任务中保持计划能力。因此，模型选择不能只看单轮回答质量，还要看 tool calling、文件操作、检索、记忆使用、对话总结和长任务稳定性。

本章会把官方页面重组为一个工程视角的模型治理章节：先解释 Deep Agents 支持哪些模型，再说明 `provider:model` 字符串、评估结果、参数配置、provider profiles 和运行时动态切换，最后给出模型选型时应当避免的误区。

## 6.1 本章要解决的问题

在 Deep Agent 中，模型承担的职责比“回答问题”更宽。它会决定下一步是否调用工具、调用哪个工具、如何解释工具结果、是否更新 memory、是否把任务拆给 subagent，以及什么时候停止。

因此，模型选型需要回答几类问题：

- 模型是否支持 LangChain chat model 接口？
- 模型是否支持 tool calling？
- 它在文件操作、检索、工具使用、memory 和总结方面是否稳定？
- 它的 provider 字符串和 model identifier 应该如何写？
- 是否需要为不同 provider 配置不同初始化参数？
- 是否允许用户在 UI 中选择模型？
- 是否需要根据任务复杂度、成本或延迟动态路由模型？

Deep Agents 的模型接口看似简单，通常只需要传入一个字符串。但生产系统真正需要管理的是模型能力、参数、评估、成本和运行时策略。

## 6.2 支持模型的基本条件

Deep Agents 可以使用任何支持 tool calling 的 LangChain chat model。这里有两个关键词。

第一是 LangChain chat model。Deep Agents 并不是直接绑定某个 provider 的 HTTP API，而是通过 LangChain 的模型抽象接入不同供应商。这样 OpenAI、Anthropic、Google、Baseten、Fireworks、OpenRouter、Ollama 等 provider 可以用相对统一的方式配置。

第二是 tool calling。Deep Agent 的核心能力依赖模型发起工具调用。如果模型不能稳定产生工具调用结构，Agent 就无法可靠地执行搜索、文件操作、代码运行、检索或业务动作。

这意味着，判断模型是否可用时，不能只问“模型会不会聊天”。更准确的问题是：它能不能在多轮上下文中稳定地产生可执行的 tool call，并在工具结果返回后继续推进任务。

## 6.3 `provider:model`：模型字符串的语义

Deep Agents 推荐用 `provider:model` 格式指定模型，例如：

```text
google_genai:gemini-3.5-flash
openai:gpt-5.4
anthropic:claude-sonnet-4-6
baseten:zai-org/GLM-5.2
```

冒号前面的 `provider` 选择 LangChain integration，冒号后面的内容会作为 model identifier 传给对应 provider。这个设计把“使用哪个集成”和“使用该 provider 下的哪个模型”拆开。

需要注意的是，model identifier 必须符合 provider 自己的格式。有些 provider 使用简单名称，例如 `gpt-5.5`；有些 provider 使用带 namespace 的 ID，例如 `zai-org/GLM-5.2`；还有些 provider 可能使用 deployment path。Deep Agents 不会替你猜测这些 ID 是否存在，应该查看 provider 的模型目录或 LangChain integration 文档。

可以把模型字符串理解为一个路由地址：

| 部分 | 示例 | 作用 |
| --- | --- | --- |
| Provider | `openai` | 决定使用哪个 LangChain provider integration |
| Separator | `:` | 分隔 provider 和 model identifier |
| Model identifier | `gpt-5.5` | 传给 provider 的模型名称或部署标识 |

这种写法的好处是配置简洁，也便于在环境变量、配置文件、用户界面和 middleware 中传递。

## 6.4 官方建议模型与评估边界

官方文档列出了一组在 Deep Agents eval suite 中表现较好的模型，包括 Google、OpenAI、Anthropic 以及一些 open-weight 模型。Open-weight 模型可以通过 Baseten、Fireworks、OpenRouter、Ollama 等 provider 使用。

这些建议模型的价值在于，它们至少通过了 Deep Agents 基础能力评测。评测覆盖的能力包括：

- File Ops；
- Retrieval；
- Tool Use；
- Memory；
- Conversation；
- Summarization。

但官方也提醒：通过这些 evals 是必要条件，不是充分条件。换句话说，模型在基础 Agent 操作上表现不错，并不保证它在更长、更复杂、更高风险的生产任务中同样可靠。

工程上应该这样使用评估结果：

| 使用方式 | 正确理解 |
| --- | --- |
| 快速筛选候选模型 | 选择已经在基础 Agent 操作中表现可接受的模型 |
| 比较能力短板 | 观察某个模型在 memory、tool use 或 summarization 上是否明显偏弱 |
| 作为上线依据 | 不够，需要补充业务场景 eval |
| 作为永久结论 | 不够，模型版本和 provider 行为会变化 |

如果你的 Agent 主要做代码修改，就要增加代码任务评估；如果它主要做数据分析，就要评估表格、文件、图表和 sandbox 执行；如果它面向客服，就要评估对话保持、拒答策略和事实准确性。

## 6.5 能力维度：不要只看 Overall 分数

Deep Agents eval suite 的表格中包含多个维度。阅读这类表格时，不应只看 Overall 分数。Deep Agent 的失败经常发生在某个具体能力短板上，而不是整体能力均匀下降。

例如：

- File Ops 高，说明模型能较好理解文件读写类任务；
- Retrieval 高，说明模型在使用检索结果时更稳定；
- Tool Use 高，说明模型更可能正确调用工具并处理返回结果；
- Memory 高，说明模型更善于使用持久化上下文；
- Conversation 高，说明模型更能保持多轮对话状态；
- Summarization 高，说明模型更适合压缩长上下文和保存摘要。

不同 Agent 对这些维度的敏感度不同。一个文件整理 Agent 对 File Ops 很敏感；一个研究 Agent 对 Retrieval 和 Summarization 更敏感；一个多轮客服 Agent 对 Conversation 和 Memory 更敏感。

因此，模型选择应该从任务形态倒推，而不是把 Overall 排名当成唯一依据。

## 6.6 配置模型参数：字符串与实例两种方式

创建 Deep Agent 时，可以直接传入 `provider:model` 字符串：

```python
from deepagents import create_deep_agent

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
)
```

这种写法适合默认参数足够、配置简单、希望保持代码清晰的场景。

如果需要更细粒度控制，例如设置 provider-specific 参数，可以先用 `init_chat_model` 创建模型实例，再传给 `create_deep_agent`：

```python
from langchain.chat_models import init_chat_model
from deepagents import create_deep_agent

model = init_chat_model(
    model="google_genai:gemini-3.5-flash",
    thinking_level="medium",
)

agent = create_deep_agent(model=model)
```

这里的参数会因 provider 不同而不同。某些 provider 支持 reasoning、thinking、temperature、max tokens、safety settings 或 deployment-specific 参数；另一些 provider 不支持相同字段。因此，配置参数时要查对应 provider 的 LangChain integration 文档。

选择两种方式的判断可以整理为：

| 方式 | 适合场景 | 代价 |
| --- | --- | --- |
| 传入模型字符串 | 快速启动、默认参数、配置文件驱动 | provider-specific 控制较少 |
| 传入模型实例 | 需要精确参数、复杂 provider 配置 | 代码更显式，也更依赖 provider 细节 |

## 6.7 Provider profiles：集中管理 provider 初始化参数

Provider profile 用于给 `provider:model` 字符串添加默认初始化参数。它适合把同一 provider 或某个具体模型的参数策略集中注册，而不是在每个 `create_deep_agent` 调用中重复写。

官方文档指出，profile 可以在两个层级注册：

- Provider level：例如 `"openai"`，适用于该 provider 下所有模型；
- Model level：例如 `"openai:gpt-5.5"`，只适用于这个具体模型，并会合并 provider-level profile。

示例：

```python
from deepagents import ProviderProfile, register_provider_profile

register_provider_profile(
    "openai",
    ProviderProfile(init_kwargs={"temperature": 0}),
)

register_provider_profile(
    "openai:gpt-5.5",
    ProviderProfile(init_kwargs={"reasoning_effort": "medium"}),
)
```

这个例子中，所有 OpenAI 模型都会默认 `temperature=0`；而 `openai:gpt-5.5` 会额外获得 `reasoning_effort="medium"`。

需要注意，ProviderProfile 只在通过 `provider:model` 字符串创建模型时生效。如果你已经手动用 `init_chat_model` 创建了预配置模型实例，再把实例传给 `create_deep_agent`，provider profile 不会再自动应用。

## 6.8 Provider profile 与 harness profile 的区别

models 页面提到，如果要塑造模型构建后的 Agent 行为，应使用 harness profile。这里很容易混淆。

Provider profile 关注“模型如何初始化”。它处理的是 provider 参数，例如 temperature、reasoning effort、thinking level 等。

Harness profile 关注“Agent harness 如何围绕模型工作”。它可能影响 system prompt、tools、middleware、subagent 或其他运行时行为。

可以这样区分：

| Profile 类型 | 作用对象 | 典型问题 |
| --- | --- | --- |
| Provider profile | 模型初始化 | 这个 provider 或模型应该带哪些默认参数？ |
| Harness profile | Agent 行为 | 这个模型在 Deep Agent harness 中需要哪些 prompt、tool 或 middleware 调整？ |

生产系统通常两者都需要。Provider profile 解决 provider API 差异；harness profile 解决不同模型在 Agent runtime 中的行为差异。

## 6.9 运行时选择模型：用 middleware 替换模型

如果应用允许用户在 UI 中选择模型，或者系统希望根据任务复杂度动态选择模型，就不能每次都重新构建 Agent。官方推荐用 middleware 在运行时替换模型。

基本模式是：

1. 在 runtime context 中传入用户选择的模型名；
2. 使用 `wrap_model_call` middleware 拦截模型调用；
3. 在 middleware 中用 `init_chat_model` 创建目标模型；
4. 调用 `request.override(model=model)` 替换本次模型。

示例：

```python
from dataclasses import dataclass
from typing import Callable

from deepagents import create_deep_agent
from langchain.agents.middleware import ModelRequest, ModelResponse, wrap_model_call
from langchain.chat_models import init_chat_model

@dataclass
class Context:
    model: str

@wrap_model_call
def configurable_model(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    model_name = request.runtime.context.model
    model = init_chat_model(model_name)
    return handler(request.override(model=model))

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    middleware=[configurable_model],
    context_schema=Context,
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "Hello!"}]},
    context=Context(model="openai:gpt-5.5"),
)
```

这个模式的关键是：Agent 结构保持不变，模型在每次 invocation 中根据 runtime context 替换。它适合模型下拉框、A/B test、成本路由和复杂度路由。

## 6.10 动态模型策略：从用户选择到系统路由

运行时切换模型不只是为了让用户从下拉框中选择模型。更常见的生产策略包括：

- 简单问题使用低成本模型；
- 复杂推理任务使用更强模型；
- 工具调用密集任务使用 tool calling 更稳定的模型；
- 长上下文任务使用上下文窗口更大的模型；
- 高风险任务使用更可控、更易评估的模型；
- provider 异常时 fallback 到备用模型。

这些策略可以逐步演化。早期系统可以只允许用户选择模型；当有足够 run history 和 eval 数据后，再根据任务类型、成本、延迟和失败率自动路由。

但动态路由也带来治理问题。不同模型对同一 system prompt、tool schema 和 memory 的响应可能不同。如果一个任务在模型 A 上稳定，在模型 B 上失败，系统就需要明确：这是模型能力问题、prompt 适配问题，还是 tool schema 对某些模型不友好。

因此，动态模型策略必须与 evaluation 和 observability 配合使用。

## 6.11 模型选择的工程误区

第一个误区是只看排行榜或整体分数。Deep Agent 的失败往往发生在某个子能力，例如 tool calling JSON 不稳定、memory 使用不充分、对检索结果过度概括、总结时丢失关键约束。选型时应按业务任务权重看能力维度。

第二个误区是把 `provider:model` 当成永久稳定的配置。Provider 的模型 ID、版本、默认参数和能力都可能变化。生产系统应把模型名放在配置中，并建立回滚路径。

第三个误区是认为同一个 prompt 可以无差别适配所有模型。不同模型对 tool schema、system prompt、结构化输出、推理参数和安全策略的敏感度不同。多模型系统必须有 profile、eval 和分层配置。

第四个误区是允许用户随意选择任何模型。生产系统通常需要 allowlist，限制可用 provider、模型、成本上限和数据合规范围。尤其当用户请求会携带企业数据或个人信息时，模型选择也属于安全边界。

## 6.12 推荐落地流程

一个务实的 Deep Agent 模型治理流程可以按下面顺序推进：

1. 先选择一个官方建议模型作为 baseline，并确保它通过你的核心业务任务。
2. 为业务任务建立最小 eval set，覆盖文件、工具、检索、memory 和最终输出质量。
3. 用 `provider:model` 字符串保持默认接入简单。
4. 当需要 provider-specific 参数时，再引入 `init_chat_model` 或 ProviderProfile。
5. 当需要多模型支持时，用 middleware 从 runtime context 中读取模型选择。
6. 将可选模型放入 allowlist，而不是允许任意字符串进入 `init_chat_model`。
7. 通过 trace、run history 和 eval 观察不同模型的失败模式。
8. 对不同模型补充 harness profile，而不是强行让所有模型共享完全相同的 prompt 与工具策略。

这套流程的目标不是一次选出“最好模型”，而是让模型成为可配置、可评估、可替换、可回滚的工程组件。

## 本章小结

Deep Agents 的模型层建立在 LangChain chat model 和 tool calling 能力之上。`provider:model` 字符串让模型接入变得简单，但真正的工程问题在于：如何评估模型是否适合 deep agent 任务，如何配置 provider-specific 参数，如何集中管理 provider profile，如何在运行时替换模型，以及如何用 eval 和 observability 管住多模型复杂度。

本章最重要的结论是：Deep Agent 的模型选择不是一次性配置，而是持续治理。模型会变化，provider 会变化，业务任务会变化，Agent harness 也会变化。把模型接入做成可配置，把模型行为做成可观测，把模型替换做成可回滚，才是生产系统中更稳妥的做法。

## 参考资料

- [Models](https://docs.langchain.com/oss/python/deepagents/models)
- [LangChain chat models](https://docs.langchain.com/oss/python/langchain/models)
- [Tool calling](https://docs.langchain.com/oss/python/langchain/tools)
- [Deep Agents Customization](https://docs.langchain.com/oss/python/deepagents/customization)
- [Deep Agents Profiles](https://docs.langchain.com/oss/python/deepagents/profiles)
