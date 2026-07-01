# 第 12 章 Structured Output：让 Agent 返回可验证的数据结构

## 导读

这一章对应 LangChain 官方文档中的 Structured output 页面。前面第 6 章在 Models 中已经提到 structured output；本章聚焦 Agent 场景，也就是 `create_agent` 如何通过 `response_format` 让最终结果进入稳定、可验证、可直接消费的数据结构。

Structured output 的价值很直接：应用不再从自然语言里用正则或字符串解析字段，而是直接拿到 JSON object、Pydantic model、dataclass 或 TypedDict。对生产系统来说，这不是语法糖，而是把 LLM 输出从“文本回答”变成“可校验接口”的关键步骤。

LangChain agents 会自动处理结构化输出：开发者定义 schema，Agent 运行结束后，结构化结果会出现在 final state 的 `structured_response` key 中。本章要讲清楚三件事：如何声明 schema，何时使用 provider-native structured output，何时使用 tool calling strategy，以及 validation error 如何反馈给模型重试。

## 12.1 本章要解决的问题

Structured output 页面主要回答这些问题：

| 问题 | 对应机制 |
| --- | --- |
| Agent 如何返回结构化数据？ | 在 `create_agent` 中设置 `response_format`。 |
| 结构化结果在哪里？ | final state 的 `structured_response` key。 |
| 有哪些策略？ | `ProviderStrategy`、`ToolStrategy`、直接传 schema 自动选择。 |
| 哪些 schema 支持？ | Pydantic、dataclass、TypedDict、JSON Schema，ToolStrategy 还支持 Union。 |
| ProviderStrategy 适合什么？ | Provider 原生支持 structured output 时，可靠性更高。 |
| ToolStrategy 适合什么？ | 模型支持 tool calling 但不支持 native structured output 时。 |
| 结构化输出失败怎么办？ | Agent 可通过 ToolMessage 反馈错误并让模型重试。 |
| 如何自定义错误处理？ | 使用 `ToolStrategy(handle_errors=...)`。 |

本章的核心思想是：结构化输出把模型结果变成应用契约，但契约需要策略、验证和错误恢复。

## 12.2 `response_format`：Agent 结构化输出的入口

`create_agent` 的 `response_format` 参数控制结构化输出。

官方类型可以理解为：

```python
response_format: (
    ToolStrategy[StructuredResponseT]
    | ProviderStrategy[StructuredResponseT]
    | type[StructuredResponseT]
    | None
)
```

四种输入含义如下：

| 形式 | 含义 |
| --- | --- |
| `ProviderStrategy[Schema]` | 使用 provider 原生 structured output API。 |
| `ToolStrategy[Schema]` | 用 tool calling 模拟结构化输出。 |
| `Schema` | 直接传 schema，LangChain 自动选择最合适策略。 |
| `None` | 不显式请求结构化输出。 |

最常见写法是直接传 schema：

```python
agent = create_agent(
    model="gpt-5.5",
    response_format=ContactInfo,
)
```

如果当前模型和 provider 支持原生 structured output，LangChain 会选择 `ProviderStrategy`；否则会使用 `ToolStrategy`。这一自动选择依赖模型 profile 数据；如果 profile 不完整，也可以手动指定策略。

## 12.3 Structured Response 在哪里

Agent 调用完成后，结构化结果保存在 final state 的 `structured_response` 中。

```python
result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "Extract contact info from: John Doe, john@example.com, (555) 123-4567",
        }
    ]
})

print(result["structured_response"])
```

这和普通最终回答不同：

| 字段 | 含义 |
| --- | --- |
| `messages` | Agent 运行过程中的 message history，包括模型回答、tool calls、tool messages。 |
| `structured_response` | 被 schema 校验后的最终结构化结果。 |

如果应用需要稳定字段，应读取 `structured_response`，不要从最后一条 `AIMessage.text` 中解析。

## 12.4 支持的 Schema 类型

Structured output 支持多种 schema。

| Schema 类型 | 返回值 | 适合场景 |
| --- | --- | --- |
| Pydantic model | Pydantic 实例。 | 需要字段校验、约束、描述、嵌套模型。 |
| Dataclass | dict。 | Python 原生类型，结构简单。 |
| TypedDict | dict。 | 类型提示轻量，适合静态检查。 |
| JSON Schema | dict。 | 与外部系统或 API schema 互通。 |
| Union types | 模型选择最合适 schema，ToolStrategy 支持。 | 输入可能对应多类结构。 |

Pydantic 是最常用的选择，因为它能写字段描述和校验约束。例如：

```python
from pydantic import BaseModel, Field

class ContactInfo(BaseModel):
    """Contact information for a person."""

    name: str = Field(description="The name of the person")
    email: str = Field(description="The email address of the person")
    phone: str = Field(description="The phone number of the person")
```

字段描述很重要。模型不是只看字段名，也会用描述理解如何抽取和填值。

## 12.5 ProviderStrategy：让 Provider 原生约束输出

某些模型 provider 原生支持 structured output，例如 OpenAI、xAI、Gemini、Anthropic Claude 等。使用 `ProviderStrategy` 时，schema 约束由 provider API 执行。

```python
from langchain.agents import create_agent

agent = create_agent(
    model="gpt-5.5",
    response_format=ContactInfo,
)
```

如果模型支持 native structured output，上面直接传 schema 的写法会自动选择 `ProviderStrategy`。也可以显式写：

```python
from langchain.agents.structured_output import ProviderStrategy

agent = create_agent(
    model="gpt-5.5",
    response_format=ProviderStrategy(ContactInfo),
)
```

Provider-native structured output 通常更可靠，因为 provider 会在 API 层强制模型遵守 schema。它适合：

- API 返回。
- 数据抽取。
- 表单填充。
- 分类与标签。
- 需要严格字段的业务流程。

页面还提到 `strict` 参数，需要 `langchain>=1.2`，部分 provider 支持开启严格 schema adherence。是否可用要看 provider 能力。

## 12.6 ToolStrategy：用工具调用生成结构化结果

如果模型不支持原生 structured output，但支持 tool calling，LangChain 可以用 `ToolStrategy` 达到类似效果。

```python
from typing import Literal
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy

class ProductReview(BaseModel):
    """Analysis of a product review."""

    rating: int | None = Field(description="The rating of the product", ge=1, le=5)
    sentiment: Literal["positive", "negative"] = Field(description="The sentiment of the review")
    key_points: list[str] = Field(
        description="The key points of the review. Lowercase, 1-3 words each."
    )

agent = create_agent(
    model="gpt-5.5",
    tools=tools,
    response_format=ToolStrategy(ProductReview),
)
```

ToolStrategy 的工作方式可以理解为：LangChain 把结构化 schema 伪装成一个特殊工具，模型通过 tool call 提交结构化参数。Agent 再校验这些参数，并把结果放入 `structured_response`。

它适合：

- Provider 不支持 native structured output。
- 模型支持 tool calling。
- 需要 Union schema。
- 希望自定义 tool message content。
- 希望对 validation error 进行自动反馈和重试。

## 12.7 ProviderStrategy 与 ToolStrategy 的取舍

两种策略的对比：

| 维度 | ProviderStrategy | ToolStrategy |
| --- | --- | --- |
| 约束位置 | Provider API 层。 | LangChain tool calling 层。 |
| 可靠性 | 通常更高。 | 依赖模型 tool calling 能力和重试。 |
| 支持范围 | 只适用于支持 native structured output 的模型。 | 适用于大多数支持 tool calling 的现代模型。 |
| Union schema | 主要看 provider 支持。 | 支持 Union types。 |
| Error feedback | Provider 侧或 LangChain 抛错。 | 可以用 ToolMessage 反馈给模型重试。 |
| 可控性 | 较少暴露中间过程。 | 可自定义 tool message 和 handle_errors。 |

实践建议：

1. 如果 provider 原生支持 structured output，优先使用 ProviderStrategy。
2. 如果没有原生支持但支持 tool calling，使用 ToolStrategy。
3. 如果你不确定，直接传 schema，让 LangChain 自动选择。
4. 如果结果稳定性非常关键，显式选择策略并写验证测试。

## 12.8 与普通 Tools 同时使用的限制

Structured output 可以和普通 tools 一起使用，但有一个重要前提：模型必须支持同时使用 tools 和 structured output。

例如：

```python
agent = create_agent(
    model="gpt-5.5",
    tools=[search_database],
    response_format=ContactInfo,
)
```

在这个场景中，模型既可能需要调用业务工具获取信息，又需要最终返回结构化 schema。如果 provider 或模型不支持二者同时工作，可能需要改用 ToolStrategy、拆分流程，或用 LangGraph 显式设计两阶段 workflow：

```text
阶段一：调用工具收集证据
阶段二：把证据交给模型生成结构化输出
```

生产中不要假设所有 provider 都能同时处理工具调用和原生结构化输出。

## 12.9 Custom Tool Message Content：控制对话历史中的工具消息

使用 ToolStrategy 时，结构化输出会以 tool call 的形式进入 conversation history。`tool_message_content` 可以自定义这条工具消息的内容。

```python
from langchain.agents.structured_output import ToolStrategy

agent = create_agent(
    model="gpt-5.5",
    tools=[],
    response_format=ToolStrategy(
        schema=MeetingAction,
        tool_message_content="Action item captured and added to meeting notes!",
    ),
)
```

如果不设置，默认 ToolMessage 可能包含类似：

```text
Returning structured response: {...}
```

自定义内容适合：

- 减少 message history 中的冗余结构。
- 让模型继续对话时看到更自然的工具反馈。
- 避免把完整结构化对象重复暴露在上下文中。
- 控制后续模型调用看到的信息量。

注意：`tool_message_content` 影响的是 conversation history，不是 `structured_response` 本身。结构化结果仍会保存在 final state 中。

## 12.10 Multiple Structured Outputs Error

当使用 Union schema 或多个结构化输出选项时，模型可能错误地同时返回多个结构化 tool calls。LangChain 会把错误作为 ToolMessage 反馈给模型，并要求它重试。

示例场景：

```python
class ContactInfo(BaseModel):
    name: str
    email: str

class EventDetails(BaseModel):
    event_name: str
    date: str

agent = create_agent(
    model="gpt-5.5",
    tools=[],
    response_format=ToolStrategy(Union[ContactInfo, EventDetails]),
)
```

如果用户输入同时包含联系人和事件信息，模型可能同时调用 `ContactInfo` 和 `EventDetails`。但当前期望只有一个 structured response，LangChain 会提示：

```text
Model incorrectly returned multiple structured responses ... Please fix your mistakes.
```

然后模型会重试，选择一个最相关的 schema。

工程上，Union schema 应谨慎使用。如果输入确实可能同时包含多种结构，不应强迫模型只选一个；可以设计一个更完整的 schema，例如包含 `contact` 和 `event` 两个可选字段。

## 12.11 Schema Validation Error

当模型生成的结构不符合 schema 时，会触发 validation error。例如 schema 要求 rating 在 1 到 5 之间，但模型填了 10。

```python
class ProductRating(BaseModel):
    rating: int | None = Field(description="Rating from 1-5", ge=1, le=5)
    comment: str = Field(description="Review comment")
```

如果模型输出：

```python
{"rating": 10, "comment": "Amazing product"}
```

LangChain 会生成 ToolMessage，说明 validation error，并要求模型修正。随后模型可能重试：

```python
{"rating": 5, "comment": "Amazing product"}
```

这说明 structured output 不只是格式化工具，也是反馈循环。模型第一次可能出错，但 schema validation 给了系统一个明确的错误边界，可以让模型修复。

## 12.12 `handle_errors`：控制结构化输出失败时是否重试

`ToolStrategy` 提供 `handle_errors` 参数，控制错误处理策略。

| 值 | 行为 |
| --- | --- |
| `True` | 默认，捕获所有错误，用默认模板提示模型重试。 |
| `str` | 捕获所有错误，使用这条自定义错误消息。 |
| `Exception type` | 只捕获指定异常类型，其他错误抛出。 |
| `tuple[Exception, ...]` | 捕获多个指定异常类型。 |
| `Callable[[Exception], str]` | 用函数根据异常生成错误消息。 |
| `False` | 不捕获，直接抛出错误。 |

自定义错误消息：

```python
ToolStrategy(
    schema=ProductRating,
    handle_errors="Please provide a valid rating between 1-5 and include a comment.",
)
```

自定义处理函数：

```python
from langchain.agents.structured_output import (
    MultipleStructuredOutputsError,
    StructuredOutputValidationError,
)

def custom_error_handler(error: Exception) -> str:
    if isinstance(error, StructuredOutputValidationError):
        return "There was an issue with the format. Try again."
    if isinstance(error, MultipleStructuredOutputsError):
        return "Multiple structured outputs were returned. Pick the most relevant one."
    return f"Error: {str(error)}"
```

如果结构化输出用于后端关键流程，建议显式设计错误处理，而不是完全依赖默认消息。

## 12.13 什么时候关闭自动错误处理

可以设置：

```python
response_format = ToolStrategy(
    schema=ProductRating,
    handle_errors=False,
)
```

这会让所有错误直接抛出，而不是反馈给模型重试。

适合关闭自动重试的场景：

- 错误应由应用层处理，而不是让模型继续尝试。
- 输入质量问题需要直接返回给用户。
- 结构化输出用于高风险业务流程，不希望模型在错误后自行修正。
- 你要在外层做自定义 retry、fallback 或人工审核。

自动重试适合可恢复格式错误；不适合掩盖业务规则错误。比如“rating 超出范围”可以重试；“用户无权限访问数据”不应让模型重试生成另一个答案。

## 12.14 Schema 设计原则

结构化输出的稳定性很大程度取决于 schema 设计。

| 原则 | 说明 |
| --- | --- |
| 字段少而明确 | 字段越多，模型越容易漏填或误填。 |
| 字段描述具体 | `Field(description=...)` 会帮助模型理解抽取规则。 |
| 枚举优先 | 有固定集合时用 `Literal` 或 enum。 |
| 可空字段显式 | 不确定时用 `None`，不要逼模型编造。 |
| 约束写进 schema | 范围、长度、格式尽量用 Pydantic 或 JSON Schema 表达。 |
| 避免过深嵌套 | 嵌套太深会增加模型错误率。 |
| 输出和业务动作分离 | 结构化输出不等于直接执行写操作。 |

例如，如果联系人可能缺少 phone，应写：

```python
phone: str | None = Field(description="Phone number if present, otherwise None")
```

不要强制模型填不存在的信息。Schema 如果逼模型提供所有字段，模型可能会编造。

## 12.15 Structured Output 与 Tools 的关系

Structured output 和 tools 都使用 schema，但语义不同。

| 能力 | 目的 |
| --- | --- |
| Tools | 让模型请求执行外部动作。 |
| Structured output | 让模型把最终结果放进特定数据结构。 |

ToolStrategy 会把 structured output 实现为一个特殊 tool call，但这只是实现机制，不代表它是业务动作。模型调用 `ProductReview` 结构化工具，并不是在外部系统执行了一个“产品评论工具”；它是在把结果提交给 LangChain 校验。

这一区分对审计和 UI 很重要。业务 tools 可能需要审批、权限和幂等；结构化输出 tool call 主要是输出协议。

## 12.16 Structured Output 与 Streaming 的关系

Structured output 最终出现在 `structured_response` 中，通常需要等待 Agent 完成后读取。Streaming 时，你可能会看到：

- 模型生成 structured output tool call 的 chunk。
- ToolMessage 表示结构化结果已被捕获。
- 最终 state 中出现 `structured_response`。

如果前端要展示结构化结果，最稳妥方式是等待 final output 或 state update，而不是在 tool call 参数未完成时解析半截 JSON。

Event Streaming 和 Streaming 章节已经解释：工具参数可能以 chunk 形式流出。结构化输出同理，流式过程中看到的只是构建中的参数，不等于最终 validated object。

## 12.17 本章在整组资料中的位置

第 5 章讲 Agent，说明 `response_format` 是核心配置之一。第 6 章从模型角度解释 `with_structured_output`。第 8 章讲 tools，解释 tool calling 如何承载 typed interface。本章把这些线索汇总到 Agent 结构化输出上。

后续 Middleware、Guardrails、Runtime 和 Deployment 章节会继续使用 structured output 的概念：

- Middleware 可以根据结构化结果做后处理。
- Guardrails 可以校验或阻止不合规输出。
- Runtime 可以把结构化结果写入 state 或 store。
- Deployment 中结构化输出是 API contract 的重要部分。

Structured output 是把 Agent 接入真实应用的关键边界之一。

## 本章小结

LangChain Agent 通过 `response_format` 支持结构化输出。开发者可以直接传 schema，让 LangChain 自动选择 ProviderStrategy 或 ToolStrategy；也可以显式指定策略。ProviderStrategy 使用 provider 原生 structured output，通常更可靠；ToolStrategy 使用 tool calling 模拟结构化输出，适合不支持原生 structured output 的模型，并提供错误反馈和重试机制。

结构化结果保存在 final state 的 `structured_response` 中。Schema 可以使用 Pydantic、dataclass、TypedDict 或 JSON Schema；ToolStrategy 还支持 Union。生产中应认真设计 schema、错误处理和重试策略：让模型可恢复地修正格式错误，但不要让自动重试掩盖权限、业务规则或高风险流程错误。Structured output 的目标不是让输出“看起来像 JSON”，而是让 Agent 的最终结果成为可验证、可消费的应用契约。

## 参考资料

- LangChain Docs: [Structured output](https://docs.langchain.com/oss/python/langchain/structured-output)
- LangChain Docs: [Models - Structured output](https://docs.langchain.com/oss/python/langchain/models)
- LangChain Docs: [Agents](https://docs.langchain.com/oss/python/langchain/agents)
- LangChain Docs: [Tools](https://docs.langchain.com/oss/python/langchain/tools)
- LangChain Docs: [Messages](https://docs.langchain.com/oss/python/langchain/messages)
- LangChain Docs: [Streaming](https://docs.langchain.com/oss/python/langchain/streaming)
- LangChain Docs: [Middleware overview](https://docs.langchain.com/oss/python/langchain/middleware)
