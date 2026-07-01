# 第 15 章 Custom Middleware：在 Agent 执行流中编写自己的控制逻辑

## 导读

这一章对应 LangChain 官方文档中的 Custom middleware 页面。前两章已经建立了两个前提：Middleware 是插入 Agent Loop 内部的控制层；常见需求可以优先使用 Prebuilt Middleware。本章进一步回答：当内置 Middleware 不够时，如何写自己的 Middleware？

Custom Middleware 的关键不是语法，而是位置感。你写的逻辑到底应该在 Agent 开始前运行，还是每次模型调用前运行？是应该顺序执行，还是包住模型调用、工具调用并决定是否 retry、fallback、short-circuit？它是否需要更新 Agent state？多个 Middleware 同时存在时，谁先运行、谁后运行、谁覆盖谁？

如果把前一章看作能力目录，本章就是机制手册。读者应重点掌握 hook 类型、state 更新、类式与装饰器式写法、执行顺序、Agent jumps，以及几种典型自定义场景。

## 15.1 本章要解决的问题

写 Custom Middleware 通常出现在以下几类需求中：

- 业务系统需要把用户身份、租户、权限、配置动态注入 prompt 或工具列表。
- 需要记录审计日志、模型调用次数、token 消耗、工具调用行为。
- 需要对模型调用或工具调用做 retry、fallback、缓存、限流。
- 需要在模型返回后检测内容，并在命中特定规则时提前结束。
- 需要扩展 Agent state，让多个 hook 共享中间数据。
- 需要把 streaming 事件映射到自定义通道，供前端或观测系统消费。

这些需求有一个共同点：它们不是某个业务工具本身的能力，而是横跨 Agent 执行过程的控制逻辑。因此，它们更适合放在 Middleware 中，而不是塞进 system prompt、工具函数或应用层 wrapper。

## 15.2 两类 Hook：Node-style 与 Wrap-style

Custom Middleware 提供两种 hook 风格：Node-style hooks 和 Wrap-style hooks。

Node-style hooks 在固定执行点顺序运行，适合日志、校验、状态更新和简单分支。官方列出的节点式 hook 包括：

| Hook | 运行时机 | 典型用途 |
| --- | --- | --- |
| `before_agent` | 每次 Agent invocation 开始前运行一次 | 初始化状态、记录入口、校验请求 |
| `before_model` | 每次模型调用前运行 | 检查上下文、动态 prompt、限制调用 |
| `after_model` | 每次模型返回后运行 | 记录模型输出、检测违规内容、统计调用 |
| `after_agent` | Agent 完成后运行一次 | 收尾、审计、清理、汇总 |

Wrap-style hooks 则包住每次模型调用或工具调用，适合控制执行本身：

| Hook | 包住什么 | 典型用途 |
| --- | --- | --- |
| `wrap_model_call` | 每次模型调用 | retry、fallback、缓存、动态模型选择、动态工具选择 |
| `wrap_tool_call` | 每次工具调用 | 工具监控、工具 retry、权限检查、结果转换 |

这一区分非常重要。Node-style 更像“在某个节点前后插入步骤”；Wrap-style 更像“接管一次调用的执行权”。Wrap-style hook 可以选择不调用 handler、调用一次 handler，或者多次调用 handler，因此它适合实现 retry、fallback、缓存和短路。

## 15.3 最小例子：消息数量限制与模型响应日志

下面是一个典型 Node-style Middleware：在模型调用前检查消息数量，超过限制就提前结束；在模型返回后打印最后一条消息。

```python
from typing import Any

from langchain.agents.middleware import AgentState, after_model, before_model
from langchain.messages import AIMessage
from langgraph.runtime import Runtime


@before_model(can_jump_to=["end"])
def check_message_limit(
    state: AgentState,
    runtime: Runtime,
) -> dict[str, Any] | None:
    if len(state["messages"]) >= 50:
        return {
            "messages": [AIMessage("Conversation limit reached.")],
            "jump_to": "end",
        }
    return None


@after_model
def log_response(
    state: AgentState,
    runtime: Runtime,
) -> dict[str, Any] | None:
    print(f"Model returned: {state['messages'][-1].content}")
    return None
```

这里有三个值得注意的点。

首先，Node-style hook 通过返回 `dict` 更新 Agent state。返回 `None` 表示不更新状态。其次，`can_jump_to=["end"]` 声明这个 hook 允许跳转到结束节点。最后，`messages` 字段不是被简单替换，而是按 LangGraph state reducer 的规则合并。

同样逻辑也可以写成类：

```python
from typing import Any

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain.messages import AIMessage
from langgraph.runtime import Runtime


class MessageLimitMiddleware(AgentMiddleware):
    def __init__(self, max_messages: int = 50):
        super().__init__()
        self.max_messages = max_messages

    @hook_config(can_jump_to=["end"])
    def before_model(
        self,
        state: AgentState,
        runtime: Runtime,
    ) -> dict[str, Any] | None:
        if len(state["messages"]) >= self.max_messages:
            return {
                "messages": [AIMessage("Conversation limit reached.")],
                "jump_to": "end",
            }
        return None
```

类式写法更适合配置化和复用，例如把 `max_messages` 作为构造参数。

## 15.4 Wrap-style：接管一次模型调用

Wrap-style hook 的核心参数是 `handler`。你可以把它理解为“继续执行原始调用”的函数。调用 `handler(request)` 表示把请求交给下一层 Middleware 或最终模型；不调用它就意味着短路；多次调用它就可以实现 retry。

```python
from collections.abc import Callable

from langchain.agents.middleware import ModelRequest, ModelResponse, wrap_model_call


@wrap_model_call
def retry_model(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    for attempt in range(3):
        try:
            return handler(request)
        except Exception:
            if attempt == 2:
                raise
    raise RuntimeError("unreachable")
```

这个例子说明了 Wrap-style 的权力边界：它能决定是否继续、何时继续、继续几次、用什么 request 继续。也正因为如此，Wrap-style 必须谨慎处理副作用。如果你在 `wrap_tool_call` 中对一个非幂等工具做 retry，例如发送邮件或创建订单，就可能造成重复执行。

在工程上可以采用以下判断：

| 需求 | 更适合的 hook |
| --- | --- |
| 记录“将要调用模型” | `before_model` |
| 记录“模型已经返回” | `after_model` |
| 修改模型请求 | `wrap_model_call` |
| 模型失败后 retry | `wrap_model_call` |
| 工具执行前后统一监控 | `wrap_tool_call` |
| 工具结果写回 Agent state | `wrap_tool_call` 返回 `Command` |

## 15.5 Decorator-based 与 Class-based 的选择

Custom Middleware 有两种创建方式：装饰器式和类式。

装饰器式适合单个 hook、快速原型、无需复杂配置的场景：

```python
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import AgentState, before_model
from langgraph.runtime import Runtime


@before_model
def log_before_model(
    state: AgentState,
    runtime: Runtime,
) -> dict[str, Any] | None:
    print(f"About to call model with {len(state['messages'])} messages")
    return None


agent = create_agent(
    model="gpt-5.5",
    tools=[...],
    middleware=[log_before_model],
)
```

类式适合多个 hook、复杂配置、需要 sync/async 双实现、需要跨项目复用的场景：

```python
from typing import Any

from langchain.agents.middleware import AgentMiddleware, AgentState
from langgraph.runtime import Runtime


class LoggingMiddleware(AgentMiddleware):
    def before_model(
        self,
        state: AgentState,
        runtime: Runtime,
    ) -> dict[str, Any] | None:
        print(f"About to call model with {len(state['messages'])} messages")
        return None

    def after_model(
        self,
        state: AgentState,
        runtime: Runtime,
    ) -> dict[str, Any] | None:
        print(f"Model returned: {state['messages'][-1].content}")
        return None
```

类式 Middleware 还可以声明三个类属性：

| 类属性 | 作用 |
| --- | --- |
| `state_schema` | 扩展 Agent state，添加自定义字段 |
| `tools` | 给 Middleware 随附工具，例如 todo middleware 提供 `write_todos` |
| `transformers` | 注册自定义 stream transformer factory |

因此，简单 hook 用 decorator，复杂组件用 class。不要为了形式统一而把所有东西都做成类，也不要把一个复杂的控制层拆成多个难以协作的 decorator。

## 15.6 自定义 State Schema：让 Middleware 拥有记忆

如果 Middleware 需要跨 hook 共享数据，就需要扩展 Agent state。例如，你想记录模型调用次数，并在超过限制时结束执行。

```python
from typing import Any

from langchain.agents.middleware import AgentState, after_model, before_model
from langgraph.runtime import Runtime
from typing_extensions import NotRequired


class CustomState(AgentState):
    model_call_count: NotRequired[int]
    user_id: NotRequired[str]


@before_model(state_schema=CustomState, can_jump_to=["end"])
def check_call_limit(
    state: CustomState,
    runtime: Runtime,
) -> dict[str, Any] | None:
    count = state.get("model_call_count", 0)
    if count > 10:
        return {"jump_to": "end"}
    return None


@after_model(state_schema=CustomState)
def increment_counter(
    state: CustomState,
    runtime: Runtime,
) -> dict[str, Any] | None:
    return {"model_call_count": state.get("model_call_count", 0) + 1}
```

这里的 `model_call_count` 和 `user_id` 不是普通局部变量，而是 Agent state 的一部分。它们可以在不同 hook 之间传递，也可以在 invocation 输入中传入。

类式写法会把 `state_schema` 放在类属性上：

```python
from typing import Any

from langchain.agents.middleware import AgentMiddleware, AgentState
from typing_extensions import NotRequired


class CustomState(AgentState):
    model_call_count: NotRequired[int]
    user_id: NotRequired[str]


class CallCounterMiddleware(AgentMiddleware[CustomState]):
    state_schema = CustomState

    def before_model(self, state: CustomState, runtime) -> dict[str, Any] | None:
        if state.get("model_call_count", 0) > 10:
            return {"jump_to": "end"}
        return None

    def after_model(self, state: CustomState, runtime) -> dict[str, Any] | None:
        return {"model_call_count": state.get("model_call_count", 0) + 1}
```

自定义 state 的设计要克制。适合放入 state 的，是与执行流程有关、需要被多个 hook 读写、可能影响后续决策的数据。一次性临时变量不应放入 state；敏感信息如果必须放入 state，也要考虑持久化、日志和 streaming 暴露风险。

## 15.7 State 更新：Node Hook 与 Wrap Hook 的差异

Node-style hooks 更新 state 的方式直接：返回一个 `dict`，由 graph reducer 合并到 state 中。

Wrap-style hooks 的更新更复杂，因为它们包住的是一次模型调用或工具调用。模型调用场景中，需要返回 `ExtendedModelResponse`，其中包含原始 `ModelResponse` 和一个 `Command`；工具调用场景中，可以直接返回 `Command`。

```python
from collections.abc import Callable

from langchain.agents.middleware import (
    AgentState,
    ExtendedModelResponse,
    ModelRequest,
    ModelResponse,
    wrap_model_call,
)
from langgraph.types import Command
from typing_extensions import NotRequired


class UsageTrackingState(AgentState):
    last_model_call_tokens: NotRequired[int]


@wrap_model_call(state_schema=UsageTrackingState)
def track_usage(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ExtendedModelResponse:
    response = handler(request)
    return ExtendedModelResponse(
        model_response=response,
        command=Command(update={"last_model_call_tokens": 150}),
    )
```

这里的关键是 `Command` 会经过 graph reducer，因此 `messages` 这类字段仍然按追加规则更新，而不是被粗暴替换。

当多个 Middleware 都返回 `ExtendedModelResponse` 时，官方文档给出三个组合规则：

| 规则 | 含义 |
| --- | --- |
| Commands 通过 reducer 应用 | 每个 `Command` 都是一次独立 state 更新 |
| 外层冲突优先 | 非 reducer 字段发生冲突时，外层 Middleware 的值获胜 |
| retry-safe | 如果外层 retry 多次调用 handler，早期失败调用产生的 command 会被丢弃 |

这解释了为什么 Middleware 顺序会影响行为。尤其是多个 Middleware 写同一个非 reducer 字段时，外层顺序决定最终结果。

## 15.8 Custom Stream Transformers：把事件投射到自定义通道

Custom stream transformers 是更高级的扩展点。官方文档说明，Middleware 注册的 transformers 需要 `langchain>=1.3.2`。它们用于把 live agent stream 中的事件投射到 typed extension channels，例如工具活动计数、旁路产物、局部输出、wire-level redaction。

类式 Middleware 可以通过 `transformers` 类属性注册 transformer factories：

```python
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware


class ToolActivityMiddleware(AgentMiddleware):
    transformers = (ToolActivityTransformer,)


agent = create_agent(
    model="gpt-5-nano",
    tools=[...],
    middleware=[ToolActivityMiddleware()],
)
```

每个 factory 会接收一个 scope tuple。根图的 scope 是空 tuple；subgraph 会有非空 scope。factory 应返回新的 transformer 实例，以保证不同 subgraph 的 streaming 状态互相隔离。

这类能力适合前端和观测系统，而不是普通业务逻辑。比如，前端希望展示“当前工具正在执行”“已发现 12 个文件”“已生成第 3 个 artifact”，但这些信息不一定应该进入最终 messages。此时，stream transformer 比把所有信息塞进 Agent 回复更合适。

## 15.9 执行顺序：为什么 Middleware 列表不是装饰品

当多个 Middleware 同时存在时，执行顺序必须被明确理解。假设创建 Agent 时传入：

```python
agent = create_agent(
    model="gpt-5.5",
    tools=[...],
    middleware=[middleware1, middleware2, middleware3],
)
```

执行规则如下：

| 阶段 | 顺序 |
| --- | --- |
| `before_*` hooks | 从前到后：`middleware1`、`middleware2`、`middleware3` |
| `wrap_*` hooks | 嵌套执行：`middleware1` 包住 `middleware2`，`middleware2` 包住 `middleware3` |
| `after_*` hooks | 从后到前：`middleware3`、`middleware2`、`middleware1` |

可以用这张图理解：

```mermaid
flowchart LR
    A["middleware1.wrap_model_call"] --> B["middleware2.wrap_model_call"]
    B --> C["middleware3.wrap_model_call"]
    C --> D["model call"]
    D --> E["middleware3 returns"]
    E --> F["middleware2 returns"]
    F --> G["middleware1 returns"]
```

这意味着列表中越靠前的 Middleware 越像外层控制器。它可以在更早阶段检查请求，也可以包住更内层的 retry、fallback、工具选择逻辑。关键 Middleware 通常应放在列表前面，例如审计、权限、成本边界；局部转换或业务增强可以放在后面。

## 15.10 Agent Jumps：从 Middleware 改变执行路径

Middleware 可以通过返回 `jump_to` 改变 Agent 执行路径。官方列出的目标包括：

| `jump_to` | 含义 |
| --- | --- |
| `"end"` | 跳到 Agent 结束位置，或进入第一个 `after_agent` hook |
| `"tools"` | 跳到 tools node |
| `"model"` | 跳到 model node，或进入第一个 `before_model` hook |

例如，在模型返回后检测到阻断内容，就可以直接结束：

```python
from typing import Any

from langchain.agents.middleware import AgentState, after_model, hook_config
from langchain.messages import AIMessage
from langgraph.runtime import Runtime


@after_model
@hook_config(can_jump_to=["end"])
def check_for_blocked(
    state: AgentState,
    runtime: Runtime,
) -> dict[str, Any] | None:
    last_message = state["messages"][-1]
    if "BLOCKED" in last_message.content:
        return {
            "messages": [AIMessage("I cannot respond to that request.")],
            "jump_to": "end",
        }
    return None
```

Jump 是强控制能力，适合明确的状态机分支，例如提前结束、强制回到模型、直接进入工具阶段。不要把它用于模糊业务偏好，否则调试时会很难判断 Agent 为什么没有按普通 loop 运行。

## 15.11 五个典型自定义场景

官方页面给出了几个例子。这里按工程用途重新整理。

第一，动态 prompt。通过 `wrap_model_call` 修改 `ModelRequest.system_message`，可以在每次模型调用前注入用户上下文、租户规则、实验配置或外部检索结果。需要注意，`system_message` 始终是 `SystemMessage` 对象，即使创建 Agent 时传入的是字符串；修改时应使用 `content_blocks`，追加新块以保留原有结构。

```python
from collections.abc import Callable

from langchain.agents.middleware import ModelRequest, ModelResponse, wrap_model_call
from langchain.messages import SystemMessage


@wrap_model_call
def add_context(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    new_content = list(request.system_message.content_blocks) + [
        {"type": "text", "text": "Additional context."},
    ]
    return handler(
        request.override(
            system_message=SystemMessage(content=new_content),
        )
    )
```

第二，动态模型选择。根据消息数量、用户等级、任务复杂度或成本预算，Middleware 可以在运行时切换模型。

```python
from collections.abc import Callable

from langchain.agents.middleware import ModelRequest, ModelResponse, wrap_model_call
from langchain.chat_models import init_chat_model


complex_model = init_chat_model("claude-sonnet-4-6")
simple_model = init_chat_model("claude-haiku-4-5-20251001")


@wrap_model_call
def dynamic_model(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    model = complex_model if len(request.messages) > 10 else simple_model
    return handler(request.override(model=model))
```

第三，动态工具选择。当工具很多时，不一定要把所有工具都暴露给模型。可以在 `wrap_model_call` 中根据 state、runtime、用户权限或当前任务筛选工具。

```python
from collections.abc import Callable

from langchain.agents.middleware import ModelRequest, ModelResponse, wrap_model_call


@wrap_model_call
def select_tools(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    relevant_tools = select_relevant_tools(request.state, request.runtime)
    return handler(request.override(tools=relevant_tools))
```

这里要区分两件事：所有可用工具仍需要预先注册；Middleware 做的是运行时过滤。动态发现 MCP 工具属于另一类能力，不应混淆。

第四，工具调用监控。`wrap_tool_call` 可以记录工具名称、参数、成功或失败。它适合审计、排障和指标采集。

```python
from collections.abc import Callable

from langchain.agents.middleware import wrap_tool_call
from langchain.messages import ToolMessage
from langchain.tools.tool_node import ToolCallRequest
from langgraph.types import Command


@wrap_tool_call
def monitor_tool(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    print(f"Executing tool: {request.tool_call['name']}")
    try:
        result = handler(request)
        print("Tool completed successfully")
        return result
    except Exception:
        print("Tool failed")
        raise
```

第五，Prompt caching。以 Anthropic 为例，可以通过结构化 content blocks 和 cache control 指令缓存大型 system prompt。它说明了一个重要模式：provider-specific 优化也可以写成 Middleware，但要明确它会降低 provider 可迁移性。

## 15.12 最佳实践：先判断是否真的需要自定义

官方文档给出的最佳实践可以归纳为七条工程原则。

| 原则 | 解释 |
| --- | --- |
| 保持单一职责 | 一个 Middleware 做一件清楚的事 |
| 优雅处理错误 | Middleware 自身不应轻易拖垮 Agent |
| 选择正确 hook | Node-style 做顺序逻辑，Wrap-style 做控制流 |
| 文档化自定义 state | 后续维护者必须知道字段含义和生命周期 |
| 独立单元测试 | 先测 Middleware，再集成进 Agent |
| 重视执行顺序 | 关键控制层应放在前面 |
| 能用内置就用内置 | 不要重复造 Prebuilt Middleware 已经覆盖的能力 |

除此之外，还应补充三点。

首先，所有影响安全、权限、成本的 Middleware 都应该可观测。至少要能回答：它是否运行了、为什么拦截、为什么跳转、为什么替换了模型或工具。

其次，Wrap-style retry 必须考虑幂等性。模型调用 retry 通常比工具 retry 更安全；工具 retry 要看工具是否会产生副作用。

最后，Middleware 不应成为隐藏业务流程的地方。它适合横切控制，不适合承载核心业务状态机。如果逻辑已经像一个完整 workflow，就应考虑 LangGraph StateGraph，而不是继续堆 Middleware。

## 15.13 与前面章节的关系

Custom Middleware 与前面章节不是孤立关系：

| 前面章节 | 与 Custom Middleware 的关系 |
| --- | --- |
| Agents | Middleware 插入 Agent Loop，改变模型与工具调用过程 |
| Messages | Hook 通过 state 读写 messages，受 reducer 规则影响 |
| Tools | `wrap_tool_call` 包住工具执行，动态工具选择改变可见工具集 |
| Short-term memory | 自定义 state、checkpointer、thread 级状态会影响记忆边界 |
| Event streaming / Streaming | Transformer 能把内部事件投射到自定义 streaming 通道 |
| Structured Output | 动态模型、prompt 修改和 retry 都可能影响结构化输出稳定性 |
| Prebuilt Middleware | 自定义前应先确认是否已有内置实现 |
| LangGraph | Agent state、Command、reducers、jump 都来自图执行模型 |

换句话说，Custom Middleware 是 LangChain Agent 的高级扩展点。它要求开发者不仅理解 LangChain API，还要理解 LangGraph 的状态更新和执行顺序。

## 本章小结

Custom Middleware 让开发者可以在 Agent 执行流中插入自己的控制逻辑。Node-style hooks 适合固定执行点上的日志、校验、状态更新；Wrap-style hooks 适合接管模型或工具调用，实现 retry、fallback、缓存、动态模型选择和动态工具选择。

本章最重要的工程结论是：Middleware 的威力来自它位于 Agent Loop 内部，但风险也来自这里。写自定义 Middleware 时，要明确 hook 类型、state 更新方式、执行顺序、jump 目标和副作用边界。能用 Prebuilt Middleware 时优先用内置；确实需要自定义时，保持职责单一、可测试、可观测。

## 参考资料

- LangChain Docs: Custom middleware, https://docs.langchain.com/oss/python/langchain/middleware/custom
- LangChain Docs: Middleware overview, https://docs.langchain.com/oss/python/langchain/middleware/overview
- LangChain Docs: Prebuilt middleware, https://docs.langchain.com/oss/python/langchain/middleware/built-in
- LangChain Docs: Agents, https://docs.langchain.com/oss/python/langchain/agents
- LangChain Docs: Tools, https://docs.langchain.com/oss/python/langchain/tools
- LangChain Docs: Streaming, https://docs.langchain.com/oss/python/langchain/streaming
- LangChain Docs: Event streaming, https://docs.langchain.com/oss/python/langchain/event-streaming
- LangGraph Docs: Graph API, https://docs.langchain.com/oss/python/langgraph/graph-api
