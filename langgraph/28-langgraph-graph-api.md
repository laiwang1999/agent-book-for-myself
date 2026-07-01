# 第 28 章 Graph API：用 State、Node 和 Edge 构建可控 Agent 工作流

## 导读

这一章对应 LangGraph 官方文档中的 Graph API overview 页面。上一章已经讨论了什么时候选择 Graph API、什么时候选择 Functional API。本章进入 Graph API 本身，解释它如何把 Agent workflow 建模为图，以及图中的 state、node、edge、reducer、message、command、runtime context 等机制如何协同工作。

Graph API 的核心思想可以压缩成一句话：nodes 做工作，edges 决定下一步，state 承载整个系统当前快照。LangGraph 的优势不只是能画出图，而是把这个图运行成一个有状态、可持久化、可恢复、可并行、可中断的程序。

## 28.1 本章要解决的问题

Graph API 初看像是在写一堆 `add_node` 和 `add_edge`，但真正重要的问题是：

| 问题 | Graph API 的回答 |
| --- | --- |
| Agent 当前状态放在哪里 | 放在 graph state 中，由 schema 和 reducers 管理。 |
| 每一步逻辑如何表达 | 用 node function 表达。 |
| 下一步如何决定 | 用 edge、conditional edge、`Send` 或 `Command` 表达。 |
| 多节点如何并行 | 多个 outgoing edges 在下一 super-step 并行执行。 |
| 多个 node 同时更新 state 怎么合并 | 每个 state key 使用独立 reducer。 |
| 对话消息如何存储 | 使用 `add_messages` reducer 或 `MessagesState`。 |
| 暂停恢复后 node 会怎样 | 受影响 node 从函数开头重新执行，因此要幂等。 |
| 运行时依赖如何传入 | 使用 `context_schema` 和 `Runtime`。 |

本章会围绕这些问题建立完整心智模型。

## 28.2 Graph 的三个核心组件

LangGraph 把 Agent workflow 建模为 graph。Graph 由三个核心组件构成：

| 组件 | 作用 |
| --- | --- |
| State | 表示应用当前快照的共享数据结构。 |
| Nodes | 执行业务逻辑的函数，接收 state，返回 state update。 |
| Edges | 决定下一个要执行哪些 nodes，可以是固定转移或条件分支。 |

可以理解为：

```mermaid
flowchart LR
  S["State"] --> N["Node: 做工作"]
  N --> U["State Update"]
  U --> R["Reducer 合并到 State"]
  R --> E["Edge 决定下一步"]
  E --> N2["Next Node"]
```

Graph API 的关键不是“节点里必须是 LLM”。Node 只是函数，可以调用 LLM，可以调用工具，也可以执行普通 Python 代码。Edge 也只是函数或静态转移，用于控制执行路径。

## 28.3 Super-step：Graph 如何运行

LangGraph 的执行模型受到 Pregel 启发，以离散的 super-step 运行。

可以这样理解：

1. Graph 开始时，所有 node 都是 inactive。
2. 当 node 收到来自 incoming edge 的 message 或 state，它变成 active。
3. Active node 执行自己的函数并返回更新。
4. 更新沿 edges 发送给后续 node。
5. 同一轮被激活的 node 属于同一个 super-step，可以并行执行。
6. 没有新输入的 node 会投票 halt，变回 inactive。
7. 当所有 node 都 inactive，且没有 message in transit，graph 结束。

这个模型解释了两个重要事实：

- 多个 outgoing edges 会让多个后续 node 在下一 super-step 并行执行。
- Checkpoint 通常保存于 super-step 边界，而不是 node function 中间某一行。

理解 super-step 后，persistence、time travel、interrupt 和并行执行都更容易解释。

## 28.4 `StateGraph`：Graph API 的主要入口

Graph API 的主要类是 `StateGraph`。它以用户定义的 `State` 为参数：

```python
from typing_extensions import TypedDict
from langgraph.graph import StateGraph

class State(TypedDict):
    input: str
    result: str

builder = StateGraph(State)
```

构建 graph 的基本流程是：

1. 定义 state schema。
2. 添加 nodes。
3. 添加 edges。
4. 调用 `.compile(...)`。
5. 使用 `invoke`、`stream` 或 `stream_events` 运行。

Compile 不是可选步骤。Graph 使用前必须 compile。Compile 会做基本结构检查，例如是否存在孤立节点，也是在这里传入 runtime 参数，例如 checkpointer、cache、breakpoints 等。

## 28.5 State Schema：定义 Graph 的共享数据空间

定义 graph 时首先要定义 State。State 包含：

- Schema：有哪些 state keys。
- Reducer：每个 key 的 update 如何合并。

官方文档中，schema 通常用 `TypedDict` 定义：

```python
from typing_extensions import TypedDict

class State(TypedDict):
    user_input: str
    search_results: list[str]
    answer: str
```

也可以使用 dataclass 提供默认值，或使用 Pydantic `BaseModel` 做递归数据校验。但 Pydantic 通常性能不如 `TypedDict` 或 dataclass。`create_agent` 这类高层 factory 不支持 Pydantic state schema。

工程上，State schema 不是随便放字段的 dict。它是 graph 内部组件、checkpoint、streaming、前端 UI 和兼容性之间的合同。

## 28.6 Multiple Schemas：Input、Output 与 Private Channels

默认情况下，graph 的输入 schema、内部 schema 和输出 schema 相同。但复杂应用常常需要更多控制：

- 输入只需要 `user_input`。
- 内部节点需要 `foo`、`bar` 等中间字段。
- 输出只希望暴露 `graph_output`。

Graph API 支持：

- `input_schema`
- `output_schema`
- internal overall state
- private state channels

示意：

```python
from typing import TypedDict
from langgraph.graph import END, START, StateGraph

class InputState(TypedDict):
    user_input: str

class OutputState(TypedDict):
    graph_output: str

class OverallState(TypedDict):
    foo: str
    user_input: str
    graph_output: str

class PrivateState(TypedDict):
    bar: str

builder = StateGraph(
    OverallState,
    input_schema=InputState,
    output_schema=OutputState,
)
```

这里要理解两个细节：

1. Node 可以写入 graph state 中任意 channel，即使它的输入 schema 不包含该字段。
2. Node 可以声明额外 private channel，只要相应 schema 存在。

这让 graph 能把外部接口和内部通信分开。

## 28.7 Private Channels 不等于安全隐藏

官方文档特别提醒：private channels 不会在 streaming 中自动隐藏。

`invoke` 返回值会受 `output_schema` 限制；但使用 `stream_events(..., stream_mode="values")` 时，默认会发出完整 state channels，包括 private channels。

如果只想 stream 输出 schema 中的字段，应传入：

```python
stream = graph.stream_events(
    {"user_input": "My"},
    version="v3",
    output_keys=["graph_output"],
)
```

如果只需要每一步 node 实际产生的 updates，而不是完整累积 state，可以使用 `stream_mode="updates"`。

工程结论很明确：private channel 是 graph 内部建模概念，不是数据安全边界。涉及敏感数据时，还要做 streaming 过滤、脱敏或权限控制。

## 28.8 Reducers：State Update 如何合并

Node 返回的不是完整 state，而是 state update：

```python
return {"foo": 2}
```

这个 update 如何合并到现有 state，由对应 key 的 reducer 决定。默认 reducer 是覆盖：

```python
class State(TypedDict):
    foo: int
    bar: list[str]
```

如果当前 `bar=["hi"]`，某节点返回：

```python
{"bar": ["bye"]}
```

最终 `bar` 会变成：

```python
["bye"]
```

如果希望追加，可以用 `Annotated` 指定 reducer：

```python
from typing import Annotated
from operator import add
from typing_extensions import TypedDict

class State(TypedDict):
    foo: int
    bar: Annotated[list[str], add]
```

此时返回 `{"bar": ["bye"]}` 后，`bar` 变成：

```python
["hi", "bye"]
```

Reducer 是并行执行、消息累积和多节点写入的基础。

## 28.9 `Overwrite`：绕过 Reducer 直接覆盖

有些情况下，即使某个 key 有 reducer，也需要直接覆盖其值。LangGraph 提供 `Overwrite` 类型支持这种行为。

适用场景包括：

- 清空一个累积列表。
- 用人工修正结果替代自动生成结果。
- 在错误恢复时重置某个字段。
- 避免 reducer 的追加或合并语义。

工程上，`Overwrite` 应谨慎使用。它是在局部绕过 state 合并规则，因此最好只在语义明确的节点中使用，并在测试中覆盖。

## 28.10 Messages in State：为什么不能只用 `operator.add`

对话 Agent 经常把历史消息保存在 state 中：

```python
messages: list[AnyMessage]
```

如果不指定 reducer，每次 update 都会覆盖整个 message list。如果用 `operator.add`，新消息会追加，但手动更新已有消息时会出现问题：更新会被追加成新消息，而不是按 message ID 替换旧消息。

因此，LangGraph 提供 `add_messages` reducer。它能：

- 追加新 message。
- 根据 message ID 更新已有 message。
- 将 dict 格式反序列化为 LangChain message objects。

示例：

```python
from typing import Annotated
from typing_extensions import TypedDict
from langchain.messages import AnyMessage
from langgraph.graph.message import add_messages

class GraphState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
```

使用 `add_messages` 后，访问 message 属性时应使用点号：

```python
state["messages"][-1].content
```

因为 state update 会被反序列化为 LangChain message object。

## 28.11 `MessagesState`：对话型 Graph 的快捷 State

由于 `messages` 是最常见的 state key，LangGraph 提供了 `MessagesState`：

```python
from langgraph.graph import MessagesState

class State(MessagesState):
    documents: list[str]
```

`MessagesState` 内置：

- `messages` key。
- `list[AnyMessage]` 类型。
- `add_messages` reducer。

多数聊天 Agent 可以从 `MessagesState` 开始，再添加业务字段，例如 `documents`、`summary`、`tool_results`、`classification`。

但不要把所有内容都塞进 `messages`。结构化数据仍然应有自己的 state keys，这样更利于测试、streaming、前端展示和长期维护。

## 28.12 Nodes：Graph 中执行工作的函数

LangGraph 中的 node 是 Python 函数，可以同步或异步。它可以接收：

| 参数 | 作用 |
| --- | --- |
| `state` | 当前 graph state。 |
| `config` | `RunnableConfig`，包含 `thread_id`、tags、metadata 等。 |
| `runtime` | `Runtime`，包含 context、store、stream_writer、execution_info、heartbeat、control 等。 |

示例：

```python
from dataclasses import dataclass
from typing_extensions import TypedDict
from langgraph.graph import StateGraph
from langgraph.runtime import Runtime

class State(TypedDict):
    input: str
    results: str

@dataclass
class Context:
    user_id: str

def node_with_runtime(state: State, runtime: Runtime[Context]):
    return {"results": f"Hello, {state['input']}!"}
```

添加 node：

```python
builder.add_node("node_with_runtime", node_with_runtime)
```

如果不显式指定 node name，默认使用函数名。生产项目中建议显式命名，因为 node name 会影响 checkpoint、trace、Studio、前端 graph execution UI 和 backward compatibility。

## 28.13 Re-execution 与幂等性

当 graph 使用 checkpointer 时，LangGraph 在 super-step 边界保存 checkpoint，而不是在 node function 内部保存。

如果执行中断后恢复，例如：

- interrupt 暂停。
- retry。
- 故障后 resume。

受影响 node 会从函数开头重新执行。也就是说，pause 前的代码会再次运行。

因此，node 中的副作用必须幂等：

- 数据库写入使用 idempotency key。
- 外部资源创建使用 upsert 或 read-before-write。
- 邮件、支付、退款等高风险动作拆到独立节点并加保护。
- interrupt 前不要执行非幂等副作用。

这是 LangGraph 生产开发中最重要的规则之一。

## 28.14 在 Node 内使用 Tasks

如果一个 node 内部包含多个独立操作，不一定都要拆成多个 graph nodes。可以把内部操作标记为 `@task`。

Task 的结果在使用 checkpointer 时会被 checkpoint。恢复时，已经完成的 task 可以跳过，不必重新执行。

示意：

```python
from langgraph.func import task

@task
def _make_request(url: str):
    return requests.get(url).text[:100]

def call_api(state: State):
    futures = [_make_request(url) for url in state["urls"]]
    results = [f.result() for f in futures]
    return {"results": results}
```

适合：

- 一个 node 中的多个 API 请求。
- 不想把每个小操作都暴露为 graph node。
- 希望 node 内部部分工作可 checkpoint。

但使用 tasks 后，要注意第 19 章提到的 determinism：resume point 前的 task 调用顺序不要随意改变。

## 28.15 `START` 与 `END`

Graph API 用两个特殊节点表示入口和终点：

```python
from langgraph.graph import START, END

graph.add_edge(START, "node_a")
graph.add_edge("node_a", END)
```

`START` 表示用户输入进入 graph 后首先触发哪些 node。`END` 表示没有后续动作的终止位置。

旧式 API 中有 `set_entry_point(node)` 和 `set_finish_point(node)`，分别等价于：

```python
builder.add_edge(START, node)
builder.add_edge(node, END)
```

官方建议使用 `add_edge(START, ...)` 和 `add_edge(..., END)` 这种现代写法。

## 28.16 Node Caching：缓存昂贵节点

LangGraph 支持基于 node 输入的缓存。使用方式：

1. Compile graph 时指定 cache。
2. 给 node 指定 `CachePolicy`。

示例：

```python
from langgraph.cache.memory import InMemoryCache
from langgraph.types import CachePolicy

builder.add_node(
    "expensive_node",
    expensive_node,
    cache_policy=CachePolicy(ttl=3),
)

graph = builder.compile(cache=InMemoryCache())
```

`CachePolicy` 支持：

| 参数 | 作用 |
| --- | --- |
| `key_func` | 根据 node 输入生成 cache key，默认使用 pickle hash。 |
| `ttl` | cache 生存时间，单位秒；未指定则不自动过期。 |

缓存适合纯计算或可安全复用结果的节点。不适合有副作用、依赖实时外部状态或权限上下文的节点，除非 cache key 明确包含这些上下文。

## 28.17 Edges：静态路由与条件路由

Edges 决定 graph 如何流动。

Graph API 支持几类 edge：

| Edge 类型 | 作用 |
| --- | --- |
| Normal edge | 从一个 node 固定转移到另一个 node。 |
| Conditional edge | 执行 routing function，根据返回值选择下一个 node。 |
| Entry point | 从 `START` 到第一个 node。 |
| Conditional entry point | 从 `START` 根据条件选择第一个 node。 |

Normal edge：

```python
graph.add_edge("node_a", "node_b")
```

Conditional edge：

```python
graph.add_conditional_edges(
    "node_a",
    routing_function,
    {True: "node_b", False: "node_c"},
)
```

一个 node 可以有多个 outgoing edges。多个目标会在下一 super-step 并行执行。

## 28.18 不要混用静态 Edge 与动态路由

官方文档特别提醒：对同一个 node，应选择一种路由机制。

不要同时：

- 给 node 定义 static `add_edge`。
- 又让 node 返回 `Command(goto=...)`。
- 或给同一 node 使用 conditional edges。

否则两条路径都可能执行，导致行为难以推理。

推荐规则：

| 需求 | 选择 |
| --- | --- |
| 固定下一步 | `add_edge` |
| 只根据 state 选择下一步 | `add_conditional_edges` |
| 需要同时 update state 并决定下一步 | `Command(update=..., goto=...)` |

每个 node 的路由方式保持单一，graph 才容易维护。

## 28.19 `Send`：动态 Map-Reduce 路由

有些场景中，下游边的数量事先不知道。例如某个 node 生成了一组 subjects，然后希望对每个 subject 运行同一个节点。

LangGraph 使用 `Send` 支持这种 map-reduce 模式：

```python
from langgraph.types import Send

def continue_to_jokes(state: OverallState):
    return [
        Send("generate_joke", {"subject": s})
        for s in state["subjects"]
    ]

graph.add_conditional_edges("node_a", continue_to_jokes)
```

`Send` 接收两个参数：

| 参数 | 含义 |
| --- | --- |
| node name | 要发送到哪个 node。 |
| state | 给该 node 的独立 state。 |

这适合动态 fan-out：每个 item 拥有自己的 state 副本，下游节点并行处理，再在后续汇合。

## 28.20 `Command`：同时更新 State 与控制流

`Command` 是 Graph API 中控制执行的通用原语。它有四个关键参数：

| 参数 | 作用 |
| --- | --- |
| `update` | 应用 state update。 |
| `goto` | 跳转到指定 node。 |
| `graph` | 从 subgraph 跳转到 parent graph。 |
| `resume` | 为 interrupt 恢复提供值。 |

`Command` 有三种使用位置：

| 位置 | 用法 |
| --- | --- |
| Node 返回值 | 用 `update`、`goto`、`graph` 合并 state 更新和路由。 |
| `invoke` / `stream` 输入 | 用 `resume` 恢复 interrupt。 |
| Tool 返回值 | 从 tool 内更新 graph state 并控制流。 |

从 node 返回：

```python
from typing import Literal
from langgraph.types import Command

def my_node(state: State) -> Command[Literal["my_other_node"]]:
    return Command(
        update={"foo": "bar"},
        goto="my_other_node",
    )
```

返回 `Command` 时，要写明 `Command[Literal["node_name"]]`，这对 graph rendering 很重要。

## 28.21 `Command(resume=...)` 只能用于恢复 Interrupt

官方文档明确说明：`Command(resume=...)` 是唯一适合作为 `invoke()` / `stream()` 输入的 `Command` 模式。

不要用 `Command(update=...)` 作为多轮对话输入：

```python
# 错误：会从最新 checkpoint 恢复，可能看起来卡住
graph.invoke(Command(update={
    "messages": [{"role": "user", "content": "follow up"}]
}), config)

# 正确：普通 follow-up 应传 plain dict，从 __start__ 开始
graph.invoke({
    "messages": [{"role": "user", "content": "follow up"}]
}, config)
```

只有当 graph 因 `interrupt()` 暂停时，才用：

```python
from langgraph.types import Command

graph.stream_events(Command(resume="yes"), config, version="v3")
```

这和第 14 章 Interrupts 中的规则一致。

## 28.22 `Command` 与 Subgraph Handoff

在 subgraph 内，可以通过：

```python
Command(graph=Command.PARENT, goto="other_subgraph")
```

跳转到父 graph 中的某个 node。

这在 multi-agent handoff 中很有用。例如某个子 Agent 完成任务后，把控制权交给父图中的另一个专家 Agent。

要注意：如果从 subgraph node 向 parent graph node 更新 shared key，父图 state 中该 key 必须定义 reducer。否则跨图更新的合并语义不清楚。

## 28.23 Graph Migrations：Graph 结构如何演进

Graph API 支持在使用 checkpointer 时迁移 graph 定义，但有边界：

| 变更 | 兼容性 |
| --- | --- |
| 已完成线程 | 可以改变整个 topology，包括添加、删除、重命名 nodes / edges。 |
| interrupted 线程 | 支持大多数 topology 变更，但不要重命名或删除可能要进入的 node。 |
| 新增 / 删除 state key | 支持前后兼容。 |
| 重命名 state key | 旧线程会丢失该 key 的保存状态。 |
| 不兼容类型变更 | 可能让旧 state 出问题。 |

这和第 19 章 Backward Compatibility 的生产升级策略是一致的。Graph API 的结构可以演进，但 node name 和 state schema 是持久化合同的一部分。

## 28.24 Runtime Context：把依赖传给 Node，但不放进 State

有些信息 node 需要使用，但不应进入 graph state，例如：

- 模型 provider。
- 当前用户身份。
- 数据库连接。
- feature flag。
- 外部服务 client。

可以定义 `context_schema`：

```python
from dataclasses import dataclass

@dataclass
class ContextSchema:
    llm_provider: str = "openai"

graph = StateGraph(State, context_schema=ContextSchema)
```

调用时传入 context：

```python
graph.invoke(inputs, context={"llm_provider": "anthropic"})
```

Node 中读取：

```python
from langgraph.runtime import Runtime

def node_a(state: State, runtime: Runtime[ContextSchema]):
    llm = get_llm(runtime.context.llm_provider)
```

State 是可持久化业务状态；context 是运行时依赖和调用上下文。不要把数据库连接、client 对象这类不可序列化依赖塞进 state。

## 28.25 Recursion Limit：限制 Super-step 数量

Recursion limit 设置单次 graph execution 可以执行的最大 super-step 数量。超过后，LangGraph 会抛出 `GraphRecursionError`。

从 LangGraph 1.0.6 开始，默认 recursion limit 是 1000 steps。可以在运行时配置：

```python
graph.invoke(
    inputs,
    config={"recursion_limit": 5},
    context={"llm": "anthropic"},
)
```

注意：`recursion_limit` 是 standalone config key，不应放进 `configurable`。

可以在 node 中读取当前 step：

```python
def my_node(state: dict, config: RunnableConfig) -> dict:
    current_step = config["metadata"]["langgraph_step"]
    return state
```

这有助于在 graph 内部主动降级，而不是等错误抛出。

## 28.26 `RemainingSteps`：主动处理复杂度上限

LangGraph 提供 `RemainingSteps` managed value，用于在 state 中跟踪距离 recursion limit 还剩多少 steps。

示意：

```python
from langgraph.managed import RemainingSteps

class State(TypedDict):
    messages: list
    remaining_steps: RemainingSteps

def reasoning_node(state: State) -> dict:
    if state["remaining_steps"] <= 2:
        return {"messages": ["Approaching limit, wrapping up..."]}
    return {"messages": ["thinking..."]}
```

主动处理比被动捕获 `GraphRecursionError` 更适合用户体验：

| 方式 | 特点 |
| --- | --- |
| Proactive | 在 graph 内提前检测，走 fallback 或结束，能保存中间 state。 |
| Reactive | 超过 limit 后在外部 catch error，graph 已经终止。 |

对复杂 Agent，建议优先设计 proactive handling，让系统在接近上限时给出 best-effort 结果。

## 28.27 Runtime Metadata：观察当前执行上下文

Node 中的 `config["metadata"]` 还包含一些 LangGraph metadata：

```python
metadata = config["metadata"]
metadata["langgraph_step"]
metadata["langgraph_node"]
metadata["langgraph_triggers"]
metadata["langgraph_path"]
metadata["langgraph_checkpoint_ns"]
```

这些信息适合：

- 调试当前执行步数。
- 打日志。
- 分析触发来源。
- 区分 subgraph path。
- 排查 checkpoint namespace。

生产代码中不要把这些 metadata 当作业务状态。它们是运行时观察信息，不是长期业务数据。

## 28.28 Visualization、Tracing 与学习路径

Graph API 天然适合可视化。随着 graph 变复杂，建议使用内置可视化能力和 LangSmith tracing：

- Graph visualization 用于理解 topology。
- Studio 用于交互式调试。
- LangSmith traces 用于生产观察。
- Frontend Graph execution UI 用于把运行过程展示给用户。

Graph API 的学习路径可以这样安排：

1. 先掌握 State、Node、Edge。
2. 再理解 reducers 和 messages。
3. 再学习 conditional edges、Send、Command。
4. 然后引入 checkpointer、interrupt、time travel。
5. 最后处理 migrations、runtime context、recursion limit 和 observability。

不要一开始就追求所有高级能力。Graph API 的核心仍然是清楚地表达 workflow。

## 本章小结

Graph API 用 `StateGraph` 把 Agent workflow 建模为 state、nodes 和 edges。State 是共享快照，node 是执行逻辑的函数，edge 决定下一步。Graph 以 super-step 运行，多个目标节点可以并行执行；node 返回 state update，update 由每个 key 的 reducer 合并。对于对话消息，应优先使用 `add_messages` 或 `MessagesState`，避免简单追加或覆盖带来的问题。

工程上要牢记几个边界：private channels 不会自动从 streaming 中隐藏；使用 checkpointer 后，恢复会让受影响 node 从函数开头重新执行，所以副作用必须幂等；同一个 node 不要混用 static edges、conditional edges 和 `Command(goto=...)`；`Command(resume=...)` 只用于恢复 interrupt；runtime context 适合传依赖，不应塞进 state。掌握这些边界后，Graph API 才能成为可靠的生产工作流建模工具。

## 参考资料

- LangChain Docs: [Graph API overview](https://docs.langchain.com/oss/python/langgraph/graph-api)
- LangChain Docs: [Choosing between Graph and Functional APIs](https://docs.langchain.com/oss/python/langgraph/choosing-apis)
- LangChain Docs: [Use the graph API](https://docs.langchain.com/oss/python/langgraph/use-graph-api)
- LangChain Docs: [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- LangChain Docs: [Backward compatibility](https://docs.langchain.com/oss/python/langgraph/backward-compatibility)
- LangChain Docs: [Streaming](https://docs.langchain.com/oss/python/langgraph/streaming)
