# 第 29 章 Use the Graph API：从 State 到控制流的实用建图手册

## 导读

这一章对应 LangGraph 官方文档中的 Use the graph API 页面。上一章解释了 Graph API 的核心模型：State、Node、Edge、Reducer、Command、Runtime Context 等。本章更像一份操作手册，展示如何把这些概念组合成真实 graph：如何定义 state、如何处理 message、如何设置 input/output schema、如何做并行、分支、循环、retry、cache、async，以及如何用 `Command` 把 state update 和控制流合并。

如果第 28 章回答“Graph API 是什么”，本章回答“Graph API 怎么用”。读者可以把本章当作常见建图模式的目录：线性流程、条件分支、并行 fan-out/fan-in、map-reduce、loop、runtime 配置、retry、可视化。

## 29.1 本章要解决的问题

Graph API 的实际使用会遇到一组非常具体的问题：

| 问题 | 本章对应模式 |
| --- | --- |
| 如何定义和更新 state | `TypedDict` / reducer / `MessagesState` |
| 如何只暴露部分输入输出 | `input_schema` / `output_schema` |
| 如何在节点间传递内部数据 | private state schema |
| 如何传运行时配置 | `context_schema` + `Runtime` |
| 外部 API 调用失败如何重试 | node-level `RetryPolicy` |
| 昂贵节点如何缓存 | node-level `CachePolicy` + graph cache |
| 如何表达顺序流程 | `add_node` + `add_edge` 或 `add_sequence` |
| 如何表达并行与汇合 | fan-out / fan-in + reducer |
| 如何表达动态分支 | `add_conditional_edges` |
| 如何表达 map-reduce | `Send` API |
| 如何表达循环 | conditional edge route to `END` |
| 如何同时更新 state 并跳转 | `Command(update=..., goto=...)` |

这些模式覆盖了大多数 Graph API 应用的骨架。

## 29.2 安装与调试基础

官方页面首先给出安装方式：

```bash
pip install -U langgraph
```

文档也建议配置 LangSmith 进行调试、测试和监控。原因很简单：Graph API 运行时有多个节点、状态更新、条件分支和可能的并行路径，只看最终输出很难定位问题。LangSmith trace 能帮助你看到每个 run、node、tool 和 LLM call 的输入输出。

本章示例默认读者已经熟悉：

- Python 类型提示。
- `TypedDict`。
- LangChain message objects。
- 基本 `StateGraph` 用法。

## 29.3 最小 State：用 Schema 定义 Graph 的数据形状

State 可以用 `TypedDict`、Pydantic model 或 dataclass 表达。官方示例从 `TypedDict` 开始：

```python
from langchain.messages import AnyMessage
from typing_extensions import TypedDict

class State(TypedDict):
    messages: list[AnyMessage]
    extra_field: int
```

这个 state 表示 graph 内部有两个字段：

| 字段 | 作用 |
| --- | --- |
| `messages` | 保存对话消息。 |
| `extra_field` | 保存额外业务状态。 |

默认情况下，graph 的输入 schema 和输出 schema 都由这个 state 决定。调用 graph 时，输入是 state update；执行完成后，返回完整 state。

## 29.4 Node 应返回 State Update，而不是原地修改 State

Node 是普通 Python 函数，第一个参数总是 state。官方示例：

```python
from langchain.messages import AIMessage

def node(state: State):
    messages = state["messages"]
    new_message = AIMessage("Hello!")
    return {
        "messages": messages + [new_message],
        "extra_field": 10,
    }
```

关键规则是：node 应返回 state update，而不是原地修改 `state`。

这使得 LangGraph 可以：

- 根据 reducer 合并 update。
- 在 super-step 边界 checkpoint。
- 处理并行节点的更新。
- 在 streaming 中发出 updates。

把 state 当作输入快照，把返回值当作“本节点贡献的更新”，这是 Graph API 的基本姿势。

## 29.5 构建最小 Graph

一个单节点 graph 可以这样构建：

```python
from langgraph.graph import StateGraph

builder = StateGraph(State)
builder.add_node(node)
builder.set_entry_point("node")
graph = builder.compile()
```

更现代的写法是使用 `START`：

```python
from langgraph.graph import START

graph = (
    StateGraph(State)
    .add_node(node)
    .add_edge(START, "node")
    .compile()
)
```

调用：

```python
from langchain.messages import HumanMessage

result = graph.invoke({"messages": [HumanMessage("Hi")]})
```

注意两点：

- 调用时可以只提供一个 state key 的 update。
- 返回值默认是完整 state。

## 29.6 Reducer：让 Node 只返回增量

如果 state key 没有 reducer，更新会覆盖旧值。对于 `messages` 这种累积字段，通常希望追加。

可以用 `Annotated` 给字段指定 reducer：

```python
from typing_extensions import Annotated

def add(left, right):
    return left + right

class State(TypedDict):
    messages: Annotated[list[AnyMessage], add]
    extra_field: int
```

这样 node 就不需要手动读取旧消息再拼接：

```python
def node(state: State):
    new_message = AIMessage("Hello!")
    return {"messages": [new_message], "extra_field": 10}
```

Reducer 的价值在于把“如何合并状态”从 node 逻辑中移走。Node 只说明自己产生了什么更新，合并规则由 state schema 管理。

## 29.7 MessagesState：对话场景的默认选择

普通 list reducer 对 messages 还不够，因为真实对话中可能需要：

- 按 message ID 更新已有消息。
- 接受 dict 简写，例如 OpenAI-style message。
- 自动反序列化成 LangChain message objects。

LangGraph 提供 `add_messages` reducer：

```python
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    extra_field: int
```

更方便的是直接使用 `MessagesState`：

```python
from langgraph.graph import MessagesState

class State(MessagesState):
    extra_field: int
```

对于聊天 Agent，`MessagesState` 通常是最合适的起点。需要注意的是，message 会被转换成 LangChain message object，因此访问内容时使用：

```python
state["messages"][-1].content
```

## 29.8 `Overwrite`：重置累积字段

有些字段虽然有 reducer，但某些节点需要直接替换它，而不是合并。官方文档给出 `Overwrite`：

```python
from langgraph.types import Overwrite

def replace_messages(state: State):
    return {"messages": Overwrite(["replacement message"])}
```

也可以使用 JSON 形式：

```python
def replace_messages(state: State):
    return {"messages": {"__overwrite__": ["replacement message"]}}
```

重要限制：同一个 super-step 中，只能有一个 node 对同一个 state key 使用 `Overwrite`。如果多个并行节点同时 overwrite 同一个 key，会抛出 `InvalidUpdateError`。

工程上，`Overwrite` 适合清空、重置、人工替换，不适合日常累积更新。

## 29.9 Input / Output Schema：控制外部接口

默认情况下，graph 输入输出都使用同一 state schema。但生产应用通常不想暴露内部字段。

可以定义独立 schema：

```python
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

class InputState(TypedDict):
    question: str

class OutputState(TypedDict):
    answer: str

class OverallState(InputState, OutputState):
    pass

def answer_node(state: InputState):
    return {"answer": "bye", "question": state["question"]}

builder = StateGraph(
    OverallState,
    input_schema=InputState,
    output_schema=OutputState,
)
```

调用：

```python
graph.invoke({"question": "hi"})
```

返回只包含：

```python
{"answer": "bye"}
```

这让内部 state 可以丰富，而外部 API 保持简洁。

## 29.10 Private State：节点间传递中间数据

有些中间数据只在相邻节点之间传递，不应该成为整体 graph 的公共 state。

官方示例中：

- `node_1` 输出 `private_data`。
- `node_2` 读取 `private_data`。
- `node_3` 只读取公共 state。

简化结构：

```python
class OverallState(TypedDict):
    a: str

class Node1Output(TypedDict):
    private_data: str

class Node2Input(TypedDict):
    private_data: str

def node_1(state: OverallState) -> Node1Output:
    return {"private_data": "set by node_1"}

def node_2(state: Node2Input) -> OverallState:
    return {"a": "set by node_2"}
```

这让 graph 内部通信更精细。一个节点不必接收它不需要的字段。

但要记住第 28 章的提醒：private state 是类型和建模边界，不是数据安全边界。Streaming 时仍要根据需要过滤输出。

## 29.11 Pydantic State：运行时校验的边界

Graph state 可以使用 Pydantic `BaseModel`：

```python
from pydantic import BaseModel

class OverallState(BaseModel):
    a: str

def node(state: OverallState):
    return {"a": "goodbye"}
```

Pydantic 的优势是运行时输入校验。例如传入 `{"a": 123}` 会报类型错误。

但官方文档列出几个限制：

| 限制 | 含义 |
| --- | --- |
| 输出不是 Pydantic model 实例 | graph 输出仍是普通数据结构。 |
| 校验只发生在 graph 第一个节点输入 | 后续 node 和最终输出不会完整递归校验。 |
| validation error trace 不显示具体 node | 定位错误可能不如预期清楚。 |
| 递归校验可能较慢 | 性能敏感应用可考虑 dataclass。 |

因此，Pydantic 适合需要输入校验的边界场景，不应无脑用于所有 graph state。

## 29.12 Runtime Context：运行时配置不要污染 State

有些参数应该在调用时配置，而不是写进 state，例如：

- 使用哪个 LLM provider。
- 使用哪个 system prompt。
- 当前用户是谁。
- 当前环境是什么。

Graph API 用 `context_schema` 和 `Runtime` 处理：

```python
from langgraph.graph import StateGraph, START, END
from langgraph.runtime import Runtime
from typing_extensions import TypedDict

class ContextSchema(TypedDict):
    my_runtime_value: str

class State(TypedDict):
    my_state_value: str

def node(state: State, runtime: Runtime[ContextSchema]):
    if runtime.context["my_runtime_value"] == "a":
        return {"my_state_value": "1"}
    return {"my_state_value": "2"}

builder = StateGraph(State, context_schema=ContextSchema)
```

调用时传入：

```python
graph.invoke(inputs, context={"my_runtime_value": "a"})
```

工程规则是：state 存业务状态，context 存调用时依赖和配置。

## 29.13 Retry Policy：给不稳定节点单独重试

调用外部 API、数据库或 LLM 时，节点可能偶发失败。Graph API 支持 node-level retry policy：

```python
from langgraph.types import RetryPolicy

builder.add_node(
    "node_name",
    node_function,
    retry_policy=RetryPolicy(),
)
```

默认 retry 策略不会重试一组明显的编程错误，例如：

- `ValueError`
- `TypeError`
- `ImportError`
- `NameError`
- `SyntaxError`
- `RuntimeError`
- `OSError`

对于 `requests`、`httpx` 等 HTTP 库，默认只对 5xx 状态码异常重试。

可以给不同节点设置不同策略：

```python
builder.add_node(
    "query_database",
    query_database,
    retry_policy=RetryPolicy(retry_on=sqlite3.OperationalError),
)

builder.add_node(
    "model",
    call_model,
    retry_policy=RetryPolicy(max_attempts=5),
)
```

这比在整个 graph 外层粗暴重试更精细，因为只重试失败节点。

## 29.14 在 Node 中访问重试信息

`langgraph>=1.1.3` 支持通过 `runtime.execution_info` 查看当前节点执行信息：

```python
from langgraph.runtime import Runtime

def my_node(state: State, runtime: Runtime):
    info = runtime.execution_info
    if info.node_attempt > 1:
        return {"result": call_fallback_api()}
    return {"result": call_primary_api()}
```

关键字段：

| 字段 | 含义 |
| --- | --- |
| `node_attempt` | 当前执行尝试次数，第一次为 1。 |
| `node_first_attempt_time` | 第一次尝试开始的 Unix timestamp。 |

这使得节点可以根据重试状态切换策略。例如第一次调用主 provider，重试时切到 fallback provider。

## 29.15 Node Caching：缓存昂贵操作

对于昂贵、稳定、无副作用的节点，可以加缓存：

```python
from langgraph.types import CachePolicy

builder.add_node(
    "node_name",
    node_function,
    cache_policy=CachePolicy(ttl=120),
)
```

编译 graph 时提供 cache：

```python
from langgraph.cache.memory import InMemoryCache

graph = builder.compile(cache=InMemoryCache())
```

缓存适合：

- 纯计算。
- 稳定 API 查询。
- 可按输入复用的 LLM 分析。
- 成本较高但结果短期不变的步骤。

不适合：

- 有副作用节点。
- 需要实时数据的节点。
- 输出依赖权限、用户、tenant，但 cache key 未包含这些上下文的节点。

## 29.16 顺序流程：`add_edge` 与 `add_sequence`

最简单的 graph 是顺序执行：

```python
from langgraph.graph import START, StateGraph

builder = StateGraph(State)
builder.add_node(step_1)
builder.add_node(step_2)
builder.add_node(step_3)

builder.add_edge(START, "step_1")
builder.add_edge("step_1", "step_2")
builder.add_edge("step_2", "step_3")
```

也可以用 shorthand：

```python
builder = StateGraph(State).add_sequence([step_1, step_2, step_3])
builder.add_edge(START, "step_1")
```

顺序拆成多个节点的价值不只是代码整洁。每个节点都是 checkpoint、interrupt、time travel、streaming、Studio visualization 的边界。

如果一个过程需要被调试、重试、回放或展示给用户，就值得拆成节点。

## 29.17 并行 Fan-out / Fan-in

Graph API 原生支持并行。一个节点可以 fan-out 到多个节点，再 fan-in 到后续节点。

典型结构：

```python
builder.add_edge(START, "a")
builder.add_edge("a", "b")
builder.add_edge("a", "c")
builder.add_edge("b", "d")
builder.add_edge("c", "d")
builder.add_edge("d", END)
```

如果多个并行节点更新同一个 state key，需要 reducer：

```python
import operator
from typing import Annotated

class State(TypedDict):
    aggregate: Annotated[list, operator.add]
```

重要规则：

- 同一 super-step 中的并行更新顺序不保证稳定。
- 如果需要固定顺序，应让输出携带排序字段，再在后续节点排序。
- 如果并行 super-step 中任一分支报错，整个 super-step 出错，更新不会应用。
- 使用 checkpointer 时，已成功节点的结果可保存，恢复时不必重复工作。
- 可用 `max_concurrency` 控制最大并发任务数。

调用时控制并发：

```python
graph.invoke(
    inputs,
    {"configurable": {"max_concurrency": 10}},
)
```

## 29.18 Defer Node：等待其他任务完成后再运行

当分支长度不同，某个汇总节点需要等所有 pending tasks 完成后再执行，可以使用 `defer=True`。

示意：

```python
builder.add_node("d", d, defer=True)
```

例如：

```text
a -> b -> b_2 -> d
a -> c --------> d
```

如果 `d` 不 defer，短分支 `c` 到达后可能提前触发。设置 `defer=True` 表示延迟执行该节点，直到其他 pending tasks 完成。

这对 map-reduce 和不等长并行分支很重要。它避免 reducer 节点在输入未齐时过早运行。

## 29.19 Conditional Branching：根据 State 选择路径

动态分支使用 `add_conditional_edges`：

```python
from typing import Literal

def conditional_edge(state: State) -> Literal["b", "c"]:
    return state["which"]

builder.add_conditional_edges("a", conditional_edge)
```

如果 `state["which"] == "c"`，graph 会从 `a` 进入 `c`。

Routing function 也可以返回多个目标：

```python
from typing import Sequence

def route_bc_or_cd(state: State) -> Sequence[str]:
    if state["which"] == "cd":
        return ["c", "d"]
    return ["b", "c"]
```

这让条件分支既可以单选，也可以动态 fan-out。

## 29.20 Map-Reduce：使用 `Send`

当 fan-out 数量运行时才知道，例如根据 topic 生成多个 subjects，再为每个 subject 生成 joke，可以使用 `Send`。

核心结构：

```python
from langgraph.types import Send

def continue_to_jokes(state: OverallState):
    return [
        Send("generate_joke", {"subject": s})
        for s in state["subjects"]
    ]

builder.add_conditional_edges(
    "generate_topics",
    continue_to_jokes,
    ["generate_joke"],
)
```

`Send` 允许为每个目标节点提供独立 state。多个 `generate_joke` 分支并行运行，结果通过 reducer 合并到 `jokes` 字段，再进入 `best_joke` 节点。

适合：

- 对多个文档并行摘要。
- 对多个候选方案并行打分。
- 对多个 API source 并行查询。
- 对多个文件并行处理。

## 29.21 Loop：用 Conditional Edge 终止循环

创建 loop 时，必须有终止机制。最常见方式是 conditional edge 在满足条件时路由到 `END`：

```python
from langgraph.graph import END

def route(state: State) -> Literal["b", END]:
    if termination_condition(state):
        return END
    return "b"

builder.add_edge(START, "a")
builder.add_conditional_edges("a", route)
builder.add_edge("b", "a")
```

Loop 还需要 recursion limit 作为安全阀：

```python
from langgraph.errors import GraphRecursionError

try:
    graph.invoke(inputs, {"recursion_limit": 3})
except GraphRecursionError:
    print("Recursion Error")
```

工程上不要只依赖 recursion limit。Graph 应该有业务终止条件，recursion limit 只是保护系统不会无限运行。

## 29.22 Async Graph：IO 密集任务使用异步

如果节点主要做 IO，例如并发调用 LLM 或 API，async 可以显著提升性能。

迁移步骤：

1. 把 node 改成 `async def`。
2. 内部调用使用 `await`。
3. 调用 graph 时使用 `.ainvoke` 或 `.astream`。

示例：

```python
from langgraph.graph import MessagesState, StateGraph

async def node(state: MessagesState):
    new_message = await llm.ainvoke(state["messages"])
    return {"messages": [new_message]}

builder = StateGraph(MessagesState).add_node(node).set_entry_point("node")
graph = builder.compile()

result = await graph.ainvoke({"messages": [{"role": "user", "content": "Hello"}]})
```

很多 LangChain objects 同时提供 sync 和 async 方法，因此从同步 graph 迁移到异步 graph 通常比较直接。

## 29.23 `Command`：在 Node 内同时更新 State 与跳转

如果一个 node 既要更新 state，又要决定下一步，可以返回 `Command`：

```python
from typing import Literal
from langgraph.types import Command

def my_node(state: State) -> Command[Literal["my_other_node"]]:
    return Command(
        update={"foo": "bar"},
        goto="my_other_node",
    )
```

这可以替代 conditional edge，尤其适合 routing decision 和 state update 强绑定的场景。

注意：

- 返回类型要写 `Command[Literal["target_node"]]`。
- 如果多个目标可能出现，Literal 中列出所有可能节点。
- 使用 `Command` 后，不要再给同一个 node 配 conditional edge 来做同一件事。

## 29.24 `Command.PARENT`：从 Subgraph 跳到父图

在 subgraph 内部，可以返回：

```python
Command(graph=Command.PARENT, goto="parent_node")
```

这允许子图把控制权交回父图，常见于 multi-agent handoff。

如果子图向父图更新 shared state key，该 key 在父图 state schema 中必须定义 reducer。否则跨图更新的合并规则不明确。

这种能力很强，但也会增加控制流复杂度。建议只在真正需要跨图 handoff 时使用，并保持 node name 和 reducer 语义清晰。

## 29.25 在 Tools 中使用 `Command`

官方页面也指出，`Command` 可以在 tools 内使用。场景是：工具执行后不只是返回文本，还需要更新 graph state 或控制下一步。

例如一个 tool 可能：

- 写入结构化结果。
- 标记审批状态。
- 更新任务 ID。
- 决定是否跳到人工确认节点。

这种模式让工具不只是 LLM 的外部函数，而能直接参与 graph state 和 control flow。

但要谨慎：工具中的 `Command` 会把控制逻辑分散到工具层。只有当工具本身就是业务动作边界时，才建议这么做。

## 29.26 可视化 Graph：Mermaid 与 PNG

Graph API 提供内置可视化能力。常见方式：

```python
from IPython.display import Image, display

display(Image(graph.get_graph().draw_mermaid_png()))
```

也可以输出 Mermaid：

```python
print(graph.get_graph().draw_mermaid())
```

可视化不是装饰，它能帮助你检查：

- Entry point 是否正确。
- 是否有孤立节点。
- 条件分支是否连接到预期节点。
- 并行 fan-out / fan-in 是否正确。
- Loop 是否有退出路径。

Graph 越复杂，越应该把可视化作为开发和 code review 的一部分。

## 29.27 本章在整组资料中的位置

Use the Graph API 是 Graph API 部分的实操章节。

- 第 27 章帮助你决定是否选择 Graph API。
- 第 28 章解释 Graph API 的心智模型。
- 本章把常见建图模式串成操作手册。
- 后续 Functional API 章节会给出另一种过程式写法。

学完本章后，读者应该能从一个普通 Python 函数开始，逐步构建出带状态、分支、并行、循环、retry、cache 和可视化的 LangGraph workflow。

## 本章小结

Graph API 的使用可以分成三层。第一层是 state：定义 schema、reducers、messages、input/output schema 和 private state。第二层是节点运行特性：runtime context、retry policy、execution info、node caching、async。第三层是控制流：sequence、parallel fan-out/fan-in、defer、conditional branching、`Send` map-reduce、loop、recursion limit 和 `Command`。

工程上要记住：节点应返回 state update 而不是原地修改 state；多个并行节点更新同一字段时必须设计 reducer；`MessagesState` 是聊天 Agent 的常用起点；runtime context 不应污染 state；retry 和 cache 应按节点配置；loop 必须有业务终止条件；`Command` 适合把 state update 和路由绑定在同一个 node，但不要和 conditional edges 混用。把这些模式组合好，Graph API 就能支撑从简单 sequence 到复杂 Agent workflow 的演进。

## 参考资料

- LangChain Docs: [Use the graph API](https://docs.langchain.com/oss/python/langgraph/use-graph-api)
- LangChain Docs: [Graph API overview](https://docs.langchain.com/oss/python/langgraph/graph-api)
- LangChain Docs: [Choosing between Graph and Functional APIs](https://docs.langchain.com/oss/python/langgraph/choosing-apis)
- LangChain Docs: [Streaming](https://docs.langchain.com/oss/python/langgraph/streaming)
- LangChain Docs: [Subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs)
- LangChain Docs: [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
