# 第 30 章 Functional API：用普通 Python 函数组织可恢复 Workflow

## 导读

这一章对应 LangGraph 官方文档中的 Functional API overview 页面。前面几章围绕 Graph API 展开：先选择 API，再理解 Graph API 的 State、Node、Edge、Reducer 和控制流，随后用 Graph API 构建复杂 workflow。本章转向另一条路线：Functional API。

Functional API 的核心目标不是让开发者先画 graph，而是让现有 Python 代码以较少改造获得 LangGraph 的关键运行时能力，包括 persistence、memory、human-in-the-loop 和 streaming。换句话说，如果 Graph API 更像“显式建模工作流结构”，Functional API 更像“在普通函数中嵌入可恢复的运行时语义”。

本章适合已经理解 LangGraph 基础能力、但在工程中更偏好 `if`、`for`、函数调用、异步任务和普通 Python 控制流的读者。

## 30.1 本章要解决的问题

Functional API 主要回答这几个问题：

| 问题 | Functional API 的回答 |
| --- | --- |
| 不想把代码改成显式 graph，是否还能使用 checkpoint？ | 可以，用 `@entrypoint` 包住 workflow 函数。 |
| 长耗时 API 调用如何避免 resume 后重复执行？ | 把调用封装成 `@task`，task 结果会写入 checkpoint。 |
| Human-in-the-loop 暂停后如何恢复？ | 在 entrypoint 中使用 `interrupt`，恢复时传入 `Command(resume=...)`。 |
| 普通 Python 分支和循环能否继续使用？ | 可以，Functional API 不要求显式声明 graph 结构。 |
| 如何保存上一轮调用的短期记忆？ | 给 entrypoint 配置 checkpointer，并通过 `previous` 注入参数读取上一轮结果。 |
| 为什么文档反复强调 determinism？ | 因为恢复时不是从暂停行继续执行，而是从 entrypoint 开始 replay。 |
| side effect 如何避免重复发生？ | 把外部副作用放进 task，并设计幂等。 |

Functional API 的学习重点不在语法，而在恢复语义：哪些代码会 replay，哪些结果会从 checkpoint 读取，哪些操作可能被重复执行。

## 30.2 Functional API 的定位

Functional API 允许你把 LangGraph 的运行时能力加入现有应用，而不强迫你把代码重构成 pipeline 或 DAG。它支持标准 Python 控制流：

- `if` 分支。
- `for` 循环。
- 普通函数调用。
- sync / async 函数。
- long-running task。
- interrupt 和 resume。

这与很多数据编排框架不同。很多框架要求开发者先声明任务节点和依赖关系，再由框架调度执行。Functional API 的取向更轻：workflow 仍然是一个函数，函数里可以写自然的业务逻辑；LangGraph 在运行时提供 checkpoint、streaming、interrupt、task 保存和恢复。

它的两个核心构件是：

| 构件 | 作用 |
| --- | --- |
| `@entrypoint` | 把一个函数标记为 workflow 入口，管理执行、checkpoint、streaming、interrupt 和 resume。 |
| `@task` | 把一个离散工作单元标记为可异步执行、可 checkpoint 的任务，例如 API 调用、数据处理、文件写入。 |

可以把 `@entrypoint` 理解为 workflow 的外壳，把 `@task` 理解为 workflow 中需要被运行时追踪和保存的操作。

## 30.3 Functional API 与 Graph API 的差异

Functional API 和 Graph API 共享同一套 LangGraph 运行时，因此它们不是两个完全分裂的系统。区别主要在建模方式。

| 维度 | Functional API | Graph API |
| --- | --- | --- |
| 控制流表达 | 使用普通 Python 代码，例如 `if`、`for` 和函数调用。 | 使用 node、edge、conditional edge、subgraph 等图结构。 |
| 状态管理 | 状态通常局限在函数调用和 task 结果中，不要求显式共享 state。 | 需要声明 State schema，并可能需要 reducer 合并状态更新。 |
| checkpoint 粒度 | task 结果保存到 entrypoint 对应 checkpoint 中。 | 每个 super-step 后生成新的 checkpoint。 |
| 可视化 | 不支持静态 graph 可视化，因为结构在运行时动态生成。 | 可以直接可视化 graph，适合调试和沟通。 |
| 适合场景 | 现有 Python 逻辑、过程式 workflow、快速接入 checkpoint 与 HIL。 | 复杂状态共享、多分支编排、需要清晰拓扑和可视化的 Agent 系统。 |

一个实用判断是：如果你的 workflow 本来就像一段过程式程序，Functional API 会减少样板代码；如果你的系统天然是多个节点共享状态、并行分支、条件路由和子图组合，Graph API 更容易表达结构。

## 30.4 最小示例：写作、暂停、人工审核、恢复

官方示例用一个写 essay 的 workflow 说明 Functional API：

```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.func import entrypoint, task
from langgraph.types import interrupt

@task
def write_essay(topic: str) -> str:
    return f"An essay about topic: {topic}"

@entrypoint(checkpointer=InMemorySaver())
def workflow(topic: str) -> dict:
    essay = write_essay("cat").result()
    is_approved = interrupt({
        "essay": essay,
        "action": "Please approve/reject the essay",
    })
    return {
        "essay": essay,
        "is_approved": is_approved,
    }
```

这个例子包含 Functional API 的几个关键点：

1. `workflow` 是一个普通函数，但被 `@entrypoint` 包装成可运行 workflow。
2. `write_essay` 是一个 task，它的结果可以保存到 checkpoint。
3. `interrupt(...)` 会暂停 workflow，把需要人工处理的信息暴露给客户端。
4. 恢复时，LangGraph 会重新执行 entrypoint，但已经完成的 task 结果会从 checkpoint 读取。

最容易误解的是第 4 点。恢复不是“从 `interrupt` 那一行继续跑”，而是“从 entrypoint 开始 replay，并跳过已完成 task 的重复计算”。这也是后文 determinism 和 side effect 规则的根源。

## 30.5 `@entrypoint`：Workflow 的执行入口

`@entrypoint` 装饰器把一个函数变成 workflow。这个函数必须接收一个位置参数作为 workflow input。如果需要传多个输入，应把它们放进一个 dict 或其他 JSON-serializable 结构中。

同步版本：

```python
from langgraph.func import entrypoint

@entrypoint(checkpointer=checkpointer)
def my_workflow(some_input: dict) -> int:
    ...
    return result
```

异步版本：

```python
from langgraph.func import entrypoint

@entrypoint(checkpointer=checkpointer)
async def my_workflow(some_input: dict) -> int:
    ...
    return result
```

被 `@entrypoint` 装饰后，函数会产生一个可执行对象，底层是 LangGraph 的 Pregel runtime。它可以处理：

- 普通 invoke。
- async invoke。
- stream / async stream。
- interrupt 后恢复。
- checkpoint 保存。
- thread 级别的短期记忆。

在工程中，通常应该给 `@entrypoint` 传入 checkpointer。没有 checkpointer，Functional API 仍可表达 workflow，但 persistence、human-in-the-loop、resume 等关键能力会受限。

## 30.6 EntryPoint 的输入输出必须可序列化

entrypoint 的输入和输出必须 JSON-serializable。原因不是语法限制，而是 checkpoint 的持久化要求。

可序列化数据通常包括：

- dict。
- list。
- string。
- number。
- boolean。
- `None`。

应避免把数据库连接、文件句柄、复杂对象实例、不可序列化的 callback、模型客户端对象作为 entrypoint 输入或输出。它们可以作为运行时依赖从外部注入，或在 task 内部创建和使用，但不要作为 checkpoint 的数据边界。

这条规则也影响 API 设计：Functional API 的 workflow 输入输出最好是干净的业务数据，而不是运行时资源。

## 30.7 Injectable Parameters：让运行时上下文进入函数

entrypoint 可以声明一些特殊关键字参数，LangGraph 会在运行时自动注入。

| 参数 | 作用 |
| --- | --- |
| `previous` | 读取同一 thread 上一个 checkpoint 关联的状态，常用于短期记忆。 |
| `store` | 访问 `BaseStore`，常用于 long-term memory。 |
| `writer` | 访问 `StreamWriter`，常用于自定义 streaming 数据。 |
| `config` | 访问本次运行的 `RunnableConfig`。 |

示意代码：

```python
from langchain_core.runnables import RunnableConfig
from langgraph.func import entrypoint
from langgraph.store.base import BaseStore
from langgraph.types import StreamWriter

@entrypoint(checkpointer=checkpointer, store=store)
def my_workflow(
    some_input: dict,
    *,
    previous: object = None,
    store: BaseStore,
    writer: StreamWriter,
    config: RunnableConfig,
):
    ...
```

这里有一个重要设计：业务输入是第一个位置参数，运行时上下文通过关键字参数注入。这样可以避免把运行时资源混进业务输入，也让 checkpoint 保存的数据边界更清晰。

## 30.8 执行 EntryPoint：invoke、ainvoke 与 stream

entrypoint 生成的 workflow 可以用多种方式执行：

```python
config = {
    "configurable": {
        "thread_id": "some_thread_id"
    }
}

result = my_workflow.invoke(some_input, config)
```

异步调用：

```python
result = await my_workflow.ainvoke(some_input, config)
```

streaming：

```python
stream = my_workflow.stream_events(some_input, config, version="v3")
for message in stream.messages:
    for token in message.text:
        print(token, end="", flush=True)
```

异步 streaming：

```python
stream = await my_workflow.astream_events(some_input, config, version="v3")
async for message in stream.messages:
    async for token in message.text:
        print(token, end="", flush=True)
```

这里的 `thread_id` 很关键。LangGraph 依靠它识别同一条对话、同一个 workflow run 或同一条可恢复执行链。没有稳定的 `thread_id`，previous state、checkpoint 和 resume 都无法可靠关联。

## 30.9 Resume：从 interrupt 或错误后继续

如果 workflow 因 `interrupt` 暂停，恢复时使用 `Command(resume=...)`：

```python
from langgraph.types import Command

my_workflow.invoke(Command(resume=some_resume_value), config)
```

异步版本：

```python
await my_workflow.ainvoke(Command(resume=some_resume_value), config)
```

streaming 版本也类似：

```python
stream = my_workflow.stream_events(
    Command(resume=some_resume_value),
    config,
    version="v3",
)
```

如果是错误修复后的恢复，官方文档说明可以用相同 thread id，并把输入设为 `None`：

```python
my_workflow.invoke(None, config)
```

这隐含一个前提：底层错误已经被修复，workflow 可以从 checkpoint 边界继续向前 replay。它不表示忽略错误，也不表示自动修复失败的外部系统。

## 30.10 Short-term Memory：通过 `previous` 保存上一轮状态

当 entrypoint 配置了 checkpointer，LangGraph 可以在同一 thread id 的多次调用之间保存信息。默认情况下，`previous` 参数拿到的是上一次 invocation 的返回值。

示例：

```python
@entrypoint(checkpointer=checkpointer)
def my_workflow(number: int, *, previous: object = None) -> int:
    previous = previous or 0
    return number + previous

config = {
    "configurable": {
        "thread_id": "some_thread_id"
    }
}

my_workflow.invoke(1, config)  # 1
my_workflow.invoke(2, config)  # 3
```

第一次调用时 `previous` 为空，返回 1。第二次调用时 `previous` 是上一轮返回值 1，因此返回 3。

这是一种函数式的短期记忆模型：不需要声明全局 State schema，也不需要 reducer；但记忆边界更依赖 entrypoint 的返回值设计。

## 30.11 `entrypoint.final`：拆分返回值与保存值

有时返回给调用方的值，不应该等同于保存到 checkpoint 的值。`entrypoint.final` 用来拆分这两个语义。

```python
@entrypoint(checkpointer=checkpointer)
def my_workflow(
    number: int,
    *,
    previous: object = None,
) -> entrypoint.final[int, int]:
    previous = previous or 0
    return entrypoint.final(value=previous, save=2 * number)
```

这里：

- `value` 是返回给调用方的结果。
- `save` 是写入 checkpoint、供下一次 `previous` 使用的值。

这对于对话系统很实用。例如你可能希望返回给用户的是本次回答，但保存到短期记忆的是经过压缩、摘要或结构化后的状态。不要把“对外响应”和“下一轮状态”强行绑定在一个值上。

## 30.12 `@task`：可恢复 Workflow 中的离散工作单元

task 表示一个离散工作单元，例如：

- 调用 LLM。
- 调用外部 API。
- 查询数据库。
- 写文件。
- 发送邮件。
- 进行数据处理。

定义方式：

```python
from langgraph.func import task

@task()
def slow_computation(input_value):
    ...
    return result
```

task 有两个核心特征：

| 特征 | 含义 |
| --- | --- |
| Asynchronous Execution | task 被设计为可异步执行，多个 I/O 操作可以并发运行。 |
| Checkpointing | task 结果会保存到 checkpoint，恢复时可以复用，不必重复计算。 |

task 的输出也必须 JSON-serializable。因为 task 结果需要进入 checkpoint，并在 replay 时恢复。

## 30.13 Task 的执行方式

task 只能在 entrypoint、另一个 task 或 state graph node 内调用，不能直接从主应用代码里当普通函数调用。

调用 task 时，它会立即返回一个 future-like object。同步 workflow 中用 `.result()` 取值：

```python
@entrypoint(checkpointer=checkpointer)
def my_workflow(some_input: int) -> int:
    future = slow_computation(some_input)
    return future.result()
```

异步 workflow 中使用 `await`：

```python
@entrypoint(checkpointer=checkpointer)
async def my_workflow(some_input: int) -> int:
    return await slow_computation(some_input)
```

这种设计让 workflow 可以在普通函数风格和异步并发之间切换。对于 I/O 密集型 Agent，例如同时检索多个系统、并发调用多个 API、并行生成多个候选答案，task 是 Functional API 中最重要的并发边界。

## 30.14 什么时候必须使用 Task

官方文档列出 task 的典型用途，本章把它整理成工程规则：

| 场景 | 为什么需要 task |
| --- | --- |
| 长耗时操作 | 结果保存到 checkpoint，resume 时不重复执行。 |
| Human-in-the-loop | 暂停恢复时需要 replay，非确定性操作必须被 task 结果固定下来。 |
| 并行执行 | 多个 I/O-bound task 可以并发，不阻塞整个 workflow。 |
| 可观测性 | task 可以作为独立执行单元进入 LangSmith trace。 |
| 可重试工作 | 失败或不一致时，可以围绕 task 设计 retry 和恢复策略。 |
| 外部副作用 | 文件写入、邮件发送、API 写操作等必须避免 resume 后重复触发。 |

一句话原则：凡是慢的、不确定的、会产生副作用的、需要观察的、可能重试的操作，都应该放进 task。

## 30.15 Serialization：Checkpoint 的数据边界

Functional API 中有两条序列化要求：

1. `entrypoint` 的输入和输出必须 JSON-serializable。
2. `task` 的输出必须 JSON-serializable。

这不是为了限制开发者，而是为了让 workflow state、task result 和中间值可以可靠保存和恢复。Human-in-the-loop、fault tolerance、parallel execution 都依赖这个能力。

如果 workflow 配置了 checkpointer，但输入或输出无法序列化，运行时会报错。工程上建议建立明确的数据边界：

- workflow input 是业务请求数据。
- workflow output 是对外返回数据。
- task output 是可恢复的中间结果。
- runtime client、数据库连接、模型对象放在依赖注入或 task 内部，不进入 checkpoint。

这样后续迁移到持久化 checkpointer、分布式执行或生产环境时，问题会少很多。

## 30.16 Determinism：恢复不是从暂停行继续

Functional API 最重要的心智模型是 determinism。

当一个 workflow run 恢复时，代码不会从暂停的那一行继续执行。它会回到 checkpoint 边界，并从 entrypoint 开始 replay。Functional API 会从 checkpointer 中恢复已完成的 task 和 subgraph 结果，避免重复执行这些步骤。

这意味着：

- entrypoint 中的普通 Python 代码可能再次运行。
- 已完成 task 的结果会从 checkpoint 读取。
- 未完成或失败中的 task 可能再次执行。
- `interrupt` 的匹配依赖执行顺序。
- 非确定性分支可能导致 resume 后走到不同路径。

因此，Functional API 要求开发者把不确定性封装起来。

常见非确定性来源包括：

- 当前时间。
- 随机数。
- 外部 API 当前状态。
- 数据库中可能变化的数据。
- LLM 输出。
- 网络请求。
- 文件系统状态。

这些操作如果影响控制流，就更应该放进 task，让它们的结果在第一次执行后写入 checkpoint。

## 30.17 Idempotency：副作用必须能承受重复执行

Idempotency 指同一个操作执行多次，结果仍然等价。它是可恢复 workflow 的基本工程要求。

Functional API 中，已经完成的 task 结果会从 checkpoint 恢复。但如果一个 task 已经开始、还没完成时发生错误，恢复时它可能再次执行。因此，只把操作放进 task 还不够，task 内部的副作用也要尽量幂等。

例如：

- 给外部支付系统创建订单时使用 idempotency key。
- 写数据库前检查业务唯一键。
- 发送邮件前记录发送状态。
- 写文件时使用确定性文件名和覆盖策略。
- 调用第三方 API 时保存 request id 和 result id。

对于 Agent 系统，这一点尤其重要。Agent workflow 经常包含 tool call，而 tool call 可能创建工单、发消息、修改 CRM、扣库存、触发支付。如果这些 tool call 不是幂等的，resume 和 retry 就可能造成重复副作用。

## 30.18 常见陷阱一：把 Side Effect 写在 EntryPoint 里

错误模式：

```python
@entrypoint(checkpointer=checkpointer)
def my_workflow(inputs: dict) -> int:
    with open("output.txt", "w") as f:
        f.write("Side effect executed")
    value = interrupt("question")
    return value
```

如果 workflow 在 `interrupt` 后恢复，entrypoint 会 replay，文件写入可能再次执行。

正确模式是把副作用封装到 task：

```python
from langgraph.func import task

@task
def write_to_file():
    with open("output.txt", "w") as f:
        f.write("Side effect executed")

@entrypoint(checkpointer=checkpointer)
def my_workflow(inputs: dict) -> int:
    write_to_file().result()
    value = interrupt("question")
    return value
```

这样恢复时，如果 `write_to_file` 已经完成，它的结果会从 checkpoint 读取，而不是再次执行。

不过仍要注意：如果文件写入过程中失败，task 可能重跑。因此生产系统还应结合幂等写入策略，而不是只依赖 task 包装。

## 30.19 常见陷阱二：非确定性控制流

另一个危险模式是用当前时间、随机数或其他变化值决定控制流。

错误示意：

```python
@entrypoint(checkpointer=checkpointer)
def my_workflow(inputs: dict) -> dict:
    t0 = inputs["t0"]
    t1 = time.time()

    if t1 - t0 > 1:
        result = slow_task(1).result()
        value = interrupt("question")
    else:
        result = slow_task(2).result()
        value = interrupt("question")

    return {"result": result, "value": value}
```

第一次执行时可能进入第一条分支，恢复 replay 时当前时间变了，可能进入另一条分支。这样 interrupt 的顺序和 resume value 的匹配就可能错位。

正确做法是把时间读取封装成 task：

```python
@task
def get_time() -> float:
    return time.time()

@entrypoint(checkpointer=checkpointer)
def my_workflow(inputs: dict) -> dict:
    t0 = inputs["t0"]
    t1 = get_time().result()

    if t1 - t0 > 1:
        result = slow_task(1).result()
        value = interrupt("question")
    else:
        result = slow_task(2).result()
        value = interrupt("question")

    return {"result": result, "value": value}
```

第一次执行得到的时间会作为 task 结果保存。恢复时，workflow 会读取同一个 task 结果，从而保持控制流稳定。

## 30.20 Interrupt 顺序与 Resume Value

Functional API 的 interrupt 恢复还涉及一个细节：多个 interrupt 的 resume value 是按顺序匹配的。文档强调，这种匹配是 index-based。

这意味着，如果第一次执行时遇到的 interrupt 顺序是：

1. 审批 essay。
2. 选择下一步 action。
3. 确认是否发送。

那么恢复时提供的 resume value 也必须对应同样顺序。如果 replay 时由于非确定性控制流跳过了第一个 interrupt 或多出一个 interrupt，后面的 resume value 就可能匹配到错误的问题。

因此，在使用多个 human-in-the-loop 节点时，要特别注意：

- interrupt 前的控制流必须稳定。
- 影响 interrupt 顺序的随机值、时间、外部查询都应封装成 task。
- 不要在 entrypoint 普通代码中做会改变分支顺序的副作用。
- 对复杂人工审批流程，应考虑是否改用 Graph API 显式表达节点和路径。

## 30.21 Functional API 的工程使用建议

Functional API 很适合以下场景：

| 场景 | 原因 |
| --- | --- |
| 现有 Python workflow | 可以小幅改造，不必重写成 graph。 |
| 简单 HIL 流程 | `interrupt` + `Command(resume=...)` 直接表达暂停和恢复。 |
| 过程式业务逻辑 | `if`、`for` 和函数调用比 graph 更自然。 |
| I/O 并发任务 | `@task` 支持 future / await 风格。 |
| 需要短期记忆 | `previous` 可以保存上一轮结果。 |
| 需要快速引入 checkpoint | `@entrypoint(checkpointer=...)` 是最小接入点。 |

它不太适合这些场景：

| 场景 | 更适合的选择 |
| --- | --- |
| 需要清晰展示 workflow 拓扑 | Graph API。 |
| 多个节点共享复杂 state | Graph API 的 State schema 和 reducer 更明确。 |
| 大量条件边、并行边、子图组合 | Graph API 更容易审查和可视化。 |
| 团队需要用图作为设计文档 | Graph API。 |
| 人工审批路径很多且顺序复杂 | Graph API 或 Functional API + 严格任务边界。 |

实践中，两种 API 可以共存。可以用 Functional API 包住一段过程式业务逻辑，也可以在 Graph API 的 node 中调用 task，或在同一个应用中为不同 workflow 选择不同 API。

## 30.22 本章在整组资料中的位置

本章承接第 27 章的 API 选择、第 28 章的 Graph API 概念、第 29 章的 Graph API 实操。它补上了另一种建模方式：不用先画 graph，而是在普通函数里获得 LangGraph runtime 能力。

读完本章后，读者应能理解：

- Functional API 为什么存在。
- `@entrypoint` 和 `@task` 分别承担什么职责。
- 为什么 Human-in-the-loop 依赖 checkpoint 和 replay。
- 为什么副作用和非确定性操作必须封装到 task。
- 为什么 task 内部仍然要考虑幂等。
- 什么时候选择 Functional API，什么时候选择 Graph API。

下一章如果继续阅读 Use the Functional API，就应进入更具体的操作层：如何组合 task、如何并发、如何在真实应用中组织 functional workflow。

## 本章小结

Functional API 是 LangGraph 为过程式 Python workflow 提供的轻量入口。它不要求开发者先声明 graph，而是通过 `@entrypoint` 和 `@task` 把 checkpoint、streaming、memory、human-in-the-loop 和恢复能力嵌入普通函数。

它的核心难点不是装饰器用法，而是恢复语义。Workflow 恢复时会从 entrypoint 开始 replay，已经完成的 task 结果从 checkpoint 读取，未完成的任务可能再次执行。因此，慢操作、非确定性操作和副作用都应放进 task；同时，task 内部涉及外部写操作时还要设计 idempotency。掌握这一点，Functional API 才能在保持代码自然表达的同时，获得 LangGraph 的可靠运行时能力。

## 参考资料

- LangChain Docs: [Functional API overview](https://docs.langchain.com/oss/python/langgraph/functional-api)
- LangChain Docs: [Use the Functional API](https://docs.langchain.com/oss/python/langgraph/use-functional-api)
- LangChain Docs: [Graph API conceptual overview](https://docs.langchain.com/oss/python/langgraph/graph-api)
- LangChain Docs: [Choosing between Graph API and Functional API](https://docs.langchain.com/oss/python/langgraph/choosing-apis)
- LangChain Docs: [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- LangChain Docs: [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
