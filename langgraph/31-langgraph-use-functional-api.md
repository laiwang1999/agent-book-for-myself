# 第 31 章 Use the Functional API：从任务编排到可恢复 Agent 的实践手册

## 导读

这一章对应 LangGraph 官方文档中的 Use the Functional API 页面。上一章解释了 Functional API 的心智模型：用 `@entrypoint` 把普通 Python 函数变成 workflow，用 `@task` 把离散工作单元纳入 checkpoint、retry、streaming 和 resume 体系。本章进入实操层，回答“在真实代码里应该怎么组织 Functional API”。

这一页覆盖的范围很广：简单 workflow、并行 task、调用 Graph API、调用其他 entrypoint、streaming、retry policy、timeout、task cache、错误恢复、human-in-the-loop、tool call 审核、short-term memory、long-term memory，以及与其他框架集成。它不像单一教程，而更像一组常见工程模式的索引。

本章会把这些模式重新整理成一条学习路径：先学会创建和执行 workflow，再加入并发与组合，然后处理可靠性问题，最后进入人工协作和记忆管理。

## 31.1 本章要解决的问题

Functional API 的使用问题可以分成五类：

| 问题类型 | 本章对应内容 |
| --- | --- |
| 基础组织 | 如何定义 `@entrypoint`、传多个输入、调用 `@task`。 |
| 组合能力 | 如何并行执行 task、调用 Graph API graph、调用其他 entrypoint。 |
| 运行时能力 | 如何 streaming、retry、timeout、cache。 |
| 可恢复性 | 任务失败后如何利用 checkpoint resume。 |
| Agent 能力 | 如何做 human-in-the-loop、tool call review、short-term memory 和 long-term memory。 |

如果第 30 章让读者理解“Functional API 为什么要这样设计”，本章则让读者掌握“每一种能力在代码中应该放在哪里”。

## 31.2 创建最小 Workflow：输入只来自第一个参数

Functional API 的 entrypoint 函数有一个重要约束：workflow 的业务输入只能来自函数的第一个参数。如果需要多个输入，应把它们合并到一个 dict 或其他可序列化对象中。

例如：

```python
@entrypoint(checkpointer=checkpointer)
def classify(inputs: dict) -> str:
    number = inputs["number"]
    label = "even" if number % 2 == 0 else "odd"
    return label

result = classify.invoke({"number": 7}, config=config)
```

这条规则看似小，但它会影响整个 workflow 的 API 设计。Functional API 把第一个参数视为可 checkpoint、可 replay 的业务输入；其他运行时参数，如 `previous`、`store`、`writer`、`config`，应通过关键字参数注入。

工程上建议把 entrypoint 输入设计成明确的 request object，例如：

```python
{
    "user_id": "u_123",
    "message": "帮我整理会议纪要",
    "options": {"language": "zh-CN"}
}
```

不要把数据库连接、模型客户端或文件句柄放进输入。它们不是业务数据，也无法可靠序列化。

## 31.3 `@task` 的基本用法：把离散工作纳入运行时管理

一个 task 是 workflow 中可追踪、可保存、可并发的工作单元。最小模式如下：

```python
@task
def is_even(number: int) -> bool:
    return number % 2 == 0

@task
def format_message(is_even: bool) -> str:
    return "even" if is_even else "odd"

@entrypoint(checkpointer=checkpointer)
def workflow(inputs: dict) -> str:
    flag = is_even(inputs["number"]).result()
    return format_message(flag).result()
```

这里的 `.result()` 表示等待 task 完成并取得结果。同步 entrypoint 中常见这种写法；异步 entrypoint 中通常使用 `await`。

Task 的价值不只是代码拆分，而是运行时语义：

- task 结果可以写入 checkpoint。
- task 可以并发执行。
- task 可以配置 retry policy。
- task 可以配置 timeout。
- task 可以配置 cache policy。
- task 在 LangSmith trace 中更容易被观察。

因此，Functional API 的一个基本设计原则是：把有意义的外部操作和昂贵计算切成 task，而不是都写在 entrypoint 主体里。

## 31.4 用 LLM 写作示例理解 Task 边界

官方页面用 LLM 写 essay 作为示例：`compose_essay(topic)` 是 task，`workflow(topic)` 是 entrypoint。这个例子简单，但它说明了 Agent 系统中最常见的边界划分。

| 代码位置 | 应放内容 |
| --- | --- |
| entrypoint | workflow 的主流程：读取输入、调用 task、合并结果、返回输出。 |
| task | LLM 调用、外部 API 调用、数据库查询、工具执行等可能耗时或失败的动作。 |
| checkpointer | 保存 workflow 与 task 的中间状态，支持 resume 和 memory。 |
| config | 传入 `thread_id` 等运行时标识。 |

一个典型结构是：

```python
@task
def call_model(prompt: str) -> str:
    return model.invoke(prompt).content

@entrypoint(checkpointer=checkpointer)
def workflow(topic: str) -> str:
    return call_model(f"write about {topic}").result()
```

在生产系统中，`call_model` 还可能加入 retry、timeout、cache 或 telemetry。入口函数仍保持清晰，不直接承载太多运行时细节。

## 31.5 并行执行：先启动多个 Task，再统一取结果

Functional API 的并行模式很直接：先调用多个 task 得到 future，再统一等待结果。

```python
@task
def fetch_source(name: str) -> str:
    return read_from_remote_source(name)

@entrypoint(checkpointer=checkpointer)
def workflow(sources: list[str]) -> list[str]:
    futures = [fetch_source(source) for source in sources]
    return [future.result() for future in futures]
```

这适合 I/O-bound 场景，例如：

- 并发调用多个 LLM。
- 并发查询多个检索源。
- 并发访问多个业务系统。
- 并发处理多个文件或文档段落。

要注意，Functional API 的并行不是让你忽略合并逻辑。并行结果回到 entrypoint 后，仍要考虑排序、失败处理、部分成功、超时、重复执行和幂等。

如果多个 task 都会写同一个外部系统，例如更新同一个订单、同一个用户状态、同一份文件，就要谨慎。并行提升性能，但也会放大竞态条件。

## 31.6 并行 LLM 调用：适合候选生成与分片处理

官方页面还展示了并行 LLM 调用：对多个 topic 分别生成段落，再合并为一个文本。这种模式在 Agent 工程里很常见。

常见应用包括：

| 场景 | 并行方式 |
| --- | --- |
| 多文档摘要 | 每个文档一个 task，最后汇总。 |
| 多候选方案生成 | 每个候选一个 task，最后排序或评估。 |
| 多工具检索 | 每个数据源一个 task，最后融合证据。 |
| 长文本分片处理 | 每个 chunk 一个 task，最后 reduce。 |

不过并行 LLM 调用有三个工程限制：

1. 成本会并发增加，需要控制并发度。
2. 输出顺序要稳定，不能因为 task 完成顺序不同导致内容混乱。
3. 每个 task 的失败策略要明确，否则单个失败可能拖垮整个 workflow。

Functional API 提供并发组织方式，但并不替你决定业务级的容错策略。

## 31.7 调用 Graph API：两种 API 可以共存

Functional API 和 Graph API 共享 LangGraph 底层 runtime，因此可以在同一个应用中互相调用。最常见模式是在 Functional API 的 entrypoint 中调用已经编译好的 graph。

```python
graph = build_some_state_graph().compile()

@entrypoint(checkpointer=checkpointer)
def workflow(inputs: dict) -> dict:
    graph_result = graph.invoke({"foo": inputs["x"]})
    return {"bar": graph_result["foo"]}
```

这种组合适合两类情况：

- 外层业务流程是过程式的，用 Functional API 表达更自然。
- 某个局部流程本身是复杂状态机，用 Graph API 表达更清晰。

例如，订单处理流程可以用 Functional API 串起“读取订单、判断状态、调用支付图、发送通知”；其中“支付图”可能是一个 Graph API graph，包含状态、分支、补偿和人工审批。

不要把两种 API 看成替代关系。更实用的做法是让它们各自承担适合的结构：Functional API 管过程式编排，Graph API 管显式状态图。

## 31.8 调用其他 EntryPoint：复用子 Workflow

Functional API 允许在 entrypoint 或 task 中调用另一个 entrypoint。被调用的 entrypoint 如果没有单独配置 checkpointer，会自动使用父 entrypoint 的 checkpointer。

示意：

```python
@entrypoint()
def multiply(inputs: dict) -> int:
    return inputs["a"] * inputs["b"]

@entrypoint(checkpointer=checkpointer)
def main(inputs: dict) -> dict:
    product = multiply.invoke({"a": inputs["x"], "b": inputs["y"]})
    return {"product": product}
```

这让你可以把一个大 workflow 拆成多个可复用子 workflow。与普通函数相比，子 entrypoint 的好处是它仍然参与 LangGraph runtime，可以继承 checkpoint、streaming、trace 等能力。

工程上要避免过度嵌套。EntryPoint 是 workflow 边界，不是普通 helper function。只有当一段逻辑确实需要独立运行时语义、独立复用或独立观察时，才值得变成子 entrypoint。

## 31.9 Streaming：Functional API 复用同一套流式机制

Functional API 使用与 Graph API 相同的 streaming 机制。常见入口是 `stream_events(...)`：

```python
stream = workflow.stream_events(inputs, config=config, version="v3")

for mode, chunk in stream.interleave("values"):
    print(mode, chunk)
```

如果只是返回最终值，streaming 的收益有限。它更适合这些场景：

- LLM token 逐步输出。
- 长任务进度通知。
- 多阶段 workflow 状态展示。
- Human-in-the-loop 前向用户解释当前进度。
- 调试时观察中间值。

Functional API 还可以写入自定义 stream 数据。常见做法是在 entrypoint 中获取 writer，或通过注入的 `StreamWriter` 发送自定义事件。

一个重要兼容性细节是：Python 3.11 以下的异步代码中，某些获取 writer 的方式不可用，需要直接使用 `StreamWriter` 注入模式。工程上如果要支持旧版本 Python，应尽早确认 runtime 版本和 streaming 写法。

## 31.10 Retry Policy：把重试配置放在 Task 边界

重试通常应配置在 task 上，而不是在 entrypoint 里手写循环。

```python
retry_policy = RetryPolicy(retry_on=ValueError)

@task(retry_policy=retry_policy)
def get_info() -> str:
    return call_unstable_service()
```

这样做有三个好处：

1. 重试范围清晰，只包住不稳定的操作。
2. trace 中能看到 task 的失败和重试。
3. 与 checkpoint、timeout、resume 的边界更一致。

官方文档提到，默认 `RetryPolicy` 针对一些网络错误做了优化。如果业务上需要重试特定异常，可以显式指定 `retry_on`。

不要把所有异常都无差别重试。适合重试的是临时网络故障、限流、服务抖动、超时等；不适合重试的是参数错误、权限错误、业务校验失败、不可恢复的数据状态错误。

## 31.11 Timeout：只支持 Async Task 和 Async EntryPoint

Functional API 支持通过 `timeout` 给 task 或 entrypoint 设置单次异步尝试的最长时间：

```python
@task(timeout=1.0, retry_policy=RetryPolicy(retry_on=NodeTimeoutError))
async def call_api(url: str) -> str:
    return await async_http_get(url)

@entrypoint(timeout=5.0)
async def workflow(inputs: dict) -> str:
    return await call_api(inputs["url"])
```

需要特别注意：timeout 只支持 async task 和 async entrypoint。如果在同步函数上设置 timeout，LangGraph 会在声明 task 或 entrypoint 时抛错。

超时后会抛出 `NodeTimeoutError`，它继承自 Python 内置的 `TimeoutError`。如果 retry policy 配置为重试 `TimeoutError` 或 `NodeTimeoutError`，则超时尝试会被重试。每次重试都有独立计时，计时器会在新尝试开始时重置。

工程上，timeout 应该比外部服务的客户端超时略高或保持一致，避免 LangGraph timeout 和 HTTP client timeout 互相干扰，导致错误定位困难。

## 31.12 Caching Tasks：缓存昂贵或重复的 Task 调用

Task 可以配置 cache policy，entrypoint 可以配置 cache 实现。

```python
@task(cache_policy=CachePolicy(ttl=120))
def slow_add(x: int) -> int:
    return expensive_compute(x)

@entrypoint(cache=InMemoryCache())
def workflow(inputs: dict) -> dict:
    a = slow_add(inputs["x"]).result()
    b = slow_add(inputs["x"]).result()
    return {"a": a, "b": b}
```

这里的 `ttl` 以秒为单位，超过时间后缓存失效。

Task cache 和 checkpoint 不完全相同：

| 机制 | 作用 |
| --- | --- |
| Checkpoint | 保存一次 workflow run 的执行状态和 task 结果，用于 resume、memory、time travel。 |
| Cache | 对相同输入的 task 结果做复用，减少重复计算或重复调用。 |

在工程上，cache 适合纯函数或接近纯函数的昂贵操作，例如格式转换、静态配置读取、稳定检索结果、短时间内可复用的 API 响应。不适合有副作用的操作，例如发送消息、创建订单、扣减库存。

## 31.13 错误恢复：已完成 Task 不需要重复执行

Functional API 的可恢复性在错误场景中很有价值。假设 workflow 先执行一个慢 task，再执行一个不稳定 task：

```python
@task
def slow_task() -> str:
    return run_slow_operation()

@task
def get_info() -> str:
    return call_unstable_service()

@entrypoint(checkpointer=checkpointer)
def workflow(inputs: dict) -> str:
    slow_result = slow_task().result()
    get_info().result()
    return slow_result
```

第一次执行时，如果 `slow_task` 已完成、`get_info` 失败，修复问题后可以使用同一个 `thread_id` 恢复：

```python
workflow.invoke(None, config=config)
```

恢复时，`slow_task` 的结果已经在 checkpoint 中，不需要再次运行。这避免了重复执行慢操作，也避免了某些外部副作用被重复触发。

这里的边界仍然要看 task 是否完成。如果一个 task 失败发生在 task 内部副作用之后、结果写入 checkpoint 之前，那么恢复时它可能再次运行。因此，错误恢复和幂等设计必须一起考虑。

## 31.14 Human-in-the-loop：用 `interrupt` 暂停，用 `Command` 恢复

Functional API 支持 human-in-the-loop workflow。基本模式是：

1. 前置 task 产生结果。
2. 某个 task 或 entrypoint 调用 `interrupt(...)`，把问题交给人。
3. 外部系统收集人工输入。
4. 使用 `Command(resume=...)` 恢复。
5. 后续 task 继续运行。

示意：

```python
@task
def draft(text: str) -> str:
    return text + " draft"

@task
def human_review(text: str) -> str:
    feedback = interrupt({"question": "请审核", "content": text})
    return text + " " + feedback

@entrypoint(checkpointer=checkpointer)
def workflow(text: str) -> str:
    first = draft(text).result()
    reviewed = human_review(first).result()
    return reviewed
```

恢复：

```python
workflow.invoke(Command(resume="通过"), config=config)
```

关键点是：`interrupt` 前已经完成的 task 结果会被持久化，恢复时不会重复运行。对于人工审批流程，这可以避免重新调用 LLM 或重新生成候选内容，保证人审核的是同一份输出。

## 31.15 Tool Call Review：在工具执行前插入人工审核

Use the Functional API 页面中一个很重要的 Agent 场景是 review tool calls。模型生成 tool call 后，不立即执行，而是先把 tool call 交给人审核。

人工审核可以有三种结果：

| 审核结果 | 含义 |
| --- | --- |
| continue | 接受原始 tool call，继续执行。 |
| update | 修改 tool call 参数后执行。 |
| feedback | 不执行工具，给模型一个工具消息，让模型重新生成或修正。 |

这种模式适合高风险工具：

- 创建订单。
- 修改客户资料。
- 发邮件或消息。
- 提交付款或退款。
- 更新权限。
- 调用会产生外部副作用的内部系统。

在 Functional API 中，典型流程是：

```text
用户消息
  -> call_model task
  -> model_response.tool_calls
  -> review_tool_call interrupt
  -> 执行被接受或修改后的 tool call
  -> 把 tool result 合并回 messages
  -> 再次 call_model
  -> 最终响应
```

这类 workflow 会把 Agent 的自主性和人的控制结合起来：LLM 可以提出行动方案，但关键动作在执行前必须经过人工确认。

## 31.16 用 `previous` 构建 Short-term Memory

Short-term memory 指同一个 `thread_id` 下，跨多次 invocation 保存信息。Functional API 中常用 `previous` 参数读取上一轮保存值。

一个聊天示例的核心结构是：

```python
@entrypoint(checkpointer=checkpointer)
def chatbot(inputs: list[BaseMessage], *, previous: list[BaseMessage] | None):
    history = add_messages(previous or [], inputs)
    response = call_model(history).result()
    new_history = add_messages(history, response)
    return entrypoint.final(value=response, save=new_history)
```

这里返回给调用方的是本次模型响应，保存到 checkpoint 的是更新后的完整消息历史。下一次相同 `thread_id` 调用时，`previous` 会拿到上一次保存的消息历史。

这和 Graph API 的 `MessagesState` 有相似目标，但表达方式不同：

| 维度 | Functional API short-term memory | Graph API `MessagesState` |
| --- | --- | --- |
| 记忆入口 | `previous` 参数。 | State 中的 `messages` 字段。 |
| 保存控制 | `entrypoint.final(save=...)`。 | Node 返回 state update，reducer 合并。 |
| 适合场景 | 过程式 chatbot 或轻量 Agent。 | 复杂多节点 Agent graph。 |

## 31.17 管理 Checkpoint：查看状态与历史

Functional API 生成的 workflow 也可以查看 checkpointer 保存的状态。常见操作包括：

- 查看当前 thread 的最新状态。
- 指定 `checkpoint_id` 查看某个历史 checkpoint。
- 获取 thread 的 checkpoint history。
- 删除或管理 checkpointer 中保存的信息。

示意配置：

```python
config = {
    "configurable": {
        "thread_id": "1",
        # "checkpoint_id": "..."
    }
}
```

查看状态：

```python
snapshot = workflow.get_state(config)
```

查看历史：

```python
history = list(workflow.get_state_history(config))
```

`StateSnapshot` 中通常会包含 values、next、config、metadata、created_at、parent_config、tasks、interrupts 等信息。它们对调试非常有用：

| 字段 | 工程价值 |
| --- | --- |
| `values` | 当前保存的业务状态。 |
| `next` | 下一步要执行的 task 或节点。 |
| `metadata` | 本次 checkpoint 来源、写入信息、step 等。 |
| `tasks` | 任务状态、错误、中断、结果。 |
| `interrupts` | 当前等待人工恢复的信息。 |

当 workflow 出现“为什么恢复后没有继续”“为什么重复调用了某个 task”“为什么 previous 不是预期值”等问题时，checkpoint history 往往比日志更直接。

## 31.18 `entrypoint.final`：分离返回值和保存值

`entrypoint.final` 用于区分两件事：

- 返回给调用方的值。
- 保存到 checkpoint、供下一轮 `previous` 使用的值。

示意：

```python
@entrypoint(checkpointer=checkpointer)
def accumulate(n: int, *, previous: int | None):
    previous = previous or 0
    total = previous + n
    return entrypoint.final(value=previous, save=total)
```

这在对话 Agent 中非常关键。你通常不希望把完整 memory 对象直接返回给用户，但你需要把它保存下来供下一轮使用。

常见策略：

| `value` | `save` |
| --- | --- |
| 本次模型回复 | 完整消息历史。 |
| 本次任务状态 | 压缩后的 workflow state。 |
| 对用户展示的摘要 | 原始结构化结果。 |
| 是否成功 | 下一轮需要继续处理的上下文。 |

这让 Functional API 的 memory 设计更灵活，也避免把“用户看到什么”和“系统记住什么”混为一谈。

## 31.19 Long-term Memory：跨 Thread 保存用户信息

Short-term memory 依赖同一个 `thread_id`。Long-term memory 则跨不同 thread 保存信息，例如同一个用户在不同会话中的偏好、事实、历史选择。

Use the Functional API 页面只简要指向 long-term memory 文档，但工程含义很重要：

| 记忆类型 | 作用范围 | 典型内容 |
| --- | --- | --- |
| Short-term memory | 单个 thread。 | 当前对话消息、当前任务状态、最近步骤。 |
| Long-term memory | 跨 thread。 | 用户偏好、长期事实、账户级配置、长期画像。 |

不要把所有东西都塞进 short-term memory。对话历史适合 thread，用户偏好和可复用事实适合 store。这样既能减少单个 thread 的上下文膨胀，也能让不同会话共享有价值的信息。

## 31.20 与其他库集成：把 LangGraph 能力加到现有 Agent 框架

官方页面最后提到，Functional API 可以用于把 LangGraph 的 persistence、memory、streaming 等能力加入其他 Agent 框架。这个方向很符合 Functional API 的定位：它不是要求你放弃现有代码，而是在现有 workflow 外层增加运行时能力。

典型集成方式：

1. 保留现有 Agent 框架或业务函数。
2. 用 `@task` 包住关键外部调用、工具执行或模型调用。
3. 用 `@entrypoint` 包住整体 workflow。
4. 配置 checkpointer、cache、streaming 和 memory。
5. 用 `thread_id` 建立可恢复执行链。

这种方式适合已有系统逐步迁移。如果一开始就重写成 Graph API，可能改动过大；如果只用普通函数，又缺少 checkpoint 和 HIL。Functional API 处在中间位置，可以作为低侵入接入层。

## 31.21 一套实践清单

使用 Functional API 时，可以用下面这份清单检查设计是否稳固：

| 检查项 | 应达到的状态 |
| --- | --- |
| 输入 | entrypoint 第一个参数是可序列化业务输入。 |
| 运行时上下文 | `previous`、`writer`、`config`、`store` 通过关键字参数或运行时配置传入。 |
| Task 边界 | LLM、API、数据库、文件、工具调用都放进 task。 |
| 并发 | 并行 task 的结果顺序和失败策略明确。 |
| Retry | 只对可恢复错误配置 retry。 |
| Timeout | async task/entrypoint 使用 timeout，且与底层客户端超时协调。 |
| Cache | 只缓存纯计算或可安全复用的结果。 |
| HIL | interrupt 前的控制流确定，resume value 与问题匹配。 |
| Memory | 用 `entrypoint.final` 区分对外返回和保存状态。 |
| 幂等 | 外部副作用使用业务唯一键、request id 或 idempotency key。 |
| 调试 | 能通过 `get_state` 和 `get_state_history` 解释运行状态。 |

这份清单的核心思想是：Functional API 看起来像普通 Python，但一旦加入 checkpoint 和 resume，它就变成了可恢复运行时。所有可能影响 replay 的操作，都要有清晰边界。

## 31.22 本章在整组资料中的位置

本章是 Functional API 的实操章节：

- 第 27 章帮助选择 Graph API 或 Functional API。
- 第 28 章解释 Graph API 的核心概念。
- 第 29 章展示 Graph API 的使用模式。
- 第 30 章解释 Functional API 的概念与恢复语义。
- 本章把 Functional API 的常见工程模式集中整理成可执行手册。

读完本章后，读者应该能够用 Functional API 写出一个可恢复的 Agent workflow：它可以并发调用 task，可以 stream 进度，可以在错误后 resume，可以在工具执行前人工审核，可以用 checkpoint 保存短期记忆，也可以逐步接入长期记忆和现有框架。

## 本章小结

Use the Functional API 页面展示了 Functional API 的完整工程表面。它从最小 entrypoint 和 task 开始，逐步扩展到并行执行、Graph API 调用、子 workflow、streaming、retry、timeout、cache、错误恢复、human-in-the-loop、tool call review 和 memory。

真正掌握 Functional API，需要记住一个原则：entrypoint 组织流程，task 承载可恢复的工作单元。凡是耗时、不稳定、需要观察、可能并发、会产生副作用或影响 replay 的操作，都应被清晰地放到 task 边界内。然后用 checkpointer、thread id、`Command(resume=...)`、`entrypoint.final` 和 state history 把 workflow 变成可恢复、可审计、可扩展的 Agent 运行过程。

## 参考资料

- LangChain Docs: [Use the functional API](https://docs.langchain.com/oss/python/langgraph/use-functional-api)
- LangChain Docs: [Functional API overview](https://docs.langchain.com/oss/python/langgraph/functional-api)
- LangChain Docs: [Choosing between Graph API and Functional API](https://docs.langchain.com/oss/python/langgraph/choosing-apis)
- LangChain Docs: [Graph API overview](https://docs.langchain.com/oss/python/langgraph/graph-api)
- LangChain Docs: [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- LangChain Docs: [Streaming](https://docs.langchain.com/oss/python/langgraph/streaming)
- LangChain Docs: [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- LangChain Docs: [Memory](https://docs.langchain.com/oss/python/langgraph/add-memory)
