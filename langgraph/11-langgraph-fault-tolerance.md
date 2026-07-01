# 第 11 章 Fault Tolerance：让 LangGraph 节点失败后可重试、可超时、可恢复

## 导读

这一章对应 LangGraph 官方文档中的 Fault tolerance 页面。前面几章已经讲了 persistence、checkpointers 和 stores：它们让 Agent 的状态可以被保存、恢复和跨 thread 复用。本章关注另一个生产级问题：当某个节点失败时，系统应该如何响应。

真实 Agent 经常会调用外部 API、LLM、数据库、工具服务和人工审核系统。任何一个节点都可能因为网络抖动、服务慢、参数错误、模型输出异常或外部系统不可用而失败。LangGraph 为节点级故障提供三类可组合机制：retries、timeouts 和 error handlers。它们按固定顺序工作：节点尝试失败后，先由 retry policy 决定是否重试；重试耗尽后，才运行 error handler 进行恢复或补偿。

## 11.1 本章要解决的问题

Fault tolerance 要解决的是“节点失败后怎么办”。这个问题不能只靠一个 try/except 解决，因为不同失败类型需要不同策略。

| 故障场景 | 合适机制 |
| --- | --- |
| 外部 API 偶发 5xx | Retry policy 自动重试。 |
| 节点执行时间过长 | Timeout 限制单次 attempt 时长。 |
| 重试耗尽后仍失败 | Error handler 执行恢复、补偿或路由。 |
| 进程收到 SIGTERM | Graceful shutdown 在 superstep 边界停止并保存 checkpoint。 |
| 并行 map-reduce 中某些 item 很慢 | Dynamic timeout with `Send` 为单次派发设置更严格限制。 |
| 需要统一默认策略 | `set_node_defaults()` 配置 graph-wide defaults。 |

本章的核心是建立故障处理层次：先判断是否可重试，再限制单次尝试时间，最后决定是否补偿、路由或失败退出。

## 11.2 三个机制的组合顺序

官方文档给出的组合顺序很明确：

```text
node attempt raises exception
        ↓
retry policy decides whether to retry
        ↓
retries exhausted
        ↓
error handler runs
```

Timeout 也会产生异常。节点 attempt 超时后，LangGraph 会抛出 `NodeTimeoutError`，清除这次失败 attempt 的 writes，然后交给 retry policy 判断是否重试。

这意味着三者不是平行关系，而是一个有序链条：

| 机制 | 发生时机 | 作用 |
| --- | --- | --- |
| Timeout | 单次 attempt 执行期间 | 限制节点执行时间，避免无限等待。 |
| Retry policy | attempt 抛出异常后 | 判断是否重新运行该节点 attempt。 |
| Error handler | 重试耗尽或无 retry policy 时 | 执行恢复、补偿、状态更新或路由。 |

这个顺序很重要。Error handler 不应该替代 retry；retry 也不应该处理需要补偿的业务失败。二者职责不同。

## 11.3 Retries：处理临时失败

Retry policy 会根据异常类型和 backoff 设置自动重新运行失败节点。最基本的用法是在 `add_node` 时传入：

```python
from langgraph.types import RetryPolicy

builder.add_node(
    "call_api",
    call_api,
    retry_policy=RetryPolicy(max_attempts=3),
)
```

这里的 `max_attempts` 包含第一次尝试。`max_attempts=3` 表示最多执行三次：第一次执行，加两次重试。

Retry 适合临时失败，例如：

- 网络短暂不可用。
- 外部服务偶发 5xx。
- rate limit 或临时过载。
- LLM provider 短时间响应失败。

Retry 不适合确定性错误，例如 schema 错误、代码 bug、参数类型错误。如果这类错误反复重试，只会浪费时间并掩盖真正问题。

## 11.4 默认 Retry 行为

LangGraph 默认的 `retry_on` 使用 `default_retry_on`。它不会重试一些明显更像代码或输入错误的异常，例如：

- `ValueError`
- `TypeError`
- `ArithmeticError`
- `ImportError`
- `LookupError`
- `NameError`
- `SyntaxError`
- `RuntimeError`
- `ReferenceError`
- `StopIteration`
- `StopAsyncIteration`
- `OSError`

对于常见 HTTP 库，例如 `requests` 和 `httpx`，默认策略只会重试 5xx 状态码。`NodeTimeoutError` 默认是可重试的。

这套默认策略体现了一个原则：只重试可能因外部临时条件恢复的失败，不重试大概率由程序或输入导致的失败。

## 11.5 RetryPolicy 参数

`RetryPolicy` 的主要参数包括：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `max_attempts` | `3` | 最大尝试次数，包含第一次尝试。 |
| `initial_interval` | `0.5` | 第一次重试前等待秒数。 |
| `backoff_factor` | `2.0` | 每次重试后等待间隔的倍增因子。 |
| `max_interval` | `128.0` | 两次重试之间的最大等待秒数。 |
| `jitter` | `True` | 是否加入随机抖动，避免大量请求同时重试。 |
| `retry_on` | `default_retry_on` | 哪些异常应该重试，可以是异常类型、异常序列或判断函数。 |

生产环境中，`jitter` 很重要。没有 jitter 时，如果许多 run 同时失败并同时重试，可能形成重试风暴，对下游服务造成更大压力。

## 11.6 自定义 Retry 逻辑

可以通过 `retry_on` 自定义哪些异常应该重试。官方文档建议可以导入 `default_retry_on` 并扩展默认行为：

```python
from langgraph.types import RetryPolicy, default_retry_on

def custom_retry_on(exc: BaseException) -> bool:
    if isinstance(exc, MyCustomError):
        return False
    return default_retry_on(exc)
```

这适合业务系统中区分错误语义。例如：

- 第三方 API 返回“临时不可用”可以重试。
- 返回“用户无权限”不应该重试。
- 返回“参数不合法”不应该重试。
- 返回“库存锁冲突”可能可以重试。

Retry 设计应该基于错误语义，而不是简单地“所有异常都重试”。

## 11.7 Inspect Retry State：根据 attempt 切换 fallback

节点内部可以通过 `runtime.execution_info` 查看当前 attempt 信息。最常见的是 `node_attempt`，它从 1 开始计数。

这让节点可以在第一次尝试失败后切换 fallback：

```python
def my_node(state: State, runtime: Runtime) -> State:
    if runtime.execution_info.node_attempt > 1:
        return {"result": call_fallback_api()}
    return {"result": call_primary_api()}
```

`execution_info` 还包含：

| 字段 | 含义 |
| --- | --- |
| `node_attempt` | 当前尝试次数。 |
| `node_first_attempt_time` | 第一次尝试开始时间。 |
| `thread_id` | 当前 thread ID，没有 checkpointer 时为 `None`。 |
| `run_id` | 当前 run ID。 |
| `checkpoint_id` | 当前 execution 的 checkpoint ID。 |
| `task_id` | 当前 task ID。 |

即使没有 retry policy，`execution_info` 也可用，此时 `node_attempt` 默认为 1。

## 11.8 Timeouts：限制单次节点尝试

Timeout 用来限制单个 node attempt 的执行时长。它可以是秒数、`timedelta`，也可以是 `TimeoutPolicy`。

注意两个关键限制：

- Per-node timeouts 需要 `langgraph>=1.2`。
- Node timeouts 只适用于 async nodes。Sync nodes 配置 timeout 会在 compile 时被拒绝。

如果有阻塞 I/O，应把它包装到 async node 中，例如使用 `asyncio.to_thread`。这说明 timeout 不是魔法中断，它依赖 async 运行模型才能可靠取消 attempt。

## 11.9 Run Timeout 与 Idle Timeout

`TimeoutPolicy` 支持两类 timeout：

| 类型 | 含义 | 是否会刷新 |
| --- | --- | --- |
| `run_timeout` | 单次 attempt 的硬性 wall-clock 上限 | 不会刷新 |
| `idle_timeout` | 节点停止产生可观察进展后的上限 | 有进展时会刷新 |

`run_timeout` 适合限制“总时间不能超过多少”。例如模型调用最多 120 秒。

`idle_timeout` 适合长任务，只要任务持续产出进展就允许继续。它会在节点产生 progress signal 时重置计时。

两者可以同时设置，哪个先触发就取消 attempt。

## 11.10 Progress Signals 与 Heartbeat

在默认 `refresh_on="auto"` 下，以下动作会刷新 idle clock：

- State writes。
- Stream output。
- Child-task scheduling。
- Runtime stream-writer calls。
- LangChain callback events，例如 LLM token、tool call、chain start/end。

如果希望更严格地定义“进展”，可以使用 `refresh_on="heartbeat"`，让 idle timeout 只由显式 `runtime.heartbeat()` 刷新。

这对某些节点很有用：如果子组件很吵，不断产生日志或 callback，但真正业务没有进展，默认 auto 可能会误以为节点仍在健康推进。Heartbeat mode 可以让开发者主动定义什么才算进展。

对于长期批处理任务，可以在每个 batch 处理后调用：

```python
runtime.heartbeat()
```

即使没有配置 idle timeout，`runtime.heartbeat()` 也是 no-op，因此可以安全调用。

## 11.11 NodeTimeoutError：超时也是可处理异常

Timeout 触发后，LangGraph 会抛出 `NodeTimeoutError`。这个错误包含结构化上下文：

| 字段 | 含义 |
| --- | --- |
| `node` | 超时节点名称。 |
| `elapsed` | 超时前已经经过的秒数。 |
| `kind` | `"idle"` 或 `"run"`。 |
| `idle_timeout` | 配置的 idle timeout。 |
| `run_timeout` | 配置的 run timeout。 |

`NodeTimeoutError` 默认可重试。结合 timeout 和 retry policy 时，每次新 attempt 会重新开始 timeout 计时，超时 attempt 的 writes 会被清除，避免失败结果污染后续重试。

## 11.12 Dynamic Timeouts with Send

使用 `Send` 动态派发节点时，可以在 `Send` 上直接传入 timeout，覆盖目标节点的静态 timeout。

这对 map-reduce、批处理和动态 fan-out 很有价值。例如同一个 `process_item` 节点默认可以运行较久，但某些 item 希望用更严格的 idle timeout：

```python
Send("process_item", {"item": item}, timeout=TimeoutPolicy(idle_timeout=15))
```

如果 `Send` 没有指定 timeout，就使用目标节点在 `add_node` 时设置的 timeout。

## 11.13 Error Handlers：重试耗尽后的恢复函数

Error handler 在节点失败且所有 retry 耗尽后运行。它接收当前 state，并可以返回 state update 或 `Command`，从而把流程路由到其他节点。

这类机制适合补偿流程，也就是 Saga pattern。例如支付节点失败后，可以更新状态为 compensated，然后进入 finalize，而不是让整个 graph 崩溃。

Error handler 的职责不是“再试一次”，而是“决定失败后如何收尾或恢复”。

典型策略包括：

- 写入失败状态。
- 路由到人工审核。
- 执行补偿节点。
- 降级到备用服务。
- 结束流程并返回可解释错误。

## 11.14 NodeError：把失败上下文传给 Handler

Error handler 可以通过类型注解接收 `NodeError`：

```python
def my_handler(state: State, error: NodeError) -> Command:
    ...
```

`NodeError` 是一个 frozen dataclass，包含：

| 字段 | 含义 |
| --- | --- |
| `node` | 失败节点名称。 |
| `error` | 节点抛出的原始异常。 |

这个上下文很重要。没有 `NodeError`，handler 只能知道“失败了”；有了它，handler 可以知道哪个节点失败、失败原因是什么，从而选择不同补偿路径。

## 11.15 用 Command 做补偿路由

Error handler 可以返回 `Command(update=..., goto=...)`。这让失败处理不仅能更新 state，还能改变 graph 下一步。

例如：

```text
reserve_inventory -> charge_payment
```

如果 `charge_payment` 重试耗尽，可以：

- 更新 state：记录支付补偿状态。
- 路由到 `finalize`：结束或进入后续收尾节点。

这比单纯抛异常更工程化。它把失败变成 graph 中的一条显式路径，而不是隐藏在异常栈里。

## 11.16 Resume-safe Failures

官方文档强调：failure provenance 会被 checkpoint。也就是说，如果节点失败后、handler 完成前，graph 被 interrupt 或进程崩溃，恢复时 handler 仍然能看到同一个 `NodeError` 上下文。

这和 checkpointer 章节密切相关。因为失败上下文也需要被保存，系统才能保证恢复后继续执行同一条错误处理路径。

这对于生产系统非常重要。否则可能出现：

- 节点失败了，但恢复后忘记为什么失败。
- handler 重新执行时拿不到原始异常上下文。
- 补偿流程无法判断应该补偿什么。

## 11.17 `interrupt()` 不进入 Error Handler

`interrupt()` 和普通异常不同。官方文档明确说明，`interrupt()` raised inside a node 不会路由到 error handler。

Interrupt 使用 `GraphBubbleUp` 机制暂停 graph，用于 human-in-the-loop。它会绕过 retry policies 和 error handlers，正常暂停执行。

这一区分很关键：

| 机制 | 含义 |
| --- | --- |
| Exception | 节点失败，需要 retry 或 error handler。 |
| `interrupt()` | 主动暂停，等待人类输入，不是失败。 |

不要把 human-in-the-loop 误当成错误处理，也不要指望 error handler 捕获 `interrupt()`。

## 11.18 Subgraph Failures

如果某个节点包装了 subgraph，而 subgraph 抛出未处理异常，这个异常会浮到父节点。如果父节点配置了 error handler，handler 会收到 subgraph 异常。

这说明 subgraph 的失败边界取决于它如何被父图调用。父图可以把 subgraph 看作一个节点，并在该节点层面配置 retry、timeout 或 error handler。

工程上，应明确：

- subgraph 内部是否自己处理错误。
- 父节点是否需要对整个 subgraph 做补偿。
- subgraph 的错误是否应该暴露给上层。
- retry subgraph 是否会重复外部副作用。

## 11.19 Graph Defaults：统一配置节点策略

如果每个节点都重复写 `retry_policy=`、`error_handler=`、`timeout=` 或 `cache_policy=`，很容易出错。LangGraph 提供 `set_node_defaults()` 配置 graph-wide defaults。

Per-node values 会覆盖 defaults。Defaults 在 compile 时解析，因此可以在 `add_node()` 前后任意顺序调用。

这适合团队项目中的统一策略，例如：

- 所有外部 API 节点默认重试 3 次。
- 所有 async 节点默认 run timeout 30 秒。
- 所有普通节点默认使用 catch-all error handler。
- 某些关键节点单独覆盖默认策略。

需要注意的是，defaults 不会被 subgraphs 继承。每个 graph 都维护自己的 defaults。

## 11.20 Default Error Handler 的边界

Default error handler 对 catch-all recovery 很有用，但它有边界。

官方文档说明，不同 defaults 对普通节点和 error-handler nodes 的适用范围不同：

| Default 参数 | 普通节点 | Error-handler nodes | 原因 |
| --- | --- | --- | --- |
| `retry_policy` | 适用 | 适用 | Handler 也可能遇到临时失败。 |
| `timeout` | 适用 | 适用 | Handler 卡住时也应取消。 |
| `error_handler` | 适用 | 不适用 | Handler 不应该捕获自己。 |
| `cache_policy` | 适用 | 不适用 | 缓存 handler 结果不安全。 |

这体现了一个重要安全原则：错误处理代码本身不能无限自我捕获，否则可能形成递归故障或隐藏真正失败。

## 11.21 Functional API 中的 Fault Tolerance

Functional API 也支持类似机制。`@task` 和 `@entrypoint` 可以设置 `timeout=` 和 `retry_policy=`。

其行为与 Graph API 的 `add_node` 一致：

- timeout 时抛出 `NodeTimeoutError`。
- 失败 attempt 的 buffered writes 会被清除。
- retry policy 决定是否重试。

这说明 fault tolerance 不是 Graph API 独有能力，而是 LangGraph 运行时能力。

## 11.22 Graceful Shutdown：在 Superstep 边界安全停止

Graceful shutdown 用于在外部系统要求停止时，让 graph 在当前 superstep 完成后停止，并保存可恢复 checkpoint。

典型场景包括：

- 进程收到 SIGTERM。
- 容器平台要回收实例。
- supervisor 要重启服务。
- 需要停止当前 run 但不丢失已完成工作。

实现方式是创建 `RunControl`，在需要停止时调用 `request_drain()`。如果还有后续 supersteps，graph 会抛出 `GraphDrained(reason)`，表示它已经安全停止并保存 checkpoint。之后可以使用相同 config 调用：

```python
graph.invoke(None, config)
```

恢复 drained run。

## 11.23 Drain 的语义

Drain 是 cooperative 的。它不会抢占正在运行的节点，只在 superstep 边界生效。

| 场景 | 行为 |
| --- | --- |
| 节点正在执行 | 节点先运行完成，drain 在下一个 superstep 生效。 |
| 节点正在 retry | Retry 循环先执行到成功或耗尽，再 drain。 |
| graph 同一 tick 自然结束 | 正常返回，可以查看 `control.drain_requested` 区分。 |
| 还有后续 supersteps | 抛出 `GraphDrained(reason)`，并保存 checkpoint。 |
| subgraph 请求 drain | `GraphDrained` 冒泡到父图，并在父图边界停止。 |

如果节点内部希望感知 drain 请求，可以通过 `runtime.drain_requested` 和 `runtime.drain_reason` 判断，并在节点内跳过昂贵工作或返回最小结果。

这适合长节点在收到停机信号后尽快收尾。

## 11.24 Fault Tolerance 的限制

官方文档列出了几个限制：

- Timeouts 只适用于 async nodes。
- 每个 node 最多只能有一个 `error_handler`。
- 如果 error handler 自己抛异常，会像没有 handler 一样向外传播。
- `set_node_defaults` 不会被 subgraphs 继承。

这些限制都很实际。尤其是 handler failure 会继续向外传播，提醒开发者：补偿逻辑本身也要简单、可靠、可测试。

## 11.25 本章在整组资料中的位置

Checkpointers 章节解释了恢复依赖的底层状态保存机制，Stores 章节解释了长期记忆，本章则补齐了“节点失败后如何响应”的运行时策略。

这三者结合起来，LangGraph 才能支撑生产级 Agent：

- Checkpointer 保存执行状态。
- Retry 和 timeout 控制节点尝试。
- Error handler 把失败变成恢复路径。
- Graceful shutdown 在进程停止时保存可恢复边界。
- Store 保存跨 thread 的长期知识。

后续学习 interrupts、time travel 和 memory 时，可以把本章作为故障处理基础。

## 本章小结

LangGraph 的 fault tolerance 由 retries、timeouts、error handlers、graph defaults、Functional API 支持和 graceful shutdown 组成。节点失败时，系统先根据 retry policy 决定是否重试；如果 attempt 超时，会抛出 `NodeTimeoutError` 并清除失败 writes；重试耗尽后，error handler 可以通过 state update 或 `Command` 执行补偿和路由。`set_node_defaults()` 可以统一配置节点策略，`RunControl` 和 drain 机制则允许 graph 在 superstep 边界安全停止并恢复。

工程上，可靠的 Agent 不应该只依赖“出错就重试”。应该区分临时故障、超时、业务失败、需要补偿的失败、人工暂停和进程关闭。LangGraph 提供的是一组可组合机制，让这些情况都能成为显式、可恢复、可调试的流程。

## 参考资料

- LangChain Docs: [Fault tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)
- LangChain Docs: [Checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers)
- LangChain Docs: [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- LangChain Docs: [Time travel](https://docs.langchain.com/oss/python/langgraph/time-travel)
- LangChain Docs: [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- LangGraph Reference: [NodeTimeoutError](https://reference.langchain.com/python/langgraph/errors/#langgraph.errors.NodeTimeoutError)
- LangGraph Reference: [NodeError](https://reference.langchain.com/python/langgraph/errors/#langgraph.errors.NodeError)
