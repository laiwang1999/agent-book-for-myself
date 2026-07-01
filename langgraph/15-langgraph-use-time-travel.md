# 第 15 章 Time Travel：在 LangGraph 中回放与分叉执行历史

## 导读

这一章对应 LangGraph 官方文档中的 Use time-travel 页面。前面几章已经讲过 persistence、checkpointers、fault tolerance、streaming 和 interrupts：这些能力共同建立了一个事实，即 LangGraph 的一次执行不是瞬时消失的函数调用，而是一条可以被保存、观察、暂停和恢复的状态轨迹。

Time Travel 建立在这条状态轨迹之上。它允许开发者从过去的 checkpoint 重新执行后续节点，或者从过去的 checkpoint 派生出一条新的执行分支。换句话说，LangGraph 不只保存最终结果，也保存了“执行走到哪里、下一步该运行什么、当时 state 是什么”的中间历史。

本章的核心问题是：当一个 Agent 已经运行过一次之后，如何回到某个中间点，重新尝试后续路径，或者修改中间 state 后探索另一种结果。

## 15.1 本章要解决的问题

在真实 Agent 系统中，执行历史经常比最终答案更重要。

例如：

- LLM 在某一步生成了不理想的中间结果，希望只重跑后面的节点。
- 某个工具调用失败，希望从失败前的 checkpoint 重试。
- 人类审批后想比较“批准”和“拒绝”两条路径。
- 多轮表单中，前一个回答保持不变，只想修改后一个回答。
- 调试 subgraph 时，希望知道能不能回到子图内部的某一步。

Time Travel 提供两类能力：

| 能力 | 含义 | 典型用途 |
| --- | --- | --- |
| Replay | 从过去的 checkpoint 重新执行后续节点 | 重试、调试、复现实验 |
| Fork | 从过去的 checkpoint 修改 state，并创建新分支继续执行 | 尝试替代路径、人工修正中间状态 |

这两个能力都依赖 checkpoint。没有 checkpoint history，就没有可回到的历史位置。

## 15.2 Time Travel 的基本模型

LangGraph 的 time travel 可以理解为“从某个 checkpoint 继续运行”。Checkpoint 记录了当时的 state、config、下一步待执行节点等信息。当你从某个 checkpoint 恢复执行时，LangGraph 会跳过 checkpoint 之前已经完成的节点，只重新执行 checkpoint 之后的节点。

这有一个非常重要的工程含义：

| 执行位置 | Time Travel 时会发生什么 |
| --- | --- |
| checkpoint 之前的节点 | 不重新执行，结果已经保存在 checkpoint 中。 |
| checkpoint 之后的节点 | 重新执行，包括 LLM call、API request、tool call 和 interrupt。 |
| 最终 checkpoint | 如果已经没有 `next` 节点，重放基本没有实际动作。 |

因此，time travel 不是“读取缓存结果”，而是“沿着历史中间状态重新向前运行”。

```mermaid
flowchart LR
  A["节点 A 已执行"] --> B["Checkpoint"]
  B --> C["节点 B 待执行"]
  C --> D["节点 C 待执行"]
  B -. "Replay / Fork from here" .-> C
```

如果节点 B 包含 LLM 调用，那么 replay 可能得到不同结果；如果节点 B 调用外部 API，那么 API 会再次被调用；如果节点 B 包含 `interrupt()`，那么它会再次暂停并等待新的 `Command(resume=...)`。

## 15.3 Replay：从过去的 checkpoint 重新执行

Replay 的作用是从一个历史 checkpoint 重新运行后续节点。它适合回答这类问题：

- 如果从某一步重新跑，后面会不会得到同样结果？
- 某个失败是否可复现？
- 某个 LLM 输出是否具有随机性？
- 修复代码后，从旧 checkpoint 继续是否能走通？

官方文档给出的基本流程是：

1. 正常运行 graph。
2. 用 `get_state_history(config)` 获取 checkpoint history。
3. 找到想要 replay 的 checkpoint。
4. 用该 checkpoint 的 `config` 调用 `invoke(None, checkpoint_config)`。

简化后的代码结构是：

```python
history = list(graph.get_state_history(config))

before_joke = next(
    state for state in history
    if state.next == ("write_joke",)
)

replay_result = graph.invoke(None, before_joke.config)
```

这里的 `None` 表示不提供新的外部输入，而是让 graph 从 checkpoint 中保存的状态继续执行。

## 15.4 `get_state_history`：找到可以回到的位置

Time Travel 的第一步通常是查看 state history。`graph.get_state_history(config)` 会返回当前 thread 的历史 checkpoint。

官方文档特别提醒，history 是 reverse chronological order，也就是越新的 checkpoint 越靠前。因此调试时不要默认第一个就是最早状态。

一个实用的查看方式是打印每个 checkpoint 的 `next` 和 `checkpoint_id`：

```python
history = list(graph.get_state_history(config))

for state in history:
    print(
        f"next={state.next}, "
        f"checkpoint_id={state.config['configurable']['checkpoint_id']}"
    )
```

其中：

| 字段 | 含义 |
| --- | --- |
| `state.next` | 从这个 checkpoint 继续时，下一步要执行的节点。 |
| `checkpoint_id` | checkpoint 的唯一标识。 |
| `state.config` | 可用于 replay 或 fork 的运行配置。 |

在工程上，`next` 通常比 `checkpoint_id` 更适合人类定位，因为它直接表达“下一步将运行哪个节点”。

## 15.5 Replay 不是缓存读取

Replay 最容易被误解成“读取历史结果”。这不是它的语义。

当你从某个 checkpoint replay 时，checkpoint 之前的结果会被保留，但 checkpoint 之后的节点会重新执行。重新执行意味着：

- LLM call 会再次请求模型。
- Tool call 会再次运行。
- API request 会再次发出。
- `interrupt()` 会再次暂停。
- 随机逻辑可能产生不同结果。

因此，replay 适合调试和实验，但也要求你认真处理副作用。如果一个节点会发送邮件、创建订单、扣款、删除数据，那么 replay 可能重复触发这些动作。

这也是前面几章反复强调 idempotency 的原因。只要系统支持重试、恢复、interrupt 或 time travel，就必须把外部副作用设计成可控、可幂等、可审计。

## 15.6 Fork：从过去创建新的执行分支

Replay 是从过去重新跑；Fork 则是在过去的 checkpoint 上修改 state，并创建一条新的执行分支。

官方文档中的 fork 流程是：

1. 找到某个历史 checkpoint。
2. 调用 `graph.update_state(checkpoint_config, values=...)`。
3. 得到新的 `fork_config`。
4. 用 `graph.invoke(None, fork_config)` 从分支继续执行。

示例结构如下：

```python
before_joke = next(
    state for state in history
    if state.next == ("write_joke",)
)

fork_config = graph.update_state(
    before_joke.config,
    values={"topic": "chickens"},
)

fork_result = graph.invoke(None, fork_config)
```

如果原始执行中的 `topic` 是 `"socks in the dryer"`，fork 后可以把它改成 `"chickens"`，然后只重新执行后续的 `write_joke` 节点。

## 15.7 `update_state` 不会回滚原线程

Fork 中最重要的边界是：`update_state` 不会回滚原来的 thread。

它做的是创建一个新的 checkpoint，让执行历史从指定位置分叉。原来的执行历史仍然保留，新的分支拥有自己的后续状态。

可以把它理解为 Git 分支：

```mermaid
gitGraph
  commit id: "start"
  commit id: "topic=socks"
  branch fork
  checkout fork
  commit id: "topic=chickens"
  commit id: "write_joke again"
  checkout main
  commit id: "original result"
```

这个模型对 Agent 调试非常重要。你可以保留原始运行轨迹，同时从某个中间点尝试新的 state，不需要破坏已经发生的历史。

## 15.8 从特定节点分叉：`as_node`

`update_state` 不只是写入 state values。它还需要知道这些 values 应该被看作是哪个节点产生的更新，因为 LangGraph 会根据节点的 writer 和 reducer 规则来合并 state，并决定后续从哪里继续。

默认情况下，LangGraph 会根据 checkpoint 的 version history 推断 `as_node`。在从某个历史 checkpoint 分叉时，这个推断通常是正确的。

但有些场景需要显式指定：

| 场景 | 为什么需要 `as_node` |
| --- | --- |
| 并行分支 | 多个节点在同一步更新 state，LangGraph 可能无法判断最后更新者。 |
| 新 thread 初始化 | 没有执行历史，无法从历史推断更新来源。 |
| 跳过节点 | 想让 graph 认为某个后置节点已经运行过。 |

示例：

```python
fork_config = graph.update_state(
    before_joke.config,
    values={"topic": "chickens"},
    as_node="generate_topic",
)
```

这表示：把这次 state update 当作 `generate_topic` 节点产生的结果。于是执行会从 `generate_topic` 的后继节点继续，例如 `write_joke`。

## 15.9 Reducer 与 `update_state`

在 LangGraph 中，state 字段可能配置 reducer。Reducer 决定多次更新如何合并。例如 list 字段可能不是覆盖，而是追加。

当 `update_state` 应用 values 时，它会使用对应节点的 writer，包括 reducer 规则。这意味着 fork 时写入的内容不一定是简单覆盖。

例如，如果某个字段使用追加型 reducer：

```python
class State(TypedDict):
    value: Annotated[list[str], operator.add]
```

那么 `update_state(..., {"value": ["forked"]})` 的含义可能是把 `["forked"]` 合并进已有列表，而不是把原列表完全替换。

工程上要记住：fork 修改的是 graph state，但修改方式仍然遵守 graph 的 state 更新语义。不要把它当成绕过 LangGraph 的低层数据库写入。

## 15.10 Time Travel 与 Interrupts

如果 graph 使用 `interrupt()` 实现 human-in-the-loop，那么 time travel 会重新触发 interrupt。

原因很直接：time travel 会重新执行 checkpoint 之后的节点。如果重新执行的节点里包含 `interrupt()`，它就会再次暂停，等待新的 `Command(resume=...)`。

这带来一个很有用的能力：你可以从 interrupt 前的 checkpoint replay 或 fork，然后让人类给出不同答案。

例如第一次执行时：

1. `ask_human` 暂停并询问名字。
2. 用户用 `Command(resume="Alice")` 恢复。
3. 后续节点完成。

之后可以从 `ask_human` 之前 replay：

1. graph 再次运行到 `interrupt()`。
2. 系统再次等待人类输入。
3. 用户可以用 `Command(resume="Bob")` 给出不同回答。

这说明 interrupt 的回答不是不可修改的最终事实，而是可以在 checkpoint history 中被重新探索的分支点。

## 15.11 多个 Interrupt：从中间位置修改后续回答

当 graph 在多个节点中收集人工输入时，time travel 可以只改变后面的回答，而保留前面的回答。

例如一个表单流程：

```text
ask_name -> ask_age -> final
```

如果用户已经回答了 name 和 age，之后发现只想修改 age，就可以找到 `ask_name` 之后、`ask_age` 之前的 checkpoint，从那里 fork。

这样：

- `ask_name` 的结果会被保留。
- `ask_age` 会重新触发 interrupt。
- 用户可以提供新的 age。
- 后续节点基于新的 age 继续执行。

这类能力很适合长表单、多步骤审批、合同生成、用户资料补全等场景。它避免了从头重新问一遍，也避免了粗暴地直接改最终结果。

## 15.12 Subgraphs 中的 Time Travel 粒度

Subgraph 是 time travel 中最容易误判的部分。关键问题是：子图有没有自己的 checkpointer。

官方文档区分两种情况：

| 子图配置 | Time Travel 粒度 |
| --- | --- |
| 默认继承父图 checkpointer | 父图把整个 subgraph 当作一个 super-step，只能从父图层级回到子图之前。 |
| 子图设置 `checkpointer=True` | 子图拥有自己的 checkpoint history，可以从子图内部某一步 time travel。 |

默认情况下，subgraph 没有自己的独立 checkpoint history。父图只知道“运行了这个 subgraph node”，不记录子图内部每个节点可被 time travel 的细粒度位置。

因此，从父图的角度回到 subgraph 前面，会让整个 subgraph 从头重新执行。

## 15.13 继承 Checkpointer 的 Subgraph

默认 subgraph 会继承父 graph 的 checkpointer，但这不等于父图可以看到子图内部每个节点的 checkpoint。

在父图视角中，整个 subgraph 被看成一个 super-step。假设子图内部是：

```text
step_a -> step_b
```

父图看到的是：

```text
subgraph_node
```

如果从 `subgraph_node` 前面 fork，`step_a` 和 `step_b` 都会重新执行。你不能从父图 checkpoint 直接回到 `step_a` 和 `step_b` 之间。

这对包含 interrupt 的 subgraph 尤其重要。如果 `step_a` 和 `step_b` 都会询问用户，那么从父图层级 time travel 可能导致两个问题都重新触发。

## 15.14 拥有独立 Checkpointer 的 Subgraph

如果希望在 subgraph 内部做更细粒度的 time travel，就需要在编译 subgraph 时设置：

```python
subgraph = (
    StateGraph(State)
    .add_node("step_a", step_a)
    .add_node("step_b", step_b)
    .add_edge(START, "step_a")
    .add_edge("step_a", "step_b")
    .compile(checkpointer=True)
)
```

这样子图会拥有自己的 checkpoint history。开发者可以使用 `graph.get_state(config, subgraphs=True)` 访问 subgraph 的 state 和 checkpoint config，然后从子图内部某个 checkpoint fork。

示例结构是：

```python
parent_state = graph.get_state(config, subgraphs=True)
sub_config = parent_state.tasks[0].state.config

fork_config = graph.update_state(
    sub_config,
    {"value": ["forked"]},
)

result = graph.invoke(None, fork_config)
```

这时可以保留子图前一步的结果，只重新执行子图后续节点。例如保留 `step_a` 的回答，只重新触发 `step_b`。

## 15.15 Replay、Fork、Interrupt 的关系

Time Travel 与 Interrupts 的关系可以总结为一句话：checkpoint 决定回到哪里，interrupt 决定在哪里再次等待人类。

| 操作 | 对 interrupt 的影响 |
| --- | --- |
| Replay 到 interrupt 前 | interrupt 重新触发，需要新的 resume value。 |
| Replay 到 interrupt 后 | 已保存的 interrupt 结果保留，后续节点重新执行。 |
| Fork 到 interrupt 前并修改 state | 使用新 state 重新触发 interrupt。 |
| Fork 到两个 interrupt 之间 | 前一个回答保留，后一个 interrupt 重新触发。 |
| Fork 到最终 checkpoint | 通常没有后续节点可执行，效果有限。 |

这意味着 human-in-the-loop 流程不必是一次性的线性流程。只要 checkpoint 设计清楚，就可以从不同人工决策点重新进入系统。

## 15.16 工程风险：副作用会再次发生

Time Travel 的最大风险来自副作用。由于 checkpoint 之后的节点会重新执行，任何外部动作都有可能重复发生。

高风险动作包括：

- 发送邮件、短信、通知。
- 创建订单、发起支付、退款。
- 写入数据库中的业务记录。
- 调用不可幂等的外部 API。
- 修改第三方系统状态。

因此，使用 time travel 的 graph 应遵守几条规则：

| 规则 | 解释 |
| --- | --- |
| 外部动作使用 idempotency key | 同一个业务动作重复调用时只产生一次效果。 |
| 把审批和执行拆成不同节点 | 方便从审批前 replay，而不重复执行外部动作。 |
| 在 state 中保存外部资源 ID | replay 时可以识别已经创建的资源。 |
| 对不可重复动作设置保护 | 例如执行前检查状态或人工确认。 |
| 调试环境与生产环境隔离 | 避免 replay 时触发真实业务副作用。 |

Time Travel 是调试和探索能力，不应该成为绕过业务一致性设计的理由。

## 15.17 适合使用 Time Travel 的场景

Time Travel 特别适合这些 Agent 工程场景：

| 场景 | 使用方式 |
| --- | --- |
| LLM 输出调试 | 从模型调用前 replay，观察不同输出。 |
| 工具调用失败重试 | 从失败节点前 checkpoint replay。 |
| 人工审批路径比较 | 从审批前 fork，分别尝试 approve / reject。 |
| 多步骤表单修正 | 从某个问题前 fork，只重新询问后续问题。 |
| Agent 评测 | 固定前半段 state，比较不同后续策略。 |
| 生产问题复盘 | 根据 checkpoint history 定位状态如何演化。 |
| Subgraph 调试 | 给子图独立 checkpointer，回到子图内部节点。 |

从系统设计角度看，Time Travel 把 Agent 从“黑盒的一次性执行”变成“可回放、可分叉、可复盘的状态机”。

## 15.18 本章在整组资料中的位置

Time Travel 是 persistence 能力的上层用法。它不直接替代 checkpointer，而是消费 checkpointer 保存的历史。

它和前面章节的关系是：

- Persistence 提供状态保存的基础。
- Checkpointers 决定 checkpoint 存储在哪里、如何读取。
- Fault tolerance 让失败后可以从 checkpoint 恢复。
- Interrupts 让人工输入成为可暂停和可重新触发的控制点。
- Time Travel 让历史 checkpoint 可以被 replay 和 fork。
- Subgraphs 决定 checkpoint 粒度能否进入子图内部。

因此，学习 Time Travel 之后，读者应该开始用“状态轨迹”而不是“函数调用”理解 LangGraph。

## 本章小结

LangGraph 的 Time Travel 建立在 checkpoint history 之上，主要提供 Replay 和 Fork 两种能力。Replay 从过去的 checkpoint 重新执行后续节点；Fork 则先用 `update_state` 修改过去 checkpoint 上的 state，再创建新的执行分支继续运行。

使用 Time Travel 时要记住三个关键点。第一，它不是缓存读取，checkpoint 之后的 LLM call、API request、tool call 和 interrupt 都会重新执行。第二，`update_state` 不会回滚原 thread，而是创建新的分支 checkpoint。第三，subgraph 的 time travel 粒度取决于子图是否拥有自己的 checkpointer。工程上，所有 checkpoint 之后可能重复执行的副作用都必须被认真设计成幂等或可控。

## 参考资料

- LangChain Docs: [Use time-travel](https://docs.langchain.com/oss/python/langgraph/use-time-travel)
- LangChain Docs: [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- LangChain Docs: [Checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers)
- LangChain Docs: [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- LangChain Docs: [Subgraphs](https://docs.langchain.com/oss/python/langgraph/subgraphs)
