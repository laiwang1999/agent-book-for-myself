# 第 19 章 Backward Compatibility：升级 LangGraph 生产代码时保护旧线程

## 导读

这一章对应 LangGraph 官方文档中的 Backward compatibility 页面。前面的章节已经讲了 persistence、checkpoints、interrupts、time travel、subgraphs 和 testing；这些能力让 graph 可以长期运行、暂停、恢复、回放和调试。进入生产之后，另一个问题会变得非常现实：代码会不断变化，但旧线程的 checkpoint 还在。

LangGraph 的关键语义是：线程恢复时会使用“最新部署的 graph code”去运行“之前持久化下来的 state”。这和某些 workflow engine 不同；LangGraph 不会把一次运行固定在启动时的代码版本上。好处是 bug fix 能立即作用到旧线程；风险是新代码可能读不懂旧 checkpoint，或者把旧线程带进新的业务流程。

本章要讲清楚：当你修改 graph code、state schema、node name、business flow 或 Functional API entrypoint 时，如何判断是否兼容已有的 in-flight runs。

## 19.1 本章要解决的问题

在生产系统中，Agent 线程可能处于多种状态：

- 已完成。
- 正在运行。
- 因 interrupt 暂停等待人工输入。
- 因错误停在某个 checkpoint。
- 等待下一轮用户消息。

当你部署新版本代码时，这些线程不会自动保留旧代码。它们下一次恢复时，会进入新代码。

因此，每次修改 graph 都要问：

| 问题 | 为什么重要 |
| --- | --- |
| 旧 checkpoint 还能被新 state schema 读取吗 | 否则恢复时会加载失败。 |
| 旧 checkpoint 保存的 node name 还存在吗 | 否则线程不知道从哪里继续。 |
| 旧线程是否应该走新业务逻辑 | 技术上可运行，不代表业务上应该改变。 |
| Functional API 中 task / interrupt 顺序是否变了 | 位置匹配错位会导致错误 replay。 |
| 是否还有线程停在将被删除的节点或字段上 | 删除前必须确认 drain。 |

Backward compatibility 不是文档版本管理问题，而是持久化状态和最新代码之间的运行时合同。

## 19.2 LangGraph 的升级语义

官方文档强调：LangGraph 会把最新部署的 graph 应用于所有线程，包括新线程和从 checkpoint 恢复的旧线程。

这意味着：

```mermaid
flowchart LR
  A["旧版本代码创建 checkpoint"] --> B["checkpoint 存在 checkpointer 中"]
  C["部署新版本代码"] --> D["旧 thread resume"]
  B --> D
  D --> E["新代码读取旧 state 并继续执行"]
```

这带来两个结果：

1. Bug fix 可以自然应用到未完成线程。
2. Breaking change 也会自然伤害未完成线程。

所以，部署 LangGraph 代码时，不能只看新请求是否通过测试。还要考虑旧 checkpoint 是否仍然能被新代码解释。

## 19.3 三类兼容性问题

官方文档把兼容性风险分为三类：

| 类别 | 发生频率 | 典型问题 |
| --- | --- | --- |
| Technical compatibility | 最常见 | 新代码无法加载旧 state，或找不到旧 node name。 |
| Business compatibility | 较少但影响大 | 旧线程技术上能运行，却不应该被套用新业务逻辑。 |
| Non-determinism | 主要影响 Functional API | `@task`、`interrupt` 或非确定性代码导致 replay 错位。 |

这三类问题的判断层级不同。

技术兼容问的是“能不能运行”；业务兼容问的是“该不该按新规则运行”；非确定性问的是“恢复和 replay 时还能不能按原来的顺序解释历史结果”。

## 19.4 Technical Compatibility：新代码能否读取旧 Checkpoint

Technical compatibility 可以理解为 graph code 和 checkpoint data 之间的 API 兼容性。

当一个 thread 恢复时，LangGraph 会：

1. 从 checkpointer 反序列化保存的 state。
2. 根据 checkpoint 中记录的信息调度到某个 node。
3. 期望 node 返回符合当前 state schema 的更新。

因此，只要你破坏了这些合同，旧线程就可能恢复失败。

常见技术破坏包括：

| 变更 | 为什么会破坏 |
| --- | --- |
| Rename node | checkpoint 可能记录旧 node name，恢复时找不到。 |
| Remove node | 停在该节点或即将进入该节点的线程无法继续。 |
| Rename state key | 旧 checkpoint 仍保存旧 key，下游节点可能读不到新 key。 |
| Remove state key | 旧 checkpoint 或旧路径依赖该字段。 |
| 添加必填字段且无默认值 | 旧 checkpoint 不包含新字段，schema 不满足。 |
| 收紧字段类型 | 旧数据可能不符合新类型。 |

把它类比成微服务会更容易理解：checkpoint 是旧客户端发来的请求体，新的 graph code 是新服务端。如果你删掉字段、改名接口、收紧类型，旧请求就会失败。

## 19.5 Node Name 是持久化合同的一部分

在 LangGraph 中，node name 不只是内部实现细节。旧 checkpoint 可能保存“下一步要进入哪个 node”或“在哪个 node 暂停”。如果删除或重命名这个 node，恢复时就没有地方可去。

特别危险的场景包括：

- thread 在 interrupt 时暂停在某个 node。
- conditional edge 已经 checkpoint 了下一步目标。
- time travel 或 partial execution 依赖某个 node name。
- subgraph 中某个节点在 checkpoint history 中出现。

因此，生产 graph 中的 node name 应该像 API 路由一样谨慎对待。不要因为代码重构就随手改名。

更稳妥的做法是：

1. 新增新 node。
2. 保留旧 node 一段时间。
3. 让新线程走新 node，旧线程继续能恢复旧 node。
4. 确认没有 in-flight threads 依赖旧 node 后再删除。

## 19.6 Edge Topology 的兼容性边界

官方文档指出：edge topology 本身不会持久化在 checkpoint 中。因此，在节点仍然存在的前提下，添加、删除或重定向 edges 通常对 in-flight threads 是安全的。

但有一个重要例外：如果线程已经被 checkpoint 到“即将进入某个旧 node”，而这个 node 被重命名或删除，就会失败。

可以理解为：

| 变更 | 通常是否安全 | 条件 |
| --- | --- | --- |
| 添加 edge | 安全 | 节点仍存在。 |
| 删除 edge | 通常安全 | 已 checkpoint 的目标 node 仍存在。 |
| 重定向 edge | 通常安全 | 业务语义另行判断。 |
| 重命名 node | 不安全 | 旧 checkpoint 可能引用旧名。 |
| 删除 node | 不安全 | 旧 checkpoint 可能停在该节点。 |

这也是为什么兼容性不能只看 graph 拓扑图。真正危险的是 checkpoint 中已经保存的运行位置。

## 19.7 State Schema 的安全演进

State schema 是另一类持久化合同。旧 checkpoint 保存的是旧 state；新代码必须能接受它。

官方推荐的模式包括：

新增字段时，把字段设为可选：

```python
from typing import NotRequired
from typing_extensions import TypedDict

class State(TypedDict):
    messages: list
    summary: NotRequired[str]
```

或者使用 `Optional[...] = None` 这样的默认语义，让旧 checkpoint 即使没有该字段也能继续执行。

删除字段时，不要立即从 schema 中删除。先把它视为 deprecated field：节点不再读它，但 schema 仍允许它存在。等确认旧 checkpoint 不再携带或不再需要它，再删除。

重命名字段时，使用 add-then-remove 策略：

1. 添加新字段。
2. 保留旧字段。
3. 一段时间内双读或双写。
4. 迁移或等待旧线程 drain。
5. 最后删除旧字段。

## 19.8 让 Node 函数容忍旧 State

除了 schema 定义，node function 本身也要容忍旧 state。

安全写法：

```python
summary = state.get("summary")
```

危险写法：

```python
summary = state["summary"]
```

如果 `summary` 是新加字段，旧 checkpoint 不一定包含它。直接索引会在旧线程恢复时抛错。

同样，处理类型变化时也要保守。例如某字段过去是字符串，现在想改成结构化对象，可以先写兼容解析：

```python
raw = state.get("profile")
if isinstance(raw, str):
    profile = {"text": raw}
else:
    profile = raw or {}
```

不要指望所有旧 checkpoint 都天然符合最新设计。持久化系统会忠实保存过去的状态，也会忠实暴露过去的设计债务。

## 19.9 Rename Through Add-Then-Remove

在生产系统中，重命名其实是“新增 + 迁移 + 删除”，不是一次性替换。

以 state key 为例，如果要把 `summary` 改成 `conversation_summary`：

| 阶段 | 做法 |
| --- | --- |
| 第 1 阶段 | 新增 `conversation_summary`，保留 `summary`。 |
| 第 2 阶段 | 节点读取时优先新字段，旧字段作为 fallback。 |
| 第 3 阶段 | 写入时双写，或把旧字段迁移到新字段。 |
| 第 4 阶段 | 观察没有旧线程依赖 `summary`。 |
| 第 5 阶段 | 删除旧字段和兼容逻辑。 |

Node name 也类似。如果要把 `triage` 改成 `classify_request`，更稳的是先增加新节点并保留旧节点。旧线程仍能恢复到 `triage`；新线程可以走 `classify_request`。

这会让代码在一段时间内显得冗余，但它换来的是生产升级的连续性。

## 19.10 Detecting In-Flight Threads：删除前先确认

在删除 node 或 state key 之前，需要知道是否还有线程依赖它。

官方文档说明，LangGraph 本身不维护一个通用的 thread state 搜索索引，具体方式取决于运行环境。

如果部署在 LangSmith / Agent Server 上，可以使用 thread search 按状态过滤：

| Status | 含义 |
| --- | --- |
| `idle` | 当前空闲，等待后续输入或恢复。 |
| `busy` | 正在运行。 |
| `interrupted` | 被 interrupt 暂停。 |
| `error` | 运行出错。 |

可以批量查询 `interrupted` 或 `busy` threads，再结合 metadata 过滤缩小范围。

如果已有具体 `thread_id`，可以直接检查：

```python
graph.get_state(config)
graph.get_state_history(config)
```

`get_state` 能看最新 checkpoint、当前暂停节点和 pending interrupts；`get_state_history` 能看完整 checkpoint history。

## 19.11 Tracing：确认节点是否仍在被使用

如果不是只检查某一个 thread，而是要判断某个节点或字段是否已经不再被生产流量使用，tracing 更有价值。

LangSmith tracing 可以观察生产中哪些 nodes 被进入和退出。相比猜测“应该没人用了”，trace 是更可靠的证据。

删除旧 node 或旧兼容字段前，建议至少确认：

- Agent Server thread list 中没有相关 `busy` / `interrupted` 线程。
- tracing 中一段时间内没有旧 node activity。
- error threads 中没有因为旧 state schema 导致的恢复失败。
- 对关键业务线程做抽样 `get_state` / `get_state_history` 检查。

兼容性删除应该由观测数据驱动，而不是只靠代码搜索。

## 19.12 Business Compatibility：能跑不代表该跑新流程

有些变更技术上完全兼容，但业务上不应该 retroactively apply 给旧线程。

官方文档举了一个流程例子：

```text
intake -> triage -> respond
```

后来你想在 `triage` 和 `respond` 之间加入 `policy_check`：

```text
intake -> triage -> policy_check -> respond
```

技术上，旧线程可能可以从 `triage` 之后继续运行新边。但业务上，如果旧线程已经通过了旧 triage 逻辑，你可能希望它继续走旧路径，而不是突然插入新的 policy check。

这类问题就是 Business compatibility：旧线程是否应该保持旧业务语义。

## 19.13 用 Flow Version 固化业务语义

官方推荐的业务兼容模式是：在线程开始时写入行为版本，然后用 conditional edge 按版本分支。

核心结构：

```python
from typing import NotRequired
from typing_extensions import TypedDict

class State(TypedDict):
    request: str
    flow_version: NotRequired[int]
    response: NotRequired[str]

def intake(state: State) -> dict:
    return {"flow_version": state.get("flow_version", 2)}

def after_triage(state: State) -> str:
    if state.get("flow_version", 1) >= 2:
        return "policy_check"
    return "respond"
```

新线程从 `intake` 开始，会写入 `flow_version=2`，因此走 `policy_check`。旧线程如果已经越过 `intake`，没有 `flow_version=2`，就按默认 v1 逻辑直接进入 `respond`。

这是一种明确的业务版本化，而不是让旧线程偶然适应新边。

## 19.14 Flow Version 必须在线程开始时写入

官方文档特别提醒：版本字段必须在线程开始时设置，且要早于任何需要版本判断的分支。

如果你把 `flow_version` 设置得太晚，旧线程恢复到需要判断的位置时可能还没有这个字段。结果就是：

- 旧线程无法正确区分旧逻辑和新逻辑。
- 新线程也可能在版本写入前就走到条件分支。
- fallback 默认值会承载过多语义，容易出错。

因此，业务版本字段应放在 intake、bootstrap、initialize 这类最早节点中。它应该是 thread-level behavior 的一部分，而不是某个后置节点的临时变量。

## 19.15 何时移除旧业务逻辑

版本化不是永久保留所有旧逻辑。它是为了让 in-flight threads 有机会自然结束。

移除旧分支前，应确认：

- 所有 v1 threads 已完成或被人工处理。
- 没有 thread state 中仍然缺失 `flow_version` 却可能继续运行。
- tracing 中没有旧路径流量。
- 相关客服、运营或用户任务已经结束。
- 数据保留和合规要求允许删除旧逻辑支持。

之后可以移除：

- `flow_version` fallback。
- v1 conditional branch。
- 旧 node 或旧 edge。
- 双写 / 双读兼容代码。

这和技术兼容中的 deprecated field 删除一样，都应该以 drain 证据为前提。

## 19.16 Non-Determinism：Functional API 的特殊风险

第三类问题是 non-determinism。官方文档说明，它主要适用于 Functional API，以及 Graph API node 内部使用 tasks 或 interrupt 的情况。

Graph API 的普通 node 在 resume 时会从 node function 开头重跑。你需要保证副作用幂等，但通常不需要维持 task call order，除非你在 node 内部使用了 tasks 或 `interrupt()`。

Functional API 的 `@entrypoint` 更特殊。它会编译成一个单节点，恢复时从 entrypoint body 开始 replay，并用已经 checkpoint 的 `@task` 结果跳过已完成工作。

这要求 entrypoint body 在 resume 前后的执行顺序稳定。

## 19.17 Task 与 Interrupt 的位置匹配

Functional API 中，`@task` 调用结果和 `interrupt()` resume value 会按它们在 replay 中的位置匹配。

因此，下面这些变更可能破坏已有 in-flight runs：

- 在 resume point 之前添加新的 `@task` 调用。
- 删除旧的 `@task` 调用。
- 重排 `@task` 调用顺序。
- 在已有 `interrupt()` 之前新增 interrupt。
- 删除或重排 interrupt。

风险在于：旧 checkpoint 中保存的第 N 个 task result 可能被新代码解释成另一个 task 的结果。旧的第 N 个 resume value 也可能被配给另一个 interrupt。

这和第 14 章 Interrupts 中“不要在同一节点内重排 interrupt”是同一个底层思想：恢复时需要稳定的调用顺序。

## 19.18 非确定性操作必须放进 Task

Functional API entrypoint 中，如果在 `@task` 外部直接执行非确定性操作，resume replay 时结果可能不同。

危险操作包括：

- `time.time()`
- `random.random()`
- 直接网络请求
- 未封装的数据库读取
- 依赖外部状态的计算

这些操作如果影响 control flow，第一次运行和恢复 replay 的路径就可能不一致。

更安全的做法是把非确定性工作封装进 `@task`，让它的结果被 checkpoint 独立保存。恢复时使用保存结果，而不是重新计算一个不同值。

## 19.19 Functional API 的安全升级策略

如果必须对有 in-flight runs 的 Functional API entrypoint 做非平凡修改，官方文档给出几种保守策略：

| 策略 | 含义 |
| --- | --- |
| 等待旧 runs drain | 先让已有运行结束，再部署破坏性变更。 |
| 新逻辑包进新的 `@task` | 让新结果独立 checkpoint，降低 replay 错位风险。 |
| 注册新的 graph name | 在 `langgraph.json` 中给新行为注册新 entrypoint，新线程路由到新 graph。 |

在生产系统中，第三种方式常常最清晰：旧 graph name 继续服务旧线程，新 graph name 承载新业务语义。等旧线程完全结束，再下线旧 graph。

## 19.20 发布前兼容性检查清单

每次部署 LangGraph graph code 前，可以使用这份清单：

| 检查项 | 问题 |
| --- | --- |
| Node name | 是否重命名或删除了旧 node？ |
| State key | 是否删除、重命名或收紧了旧字段？ |
| Required field | 是否新增了没有默认值的必填字段？ |
| Edge change | 是否改变了旧线程应该遵循的业务路径？ |
| Version flag | 新业务逻辑是否需要 `flow_version` 或类似字段？ |
| In-flight threads | 是否还有 `busy`、`interrupted`、`error` 线程依赖旧逻辑？ |
| Time travel spot check | 是否在 staging 用旧 checkpoint 检查过新代码？ |
| Functional API order | 是否新增、删除或重排了 resume point 前的 `@task` / `interrupt`？ |
| Non-determinism | 非确定性操作是否放进 task 或被隔离？ |
| Observability | 是否用 tracing 确认旧 node / field 不再活跃？ |

这份清单的目标不是阻止变化，而是让变化可发布、可回滚、可解释。

## 19.21 本章在整组资料中的位置

Backward Compatibility 是生产化能力的关键章节。

- Persistence 让旧 checkpoint 长期存在，因此带来兼容性责任。
- Interrupts 让线程长期暂停，因此 node name 和 state schema 更不能随意变。
- Time Travel 和 `get_state_history` 可以用于升级前抽查旧线程。
- Testing 可以验证新代码对旧 state 的兼容性。
- Subgraphs 让兼容性边界从单图扩展到嵌套图。
- Functional API 增加了 task order 和 replay determinism 的额外要求。

学完本章后，读者应该把 LangGraph graph code 看成一种对 checkpoint 数据负责的长期 API。它可以演进，但不能假装过去不存在。

## 本章小结

LangGraph 的 backward compatibility 来自一个核心事实：旧 thread 恢复时会运行最新部署的 graph code。因此，graph code 的变更必须兼容已有 checkpoint。技术上，要避免删除或重命名旧 node，避免删除、重命名或收紧旧 state 字段，新增字段应可选或有默认值；业务上，如果新流程不应作用于旧线程，应在线程开始时写入 `flow_version` 并用 conditional edge 分流；Functional API 中，要保持 resume point 前的 `@task` 和 `interrupt` 顺序稳定，并把非确定性操作封装进 task。

生产升级时，最稳妥的策略是 add-then-remove、deprecated window、thread drain、tracing 观测和 staging spot check。LangGraph 给了你让旧线程自然受益于新代码的便利，也要求你像维护公开 API 一样维护 graph、state 和 checkpoint 之间的合同。

## 参考资料

- LangChain Docs: [Backward compatibility](https://docs.langchain.com/oss/python/langgraph/backward-compatibility)
- LangChain Docs: [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- LangChain Docs: [Checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers)
- LangChain Docs: [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- LangChain Docs: [Use time-travel](https://docs.langchain.com/oss/python/langgraph/use-time-travel)
- LangChain Docs: [Test](https://docs.langchain.com/oss/python/langgraph/test)
