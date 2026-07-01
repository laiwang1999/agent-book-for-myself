# 第 14 章 Interrupts：把人工输入放进 LangGraph 执行图

## 导读

这一章对应 LangGraph 官方文档中的 Interrupts 页面。前面几章已经讲了 persistence、checkpointers、fault tolerance 和 streaming：这些能力让 graph 能保存状态、恢复执行、处理失败并持续暴露运行过程。本章关注 human-in-the-loop 的核心机制：`interrupt()`。

Interrupts 允许 graph 在节点内部的任意位置暂停，向外部调用方暴露一个 JSON-serializable payload，然后无限期等待外部输入。恢复时，调用方用 `Command(resume=...)` 再次调用同一个 thread，resume value 会成为 `interrupt()` 调用的返回值，节点随后继续执行。

## 14.1 本章要解决的问题

真实 Agent 不应该把所有事情完全自动化。很多动作需要人工确认、编辑或补充信息，例如发邮件、转账、修改数据库、创建工单、审核模型输出、校验用户输入。

Interrupts 要解决的是：

| 问题 | Interrupt 的回答 |
| --- | --- |
| 如何在流程中暂停等待人工输入 | 在节点中调用 `interrupt(payload)`。 |
| 暂停后状态如何保存 | 依赖 checkpointer 保存 graph state。 |
| 如何恢复执行 | 使用同一个 `thread_id`，传入 `Command(resume=...)`。 |
| 人工输入如何返回节点 | `Command(resume=...)` 的值成为 `interrupt()` 的返回值。 |
| 如何在 UI 中发现暂停 | Event streaming 中看 `stream.interrupted` 和 `stream.interrupts`。 |
| 如何处理多个并发 interrupt | 用 interrupt ID 到 resume value 的映射。 |

这让 human-in-the-loop 成为 graph 的正式控制点，而不是最终输出后的附加反馈按钮。

## 14.2 Interrupt 的基本机制

`interrupt()` 的工作方式可以分成五步：

1. 节点调用 `interrupt(payload)`。
2. LangGraph 暂停当前 graph 执行。
3. Checkpointer 保存当前 graph state。
4. payload 暴露给调用方，例如通过 `stream.interrupts`。
5. 调用方用 `Command(resume=value)` 恢复，value 回到节点中成为 `interrupt()` 返回值。

最小示例可以理解为：

```python
from langgraph.types import interrupt

def approval_node(state):
    approved = interrupt("Do you approve this action?")
    return {"approved": approved}
```

第一次运行到这里时，节点暂停；恢复时，`approved` 就是 `Command(resume=...)` 传入的值。

## 14.3 使用 Interrupt 的三个前提

官方文档明确说明，使用 `interrupt()` 需要三个条件：

| 条件 | 原因 |
| --- | --- |
| Checkpointer | 暂停后必须保存 graph state，才能之后恢复。 |
| `thread_id` | 运行时需要知道恢复哪一条状态轨迹。 |
| JSON-serializable payload | interrupt payload 要暴露给调用方和持久化系统。 |

`thread_id` 是持久 cursor。复用同一个 `thread_id` 会恢复同一条 checkpoint 轨迹；使用新 `thread_id` 会启动全新 thread。

因此，human-in-the-loop 不是只在代码里写一个 `input()`。它是和 persistence、thread、checkpoint 强绑定的运行机制。

## 14.4 Resume：用 `Command(resume=...)` 继续执行

恢复 interrupt 的推荐方式是继续使用 event streaming：

```python
from langgraph.types import Command

config = {"configurable": {"thread_id": "thread-1"}}

stream = graph.stream_events({"input": "data"}, config=config, version="v3")
_ = stream.output

if stream.interrupted:
    print(stream.interrupts)

resumed = graph.stream_events(Command(resume=True), config=config, version="v3")
final = resumed.output
```

这里有几个关键点：

- 恢复时必须使用同一个 `thread_id`。
- `Command(resume=...)` 的值会成为节点内 `interrupt()` 的返回值。
- 节点会从头重新执行，而不是从 `interrupt()` 那一行继续。
- resume value 可以是任何 JSON-serializable 值。

官方文档还提醒：`Command(resume=...)` 是唯一适合作为 `invoke()` / `stream()` / `stream_events()` 输入的 `Command` 模式。其他 `Command(update=...)`、`Command(goto=...)`、`Command(graph=...)` 是给 node function 返回用的，不要把它们当作继续多轮对话的输入。

## 14.5 推荐驱动方式：Event Streaming 循环

对于 interactive agent，官方推荐用 `graph.stream_events(..., version="v3")` 驱动运行。典型循环是：

1. 调用 `stream_events` 启动或恢复 run。
2. 消费 `stream.messages` 展示模型 token。
3. 等 run 暂停或完成。
4. 如果 `stream.interrupted` 为 false，读取 `stream.output` 并结束。
5. 如果为 true，读取 `stream.interrupts`，向用户展示 payload。
6. 收集用户输入，用 `Command(resume=...)` 作为下一轮输入。
7. 重复直到不再 interrupt。

这个循环让 UI 可以同时处理模型流式输出和人工暂停：

```mermaid
flowchart TD
  A["stream_events(input)"] --> B["stream.messages 输出 token"]
  B --> C{"stream.interrupted?"}
  C -->|"no"| D["stream.output 最终状态"]
  C -->|"yes"| E["读取 stream.interrupts"]
  E --> F["展示给用户并收集输入"]
  F --> G["Command(resume=user_input)"]
  G --> A
```

这也是 interrupt 和 event streaming 的结合点：streaming 提供观察，interrupt 提供暂停和恢复。

## 14.6 常见模式一：Approve or Reject

最常见的 interrupt 模式是在关键动作前暂停，让人类批准或拒绝。

适用场景包括：

- API 调用。
- 数据库修改。
- 资金或订单操作。
- 发送外部消息。
- 删除或覆盖重要数据。

节点可以把要执行的动作细节作为 payload 暴露出去：

```python
decision = interrupt({
    "question": "Approve this action?",
    "details": state["action_details"],
})
```

恢复时：

- `Command(resume=True)` 表示批准。
- `Command(resume=False)` 表示拒绝。

节点再用 `Command(goto=...)` 路由到 proceed 或 cancel。

这个模式的工程价值是把高风险动作从自动执行变成显式审批路径。

## 14.7 常见模式二：Review and Edit State

另一类常见模式是让人类检查并修改 graph state 的一部分。例如 LLM 生成了一段回复草稿，在发送前需要人工编辑。

节点可以把当前内容作为 payload：

```python
edited_content = interrupt({
    "instruction": "Review and edit this content",
    "content": state["generated_text"],
})
return {"generated_text": edited_content}
```

恢复时，用户编辑后的文本会成为 `interrupt()` 返回值，并写回 state。

这适合：

- 审核客户邮件回复。
- 编辑工具调用参数。
- 补充缺失字段。
- 修正 LLM 生成的文档或代码。

这种模式比“最终让用户反馈”更强，因为编辑发生在 graph 中间，后续节点可以继续基于修正后的 state 执行。

## 14.8 常见模式三：Interrupts in Tools

Interrupt 不只可以放在 graph node 中，也可以放在 tool function 中。这样，每当 LLM 调用这个 tool 时，tool 自己会暂停等待人工审核。

例如 `send_email` tool 可以在真正发送前 interrupt：

```python
response = interrupt({
    "action": "send_email",
    "to": to,
    "subject": subject,
    "body": body,
    "message": "Approve sending this email?"
})
```

恢复值可以包含：

- approve / cancel。
- 修改后的收件人。
- 修改后的主题。
- 修改后的正文。

这种做法的好处是审批逻辑和工具绑定。无论哪个 graph 或 agent 调用这个 tool，都会走同一套人工审核流程。

适合把 interrupt 放进 tool 的场景：

- 发送邮件、短信、WhatsApp。
- 下单、付款、退款。
- 修改数据库。
- 调用会影响外部世界的 API。

## 14.9 常见模式四：多个 Interrupt 同时等待

如果 graph 有并行分支，每个分支都调用 `interrupt()`，可能会同时出现多个 pending interrupts。

这时不能只传一个 resume value，而应该传一个映射：

```python
resume_map = {
    interrupt.id: f"answer for {interrupt.value}"
    for interrupt in stream.interrupts
}

graph.stream_events(Command(resume=resume_map), config=config, version="v3")
```

这样 LangGraph 可以根据 interrupt ID 把每个回答配回正确的暂停点。

这个模式适合并行审批、批量表单、多个 worker 同时请求输入等场景。关键是不要假设 interrupts 的顺序永远稳定；使用 ID 映射更安全。

## 14.10 常见模式五：验证人工输入

表单和数据补全场景经常需要验证用户输入。如果输入无效，需要重新提问。

官方文档推荐的模式是：

- 每次 node invocation 只调用一次 `interrupt()`。
- 把下一次要问的问题保存在 state 中，例如 `pending_question`。
- 如果答案无效，返回新的 `pending_question`。
- 用 conditional edge 回到同一个节点，重新发起下一次 interrupt。

不要在一个节点里写：

```python
while True:
    answer = interrupt(...)
```

因为每次 resume 时节点会从头执行，这会导致前面的 loop iteration 被重复执行，甚至造成指数级重复执行。

正确思维是：验证失败不是同一个节点内部的 while 循环，而是 graph 级别的一次新节点执行。

## 14.11 Interrupt 的第一条规则：不要用 try/except 包住

`interrupt()` 的底层机制是抛出一个特殊异常，让运行时捕获并暂停 graph。如果把 `interrupt()` 放进 bare try/except 中，就可能把这个特殊异常吞掉，导致 graph 无法正常暂停。

错误写法：

```python
try:
    interrupt("What's your name?")
except Exception as e:
    print(e)
```

正确做法是把 interrupt 和可能出错的逻辑分开：

```python
answer = interrupt("What's your name?")
try:
    fetch_data()
except SpecificError:
    ...
```

这也解释了前一章 Fault tolerance 中的边界：interrupt 不是普通异常，不会进入 error handler，也不应该被当作错误处理。

## 14.12 第二条规则：不要重排或条件跳过 Interrupt

节点恢复时会从头执行。对于同一个节点内的多个 interrupt，LangGraph 会按 index 匹配 resume value。因此，interrupt 调用顺序必须稳定。

安全写法：

```python
name = interrupt("What's your name?")
age = interrupt("What's your age?")
city = interrupt("What's your city?")
```

危险写法：

```python
name = interrupt("What's your name?")
if state.get("needs_age"):
    age = interrupt("What's your age?")
city = interrupt("What's your city?")
```

如果某次执行跳过了 age，另一次执行没有跳过，resume value 的 index 就会错位。

因此：

- 不要条件性跳过同一节点内的 interrupt。
- 不要重排 interrupt 调用。
- 不要在同一节点里用非确定性循环调用 interrupt。
- 需要动态问题时，改用 graph conditional edge 分多次执行。

## 14.13 第三条规则：Interrupt Payload 必须简单可序列化

`interrupt()` payload 会暴露给调用方，也会被持久化系统处理。因此 payload 应该是简单、JSON-serializable 的值。

推荐：

- string
- number
- boolean
- list
- dict with simple values

不要传：

- function
- class instance
- database connection
- file handle
- large unserializable object

这不仅是技术限制，也有产品意义。Interrupt payload 应该能被 UI 清楚展示，能被日志记录，能在不同部署环境中稳定传输。

## 14.14 第四条规则：Interrupt 前的副作用必须幂等

这是 interrupts 最重要的工程规则。

因为 resume 时节点会从头执行，`interrupt()` 之前的代码会再次运行。如果这些代码包含非幂等副作用，就可能造成重复记录、重复发送、重复扣款或重复创建资源。

危险示例：

```python
audit_id = db.create_audit_log(...)
approved = interrupt("Approve this change?")
```

每次 resume 都可能创建新的 audit log。

安全策略包括：

- 把副作用放在 `interrupt()` 之后。
- 把副作用拆到单独节点中。
- 使用幂等操作，例如 upsert。
- 为外部动作提供 idempotency key。
- 在 state 中保存稳定业务 ID，而不是每次生成新记录。

工程上，如果一个动作会影响外部世界，最好把它拆成“准备审批节点”和“执行动作节点”。审批节点只 interrupt，不做非幂等副作用；执行节点只在审批通过后运行。

## 14.15 Subgraph 中的 Interrupt

当父 graph 的某个节点像函数一样调用 subgraph，而 subgraph 内部触发 interrupt，恢复时会发生两层重新执行：

- 父 graph 会从调用 subgraph 的那个父节点开头重新执行。
- subgraph 会从触发 interrupt 的子节点开头重新执行。

这进一步强化了幂等性规则。父节点在调用 subgraph 前的代码也会重跑，subgraph 中 interrupt 前的代码也会重跑。

因此，如果 subgraph 里使用 interrupt，应特别注意：

- 父节点调用 subgraph 前不要执行非幂等副作用。
- 子图节点 interrupt 前不要执行非幂等副作用。
- 需要外部动作时拆分节点。
- 对跨图状态更新保持明确边界。

## 14.16 Static Interrupts：调试断点，不是 HITL

除了动态 `interrupt()`，LangGraph 还支持 static interrupts，用作调试断点。可以在 compile 或 invoke 时配置：

```python
graph = builder.compile(
    interrupt_before=["node_a"],
    interrupt_after=["node_b"],
    checkpointer=checkpointer,
)
```

或者运行时：

```python
graph.invoke(
    inputs,
    interrupt_before=["node_a"],
    interrupt_after=["node_b"],
    config=config,
)
```

Static interrupts 会在指定节点前或后暂停，便于开发者逐步执行 graph，检查 state。

它们不推荐用于 human-in-the-loop workflow。HITL 应使用动态 `interrupt()`，因为动态 interrupt 可以携带业务 payload，并由应用逻辑决定何时暂停。

## 14.17 LangSmith Studio 与 Interrupt 调试

官方文档提示可以用 LangSmith Studio 调试 interrupts。Studio 支持在 UI 中设置 static interrupts，也可以在任意执行点检查 graph state。

这对开发阶段很有帮助：

- 看 graph 在哪里暂停。
- 检查 interrupt payload。
- 查看暂停时的 state。
- 逐步运行节点。
- 比较 resume 前后的 state 变化。

对于复杂 HITL 系统，建议结合 Studio、event streaming 和 checkpoint history 一起调试。

## 14.18 本章在整组资料中的位置

Interrupts 把前面几个能力串了起来：

- Persistence 和 checkpointers 负责保存暂停状态。
- Event streaming 负责暴露 `stream.interrupts` 和 `stream.interrupted`。
- Fault tolerance 区分普通异常和 interrupt。
- Time travel 可以回看和调试暂停前后的 checkpoint。
- Human-in-the-loop workflow 借助 interrupt 把人放进 graph 控制流。

后续学习 time travel、memory 和 subgraphs 时，要记住 interrupt 的核心语义：恢复时节点从头执行，而不是从那一行继续。

## 本章小结

`interrupt()` 是 LangGraph 中实现 human-in-the-loop 的核心机制。它可以在 node 或 tool 中动态暂停 graph，暴露 JSON-serializable payload，依赖 checkpointer 保存状态，并通过同一 `thread_id` 下的 `Command(resume=...)` 恢复执行。Resume value 会作为 `interrupt()` 的返回值回到节点中。

使用 interrupts 时最重要的不是 API，而是规则：不要用 try/except 吞掉 interrupt；不要在同一节点中重排、跳过或非确定性循环调用 interrupt；payload 要简单可序列化；interrupt 前的副作用必须幂等或拆到别的节点。遵守这些规则，interrupt 才能成为可靠的人工控制点，而不是隐藏的重复执行风险。

## 参考资料

- LangChain Docs: [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- LangChain Docs: [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- LangChain Docs: [Checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers)
- LangChain Docs: [Event streaming](https://docs.langchain.com/oss/python/langgraph/event-streaming)
- LangChain Docs: [Fault tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)
- LangSmith Docs: [LangSmith Studio](https://docs.langchain.com/oss/python/langgraph/studio)
