# 第 37 章 Human-in-the-loop：让高风险工具调用先经过人工判断

## 导读

这一章对应 LangChain 官方文档中的 Human-in-the-loop 页面。前面几章已经讲过 Guardrails、Runtime、Context Engineering 和 MCP，它们共同回答了一个问题：Agent 在执行外部动作时，如何获得正确上下文、调用正确工具，并尽量避免越界。Human-in-the-loop，简称 HITL，则进一步处理一个更直接的风险：当模型准备执行某个可能带来副作用的工具调用时，是否应该先暂停，让人来审核。

LangChain 的 HITL 能力通过 middleware 实现。它会在模型生成 tool call 之后、工具真正执行之前检查这次调用是否命中审核策略。如果需要人工介入，middleware 会发出 interrupt，中断当前执行。由于底层依赖 LangGraph 的 persistence layer，Agent 状态可以被保存下来，稍后再根据人工决策恢复执行。

这一章的核心不是“让人参与聊天”，而是“让人参与动作授权”。它适合文件写入、数据库修改、发邮件、删除数据、付款、发布内容、调用生产系统 API 等场景。读完本章后，读者应该能判断哪些工具需要审核、如何配置中断策略、如何处理人工决策，以及为什么 `respond` 不能被误用来拒绝有副作用的工具。

## 37.1 本章要解决的问题

Agent 的风险通常不是来自自然语言回答本身，而是来自它能执行真实动作。一旦模型可以调用 `write_file`、`execute_sql`、`send_email`、`delete_record` 这类工具，错误就不再只是“回答不准确”，而可能变成真实的数据损坏、错误发送、越权操作或合规事故。

普通 guardrails 可以在输入、输出或工具调用参数上做检查，但很多判断仍然需要人来完成。例如：

- 模型生成了一条 `DELETE` SQL，但是否真的应该执行，取决于业务背景。
- 模型准备给客户发送邮件，内容看起来合理，但收件人可能需要人工确认。
- 模型想修改某个文件路径，路径是否属于允许工作区，需要策略判断。
- 模型向用户追问信息时，工具本身可能只是一个占位，真正的“工具结果”来自人的回答。

HITL 的作用，是在这些关键动作发生前插入一个可恢复的人工决策点。它不要求你重写 Agent loop，而是通过 middleware 在工具调用前拦截执行。

可以把它理解为 Agent 系统里的“审批闸门”：

```mermaid
flowchart LR
    A["用户请求"] --> B["模型生成回复与 tool calls"]
    B --> C["HITL middleware 检查 tool call"]
    C -->|无需审核| D["直接执行工具"]
    C -->|需要审核| E["interrupt 暂停执行"]
    E --> F["人工做出决策"]
    F -->|approve/edit| D
    F -->|reject/respond| G["生成 ToolMessage 并恢复 Agent"]
    D --> H["Agent 继续执行"]
    G --> H
```

这个流程里最关键的工程事实是：中断发生在工具执行之前。因此，审核人面对的是“模型准备做什么”，而不是“工具已经做了什么”。

## 37.2 HITL 在 LangChain Agent 中的位置

LangChain 的 HITL 能力由 `HumanInTheLoopMiddleware` 提供。它作为 agent 的 middleware 插入运行过程，核心配置是 `interrupt_on`：哪些工具调用需要中断，允许审核人做哪些决策。

一个典型配置如下：

```python
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model="gpt-5.5",
    tools=[write_file, execute_sql, read_data],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "write_file": True,
                "execute_sql": {"allowed_decisions": ["approve", "reject"]},
                "read_data": False,
            },
            description_prefix="Tool execution pending approval",
        ),
    ],
    checkpointer=InMemorySaver(),
)
```

这段配置表达了三种不同策略：

| 工具 | 配置 | 含义 |
| --- | --- | --- |
| `write_file` | `True` | 命中时中断，并使用默认允许的决策类型 |
| `execute_sql` | 指定 `allowed_decisions` | 命中时中断，但只允许批准或拒绝，不允许编辑 |
| `read_data` | `False` | 认为是安全读取操作，不需要人工审核 |

这里有一个硬性前提：HITL 需要 checkpointer。因为中断意味着执行会暂停，暂停后必须能保存并恢复 graph state。文档示例使用 `InMemorySaver` 方便测试；生产环境应使用持久化 checkpointer，例如 Postgres 类型的 saver。否则进程重启、服务扩缩容或多实例部署时，暂停中的会话可能无法可靠恢复。

## 37.3 四种人工决策：approve、edit、reject、respond

HITL middleware 内置四种决策类型。理解它们的边界，比记住调用格式更重要。

| 决策类型 | 作用 | 适合场景 | 工程含义 |
| --- | --- | --- | --- |
| `approve` | 按模型原始参数执行工具 | 邮件草稿确认无误，可以发送 | 工具真实执行 |
| `edit` | 修改工具名或参数后执行 | 修改收件人、路径、查询条件 | 工具真实执行，但参数被人工调整 |
| `reject` | 不执行工具，并把拒绝反馈交给 Agent | 拒绝删除文件或写入数据库 | 工具不执行，模型收到失败反馈 |
| `respond` | 不执行工具，把人的回复作为成功工具结果 | `ask_user` 这类向用户追问的工具 | 工具不执行，但模型看到成功结果 |

这四种决策最大的误区是混淆 `reject` 和 `respond`。

`reject` 表示“这个动作不能执行”。它会把拒绝原因作为反馈交给模型，让模型知道工具没有执行。对于删除、写入、付款、发邮件等有副作用工具，应使用 `reject` 来拒绝。

`respond` 表示“人就是这个工具的结果”。它适合 `ask_user` 这样的工具：模型调用工具向用户询问“你喜欢什么颜色”，人回答“Blue”，这个回答就是工具结果。`respond` 会被模型视为一次成功的 `ToolMessage`。因此，不应该用 `respond` 来拒绝有副作用的工具，否则模型可能误以为工具已经成功完成。

## 37.4 interrupt_on：把审核策略写成显式配置

`interrupt_on` 是 HITL 的核心配置项。它是一个以工具名为 key 的映射，value 可以是 `True`、`False` 或更细的配置对象。

| 配置值 | 行为 |
| --- | --- |
| `True` | 工具调用总是中断，使用默认审核配置 |
| `False` | 工具调用自动通过，不进入人工审核 |
| 配置对象 | 指定允许的决策类型、描述文本和条件函数 |

配置对象常见字段包括：

| 字段 | 用途 |
| --- | --- |
| `allowed_decisions` | 限定审核人可以选择的决策类型 |
| `description` | 自定义展示给审核人的动作描述 |
| `when` | 根据本次 tool call 参数决定是否中断 |

`description_prefix` 则用于统一生成审核请求描述。它通常会与工具名和参数组合起来，形成“某个工具调用等待批准”的提示。

在工程上，`interrupt_on` 应该被当成安全策略的一部分，而不是 UI 配置。尤其是有副作用的工具，应默认要求更严格的决策类型。例如 SQL 执行工具可以允许 `approve` 和 `reject`，但不一定允许 `edit`，因为人工随意改 SQL 可能造成比原始调用更难预测的行为。

## 37.5 Conditional Interrupts：只拦截真正危险的调用

并不是每个工具调用都需要人工审核。一个文件写入工具写入 `/workspace/tmp.txt` 与写入 `/etc/passwd` 的风险不同；一个 SQL 工具执行 `SELECT` 与执行 `DELETE` 的风险也不同。为避免审核疲劳，可以用 `when` predicate 做条件中断。

`when` 会接收一个 `ToolCallRequest`，返回 `True` 表示需要中断，返回 `False` 表示自动通过。文档示例中有两个典型判断：

```python
def writes_outside_workspace(request: ToolCallRequest) -> bool:
    path = request.tool_call["args"].get("path", "")
    return not path.startswith("/workspace/")

def is_write_query(request: ToolCallRequest) -> bool:
    query = request.tool_call["args"].get("query", "")
    return not query.lstrip().upper().startswith("SELECT")
```

这类条件中断体现了更成熟的安全思路：不要把所有动作都交给人审，也不要完全放任模型执行。应先用可自动判断的规则过滤掉明显安全的调用，只把真正需要判断的动作交给人。

可以按风险层级设计策略：

| 工具调用类型 | 推荐策略 |
| --- | --- |
| 纯读取、无敏感数据 | 自动通过 |
| 读取敏感数据 | 条件中断或权限检查 |
| 写入沙箱或工作区 | 低风险时自动通过，高风险时中断 |
| 修改生产数据库 | 默认中断，只允许 approve/reject |
| 删除、付款、外发消息 | 默认中断，必要时加入二次确认 |

需要注意，条件中断依赖具体 LangChain 版本。文档指出 `when` predicate 要求 `langchain>=1.3.3`。在写生产代码时，应把版本要求写进依赖约束，避免部署环境不支持该配置。

## 37.6 中断后的返回结构：action_requests 与 review_configs

当 agent 运行到需要人工审核的工具调用时，执行不会直接完成。使用 `version="v2"` 调用时，返回结果会包含 `interrupts`，其中列出需要审核的动作和对应审核配置。

一个 interrupt 通常包含两类信息：

| 字段 | 作用 |
| --- | --- |
| `action_requests` | 模型想调用的工具名称、参数和描述 |
| `review_configs` | 每个动作允许哪些决策类型 |

应用层通常要把这些信息展示给审核人。例如：

- 工具名：`execute_sql`
- 参数：`{"query": "DELETE FROM records ..."}`
- 描述：这次工具调用等待批准
- 可选决策：`approve` 或 `reject`

这一步是后端与前端协作的关键边界。后端负责提供准确的 action request 和 review config；前端负责把高风险参数清楚地展示给人，并收集人的决策。不要只显示“Agent 请求执行 SQL”，而应该尽量展示完整 SQL、目标环境、影响范围、来源对话和允许动作。

## 37.7 恢复执行：Command(resume=...) 与 thread_id

Agent 暂停后，需要用 LangGraph 的 `Command(resume=...)` 恢复执行。恢复时必须使用同一个 `config`，特别是同一个 `thread_id`，这样系统才能找到之前保存的 graph state。

```python
from langgraph.types import Command

config = {"configurable": {"thread_id": "some_id"}}

result = agent.invoke(
    {"messages": [{"role": "user", "content": "Delete old records from the database"}]},
    config=config,
    version="v2",
)

agent.invoke(
    Command(resume={"decisions": [{"type": "approve"}]}),
    config=config,
    version="v2",
)
```

这里的 `thread_id` 不是普通 metadata，而是暂停与恢复的身份锚点。没有稳定的 thread ID，系统就无法把人工决策关联回原来的执行上下文。

在真实应用里，`thread_id` 往往来自对话 ID、任务 ID 或业务流程 ID。它需要能跨请求、跨页面刷新、跨服务实例保持稳定。

## 37.8 多个工具调用：决策顺序必须与动作顺序一致

模型一次回复中可能生成多个 tool calls。如果多个动作同时需要人工审核，恢复时必须为每个动作提供一个决策，并且决策顺序要与 interrupt request 中的动作顺序一致。

```json
{
  "decisions": [
    {"type": "approve"},
    {
      "type": "edit",
      "edited_action": {
        "name": "tool_name",
        "args": {"param": "new_value"}
      }
    },
    {
      "type": "reject",
      "message": "This action is not allowed"
    }
  ]
}
```

这个设计带来一个前端实现要求：UI 不仅要展示每个 action，还要保持它们的顺序。不要在提交审核结果时丢失排序，也不要只按工具名合并决策，因为同一个工具可能在一次响应里被调用多次。

对于多工具审核，建议 UI 明确展示：

- 第几个动作；
- 工具名；
- 参数摘要与完整参数；
- 允许的决策；
- 当前选择；
- 审核理由或修改后的参数。

## 37.9 edit：可以修改，但要克制

`edit` 允许审核人在工具执行前修改工具名或参数。它看起来很方便，但文档特别提醒：修改应当保守。大幅修改原始参数可能导致模型重新评估策略，甚至出现重复执行或意外行为。

这背后的原因是，Agent 不是普通表单提交系统。模型生成 tool call 时，是基于当前消息历史和它自己的计划。如果人工把参数改成另一个意图，模型后续看到的工具结果可能与它原本计划不一致，于是继续做出补偿性或重复性动作。

因此，`edit` 更适合小范围修正：

| 适合 edit | 不适合 edit |
| --- | --- |
| 修正邮箱拼写 | 把发送邮件改成删除记录 |
| 调整文件路径到允许目录 | 把读取操作改成写入操作 |
| 修改 SQL 的时间范围 | 把 SELECT 改成 DELETE |
| 补充缺失的可选参数 | 替换成完全不同工具 |

如果人工希望改变任务方向，通常更好的做法是 `reject` 并给出明确反馈，让模型基于反馈重新规划，而不是把一个原始 tool call 大幅改造成另一个动作。

## 37.10 reject：拒绝动作，也要告诉 Agent 下一步

`reject` 会跳过工具执行，并向 Agent 返回拒绝反馈。反馈可以省略，middleware 会提供默认拒绝消息；但对于有副作用工具，最好给出领域化、明确的拒绝理由。

好的拒绝消息应该告诉模型三件事：

1. 工具没有执行。
2. 为什么不能执行。
3. 接下来应该停止、询问用户，还是尝试更安全的替代方案。

例如：

```json
{
  "type": "reject",
  "message": "Do not execute this DELETE query. Ask the user to confirm the target table and date range first."
}
```

这样的反馈比简单写“rejected”更有价值。模型能据此改变下一步行动，而不是盲目重试同一个工具。

在生产环境中，拒绝理由也常常是审计信息的一部分。它应该被记录到任务日志或审核日志中，便于后续追踪高风险动作为什么没有执行。

## 37.11 respond：人作为工具，而不是人拒绝工具

`respond` 的语义非常特殊：它会把人的消息直接作为成功的 tool result 返回给 Agent。它适合“ask user”风格的工具。

例如，Agent 需要用户补充颜色偏好，于是调用 `ask_user`。这时不需要真的执行某个外部工具，人的回答就是工具结果：

```json
{
  "decisions": [
    {
      "type": "respond",
      "message": "Blue."
    }
  ]
}
```

模型随后会像读取普通工具结果一样读取这个回答。

但是，如果模型准备执行的是 `send_email`、`delete_file`、`execute_sql` 等有副作用工具，绝不能用 `respond` 来表达拒绝。因为 `respond` 会让模型看到一次成功的 `ToolMessage`，这会污染模型对世界状态的理解。它可能以为邮件已发送、文件已删除、SQL 已执行。

可以把规则记成一句话：人回答问题用 `respond`，人否决动作用 `reject`。

## 37.12 Streaming 与 HITL：流式运行也要处理暂停

HITL 可以与 `stream_events()` 一起使用。文档示例中，使用 `version="v3"` 可以在 agent 运行时流式读取模型 token 和状态变化。当执行命中 interrupt 时，stream 会显示被中断，并提供 interrupts 信息。

基本流程是：

1. 调用 `agent.stream_events(...)` 启动流式执行。
2. 通过 `stream.messages` 读取模型输出 token。
3. 检查 `stream.interrupted`。
4. 如果中断，把 `stream.interrupts` 展示给审核人。
5. 审核后再次调用 `stream_events(Command(resume=...))` 恢复流式执行。

这对前端体验很重要。用户可能已经看到模型在解释计划，然后系统突然需要人工审批。如果 UI 没有正确处理中断，会让用户误以为执行卡住。更好的体验是把状态显式展示为“等待人工审核”，同时显示待审核动作。

## 37.13 执行生命周期：after_model 到工具执行前的暂停点

HITL middleware 的关键 hook 是 `after_model`。它发生在模型生成回复之后、任何工具执行之前。

官方文档描述的生命周期可以整理为：

1. Agent 调用模型，模型生成响应。
2. Middleware 检查响应中是否包含 tool calls。
3. 如果 tool call 命中 `interrupt_on` 策略，middleware 构造 `HITLRequest`，其中包含 `action_requests` 和 `review_configs`。
4. Middleware 调用 `interrupt`，暂停执行并保存 graph state。
5. 系统等待人工决策。
6. 根据 `HITLResponse` 中的决策，middleware 执行批准或编辑后的工具调用，或者合成拒绝、人工回复对应的 `ToolMessage`。
7. Agent 从暂停点继续执行。

这个生命周期解释了为什么 checkpointer 必不可少，也解释了为什么 HITL 不应该被视为普通回调。它改变了 Agent 的执行时间线：一次调用可能先返回“等待人工审核”，随后在另一次请求中继续完成。

## 37.14 Custom HITL：什么时候不用预置 middleware

预置的 `HumanInTheLoopMiddleware` 适合大多数“工具调用前审核”的场景。但如果业务流程更复杂，可以直接使用 LangGraph 的 `interrupt` primitive 和 middleware abstraction 构建自定义 HITL。

适合自定义的情况包括：

- 审核点不在工具调用前，而在多个节点之间；
- 审核需要分级，例如普通用户、管理员、财务分别审批；
- 一个动作需要多个人同时批准；
- 审核决策需要写入业务数据库；
- 审核失败后要跳转到特定恢复流程；
- UI 需要更复杂的表单、附件或风险评分。

自定义 HITL 的原则仍然相同：暂停前保存足够上下文，展示给人可判断的信息，恢复时明确告诉系统下一步应该执行、拒绝、追问还是结束。

## 37.15 工程设计建议

把 HITL 放进生产 Agent 时，建议从工具风险分级开始，而不是从 middleware 代码开始。

| 风险等级 | 工具例子 | 推荐处理 |
| --- | --- | --- |
| 低风险读取 | 查询公开文档、读取非敏感缓存 | 不需要 HITL |
| 中风险读取 | 查看客户数据、读取内部配置 | 权限检查，必要时条件中断 |
| 可恢复写入 | 写临时文件、创建草稿 | 条件中断或允许 edit |
| 高风险写入 | 更新数据库、发送邮件、发布内容 | 默认中断，限制决策类型 |
| 不可逆动作 | 删除数据、付款、执行生产变更 | 默认中断，记录审计，必要时多级审批 |

此外，还应注意几个实现细节：

- `thread_id` 要稳定，否则无法可靠恢复。
- checkpointer 在生产环境必须持久化。
- 审核 UI 要展示完整参数，而不是只展示工具名。
- 多个 action 的决策顺序必须保留。
- `edit` 只能做小修正，大改应使用 `reject` 加反馈。
- `respond` 只用于“人作为工具结果”的场景。
- 所有高风险决策都应记录日志，便于审计。
- 条件中断可以减少审核疲劳，但规则要可测试。

HITL 的目标不是让人审每一步，而是在最有风险、最需要判断的位置让人介入。过度审核会让系统不可用；审核不足则会让 Agent 失控。好的设计是在安全性、效率和可恢复性之间建立清晰边界。

## 本章小结

Human-in-the-loop 是 LangChain Agent 中处理高风险工具调用的重要机制。它通过 `HumanInTheLoopMiddleware` 在模型生成 tool call 后、工具执行前插入 interrupt，让执行可以暂停、保存状态、等待人工决策，并在之后恢复。

本章最重要的概念是四种决策类型：`approve` 表示按原样执行，`edit` 表示修改后执行，`reject` 表示不执行并给模型反馈，`respond` 表示把人的回复作为成功工具结果。尤其要记住，拒绝有副作用工具时应使用 `reject`，不要使用 `respond`。

在工程上，HITL 依赖 checkpointer、thread ID、清晰的 `interrupt_on` 策略和可用的审核 UI。它不是所有动作都人工审批，而是把人工判断放在真正有风险的位置。结合 Guardrails、Runtime、Context Engineering 和 MCP，HITL 可以让 Agent 在保持自动化能力的同时，对关键动作保留必要的人类控制权。

## 参考资料

- LangChain Docs: Human-in-the-loop  
  https://docs.langchain.com/oss/python/langchain/human-in-the-loop
- LangGraph Interrupts Documentation  
  https://docs.langchain.com/oss/python/langgraph/interrupts
- LangGraph Persistence Documentation  
  https://docs.langchain.com/oss/python/langgraph/persistence
