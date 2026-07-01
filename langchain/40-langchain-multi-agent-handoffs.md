# 第 40 章 Handoffs：用状态驱动 Agent 行为切换

## 导读

这一章对应 LangChain 官方文档中的 Multi-agent / Handoffs 页面。上一章讲 Subagents：主 Agent 作为 supervisor，把子 Agent 当作工具调用，并在集中控制下合成结果。Handoffs 则不同，它关注的是“当前活跃行为或活跃 Agent 如何随着状态变化而切换”。

在 Handoffs 架构中，工具调用不只是完成业务动作，还可以更新一个状态变量，例如 `current_step` 或 `active_agent`。系统在后续轮次读取这个状态变量，并据此切换 system prompt、可用 tools，或者路由到不同的 agent node。OpenAI 用 handoffs 这个词描述通过工具调用把控制权转移给其他 Agent 或状态的模式；LangChain 在这里把它抽象为一种 state-driven behavior。

本章的重点不是“多个 Agent 如何互相调用”，而是“如何让对话在多个阶段之间可靠流转”。它尤其适合客服、售前、退款、保修、开户、审批等多阶段对话场景：用户必须先提供某些信息，系统才能解锁下一步能力。

## 40.1 本章要解决的问题

很多 Agent 对话并不是一次性问答，而是分阶段推进的业务流程。以客服退款为例，系统可能必须先收集订单号，再验证保修状态，然后才允许处理退款。如果模型一开始就调用退款工具，流程就越过了必要前置条件。

普通单 Agent 可以通过 prompt 要求“先问保修号再退款”，但 prompt 约束不够稳定。更稳的方式是把流程阶段写进 state，让工具更新 state，让系统根据 state 改变行为。这样，能力解锁不再只依赖模型是否记得规则，而是由状态机式的运行机制保证。

Handoffs 要解决的就是这类问题：

- 如何让 Agent 在不同阶段使用不同 prompt 和 tools？
- 如何让状态跨多轮对话持久存在？
- 如何通过工具调用切换当前阶段或活跃 Agent？
- 如何保证 handoff 之后的消息历史仍然是合法的？
- 什么时候用一个 Agent 加 middleware，什么时候用多个 agent subgraphs？

## 40.2 Handoffs 的核心机制

Handoffs 的核心机制可以概括为一句话：工具更新状态，状态决定下一步行为。

```mermaid
flowchart LR
    A["用户消息"] --> B["当前配置下的 Agent"]
    B --> C["模型决定调用 handoff tool"]
    C --> D["tool 返回 Command(update=...)"]
    D --> E["更新 current_step 或 active_agent"]
    E --> F["下一轮读取状态"]
    F --> G["切换 prompt/tools 或路由到新 Agent"]
```

这个机制有四个关键特征：

| 特征 | 含义 |
| --- | --- |
| State-driven behavior | 行为由 `current_step`、`active_agent` 等状态变量决定 |
| Tool-based transitions | 工具调用通过 `Command` 更新状态变量 |
| Direct user interaction | 每个阶段或活跃 Agent 都可以直接处理用户消息 |
| Persistent state | 状态跨对话轮次保留 |

与 Subagents 相比，Handoffs 更强调“谁现在在和用户对话”。Subagent 默认不直接面对用户，主 Agent 负责最终表达；Handoffs 中，某个阶段配置或某个 Agent 可以成为当前活跃处理者，并在后续轮次继续接收用户消息。

## 40.3 什么时候使用 Handoffs

Handoffs 适合有顺序约束、多阶段对话和直接用户互动的场景。

典型例子包括：

- 客服流程：先收集保修信息，再进入技术支持或退款处理。
- 销售流程：先判断购买意图，再切换到报价、试用或合同阶段。
- 账户恢复：先验证身份，再允许修改邮箱或重置密码。
- 审批流程：先收集申请信息，再进入审核、补充材料或执行阶段。
- 教学系统：先评估水平，再切换到练习、讲解或测试模式。

如果任务只是一次性分派给专家执行，Subagents 或 Router 通常更合适。如果用户需要在某个专家或阶段中持续对话，Handoffs 更自然。

可以用下面的判断：

| 需求 | 更适合的模式 |
| --- | --- |
| 主 Agent 委托专家完成子任务，然后收回结果 | Subagents |
| 用户进入某个专家或阶段，并在后续轮次继续对话 | Handoffs |
| 输入先分类再分发 | Router |
| 只是按需加载专业说明 | Skills |
| 有强业务流程和复杂状态 | Custom workflow 或 Handoffs + LangGraph |

## 40.4 最小实现：handoff tool 返回 Command

Handoff 的基本实现是一个工具返回 `Command`，并在 `update` 中修改状态变量。

```python
from langchain.tools import tool
from langchain.messages import ToolMessage
from langgraph.types import Command

@tool
def transfer_to_specialist(runtime) -> Command:
    """Transfer to the specialist agent."""
    return Command(
        update={
            "messages": [
                ToolMessage(
                    content="Transferred to specialist",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
            "current_step": "specialist",
        }
    )
```

这段代码里有两个必须理解的点。

第一，`current_step` 是行为切换的触发器。后续 middleware、router 或 graph node 会读取它，并决定使用哪套 prompt、tools 或 agent。

第二，`ToolMessage` 不是可选装饰。LLM 调用工具后，消息历史中需要出现与该 tool call 匹配的工具响应。`tool_call_id` 用来把 `ToolMessage` 和模型生成的 tool call 配对。如果缺少这个响应，conversation history 会变成不完整结构，下游模型可能报错或产生异常行为。

因此，handoff tool 即使只是更新状态，也要完成工具调用的请求-响应闭环。

## 40.5 单 Agent + Middleware：多数 Handoff 的首选方案

LangChain 文档明确建议：多数 handoffs 场景优先使用 single agent with middleware。也就是说，系统只有一个 Agent，但它的行为会根据 state 动态改变。

基本做法是：

1. 在 state 中定义 `current_step`，例如默认值为 `"triage"`。
2. 工具调用返回 `Command`，更新 `current_step` 和其他业务字段。
3. Middleware 在每次 model call 前读取 `current_step`。
4. Middleware 根据当前阶段替换 system prompt 和可用 tools。
5. Agent 在新配置下继续处理用户消息。

文档中的客服示例大致如下：

```python
class SupportState(AgentState):
    current_step: str = "triage"
    warranty_status: str | None = None

@tool
def record_warranty_status(status: str, runtime: ToolRuntime[None, SupportState]) -> Command:
    return Command(update={
        "messages": [
            ToolMessage(
                content=f"Warranty status recorded: {status}",
                tool_call_id=runtime.tool_call_id,
            )
        ],
        "warranty_status": status,
        "current_step": "specialist",
    })
```

随后，`wrap_model_call` middleware 根据 `current_step` 应用不同配置：

```python
@wrap_model_call
def apply_step_config(request: ModelRequest, handler: Callable) -> ModelResponse:
    step = request.state.get("current_step", "triage")
    configs = {
        "triage": {
            "prompt": "Collect warranty information...",
            "tools": [record_warranty_status],
        },
        "specialist": {
            "prompt": "Provide solutions based on warranty: {warranty_status}",
            "tools": [provide_solution, escalate],
        },
    }
    config = configs[step]
    request = request.override(
        system_prompt=config["prompt"].format(**request.state),
        tools=config["tools"],
    )
    return handler(request)
```

这种方案的好处是简单。消息历史自然保留在同一个 Agent 中，不需要在多个 graph node 之间手动搬运消息。对于客服、表单收集、阶段式业务流程，这是最稳的起点。

## 40.6 为什么 middleware 方案适合多数场景

Single agent with middleware 看起来没有“多个 Agent”那么直观，但它往往更可靠。

| 优势 | 说明 |
| --- | --- |
| 消息历史自然连续 | 不需要手动决定哪些消息传给下一个 agent |
| 状态变量清晰 | `current_step` 直接表达当前阶段 |
| 工具可动态切换 | 每个阶段只暴露当前允许的 tools |
| Prompt 可动态切换 | 每个阶段有自己的行为说明 |
| 实现成本低 | 不需要构建多节点 graph |
| 调试更简单 | trace 中只有一个 Agent，配置变化由 state 决定 |

它特别适合“同一个身份在不同阶段做不同事情”的系统。例如一个客服 Agent 在 triage 阶段负责收集信息，在 specialist 阶段负责解决问题，在 escalation 阶段负责转人工。这些阶段不一定需要变成多个独立 Agent；它们可以是同一个 Agent 的不同配置。

这也减少了上下文工程的复杂度。因为对话历史在同一个 Agent 内自然流动，不需要手动构造 handoff message pair，也不容易出现跨 agent 消息不合法。

## 40.7 多 Agent Subgraphs：真正切换到不同 Agent 节点

另一种实现方式是 multiple agent subgraphs。每个 agent 是 graph 中的独立节点，handoff tool 返回 `Command(goto=..., graph=Command.PARENT)`，让父图路由到另一个 agent node。

这种方式适合 agent 实现真的不同的场景。例如 sales agent 和 support agent 不只是 prompt 不同，而是各自本身就是复杂 graph：一个包含报价、合同和 CRM 检索；另一个包含故障诊断、知识库检索和人工升级。

一个 handoff tool 可能类似这样：

```python
@tool
def transfer_to_sales(runtime: ToolRuntime) -> Command:
    last_ai_message = next(
        msg for msg in reversed(runtime.state["messages"])
        if isinstance(msg, AIMessage)
    )
    transfer_message = ToolMessage(
        content="Transferred to sales agent",
        tool_call_id=runtime.tool_call_id,
    )
    return Command(
        goto="sales_agent",
        update={
            "active_agent": "sales_agent",
            "messages": [last_ai_message, transfer_message],
        },
        graph=Command.PARENT,
    )
```

这里有一个关键点：`graph=Command.PARENT` 表示这次跳转发生在父图层级，而不是停留在当前子图内部。`goto="sales_agent"` 告诉父图下一步执行 sales agent node。

## 40.8 单 Agent 与多 Subgraph 的选择

LangChain 文档给出的建议很直接：大多数 handoffs 用 single agent with middleware，只有当你需要 bespoke agent implementations 时，才使用 multiple agent subgraphs。

可以把选择标准整理如下：

| 场景 | 推荐方案 |
| --- | --- |
| 只是不同阶段使用不同 prompt 和 tools | 单 Agent + middleware |
| 同一对话身份根据状态变化能力 | 单 Agent + middleware |
| 需要简单客服、退款、保修流程 | 单 Agent + middleware |
| 每个阶段本身是复杂 Agent 或 graph | 多 agent subgraphs |
| 各 agent 有独立 retrieval、reflection、planning 流程 | 多 agent subgraphs |
| 需要显式图级路由和节点级隔离 | 多 agent subgraphs |

多 subgraph 的代价主要是 context engineering。不同 agent node 之间不会自动知道“应该继承哪些消息”。你必须显式决定传递哪些消息、摘要或状态。如果传少了，下游 agent 缺上下文；传多了，下游 agent 会被无关历史干扰，并增加 token 成本。

## 40.9 Handoff 中的消息配对：AIMessage 与 ToolMessage

在 subgraph handoffs 中，最容易出错的是消息历史合法性。LLM 期望每个 tool call 都有对应 tool response。因此，当一个 agent 通过 tool call 发起 handoff，并用 `Command.PARENT` 跳转到另一个 agent 时，传递给父图或接收 agent 的 messages 至少要包含两部分：

1. 触发 handoff 的 `AIMessage`，其中包含 tool call。
2. 响应该 tool call 的 `ToolMessage`，其中使用相同 `tool_call_id`。

如果只传 `ToolMessage`，接收方不知道它响应的是哪个 tool call；如果只传 `AIMessage`，消息历史中有未完成工具调用。两者缺一都会造成不完整对话。

这也是为什么文档示例在 `update["messages"]` 中传 `[last_ai_message, transfer_message]`，而不是只更新 `active_agent`。

可以把它记成一条规则：handoff 不是悄悄改路由，它仍然是一次工具调用，所以必须完成工具调用的消息闭环。

## 40.10 为什么不要传完整 subagent 历史

文档特别提醒：handoff 时不建议把完整 subagent conversation 全部传给接收 agent。原因有两个。

第一，完整历史可能包含大量内部推理、工具调用、局部约束和临时信息。接收 agent 不一定需要这些内容，甚至可能被它们误导。

第二，完整历史会显著增加 token 成本。随着多次 handoff，消息历史会不断膨胀，最终让系统在每次调用中处理大量无关信息。

更好的做法是传递高层协调所需的最小消息集。通常是 handoff pair，即触发 handoff 的 `AIMessage` 和一个说明转交原因的 `ToolMessage`。如果接收 agent 需要更多背景，可以把摘要写进 `ToolMessage.content`，而不是传 raw history。

例如：

```python
ToolMessage(
    content=(
        "Transferred to sales agent. User is asking about enterprise pricing. "
        "Support triage found no technical issue."
    ),
    tool_call_id=runtime.tool_call_id,
)
```

这就是 Context Engineering 在 handoffs 中的体现：不是把所有信息搬过去，而是传递下游 agent 做决策所需的最小充分上下文。

## 40.11 active_agent：跨轮次保持当前处理者

Handoffs 的一个重要价值是状态可以跨轮次持久存在。多 agent subgraph 示例里，state 中有 `active_agent` 字段。图启动时先通过 `route_initial` 读取 `active_agent`，决定从 sales agent 还是 support agent 开始；每个 agent 执行后，再通过 `route_after_agent` 决定是结束还是继续路由。

这让系统支持这样的体验：

1. 用户最初进入 sales agent。
2. 用户问技术问题，sales agent 调用 `transfer_to_support`。
3. `active_agent` 更新为 `support_agent`。
4. 后续用户继续说“还有一个问题”，系统默认从 support agent 开始，而不是重新从 sales agent 或通用入口开始。

这就是 Handoffs 与一次性 Router 的关键区别：Router 常常是每轮重新分类；Handoffs 借助持久状态让当前活跃处理者跨轮次保留。

## 40.12 结束对话：最终消息应是 AIMessage

当 Agent 把控制权还给用户，也就是结束当前 turn 时，最终消息应该是 `AIMessage`。这有两个原因。

第一，从消息结构看，最终 `AIMessage` 表示模型已经完成本轮响应，没有未处理的 tool calls。第二，从前端或应用层看，最终 `AIMessage` 通常意味着可以把内容显示给用户，并把本轮执行视为完成。

如果最后停在 `ToolMessage` 或中间状态，UI 可能不知道该显示什么，Agent 也可能在下一轮看到不完整的上下文。因此，在 handoff 流程中，router 判断是否结束时，常见逻辑是：如果最后一条消息是没有 tool calls 的 `AIMessage`，则进入 `END`。

## 40.13 Tool semantics：handoff tool 是否应该有副作用

Handoff tool 最核心的职责是更新路由状态，例如 `current_step` 或 `active_agent`。但真实业务中，人们常常想让它顺手做别的事，例如创建工单、记录日志、发送通知、写入 CRM。

这需要谨慎。文档在 implementation considerations 中提醒，要明确 handoff tools 的语义：它们只是更新 routing state，还是也执行 side effects。

一个稳妥原则是：

- Handoff tool 默认只做状态转移和必要消息闭环。
- 业务副作用拆成独立 tool，例如 `create_support_ticket`。
- 如果必须在 handoff 中做副作用，要保证幂等性、错误处理和审计。

原因很简单：handoff 是控制流操作。如果它还混合业务写入，一旦出现重试、回滚、用户取消、人工审核或并发执行，调试会变复杂。把“转交控制权”和“执行业务动作”拆开，通常更清晰。

## 40.14 与 Subagents 的对比

Subagents 和 Handoffs 都属于 multi-agent 模式，但它们解决的问题不同。

| 对比项 | Subagents | Handoffs |
| --- | --- | --- |
| 控制权 | 主 Agent 始终是协调者 | 当前活跃状态或 Agent 会切换 |
| 用户交互 | 用户通常只与主 Agent 对话 | 用户可以持续与当前活跃 Agent/状态对话 |
| 子任务语义 | 委托任务，返回结果 | 转移对话阶段或控制权 |
| 状态默认 | Subagent 通常 stateless | Handoff 依赖持久状态 |
| 最适合 | 并行专家、上下文隔离、集中合成 | 多阶段对话、顺序约束、能力解锁 |
| 风险点 | 输入输出设计、结果合成 | 消息配对、状态路由、上下文传递 |

如果你只是想让 research agent 帮忙查资料，然后主 Agent 写总结，选 Subagents。如果用户先进入售前，再转技术支持，并希望后续多轮都由技术支持继续处理，选 Handoffs。

## 40.15 实现检查表

设计 Handoffs 时，可以按下面顺序检查。

| 检查项 | 推荐判断 |
| --- | --- |
| 是否真的需要 handoff | 如果只是一次性委托任务，用 Subagents 或 Router 更简单 |
| 状态变量是什么 | `current_step` 表示阶段，`active_agent` 表示当前处理者 |
| 状态是否持久化 | 使用 checkpointer 让状态跨轮次保留 |
| 转移由谁触发 | 通常由 tool 返回 `Command(update=...)` |
| 是否需要 ToolMessage | 只要是 tool call，就要有匹配 `tool_call_id` 的响应 |
| 用 middleware 还是 subgraph | 大多数用单 Agent + middleware，复杂 Agent 才用 subgraph |
| 每个阶段暴露哪些 tools | 只暴露当前阶段允许的工具 |
| 每个阶段的 prompt 是什么 | prompt 应反映当前业务职责和约束 |
| handoff 传递哪些上下文 | 优先传 handoff pair 和摘要，不传完整历史 |
| tool 是否有副作用 | 控制流转移与业务副作用尽量分离 |
| 如何结束 | 最终返回无 tool calls 的 `AIMessage` |

Handoffs 的关键不是让 Agent “看起来会转交”，而是让转交后的行为、权限、上下文和历史结构都保持一致。状态变量、工具消息配对和上下文过滤，是这套模式能否稳定工作的核心。

## 本章小结

Handoffs 是一种通过状态驱动 Agent 行为切换的 multi-agent 模式。它的核心机制是：工具调用返回 `Command`，更新 `current_step` 或 `active_agent`，后续模型调用或图路由根据这些状态切换 prompt、tools 或 agent node。

本章最重要的判断有三点。第一，多数 handoff 场景优先用单 Agent + middleware，因为消息历史自然连续，动态配置更简单。第二，只有当不同阶段本身是复杂 Agent 或 graph 时，才使用多 agent subgraphs。第三，subgraph handoff 必须做好 context engineering：传递触发 handoff 的 `AIMessage` 和匹配的 `ToolMessage`，必要时用摘要补充背景，不要把完整内部历史直接交给下一个 agent。

读完这一章后，读者应该能区分 Subagents 与 Handoffs，能用 `Command` 和状态变量实现阶段切换，也能理解为什么 handoff tool 的消息闭环、持久状态和上下文过滤是生产系统里的关键细节。

## 参考资料

- LangChain Docs: Handoffs  
  https://docs.langchain.com/oss/python/langchain/multi-agent/handoffs
- LangChain Docs: Multi-agent  
  https://docs.langchain.com/oss/python/langchain/multi-agent
- LangChain Docs: Subagents  
  https://docs.langchain.com/oss/python/langchain/multi-agent/subagents
- LangChain Docs: Context engineering  
  https://docs.langchain.com/oss/python/langchain/context-engineering
- LangGraph Docs: Command  
  https://docs.langchain.com/oss/python/langgraph/use-graph-api
