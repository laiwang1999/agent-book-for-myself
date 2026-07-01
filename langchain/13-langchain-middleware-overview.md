# 第 13 章 Middleware Overview：在 Agent Loop 中插入可组合控制层

## 导读

这一章对应 LangChain 官方文档中的 Middleware overview 页面。它是 Middleware 章节的入口页，内容不长，但定位非常关键：Middleware 是控制和定制 Agent 执行过程的主要机制。

前面几章已经讲过 Agent loop：模型读取 messages，决定是否调用 tools，工具结果回写，模型继续运行，直到任务完成。Middleware 的作用是让开发者在这个 loop 的关键位置插入逻辑：记录日志、改写 prompt、过滤工具、格式化输出、增加重试、设置 fallback、提前终止、应用 rate limit、执行 guardrails、检测 PII、插入 human-in-the-loop。

可以把 middleware 理解为 Agent harness 的横切控制层。它不替代模型、工具、messages 或 state，而是在它们之间的流动路径上施加策略。

## 13.1 本章要解决的问题

Middleware overview 页面主要回答这些问题：

| 问题 | 对应答案 |
| --- | --- |
| Middleware 用来做什么？ | 更精细地控制 agent 内部发生的事情。 |
| 如何加入 middleware？ | 在 `create_agent(..., middleware=[...])` 中传入。 |
| Middleware 能控制哪些行为？ | logging、prompt transformation、tool selection、output formatting、retries、fallbacks、early termination、rate limits、guardrails、PII detection。 |
| Middleware 位于哪里？ | 它运行在 `create_agent` 返回的 compiled LangGraph 中。 |
| Agent 被放入更大 StateGraph 后 middleware 还有效吗？ | 有效，hooks 会随 agent node/subgraph 一起运行。 |
| 什么时候需要把 Agent 嵌入更大 LangGraph？ | 当标准 loop 之外还需要分类、路由、fan-out、deterministic steps 或多 Agent stitching。 |

本章是后续 Prebuilt middleware 和 Custom middleware 的概念入口。

## 13.2 Agent Loop 中可以插入哪些控制点

核心 Agent loop 可以简化为：

```text
准备上下文
  -> 调用模型
  -> 模型选择工具
  -> 执行工具
  -> 把工具结果写回 messages
  -> 再次调用模型
  -> 直到没有更多 tool call
```

Middleware 可以在这些步骤前后运行。它让开发者回答更细的问题：

- 模型调用前，是否要裁剪或总结 messages？
- 模型调用前，是否要动态改写 system prompt？
- 模型调用前，是否要根据权限过滤 tools？
- 模型调用失败时，是否要 retry 或 fallback 到另一个模型？
- 工具调用前，是否要检查参数、权限或 PII？
- 工具调用失败时，是否要把错误转成模型可恢复的 ToolMessage？
- 工具调用前，是否需要人工审批？
- 模型输出后，是否要检查内容安全或结构化格式？
- 整个 loop 是否应该提前终止？

这些能力如果全部写进业务代码，会让 Agent 很快变成难以维护的大函数。Middleware 把每类 concern 拆成独立组件，便于组合和测试。

## 13.3 为什么 Middleware 是横切层

Agent 生产化常见问题往往不是单个工具函数能解决的，而是横跨整个运行过程。

| Concern | 为什么适合 Middleware |
| --- | --- |
| Logging / analytics | 需要观察模型调用、工具调用和中间状态。 |
| Prompt transformation | 发生在模型调用前，可能依赖 state、context 或用户信息。 |
| Tool selection | 每次模型调用前都可能根据权限或状态改变可用工具。 |
| Output formatting | 模型输出后需要统一处理。 |
| Retries / fallbacks | 模型或工具失败时需要跨组件统一策略。 |
| Early termination | 需要拦截 loop，而不是等模型自然结束。 |
| Rate limits | 需要对模型调用或工具调用施加全局约束。 |
| Guardrails | 需要在输入、输出或工具调用路径上确定性执行。 |
| PII detection | 需要对 messages、tool input/output、stream output 做统一脱敏或阻断。 |
| Human-in-the-loop | 需要在高风险工具调用前暂停和恢复。 |

这些 concern 的共同点是：它们不属于某一个工具，也不属于某一次模型调用，而是覆盖 Agent loop 的某一段路径。Middleware 正是为这种横切控制设计的。

## 13.4 最小使用方式

官方页面给出最小模式：

```python
from langchain.agents import create_agent
from langchain.agents.middleware import (
    SummarizationMiddleware,
    HumanInTheLoopMiddleware,
)

agent = create_agent(
    model="gpt-5.5",
    tools=[...],
    middleware=[
        SummarizationMiddleware(...),
        HumanInTheLoopMiddleware(...),
    ],
)
```

这里有两个信息。

第一，middleware 是一个列表，可以组合多个。它们不是互斥开关。

第二，middleware 的顺序会影响执行。比如先做 PII redaction 再写日志，和先写日志再做 redaction，安全结果完全不同。设计 middleware 列表时，必须明确哪些逻辑应该更早运行。

工程上建议：把安全、权限、脱敏类 middleware 放在靠前位置；把日志、观测类 middleware 的输出范围和敏感数据策略设计清楚。

## 13.5 Middleware 与 Prebuilt 能力

LangChain 提供许多 prebuilt middleware。Overview 页面只列出类别，后续页面会展开。可以先按功能分组理解。

| 类型 | 解决问题 |
| --- | --- |
| Summarization | 控制 message history 和 context window。 |
| Human-in-the-loop | 在高风险工具调用前暂停等待人工决策。 |
| Retry | 模型或工具调用失败时重试。 |
| Fallback | 主模型或工具失败时切换备用路径。 |
| PII detection | 检测、阻断、脱敏敏感信息。 |
| Guardrails | 对输入、输出、工具参数执行策略。 |
| Tool selection | 根据权限、状态或上下文动态暴露工具。 |
| Output formatting | 统一整理输出或写入 structured result。 |

Prebuilt middleware 适合常见问题。Custom middleware 适合业务特定逻辑，例如租户权限、内部合规策略、特定日志格式、特定上下文注入、特定工具审批流程。

## 13.6 Middleware 不只是 Agent 外层 Wrapper

官方页面强调：Middleware is not a separate runtime。Hooks run inside the compiled LangGraph that `create_agent` returns。

这句话很重要。它说明 middleware 不是包在 agent 外面的普通函数装饰器，而是被编译进 Agent 的 LangGraph 运行结构中。它能访问 Agent state、tool calls、model requests、runtime context，并参与 checkpoint、interrupt、streaming 等运行过程。

因此，middleware 可以做到普通外层 wrapper 做不到的事情：

- 在每次模型调用前改写 messages。
- 在工具调用前暂停。
- 在工具调用失败后返回 ToolMessage。
- 在 streaming wire output 离开 run 前脱敏。
- 在 state 更新前后插入逻辑。
- 与 checkpointer 和 thread state 一起工作。

这也是 LangChain agent 构建在 LangGraph 之上的直接体现。

## 13.7 在 LangGraph Workflow 中使用带 Middleware 的 Agent

官方页面给出一个重要模式：可以把整个 agent，包括它的 middleware，放入更大的 `StateGraph` 中，作为 node 或 subgraph 使用。

示例结构：

```python
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.graph import START, StateGraph

email_agent = create_agent(
    model="claude-sonnet-4-6",
    tools=[read_email, send_email],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={"send_email": True},
        )
    ],
)

graph = (
    StateGraph(AgentState)
    .add_node("classify", classify_node)
    .add_node("email_agent", email_agent)
    .add_edge(START, "classify")
    .add_conditional_edges("classify", route)
    .compile()
)
```

在这个结构中，`email_agent` 不是被剥掉 middleware 后放进 graph，而是连同 HITL、summarization、PII redaction、retries、自定义 hooks 一起作为 node/subgraph 运行。

这使得 LangChain agent 可以嵌入更复杂的 deterministic workflow 中，而不失去 agent 内部控制能力。

## 13.8 什么时候需要更大的 StateGraph

标准 `create_agent` 适合“模型调用工具直到结束”的 loop。但有些应用需要更明确的外层拓扑。

官方页面给出几个信号：

| 信号 | 为什么需要更大 Graph |
| --- | --- |
| 先分类再路由 | 标准 Agent loop 不表达外部分类节点和条件分支。 |
| 在多个 agents 之间路由 | 需要 supervisor、specialists 或业务路由。 |
| Fan-out 并行工作 | 需要同时调用多个分支，再合并结果。 |
| Deterministic steps | 某些步骤不应该由模型决定，而应固定执行。 |
| 多个 agent calls stitch together | 需要把多个 agent 输出按业务流程串起来。 |

示例：邮件处理系统可以先由 deterministic `classify_node` 判断邮件类型，再路由到 `email_agent`、`billing_agent` 或 `support_agent`。每个 agent 内部仍可有自己的 middleware。

这种分层设计比把所有逻辑塞进一个巨大的 agent prompt 更可维护。

## 13.9 HumanInTheLoopMiddleware 的工具名匹配

官方页面特别提醒：`HumanInTheLoopMiddleware` 根据每个 tool 的 `.name` 匹配。

Python 中，`@tool` 装饰的函数默认使用函数名作为工具名。因此：

```python
@tool
def send_email(...):
    ...
```

对应 middleware 配置应写：

```python
HumanInTheLoopMiddleware(
    interrupt_on={"send_email": True}
)
```

如果自定义了工具名，就要使用自定义后的 name。这个细节很容易造成审批失效：你以为拦截了工具，实际 tool name 不匹配，Agent 直接执行了高风险操作。

工程上，高风险工具应有测试覆盖，验证 middleware 确实拦截了目标工具。

## 13.10 Subgraph Checkpointer Scope：需要关注状态边界

官方页面最后提到可参考 Use subgraphs，了解 subgraph composition patterns，包括 checkpointer scoping：per-invocation versus per-thread。

这意味着，当 agent 被嵌入更大 LangGraph 中时，要明确它的 checkpoint 和 memory 范围：

| Scope | 含义 |
| --- | --- |
| Per-invocation | 每次调用子图时独立保存，适合临时任务。 |
| Per-thread | 同一 thread 中复用子图状态，适合持续对话或长期任务链。 |

如果不明确 state boundary，可能出现：

- 子 Agent 记住了不该跨调用保留的信息。
- 子 Agent 无法记住应保留的上下文。
- HITL 恢复点与外层 graph 不一致。
- checkpoint history 难以解释。

Middleware 随 agent node 运行，但 memory 和 checkpoint scope 仍需要在 graph 设计时明确。

## 13.11 Middleware 与前面章节的关系

Middleware 不是孤立主题，它会连接前面所有核心组件。

| 前面章节 | Middleware 如何介入 |
| --- | --- |
| Agents | 在 agent loop 的模型调用、工具调用、结束条件中插入逻辑。 |
| Models | 对模型调用做 retry、fallback、dynamic model selection、rate limit。 |
| Messages | 在 before model 阶段裁剪、总结、改写、脱敏 messages。 |
| Tools | 在工具调用前过滤、审批、重试、处理错误。 |
| Short-term memory | 读取或更新 state，执行 summarization 和 memory trimming。 |
| Event streaming | 注册 transformers，或在 wire output 前做 redaction。 |
| Structured output | 对结构化结果做验证、修复或后处理。 |

这也是为什么 middleware 是 LangChain agent 生产化的重要分界线。Demo 可以只用 model + tools；生产系统通常离不开 middleware。

## 13.12 Middleware 设计原则

设计 middleware 时，可以遵守几条原则。

第一，一个 middleware 只处理一个 concern。不要写一个同时做 prompt 拼接、权限检查、日志、重试、PII 脱敏和工具审批的巨大 middleware。

第二，顺序要明确。安全和权限相关逻辑通常应早于日志和输出；redaction 应早于外部暴露；retry 应只包住可恢复错误。

第三，不要用 prompt 替代确定性策略。安全、权限、PII、支付、发消息这类策略应在 middleware 或后端逻辑中执行，而不是只写在 system prompt 中。

第四，middleware 应可测试。尤其是 HITL、tool filtering、guardrails 和 PII redaction，应有明确输入输出测试。

第五，middleware 应保留可观测性。它们改变 Agent 行为，应让 LangSmith trace、日志或 custom events 能解释这些改变。

## 13.13 本章在整组资料中的位置

第 5 到第 12 章讲了 Agent 的核心组件：Agent loop、models、messages、tools、memory、streaming 和 structured output。本章开始进入“控制 Agent 如何运行”的层次。

后续 Prebuilt middleware 页面会讲官方内置能力；Custom middleware 页面会讲如何自己写 hooks 和 decorators。再往后的 guardrails、runtime、context engineering、human-in-the-loop，也都可以理解为 middleware 思想在特定场景中的展开。

Middleware 是从“能跑的 Agent”走向“可控的 Agent”的关键步骤。

## 本章小结

Middleware 提供了一种在 Agent loop 中控制和定制执行过程的机制。它可以用于 logging、analytics、debugging、prompt transformation、tool selection、output formatting、retries、fallbacks、early termination、rate limits、guardrails、PII detection 和 human-in-the-loop。

它不是单独运行时，而是运行在 `create_agent` 返回的 compiled LangGraph 中。因此，当 agent 被放入更大的 StateGraph 作为 node 或 subgraph 时，middleware 会随 agent 一起运行。工程上应把 middleware 当作 Agent harness 的横切控制层：每个 middleware 处理一个清晰 concern，顺序明确，安全策略确定性执行，并通过测试和 trace 保持可解释。

## 参考资料

- LangChain Docs: [Middleware overview](https://docs.langchain.com/oss/python/langchain/middleware/overview)
- LangChain Docs: [Prebuilt middleware](https://docs.langchain.com/oss/python/langchain/middleware)
- LangChain Docs: [Custom middleware](https://docs.langchain.com/oss/python/langchain/middleware/custom)
- LangChain Docs: [Agents](https://docs.langchain.com/oss/python/langchain/agents)
- LangChain Docs: [Tools](https://docs.langchain.com/oss/python/langchain/tools)
- LangChain Docs: [Short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)
- LangChain Docs: [Event streaming](https://docs.langchain.com/oss/python/langchain/event-streaming)
- LangChain Docs: [Human-in-the-loop](https://docs.langchain.com/oss/python/langchain/human-in-the-loop)
- LangGraph Docs: [Use subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs)
