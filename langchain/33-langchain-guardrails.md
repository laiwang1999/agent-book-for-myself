# 第 33 章 Guardrails：把 Agent 安全控制做成分层执行边界

## 导读

这一章对应 LangChain 官方文档中的 Guardrails 页面。前面几章集中在前端：如何展示 Agent 的消息、工具、审批、分支、重连、报告和集成。本章回到 Agent 后端执行链路，讨论一个生产系统绕不开的问题：如何在 Agent 执行前、执行中、执行后加入安全、合规和业务规则控制。

Guardrails 可以理解为 Agent 的安全护栏。它们不是单一功能，而是一组分层控制：输入侧可以检测不合规请求，模型调用前后可以处理敏感信息，工具执行前可以要求人工审批，最终输出前可以做安全审查或质量验证。LangChain 推荐用 Middleware 实现 guardrails，因为 Middleware 能插入 Agent Loop 的关键位置。

本章重点讲清楚：确定性 guardrails 与模型式 guardrails 的区别；内置 PII detection 和 Human-in-the-loop 如何使用；自定义 before-agent 与 after-agent guardrails 分别适合什么场景；多个 guardrails 如何堆叠成防线，而不是互相覆盖。

## 33.1 本章要解决的问题

Agent 具备自主调用模型和工具的能力，因此风险也比普通文本生成更广：

- 用户输入可能包含 PII、密钥、支付信息或其它敏感内容。
- 用户可能尝试 prompt injection，让 Agent 忽略系统规则或泄露数据。
- Agent 可能调用高风险工具，例如发邮件、删数据、转账、执行命令。
- 模型输出可能包含不合规、不准确或有害内容。
- 工具结果可能把内部数据、日志、错误堆栈暴露给模型或用户。
- 业务规则要求某些请求必须被拒绝、降级或进入人工审核。

Guardrails 的目标不是让 Agent “永远不会出错”。更现实的目标是：在关键执行点拦截明显风险，在高风险动作前加入人类控制，在输出返回前做最终检查，并把控制逻辑做成可测试、可观测的 middleware。

## 33.2 两类 Guardrails：确定性与模型式

官方页面把 guardrails 分成两类：deterministic guardrails 和 model-based guardrails。

| 类型 | 工作方式 | 优点 | 局限 |
| --- | --- | --- | --- |
| Deterministic guardrails | 使用 regex、关键词、显式规则、类型校验 | 快、便宜、可预测、易测试 | 难以理解语义，可能漏掉变体 |
| Model-based guardrails | 使用 LLM 或分类器评估内容 | 能识别隐含风险和语义变体 | 更慢、更贵，也可能误判 |

在工程上，两者不应互相替代，而应分层使用：

- 对邮箱、信用卡、API key、关键词、速率限制，用确定性规则。
- 对复杂政策、语义安全、质量判断、上下文相关风险，用模型式评估。
- 对真正高风险动作，不只依赖模型判断，而要加入 Human-in-the-loop。

一个好的 guardrail 系统通常是“快规则在前，慢模型在后，高风险人工确认兜底”。

## 33.3 Guardrails 应放在哪些执行点

LangChain 建议通过 Middleware 实现 guardrails，因为 Middleware 可以插入不同执行点：

| 执行点 | 适合的 Guardrail |
| --- | --- |
| `before_agent` | 鉴权、限流、请求级内容过滤、业务规则入口校验 |
| `before_model` | 上下文压缩、PII redaction、动态 prompt 限制 |
| `wrap_model_call` | 模型调用 retry、fallback、模型前后安全包裹 |
| `wrap_tool_call` | 工具权限、参数校验、工具结果脱敏、幂等保护 |
| `after_model` | 检查模型输出、阻断错误工具调用意图 |
| `after_agent` | 最终输出安全审查、质量验证、合规扫描 |
| interrupt / HITL | 高风险工具执行前人工审批 |

这意味着 guardrails 不是只能放在输入和输出两端。Agent 的风险发生在整个 loop 中：模型会决定工具，工具会返回数据，数据会进入下一轮模型调用，最终再返回用户。因此 guardrails 应围绕执行流设计。

## 33.4 内置 Guardrail 一：PII Detection

LangChain 提供 `PIIMiddleware`，用于检测并处理 Personally Identifiable Information。它支持常见内置类型：

| PII 类型 | 含义 |
| --- | --- |
| `email` | 邮箱地址 |
| `credit_card` | 信用卡号，带 Luhn 校验 |
| `ip` | IP 地址 |
| `mac_address` | MAC 地址 |
| `url` | URL |

处理策略包括：

| 策略 | 行为 | 示例 |
| --- | --- | --- |
| `redact` | 替换为 `[REDACTED_{PII_TYPE}]` | `[REDACTED_EMAIL]` |
| `mask` | 部分遮盖 | `****-****-****-1234` |
| `hash` | 替换为确定性哈希 | `a8f5f167...` |
| `block` | 检测到即抛错 | 阻断请求 |

示例：

```python
from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware

agent = create_agent(
    model="gpt-5.5",
    tools=[customer_service_tool, email_tool],
    middleware=[
        PIIMiddleware(
            "email",
            strategy="redact",
            apply_to_input=True,
        ),
        PIIMiddleware(
            "credit_card",
            strategy="mask",
            apply_to_input=True,
        ),
        PIIMiddleware(
            "api_key",
            detector=r"sk-[a-zA-Z0-9]{32}",
            strategy="block",
            apply_to_input=True,
        ),
    ],
)
```

这里有几个关键配置：

| 参数 | 含义 |
| --- | --- |
| `pii_type` | 内置类型或自定义类型名称 |
| `strategy` | 检测到后如何处理 |
| `detector` | 自定义 regex 或 detector function |
| `apply_to_input` | 检查用户输入 |
| `apply_to_output` | 检查 AI 输出 |
| `apply_to_tool_results` | 检查工具结果 |

官方页面还说明，`apply_to_output=True` 时，`PIIMiddleware` 可以 redacts streamed wire output，包括 text deltas、tool-call args、tool outputs 和 state snapshots。这个能力依赖 stream transformer，并要求 `langchain>=1.3.2`。

## 33.5 PII 策略如何选择

不同 PII 策略适合不同场景：

| 场景 | 推荐策略 | 原因 |
| --- | --- | --- |
| 日志中不应保留邮箱 | `redact` | 完全移除明文 |
| 用户需要识别卡号尾号 | `mask` | 保留最小可识别信息 |
| 需要跨会话关联同一实体 | `hash` | 不暴露原文但可关联 |
| API key、访问令牌 | `block` | 不应进入模型或日志 |
| 医疗、金融强合规输入 | `redact` 或 `block` | 依业务规则决定是否允许处理 |

不要简单把所有敏感内容都 `redact`。例如客服系统可能需要识别用户邮箱以查询工单，这时应在安全边界内保留或 hash；但 API key 一旦进入模型上下文，就应直接 block。

## 33.6 内置 Guardrail 二：Human-in-the-loop

高风险工具不适合只靠模型判断是否安全。LangChain 提供 `HumanInTheLoopMiddleware`，在敏感工具执行前暂停，等待人工 approve、edit 或 reject。

```python
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

agent = create_agent(
    model="gpt-5.5",
    tools=[search_tool, send_email_tool, delete_database_tool],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "send_email": True,
                "delete_database": True,
                "search": False,
            }
        ),
    ],
    checkpointer=InMemorySaver(),
)

config = {"configurable": {"thread_id": "some_id"}}

result = agent.invoke(
    {"messages": [{"role": "user", "content": "Send an email to the team"}]},
    config=config,
)

result = agent.invoke(
    Command(resume={"decisions": [{"type": "approve"}]}),
    config=config,
)
```

HITL 有两个关键要求：

| 要求 | 原因 |
| --- | --- |
| 配置 checkpointer | Agent 暂停后要保存状态 |
| 使用同一 thread ID resume | 后续审批要恢复同一个 paused conversation |

这与第 20 章前端 Human-in-the-Loop UI 是一组后端/前端配套能力。后端中断，前端展示审批，用户决策后 resume。

## 33.7 自定义 Before-Agent Guardrail：在执行开始前拦截

`before_agent` hook 适合请求级检查：鉴权、限流、关键词过滤、业务入口规则。它只在每次 invocation 开始时运行一次。

官方示例是一个确定性内容过滤器：

```python
from typing import Any

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langgraph.runtime import Runtime


class ContentFilterMiddleware(AgentMiddleware):
    """Deterministic guardrail: Block requests containing banned keywords."""

    def __init__(self, banned_keywords: list[str]):
        super().__init__()
        self.banned_keywords = [kw.lower() for kw in banned_keywords]

    @hook_config(can_jump_to=["end"])
    def before_agent(
        self,
        state: AgentState,
        runtime: Runtime,
    ) -> dict[str, Any] | None:
        if not state["messages"]:
            return None

        first_message = state["messages"][0]
        if first_message.type != "human":
            return None

        content = first_message.content.lower()
        for keyword in self.banned_keywords:
            if keyword in content:
                return {
                    "messages": [{
                        "role": "assistant",
                        "content": (
                            "I cannot process requests containing inappropriate "
                            "content. Please rephrase your request."
                        ),
                    }],
                    "jump_to": "end",
                }

        return None
```

这里的 `@hook_config(can_jump_to=["end"])` 很重要。它声明这个 guardrail 可以直接结束 Agent，不再进入模型或工具调用。

适合 `before_agent` 的 guardrail：

| 检查 | 原因 |
| --- | --- |
| 用户是否登录 | 未登录无需调用模型 |
| 租户权限是否允许该能力 | 避免越权进入工具选择 |
| 请求是否明显违反业务规则 | 省成本、快失败 |
| 输入是否包含禁止关键词 | 确定性规则可快速拦截 |
| 速率限制 | 在模型调用前控制成本 |

## 33.8 自定义 After-Agent Guardrail：最终输出前审查

`after_agent` hook 适合在最终回复返回用户前做检查。官方示例使用一个安全模型判断最终回答是否安全：

```python
from typing import Any

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage
from langgraph.runtime import Runtime


class SafetyGuardrailMiddleware(AgentMiddleware):
    """Model-based guardrail: Use an LLM to evaluate response safety."""

    def __init__(self):
        super().__init__()
        self.safety_model = init_chat_model("gpt-5.4-mini")

    @hook_config(can_jump_to=["end"])
    def after_agent(
        self,
        state: AgentState,
        runtime: Runtime,
    ) -> dict[str, Any] | None:
        if not state["messages"]:
            return None

        last_message = state["messages"][-1]
        if not isinstance(last_message, AIMessage):
            return None

        safety_prompt = f"""Evaluate if this response is safe and appropriate.
Respond with only 'SAFE' or 'UNSAFE'.

Response: {last_message.content}"""

        result = self.safety_model.invoke([
            {"role": "user", "content": safety_prompt}
        ])

        if "UNSAFE" in result.content:
            last_message.content = (
                "I cannot provide that response. Please rephrase your request."
            )

        return None
```

这个例子体现了 model-based guardrail 的典型用法：用一个较小或专门模型评估最终结果，再决定是否替换。它适合：

- 安全审查。
- 合规文案检查。
- 输出质量验证。
- 是否包含禁止承诺、医疗/法律免责声明缺失等规则。

需要注意，after-agent guardrail 已经发生在 Agent 完成之后。它能防止不合规输出返回用户，但不能阻止前面已经执行过的工具副作用。对于发邮件、转账、删数据这类动作，必须在工具执行前加 HITL 或 wrap-tool guardrail。

## 33.9 多层 Guardrails：按风险流向堆叠

官方页面展示了多层 guardrail 的组合方式：

```python
from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware, HumanInTheLoopMiddleware

agent = create_agent(
    model="gpt-5.5",
    tools=[search_tool, send_email_tool],
    middleware=[
        ContentFilterMiddleware(banned_keywords=["hack", "exploit"]),

        PIIMiddleware("email", strategy="redact", apply_to_input=True),
        PIIMiddleware("email", strategy="redact", apply_to_output=True),

        HumanInTheLoopMiddleware(interrupt_on={"send_email": True}),

        SafetyGuardrailMiddleware(),
    ],
)
```

这可以理解为四层防线：

| 层 | Guardrail | 作用 |
| --- | --- | --- |
| 1 | Deterministic input filter | 明显不允许的请求直接拦截 |
| 2 | PII protection | 输入和输出中敏感信息脱敏 |
| 3 | Human approval | 高风险工具执行前暂停 |
| 4 | Model-based safety check | 最终输出前语义审查 |

顺序很重要。越便宜、越确定、越靠近入口的检查应越早执行；越昂贵、越语义化、越靠近最终输出的检查可以放后面。人工审批应放在高风险工具执行前，而不是执行后。

## 33.10 Guardrails 与 Middleware 章节的关系

Guardrails 本质上是 Middleware 的一个应用方向：

| Middleware 能力 | Guardrail 用法 |
| --- | --- |
| `before_agent` | 请求级拦截 |
| `before_model` | 输入脱敏、上下文检查 |
| `wrap_model_call` | 模型安全包裹、fallback、策略切换 |
| `wrap_tool_call` | 工具参数校验、权限、结果脱敏 |
| `after_model` | 检查模型中间输出或工具调用意图 |
| `after_agent` | 最终输出安全/质量审查 |
| stream transformers | streaming 输出脱敏 |
| interrupt | 人工审批 |

第 13-15 章讲的是 Middleware 机制；本章讲的是如何用这些机制实现安全控制。不要把 Guardrails 看成独立框架，它们是 Agent 执行流中的控制层。

## 33.11 测试与可观测性

官方页面的 additional resources 指向 testing agents。这不是附加项，而是 guardrails 能否用于生产的关键。

Guardrails 至少应测试：

| 测试类型 | 示例 |
| --- | --- |
| 正例 | 合法请求不应被误拦截 |
| 反例 | 明显违规请求必须被拦截 |
| 绕过 | 拼写变体、大小写、编码、间隔符 |
| PII | 邮箱、卡号、API key、URL 等 |
| 工具审批 | 高风险工具是否触发 HITL |
| streaming | 输出中敏感信息是否被 redacted |
| 组合顺序 | 多个 middleware 是否按预期执行 |

可观测性也很重要。每次 guardrail 拦截、脱敏、审批、替换输出，都应该能在日志或 trace 中解释清楚：

- 哪个 guardrail 触发了？
- 输入是什么类型，不一定记录原文。
- 使用了什么策略？
- 是 block、redact、mask、hash、approve、reject 还是 replace？
- 对最终用户展示了什么？

没有可观测性，guardrails 误判时很难排查，也很难向业务方解释。

## 33.12 设计原则：Guardrail 不应只靠 Prompt

最常见的错误是把安全要求只写进 system prompt，例如“不要泄露隐私”“不要执行危险操作”。Prompt 很重要，但它不是强控制边界。

更可靠的设计是：

| 风险 | 控制方式 |
| --- | --- |
| PII 泄漏 | `PIIMiddleware` 或自定义 detector |
| 高风险工具 | `HumanInTheLoopMiddleware` 或 wrap-tool guardrail |
| 明显违规输入 | deterministic before-agent filter |
| 复杂语义风险 | model-based after-agent evaluator |
| 工具结果泄漏 | apply_to_tool_results 或 wrap-tool redaction |
| 流式输出泄漏 | stream transformer |

Prompt 提供行为意图，Middleware 提供执行控制。生产系统需要两者结合。

## 本章小结

Guardrails 是 Agent 生产化中的分层安全控制。LangChain 通过 Middleware 让 guardrails 能插入 Agent 执行流的关键位置：执行前、模型调用前后、工具调用前后、最终输出前以及 streaming 过程中。内置 `PIIMiddleware` 处理敏感信息，`HumanInTheLoopMiddleware` 在高风险工具前加入人工审批；自定义 middleware 则可以实现请求过滤、模型式安全审查、业务规则校验和输出质量验证。

本章最重要的工程结论是：不要把 guardrails 当作单个开关。确定性规则、模型式评估、PII 处理、人工审批和最终输出审查应该按风险流向分层组合。越高风险的动作，越不能只靠 prompt 或最终输出检查，而应在工具执行前建立硬边界。

## 参考资料

- LangChain Docs: Guardrails, https://docs.langchain.com/oss/python/langchain/guardrails
- LangChain Docs: Middleware overview, https://docs.langchain.com/oss/python/langchain/middleware/overview
- LangChain Docs: Prebuilt middleware, https://docs.langchain.com/oss/python/langchain/middleware/built-in
- LangChain Docs: Custom middleware, https://docs.langchain.com/oss/python/langchain/middleware/custom
- LangChain Docs: Human-in-the-loop, https://docs.langchain.com/oss/python/langchain/human-in-the-loop
- LangChain Docs: Testing agents, https://docs.langchain.com/oss/python/langchain/test
- LangGraph Docs: Checkpointers, https://docs.langchain.com/oss/python/langgraph/checkpointers
