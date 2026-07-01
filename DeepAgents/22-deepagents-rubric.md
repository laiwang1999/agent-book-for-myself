# 第 22 章 Rubric：用评分标准驱动 Agent 自我修订

## 导读

这一章对应 Deep Agents 官方文档中的 Grading rubrics 页面。它介绍了 `RubricMiddleware`：一种在运行时使用 LLM-as-a-judge 的机制，让 Deep Agent 根据用户提供的 rubric 反复自评、自改，直到评分标准满足、达到最大迭代次数，或判定任务无法完成。

Rubric 的价值在于把“完成”的定义显式化。很多 Agent 任务不是生成一次回答就结束，而是必须满足一组可检查条件：诗歌要符合格式，代码要通过测试，报告要覆盖所有章节，重构要保持行为一致。`RubricMiddleware` 让一个独立的 grader model 在 Agent 产出后检查这些条件，并把逐项反馈注入回对话，驱动工作模型继续修订。

需要注意，官方文档标注该能力需要 `deepagents>=0.6.5`，并且处于 beta，API 未来可能变化。本章会把页面内容整理为一套运行时质量闭环指南：先解释 RubricMiddleware 的机制，再讲配置、调用、verdict、事件流、callback、持久化和代码生成示例。

## 22.1 本章要解决的问题

普通 Agent 的最大问题之一是“看起来完成了，但没有真正满足要求”。例如：

- 用户要求三行 5-7-5 音节的 haiku，模型写了三行但音节不对；
- 用户要求代码通过测试，模型给了看似合理但未验证的实现；
- 用户要求报告包含所有指定章节，模型漏掉了风险分析；
- 用户要求重构保持 API 兼容，模型改了函数签名；
- 用户要求回答引用来源，模型给了没有证据的总结。

Rubric 的作用是把这些要求变成 checklist，并让独立 grader 在运行时检查。这样 Agent 不只是“生成”，还会“被评分并修订”。

## 22.2 LLM-as-a-judge：离线评估与运行时闭环

LLM-as-a-judge 是一种让语言模型评估另一个模型输出的模式。在 LangSmith evaluations 中，LLM-as-a-judge 常用于离线批量评估：拿一批样本，评估应用输出是否符合标准。

`RubricMiddleware` 把这个模式放到运行时：

1. 工作 Agent 先完成任务；
2. Grader sub-agent 根据 rubric 检查 transcript 和最终输出；
3. Grader 返回 verdict；
4. 如果需要修订，反馈被注入对话；
5. 工作 Agent 再运行一次；
6. 重复直到满足、失败或达到迭代上限。

这不是离线评测，而是在线质量控制。用户的一次请求中可能包含多个“生成 -> 评分 -> 修订”的循环。

## 22.3 RubricMiddleware 的基本配置

使用时，把 `RubricMiddleware` 加入 `create_deep_agent(..., middleware=[...])`：

```python
from deepagents import RubricMiddleware, create_deep_agent
from langgraph.checkpoint.memory import InMemorySaver

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    middleware=[
        RubricMiddleware(
            model="anthropic:claude-haiku-4-5",
            max_iterations=3,
        ),
    ],
    checkpointer=InMemorySaver(),
)
```

`RubricMiddleware` 的主要参数：

| 参数 | 是否必需 | 默认值 | 作用 |
| --- | --- | --- | --- |
| `model` | 是 | `None` | Grader sub-agent 使用的 chat model |
| `system_prompt` | 否 | 内置 grader prompt | 自定义评分说明 |
| `tools` | 否 | `None` | Grader 可调用的证据收集工具 |
| `max_iterations` | 否 | `3` | 每次 rubric attempt 的最大评分迭代数，最大输入值为 20 |
| `on_evaluation` | 否 | `None` | 每次评分后调用的 callback |

Grader model 往往可以比工作模型更小、更便宜，因为它的任务是判断输出是否符合 rubric，而不是完成全部工作。但如果 rubric 很复杂，grader model 太弱也会误判。

## 22.4 Grader tools：让评估有证据，而不是只靠直觉

`tools` 参数允许 grader 在评分前调用工具收集证据。例如，代码生成任务中，grader 可以运行测试；文档任务中，grader 可以读取文件；格式任务中，grader 可以统计行数或 token。

没有 tools 时，grader 只能根据 transcript 推理。对于可执行任务，这通常不够。

例如，代码任务的 grader 可以使用 `run_test_suite`：

```python
from langchain.tools import tool

@tool
def run_test_suite(code: str) -> dict:
    """Run tests against Python source code."""
    namespace: dict = {"__builtins__": __builtins__}
    try:
        exec(code, namespace)
    except Exception as exc:
        return {"ok": False, "failures": [f"Failed to execute code: {exc}"]}

    find_duplicates = namespace.get("find_duplicates")
    if find_duplicates is None:
        return {"ok": False, "failures": ["Function find_duplicates is not defined"]}

    tests = [
        ("test_basic", [1, 2, 2, 3, 1], [2, 1]),
        ("test_empty", [], []),
        ("test_no_duplicates", [1, 2, 3], []),
    ]

    failures: list[str] = []
    for name, args, expected in tests:
        try:
            actual = find_duplicates(args)
            if actual != expected:
                failures.append(f"{name}: expected {expected}, got {actual}")
        except Exception as exc:
            failures.append(f"{name}: {exc}")

    return {"ok": not failures, "failures": failures}
```

在生产中，执行代码应放在 sandbox 中，而不是 host 环境。这里的例子用于说明 grader tools 的机制。

## 22.5 Invocation：在输入 state 中传入 rubric

配置 middleware 只是启用能力。真正触发 rubric loop，需要在 invocation state 中传入 `rubric` 字符串。

```python
from langchain.messages import HumanMessage

config = {"configurable": {"thread_id": "my-rubric-thread"}}

result = agent.invoke(
    {
        "messages": [HumanMessage("Write a haiku about spring.")],
        "rubric": (
            "- The poem has three lines\n"
            "- Lines follow a 5-7-5 syllable pattern\n"
            "- The theme is spring"
        ),
    },
    config=config,
)
```

如果本次 input state 没有 `rubric`，`RubricMiddleware` 不会运行。

Rubric 应该写成明确、可判断的 criteria。越模糊，grader 越容易给出不稳定结果。例如，“写得好”不如“包含三个部分：背景、风险、下一步；每个部分至少两句话；必须提到 X 和 Y”。

## 22.6 Rubric verdicts：评分循环如何结束

当工作 Agent 产出结果后，grader 会给出 verdict。官方列出的 verdict 包括：

| Verdict | 含义 | 是否继续循环 |
| --- | --- | --- |
| `satisfied` | 所有 criteria 都通过 | 否 |
| `needs_revision` | 至少一个 criterion 失败，feedback 会注入对话 | 是 |
| `max_iterations_reached` | 达到迭代上限，仍未满足 | 否 |
| `failed` | rubric malformed，或无法根据 transcript 评估 | 否 |
| `grader_error` | grader sub-agent 异常，例如 provider timeout、缺凭据、结构化响应错误 | 否 |

这套状态非常适合前端展示。用户不只应该看到最终文本，还应该知道：

- 是否通过 rubric；
- 哪些 criteria 未通过；
- Agent 是否已经修订；
- 是否因为 max iterations 停止；
- 是否是 grader 本身失败。

## 22.7 Feedback injection：修订如何发生

当 grader 返回 `needs_revision` 时，它会给出逐项反馈。`RubricMiddleware` 会把这些反馈注入回 conversation，然后工作 Agent 重新运行。

这个过程相当于一个自动 reviewer：

```text
User request
  -> Agent draft
  -> Grader: criterion 2 failed, missing tests
  -> Agent revision
  -> Grader: all criteria pass
  -> Final output
```

关键点是，feedback 应该是 actionable。Grader 不应只说“不好”，而应指出哪个 criterion 失败、缺口是什么、如何修正。官方的 evaluation record 中，每个失败 criterion 可以包含 `gap` 字段。

## 22.8 Stream rubric events：用 `stream.custom` 观察评分过程

如果使用 `stream_events(..., version="v3")`，可以配合 `CustomTransformer` 在 `stream.custom` 中接收 rubric grading events：

```python
from langchain.messages import HumanMessage
from langgraph.stream import CustomTransformer

config = {"configurable": {"thread_id": "my-rubric-thread"}}

stream = agent.stream_events(
    {
        "messages": [HumanMessage("Write a haiku about spring.")],
        "rubric": (
            "- The poem has three lines\n"
            "- Lines follow a 5-7-5 syllable pattern\n"
            "- The theme is spring"
        ),
    },
    config=config,
    version="v3",
    transformers=[CustomTransformer],
)

for event in stream.custom:
    event_type = event.get("type")
    if event_type == "rubric_evaluation_start":
        print(f"Grading iteration {event['iteration']}")
    elif event_type == "rubric_evaluation_end":
        print(f"Verdict: {event['result']} - {event.get('explanation', '')}")
```

官方列出的 custom events：

| Event | 触发时机 | 关键字段 |
| --- | --- | --- |
| `rubric_evaluation_start` | grader 运行前 | `type`、`grading_run_id`、`iteration` |
| `rubric_evaluation_end` | grader 返回或异常后 | `type`、`grading_run_id`、`iteration`、`result`、`explanation`、`criteria` |

这让前端可以显示“正在第几轮评分”“哪些 criteria 失败”“正在修订”等状态，而不是等最终答案。

## 22.9 `on_evaluation`：不读 stream 时的观察入口

`on_evaluation` 是一个 callback，每次评分迭代结束后都会调用，无论你使用 `invoke()`、`stream()` 还是 `stream_events()`。

```python
from deepagents.middleware.rubric import RubricEvaluation

def log_evaluation(ev: RubricEvaluation) -> None:
    print(f"iteration {ev['iteration']}: {ev['result']} - {ev['explanation']}")

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    middleware=[
        RubricMiddleware(
            model="anthropic:claude-haiku-4-5",
            on_evaluation=log_evaluation,
        ),
    ],
    checkpointer=InMemorySaver(),
)
```

`RubricEvaluation` 包含：

| 字段 | 含义 |
| --- | --- |
| `grading_run_id` | 同一次 rubric attempt 内共享的 ID |
| `iteration` | 当前 grader pass 的 zero-based index |
| `result` | `satisfied`、`needs_revision`、`failed` 或 `grader_error` |
| `explanation` | Grader 的摘要解释，异常时包含异常类型和消息 |
| `criteria` | 每个 criterion 的通过情况，失败时包含 `gap` |

注意，callback 中的异常会被记录并抑制，grading loop 会继续。不要用 `on_evaluation` 抛异常来控制 Agent 流程。

## 22.10 Max iterations：评分结果与终止状态不同

一个细节容易误解：当 grader 返回 `needs_revision`，但 `max_iterations` 已经达到时，callback 仍会收到 `result: "needs_revision"`，因为这是 grader 本轮 verdict。真正的 run 终止状态是私有 state `_rubric_status = "max_iterations_reached"`。

如果业务逻辑需要区分“满足”与“达到上限仍未满足”，应在 `invoke()` 完成后检查：

- `_rubric_status`；
- `_rubric_evaluations`；
- `_rubric_iterations`。

这比只看最后一个 `RubricEvaluation.result` 更可靠。

## 22.11 Rubric persistence：跨 invocation 保留评分标准

一次 `agent.invoke()` 或 `agent.stream_events()` 会把 rubric loop 跑到终止 verdict。若要在后续 invocation 中继续使用同一个 rubric，需要：

1. 配置 checkpointer；
2. 使用同一个 `thread_id`；
3. 不传入新的 rubric，或传入相同 rubric。

官方说明，同一 rubric 会跨后续调用持续存在，直到你传入新的 rubric。

如果 `KeyboardInterrupt` 或 `asyncio.CancelledError` 中断了调用，异常会向外传播；在 checkpointed thread 上，下一次使用相同 rubric 调用会恢复 in-flight grading run。

这说明 rubric loop 本身也是 durable execution 的一部分，前提是你使用了持久化 checkpointer。

## 22.12 示例：用 rubric 生成并验证 Python 代码

官方示例展示了一个 `find_duplicates` 函数生成任务。设计上分成三层：

第一，工作 Agent 的 `system_prompt` 告诉它作为谨慎 Python 工程师写正确、可读代码。

第二，`RubricMiddleware` 定义 grader：使用单独 grader model、可调用 `run_test_suite` 工具、最多迭代 5 次。

第三，调用时传入用户请求和 rubric：

```python
result = agent.invoke(
    {
        "messages": [
            HumanMessage(
                content=(
                    "Write a Python function `find_duplicates(lst)` that returns a list "
                    "of all elements that appear more than once, in first-seen order."
                )
            )
        ],
        "rubric": (
            "- All tests pass in run_test_suite\n"
            "- The function is named `find_duplicates` and accepts a single list argument\n"
        ),
    },
    config={"configurable": {"thread_id": "code-generation-session"}},
)
```

这里的关键是，rubric 不只是自然语言偏好，而是把可执行验证工具纳入评分过程。Grader 不必抽象判断代码是否正确，可以调用测试工具获得证据。

## 22.13 Rubric 设计原则

好的 rubric 应该具备几个特征：

| 原则 | 说明 |
| --- | --- |
| 明确可判断 | 每条 criterion 能被 grader 判断通过或失败 |
| 面向结果 | 关注最终输出必须满足什么，而不是只描述过程 |
| 可行动反馈 | 失败时能指出可修正 gap |
| 证据优先 | 能用工具验证的条件，尽量给 grader tools |
| 不过度宽泛 | 避免“质量高”“写得好”这种模糊表达 |
| 控制长度 | rubric 太长会让 grader 判断不稳定 |

示例：

```text
- The report has sections: Background, Risks, Recommendation
- The Risks section names at least three concrete risks
- Each recommendation maps to one named risk
- The final answer is under 800 words
```

比下面这种更好：

```text
- The report is good
- The report is detailed
```

## 22.14 什么时候适合使用 RubricMiddleware

适合场景：

- 输出有明确 checklist；
- 任务需要多轮修订；
- 可以用工具验证结果；
- 用户对格式、覆盖范围或测试通过有硬要求；
- 你希望把 quality gate 放进运行时，而不是只做离线 eval。

不适合场景：

- 用户只需要开放式聊天；
- 任务没有明确 completion criteria；
- Grader 成本或延迟不可接受；
- 错误反馈可能诱导 Agent 越修越偏；
- 结果必须由人类专家审查，而不是模型评审。

RubricMiddleware 不是替代人工审查，也不是通用安全机制。它是一个运行时质量闭环，适合明确、可评价、可修订的任务。

## 22.15 常见失败模式

**Rubric 太模糊**

Grader 只能给出不稳定判断。应把要求拆成可判定 criteria。

**Grader 没有工具**

对代码、测试、格式、文件类任务，只靠推理容易误判。应给 grader 提供证据收集工具。

**Max iterations 太低**

复杂任务可能还没修好就停止。可以提高 `max_iterations`，但要注意成本和延迟，上限最大为 20。

**Grader model 太弱**

弱模型可能误判满足或误判失败。关键质量门槛应使用足够可靠的 grader。

**Callback 里控制流程**

`on_evaluation` 异常会被抑制，不应依赖它中止 Agent。控制流程应读取最终状态。

**没有 checkpointer**

跨 invocation 持久化 rubric 或恢复中断 grading run 需要 checkpointer。

## 22.16 设计检查表

设计 rubric loop 时，可以使用下面清单：

| 问题 | 检查点 |
| --- | --- |
| 版本是否满足 | 是否 `deepagents>=0.6.5` |
| 是否需要 rubric | 任务是否有明确 done criteria |
| Grader model 是否合适 | 是否足够可靠且成本可接受 |
| Rubric 是否可判定 | 每条 criteria 是否能通过/失败 |
| 是否需要工具 | 测试、读取文件、统计格式是否给 grader tools |
| 迭代上限是否合理 | `max_iterations` 是否平衡质量、成本和延迟 |
| 是否观察过程 | 是否使用 `stream.custom` 或 `on_evaluation` |
| 是否处理终态 | 是否区分 satisfied、failed、grader_error、max_iterations_reached |
| 是否持久化 | 是否配置 checkpointer 和稳定 thread ID |
| 是否审计 | 是否记录 grading_run_id、criteria 和 feedback |

## 本章小结

RubricMiddleware 把 LLM-as-a-judge 从离线评估带到 Deep Agent 的运行时。用户在 invocation state 中提供 rubric，工作 Agent 产出结果后，grader sub-agent 按 criteria 检查输出；如果不满足，就把逐项反馈注入回对话，让工作 Agent 修订；循环直到满足、失败或达到迭代上限。

本章最重要的结论是：rubric 是对“完成”的工程化定义。它适合可评价、可修订、可用工具验证的任务。设计时应写清 criteria，给 grader 足够证据，控制迭代上限，使用 `stream.custom` 或 `on_evaluation` 观察过程，并用 checkpointer 支持持久化和恢复。

## 参考资料

- [Grading rubrics](https://docs.langchain.com/oss/python/deepagents/rubric)
- [Event streaming](https://docs.langchain.com/oss/python/deepagents/event-streaming)
- [LangSmith evaluations](https://docs.smith.langchain.com/evaluation)
- [Deep Agents Streaming](https://docs.langchain.com/oss/python/deepagents/streaming)
- [Deep Agents Going to Production](https://docs.langchain.com/oss/python/deepagents/going-to-production)
