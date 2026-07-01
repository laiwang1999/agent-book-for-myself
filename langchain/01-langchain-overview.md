# 第 1 章 LangChain Overview：用 `create_agent` 构建可组合的 Agent Harness

## 导读

这一章对应 LangChain 官方文档中的 LangChain overview 页面。它是 LangChain Python 文档的入口页，内容不长，但定位很关键：LangChain 在新版文档中把核心入口收束到 `create_agent`，并把自己描述为一个 minimal、highly configurable 的 agent harness。

这里的 harness 可以理解为“围绕模型循环的运行外壳”。模型本身只负责生成内容或 tool call；harness 负责把 prompt、tools、middleware、model interface、streaming、memory、debugging 和底层 LangGraph runtime 组织在一起。换句话说，LangChain 的价值不只是“调用模型”，而是帮助开发者把模型、工具和控制策略组合成一个可运行的 Agent。

本章适合作为 LangChain 主题的起点。读者不需要先理解所有 LangGraph 细节，但应知道：LangChain agents 构建在 LangGraph 之上，因此天然继承 durable execution、human-in-the-loop、persistence 等能力；当需求继续变复杂时，可以下探到 LangGraph。

## 1.1 本章要解决的问题

LangChain overview 页面主要回答四个问题：

| 问题 | 页面给出的方向 |
| --- | --- |
| LangChain 当前最小 Agent 入口是什么？ | 使用 `create_agent`。 |
| 一个 Agent 由什么构成？ | Agent = Model + Harness。 |
| LangChain、LangGraph、Deep Agents 怎么分工？ | Deep Agents 更开箱即用，LangChain 更可定制，LangGraph 更底层。 |
| 为什么还要接入 LangSmith？ | 用于 trace、debug、evaluate，并观察 agent 行为。 |

这几个问题决定了读者后续应该如何学习 LangChain：不是先记住大量类名，而是先理解它的产品边界和工程入口。

## 1.2 Agent = Model + Harness

文档中有一句很重要的话：Agent = Model + Harness。

这句话把 Agent 拆成两层：

| 层次 | 职责 |
| --- | --- |
| Model | 生成回复、决定是否调用工具、产出结构化内容或中间推理结果。 |
| Harness | 管理模型循环周边的一切：prompt、tools、middleware、tool policy、routing、guardrails、memory、streaming、trace 等。 |

很多初学者会把 Agent 等同于一个 LLM。但在工程中，LLM 只是 Agent 的决策引擎。真正让 Agent 能在应用中工作的是 harness：它规定模型看到什么上下文，可以调用什么工具，工具结果如何回写，失败如何处理，是否需要人工审核，输出如何被追踪和评估。

LangChain 提供的 `create_agent` 就是一个可配置 harness。它不是一套固定的“全功能 Agent 模板”，而是一个可以从小开始、逐步添加能力的入口。

## 1.3 `create_agent` 的最小使用路径

官方页面给出的核心示例是：定义一个工具函数，然后用 `create_agent` 组合 model、tools 和 system prompt。

```python
from langchain.agents import create_agent

def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
    system_prompt="You are a helpful assistant",
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]}
)

print(result["messages"][-1].content_blocks)
```

这个例子展示了 LangChain agent 的最小结构：

| 参数或对象 | 含义 |
| --- | --- |
| `model` | 使用哪个模型提供商和模型。 |
| `tools` | 模型可以调用的 Python 函数或工具集合。 |
| `system_prompt` | 规定 agent 行为边界和角色。 |
| `messages` | 对话输入，使用消息列表表达。 |
| `invoke` | 运行 agent，并得到包含消息历史的结果。 |

这里最值得注意的是工具函数。`get_weather` 只是普通 Python 函数，但因为它被传入 `tools`，LangChain 会把它变成 agent 可调用的工具。函数签名和 docstring 都会影响模型理解工具用途。

## 1.4 `create_agent` 不是黑盒模板

`create_agent` 的设计重点是“minimal”和“highly configurable”。这意味着它不是要隐藏所有机制，而是给开发者一个低样板代码的组合入口。

你可以从很小的配置开始：

```python
agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
    system_prompt="You are a helpful assistant",
)
```

然后按需求逐步加入：

- 更多 tools。
- middleware。
- guardrails。
- retry。
- routing。
- custom tool policy。
- memory。
- streaming。
- observability。

这种增量组合方式适合生产应用。因为真实 Agent 很少一开始就知道所有能力边界，通常是在业务推进中逐步发现：某些工具需要审批，某些模型调用要重试，某些输入要拦截，某些输出要结构化，某些路径要切到 LangGraph。

## 1.5 LangChain、Deep Agents、LangGraph、LangSmith 的分工

Overview 页面明确比较了 LangChain、Deep Agents、LangGraph 和 LangSmith。可以把它们理解为四个层次：

| 名称 | 主要定位 | 适合场景 |
| --- | --- | --- |
| Deep Agents | 开箱即用的高级 Agent，内置自动上下文压缩、虚拟文件系统、subagent spawning 等能力。 | 希望快速使用完整 Agent 能力，不想从 harness 细节开始。 |
| LangChain | 高度可配置的 `create_agent` harness。 | 想控制模型、工具、prompt、middleware 和行为策略。 |
| LangGraph | 更底层的 orchestration framework。 | 需要组合 deterministic workflow 和 agentic workflow，或显式控制状态图。 |
| LangSmith | tracing、debugging、evaluation 平台。 | 需要观察、调试、评估任何 LangChain/LangGraph/Deep Agents 构建的 Agent。 |

一个务实选择路径是：

1. 需要快速拿到完整 Agent 体验，可以先看 Deep Agents。
2. 需要自己定制工具、prompt、middleware 和行为策略，用 LangChain `create_agent`。
3. 需要精细控制状态、分支、恢复、human-in-the-loop、复杂 workflow，下探 LangGraph。
4. 无论用哪一层，都应接入 LangSmith 观察运行行为。

这不是互斥选择。Deep Agents 构建在 LangChain agents 上，LangChain agents 构建在 LangGraph 上，LangSmith 可以观测这些框架构建的应用。

## 1.6 LangChain 的核心收益

Overview 页面列出几项 core benefits，本章把它们整理成工程视角。

### Standard model interface

LangChain 提供统一模型接口，用同一种方式接入 chat models、embeddings 等能力，并支持 OpenAI、Anthropic、Google 等多个 provider。

这带来的工程收益是：

- 切换模型时减少调用代码改动。
- 保持应用结构稳定。
- 避免 provider-specific API 侵入业务逻辑。
- 更容易做模型评估和 A/B 测试。

不过统一接口不等于完全抹平差异。不同 provider 在 tool calling、structured output、streaming、上下文窗口、错误码和计费方式上仍可能不同。LangChain 降低迁移成本，但开发者仍应理解关键 provider 差异。

### Highly configurable harness

`create_agent` 是最小 harness，但可以通过 middleware 等机制逐步扩展。它适合从简单 Agent 迭代到复杂 Agent。

常见扩展方向包括：

- 在模型调用前改写 prompt。
- 在工具调用前检查权限。
- 对高风险 tool call 加人工审核。
- 对模型输出做 guardrail。
- 根据上下文路由到不同模型。
- 对失败调用加入 retry。
- 对长对话加入 memory 或 context compression。

这让 LangChain 更像一个 Agent 组装框架，而不是单一 agent 实现。

### Built on top of LangGraph

文档强调 LangChain agents built on top of LangGraph。这一点很重要。

它意味着 LangChain agents 可以利用 LangGraph 的能力：

- durable execution。
- human-in-the-loop support。
- persistence。
- 更底层的 workflow orchestration。

对开发者来说，这提供了一条自然演进路径：早期用 `create_agent` 快速构建；当业务需要更复杂的状态机、并行分支、持久 checkpoint、subgraph、time travel 或更细粒度的控制时，可以进入 LangGraph 层，而不是换掉整个技术栈。

### Debug with LangSmith

LangSmith 用于 inspect traces、tool calls、state transitions 和 latency。Agent 与普通 API 服务不同，它的错误不一定表现为异常；更多时候是：

- 调错工具。
- 工具参数不对。
- 上下文缺失。
- prompt 诱导失败。
- 模型输出质量不稳定。
- 延迟来自某个工具或模型调用。
- 多轮对话中状态污染。

这些问题靠普通日志很难定位。LangSmith trace 可以把一次 agent run 展开成可观察的执行链，让团队看到每一步输入输出和耗时。

## 1.7 最小 Agent 的运行流程

用 `create_agent` 创建的最小 Agent，可以理解为下面的流程：

```mermaid
flowchart TD
    A["User messages"] --> B["Agent harness"]
    B --> C["System prompt + messages"]
    C --> D["Model"]
    D --> E{"Tool call?"}
    E -- "No" --> F["Final assistant message"]
    E -- "Yes" --> G["Execute tool"]
    G --> H["Tool result"]
    H --> C
```

这个流程说明了 harness 的位置。模型每次调用前，harness 负责整理 prompt、messages 和可用 tools；模型如果请求 tool call，harness 负责执行工具并把结果写回消息历史；如果模型给出最终回复，harness 返回结果。

随着 Agent 变复杂，这个循环会加入更多控制点：middleware、guardrails、memory、routing、human approval、LangSmith tracing、LangGraph persistence。`create_agent` 的价值就是让这些控制点有统一的接入位置。

## 1.8 本章的工程启示

从 overview 页可以得出几条实用结论。

第一，LangChain 当前推荐的 Agent 入口是 `create_agent`。如果目标是构建一个可定制 Agent，不应从过时的 chain 抽象或历史 agent API 开始。

第二，把 Agent 看成 Model + Harness。模型能力很重要，但工具设计、prompt、middleware、状态、观测和安全策略同样决定最终效果。

第三，LangChain 适合做可组合 agent harness；LangGraph 适合做更底层、更显式的 workflow orchestration；Deep Agents 适合更开箱即用的高级 Agent；LangSmith 适合跨框架观测与评估。

第四，越早接入 tracing，越容易调试 Agent。Agent 行为是运行时涌现出来的，不能只靠代码 review 判断质量。

第五，工具函数不是普通 helper。它们一旦暴露给 Agent，就成为模型可执行外部动作的一部分，需要考虑命名、参数、docstring、权限、幂等、审计和失败策略。

## 1.9 本章在整组资料中的位置

前面 LangGraph 章节从底层 workflow runtime 的角度解释了 Agent 编排：StateGraph、Functional API、Pregel、checkpoint、streaming、interrupts、memory 等。本章转向 LangChain，把视角抬到“如何快速创建一个可组合 Agent”。

读者可以用这条路径理解两者关系：

- LangGraph 解释 Agent workflow 如何可靠运行。
- LangChain 提供更高层的 Agent harness。
- Deep Agents 在 LangChain agents 之上提供更完整的默认能力。
- LangSmith 为这些 Agent 提供调试和评估视角。

因此，LangChain overview 不是重复 LangGraph，而是把 LangGraph 的运行时能力包装成更容易上手的 Agent 开发入口。

## 本章小结

LangChain overview 页把 LangChain 的当前定位讲得很集中：它提供 `create_agent`，一个 minimal、highly configurable 的 agent harness。Agent 不只是模型，而是 Model + Harness；harness 管理 prompt、tools、middleware 和模型循环周边的运行策略。

LangChain agents 构建在 LangGraph 之上，因此可以继承 durable execution、persistence 和 human-in-the-loop 等能力；当需求变复杂时，可以下探到 LangGraph。Deep Agents 更偏开箱即用，LangChain 更偏可定制，LangGraph 更偏底层编排，LangSmith 则负责 trace、debug 和 evaluate。掌握这些边界，后续学习 LangChain 的 install、quickstart、agents、models、tools、middleware 和 memory 才会更有方向。

## 参考资料

- LangChain Docs: [LangChain overview](https://docs.langchain.com/oss/python/langchain/overview)
- LangChain Docs: [Install LangChain](https://docs.langchain.com/oss/python/langchain/install)
- LangChain Docs: [Quickstart](https://docs.langchain.com/oss/python/langchain/quickstart)
- LangChain Docs: [Agents](https://docs.langchain.com/oss/python/langchain/agents)
- LangChain Docs: [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview)
- LangChain Docs: [Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview)
- LangSmith Docs: [LangSmith](https://docs.smith.langchain.com/)
