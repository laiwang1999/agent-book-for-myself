# 第 3 章 LangGraph Quickstart：从计算器 Agent 理解执行循环

## 导读

这一章对应 LangGraph 官方文档中的 Quickstart 页面。它通过一个 calculator agent 示例，展示如何用 LangGraph 构建一个能调用工具完成算术任务的 Agent。

这个页面的价值不在于计算器本身，而在于它把 LangGraph 的核心运行模型压缩进了一个最小案例：模型先判断是否需要调用工具，工具执行后把结果写回消息列表，模型再基于新消息继续推理，直到不再需要工具调用为止。这个循环正是很多 tool-calling Agent 的基本形态。

官方页面提供了两种实现路径：

- Graph API：把 Agent 明确定义成 nodes 和 edges 组成的 graph。
- Functional API：用一个函数表达流程，在函数内部使用循环和条件分支。

本章会把这两种路径放在同一个章节文件中解释，因为它们来自同一个 Quickstart 链接，解决的是同一个入门问题：如何搭建第一个 LangGraph Agent。

## 3.1 本章要解决的问题

安装完成后，读者接下来要面对的不是“LangGraph 有哪些 API”，而是“LangGraph 程序到底如何运行”。Quickstart 的 calculator agent 正是为了解决这个问题。

它让读者看到一个最小 Agent 需要哪些部分：

| 组成部分 | 作用 |
| --- | --- |
| Model | 接收消息，判断是否直接回答，还是发起 tool call。 |
| Tools | 执行具体动作，例如加法、乘法、除法。 |
| State | 保存消息历史和运行中的计数信息。 |
| Model node | 调用 LLM，并把模型输出写回状态。 |
| Tool node | 读取模型产生的 tool call，执行对应工具，并返回 tool result。 |
| Conditional edge | 判断下一步是继续调用工具，还是结束执行。 |
| Compiled agent | 把 graph 或函数式流程变成可运行对象。 |

这套结构虽然用于计算器，但它代表的是更通用的 Agent 模式：模型负责决策，工具负责执行，状态负责承载上下文，控制流负责决定是否继续。

## 3.2 Quickstart 的前置条件

官方示例使用 Anthropic 的 Claude 模型，因此需要 Anthropic 账号和 API key。运行前需要在终端中设置 `ANTHROPIC_API_KEY` 环境变量。

文档文字说明中提到 Claude Sonnet 4.5，代码示例中当前使用的模型字符串是 `claude-sonnet-4-6`。这里要注意：模型名称和 provider 包版本都可能随时间变化。学习时应把它理解为“选择一个支持 tool calling 的 chat model”，而不是把某个具体模型字符串当作 LangGraph 的固定要求。

这一点也延续了上一章的安装结论：LangGraph 本身负责执行编排，具体 LLM provider 的认证、模型名称和 SDK 集成属于模型访问层。

## 3.3 Graph API 与 Functional API 的选择

Quickstart 页面一开始就给出选择建议：

| API            | 适合的思维方式            | 典型表达                                    |
| -------------- | ------------------ | --------------------------------------- |
| Graph API      | 想把 Agent 明确定义为节点和边 | `StateGraph`、node、edge、conditional edge |
| Functional API | 想把 Agent 写成一个函数    | `@entrypoint`、`@task`、循环、条件分支           |

这两种方式并不是谁取代谁，而是表达同一个执行逻辑的两种风格。

Graph API 更适合学习 LangGraph 的底层模型，因为你能直接看到：

- 从 `START` 进入模型节点。
- 模型节点之后根据条件进入工具节点或结束。
- 工具节点执行后回到模型节点。
- 整个 Agent 是一个显式循环 graph。

Functional API 更接近普通 Python 程序。它用 `while` 循环表达“只要还有 tool call，就继续执行工具并再次调用模型”。对于偏好函数式控制流的开发者，这种写法更直接。

可以把二者关系理解为：

```mermaid
flowchart LR
  A["同一个 Agent 逻辑"] --> B["Graph API\n显式节点与边"]
  A --> C["Functional API\n函数内控制流"]
  B --> D["模型决定是否调用工具"]
  C --> D
  D --> E["工具执行后把结果写回消息"]
  E --> D
```

## 3.4 第一步：定义模型与工具

Quickstart 的计算器 Agent 定义了三个工具：加法、乘法和除法。每个工具都是一个普通 Python 函数，并通过 LangChain 的 `@tool` 装饰器转换成模型可调用的 tool。

这一小步背后有三个重要概念。

首先，tool 不是模型内部能力，而是外部函数。模型只是生成调用意图和参数，真正的计算由 Python 函数完成。

其次，工具需要能被模型理解。函数名、参数类型和 docstring 会影响模型是否知道何时调用它，以及如何构造参数。

最后，模型需要绑定工具。示例中会把工具列表绑定到 chat model，使模型具备生成 tool calls 的能力。

工程上可以把这一层分成两个映射：

| 映射 | 作用 |
| --- | --- |
| `tools` | 提供给模型的工具集合。 |
| `tools_by_name` | 运行时根据模型输出的工具名找到实际 Python 函数。 |

这说明 tool-calling Agent 有两个阶段：模型侧“知道有哪些工具”，运行时侧“能根据名称执行对应工具”。

## 3.5 第二步：定义 State

Graph API 示例中定义了 `MessagesState`，用于保存消息列表和 LLM 调用次数。消息列表使用 `Annotated` 与 `operator.add`，表示新的消息会追加到现有列表，而不是覆盖原列表。

这个细节非常关键。Agent 的多步执行依赖历史消息，如果每次节点返回新消息时都覆盖旧消息，模型就会丢失上下文。追加消息让状态形成一条执行轨迹：

```text
HumanMessage -> AIMessage(tool call) -> ToolMessage(result) -> AIMessage(final answer)
```

因此，State 不是简单的数据容器，而是 Agent 执行过程的记忆载体。它决定了节点之间传递什么信息，也决定了下一次模型调用能看到什么上下文。

在 Quickstart 示例里，`llm_calls` 只是一个计数器，但它提示了一个更大的设计空间：实际系统可以在 state 中记录更多运行信息，例如重试次数、审批状态、用户上下文、检索结果、业务对象 ID 等。

## 3.6 第三步：定义 Model Node

model node 的职责是调用 LLM，并让模型决定下一步是否需要工具。

它接收当前 state，把系统提示和已有消息组合起来，调用绑定了工具的模型，然后返回新的模型消息。与此同时，它会更新 `llm_calls` 计数。

从执行语义看，model node 是 Agent 的决策点。它可能产生两类结果：

| 模型输出                | 后续含义                       |
| ------------------- | -------------------------- |
| 带有 tool calls 的消息   | Agent 需要进入 tool node 执行动作。 |
| 不带 tool calls 的普通回答 | Agent 可以结束，并把答案返回给用户。      |
|                     |                            |

这也是 LangGraph 中“模型并不直接执行工具”的体现。模型只提出工具调用请求，真正的执行由下一步的 tool node 完成。

## 3.7 第四步：定义 Tool Node

tool node 的职责是读取上一条模型消息中的 tool calls，找到对应工具，执行工具，并把结果包装成 `ToolMessage` 返回。

这一节点是模型世界和外部执行世界之间的边界。它要处理三个问题：

1. 模型要调用哪个工具。
2. 工具参数是什么。
3. 工具执行结果如何写回消息流。

Quickstart 示例中用 `tools_by_name` 根据工具名找到函数，再调用工具并生成 `ToolMessage`。这个结果会追加到 state 的 `messages` 中，供下一轮模型调用读取。

这一步说明了 tool-calling loop 的闭环：

```mermaid
sequenceDiagram
  participant User as 用户
  participant LLM as 模型节点
  participant Tool as 工具节点
  participant State as 状态

  User->>State: 写入 HumanMessage
  State->>LLM: 提供当前消息
  LLM->>State: 写入 tool call
  State->>Tool: 提供 tool call
  Tool->>State: 写入 ToolMessage
  State->>LLM: 提供工具结果
  LLM->>State: 写入最终回答
```

## 3.8 第五步：定义结束逻辑

在 Graph API 中，结束逻辑由 conditional edge function 表达。这个函数检查最后一条消息：如果其中包含 tool calls，就路由到 `tool_node`；如果没有，就返回 `END`，表示执行结束。

这段逻辑看似简单，但它是 Agent loop 的核心控制点。它把“是否继续行动”的判断变成了 graph 的边选择。

换句话说，Agent 并不是固定执行一次模型、一次工具、再一次模型。它会根据模型输出动态决定是否继续：

```text
llm_call -> tool_node -> llm_call -> ... -> END
```

这种结构允许 Agent 多次调用工具，直到模型认为已经具备回答用户的条件。

## 3.9 第六步：构建与编译 Graph API Agent

Graph API 的最后一步是构建 `StateGraph`，添加节点，连接边，然后编译成可运行 Agent。

它的结构可以概括为：

```mermaid
flowchart TD
  START([START]) --> LLM["llm_call"]
  LLM -->|"有 tool call"| TOOL["tool_node"]
  LLM -->|"无 tool call"| END([END])
  TOOL --> LLM
```

这个图就是 Quickstart 的核心。它把 calculator agent 的执行逻辑清楚地表达出来：

- 开始时进入模型节点。
- 模型决定是否调用工具。
- 如果需要工具，执行工具后再回到模型节点。
- 如果不需要工具，结束执行。

编译之后，开发者可以用用户消息调用 Agent，例如让它计算 `Add 3 and 4.`。执行过程中，消息会在 state 中累积，最终可以打印每条消息，查看人类输入、模型工具调用、工具结果和最终回答。

Quickstart 还展示了如何绘制 graph 的 Mermaid 图。这不是装饰功能，而是调试和教学都很有用的能力。对于更复杂的 Agent，能看到 graph 结构可以明显降低理解成本。

## 3.10 Functional API：用函数表达同一个循环

Quickstart 的另一条路径是 Functional API。它没有显式创建 `StateGraph`，也不手工添加节点和边，而是用 `@task` 和 `@entrypoint` 把流程写成函数。

其中：

| 元素 | 作用 |
| --- | --- |
| `@task` | 标记可作为 Agent 任务执行的函数，例如调用 LLM 或调用工具。 |
| `@entrypoint` | 定义 Agent 的入口函数。 |
| `add_messages` | 把模型响应和工具结果追加到消息列表。 |
| `stream_events` | 以事件流方式观察运行过程。 |

Functional API 的核心控制流是：

1. 先调用 LLM。
2. 如果模型没有产生 tool calls，就退出循环。
3. 如果模型产生 tool calls，就并行或批量执行这些工具调用。
4. 把模型响应和工具结果追加到 messages。
5. 再次调用 LLM。
6. 重复直到模型不再请求工具。

与 Graph API 相比，Functional API 的优势是贴近普通 Python 写法。它适合那些更愿意通过函数、循环和条件来表达流程的开发者。

但从概念上看，它仍然在执行同一个 Agent loop：模型决策，工具执行，消息追加，再次模型决策。

## 3.11 两种 API 的工程取舍

Quickstart 把两种 API 放在同一页，是为了让读者按自己的思维方式选择入口。工程上可以这样判断：

| 判断标准 | 更偏 Graph API | 更偏 Functional API |
| --- | --- | --- |
| 是否需要清晰展示节点和边 | 是 | 不一定 |
| 是否希望流程结构可视化 | 是 | 较弱 |
| 是否偏好普通 Python 控制流 | 不一定 | 是 |
| 是否需要显式表达复杂分支 | 是 | 视复杂度而定 |
| 是否适合教学理解 LangGraph graph model | 是 | 次之 |

对于初学 LangGraph 的读者，建议先学习 Graph API，因为它能帮助建立 LangGraph 的核心心智模型：Agent 是一个围绕 state 运转的执行图。理解 Graph API 后，再看 Functional API，会更容易知道函数式写法背后仍然对应着可追踪的任务与事件。

## 3.12 调试、追踪与生产化提示

Quickstart 在示例结束后提醒读者使用 LangSmith 追踪和调试 Agent，并进一步查看 deployment 相关内容。它还建议设置 LangSmith Engine，用于监控 trace、发现问题并提出修复建议。

这和前两章的主题是一致的：LangGraph 不只是让示例跑起来，它的目标是支撑复杂 Agent 的生产化。一个 calculator agent 看起来简单，但一旦替换成真实业务工具，问题就会变复杂：

- 工具可能失败。
- 模型可能选择错误工具。
- 参数可能不合法。
- 多轮工具调用可能进入不必要循环。
- 用户可能需要看到中间过程。
- 生产环境需要部署、追踪和问题定位。

因此，Quickstart 的最后一步不是“代码跑通就结束”，而是把读者引向 tracing、debugging 和 deployment。这说明 LangGraph 的学习路线从第一天起就把运行可观察性作为重要部分。

## 3.13 本章在整组资料中的位置

前两章分别回答了“LangGraph 为什么存在”和“如何安装”。本章则让读者第一次看到 LangGraph Agent 的实际形态。

通过 calculator agent，读者应该建立三个基础判断：

1. LangGraph 的 Graph API 用节点和边表达 Agent 执行结构。
2. State 是节点之间传递上下文和累积消息的核心。
3. Tool-calling Agent 的基本循环是模型决策、工具执行、消息回写、再次模型决策。

后续学习 persistence、interrupts、memory、streaming 和 deployment 时，都可以回到这个最小循环来理解：那些能力不是孤立功能，而是围绕这个执行循环增强可靠性、可观察性和可控性。

## 本章小结

LangGraph Quickstart 通过 calculator agent 展示了构建第一个 Agent 的完整路径。Graph API 路线把 Agent 明确定义为 `StateGraph`，通过 model node、tool node 和 conditional edge 形成循环；Functional API 路线则用 `@entrypoint`、`@task` 和普通 Python 控制流表达同一个逻辑。

这个示例最重要的收获不是算术工具，而是 Agent 的执行结构：模型不直接做所有事情，它根据上下文决定是否调用工具；工具执行结果写回消息状态；模型再读取结果继续判断，直到可以结束。理解这个闭环，是继续学习 LangGraph 高级能力的基础。

## 参考资料

- LangChain Docs: [LangGraph Quickstart](https://docs.langchain.com/oss/python/langgraph/quickstart)
- LangChain Docs: [Graph API overview](https://docs.langchain.com/oss/python/langgraph/graph-api)
- LangChain Docs: [Functional API overview](https://docs.langchain.com/oss/python/langgraph/functional-api)
- LangSmith: [Tracing quickstart](https://docs.smith.langchain.com/observability/how_to_guides/tracing/trace_with_langchain)
- LangGraph: [Deploy](https://docs.langchain.com/oss/python/langgraph/deployment)
