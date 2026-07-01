# 第 48 章 Unit Testing：不用真实 API 测试 Agent 的确定性逻辑

## 导读

这一章对应 LangChain 官方文档中的 Unit testing 页面。上一章讲测试总览，把 Agent 测试分成 unit tests、integration tests 和 evals。本章聚焦第一层：如何在不调用真实 LLM API 的情况下，快速、稳定、可重复地测试 Agent 的小型确定性逻辑。

LangChain 推荐的核心方法有两个。第一，用 `GenericFakeChatModel` 替代真实模型，脚本化模型每次返回的内容、tool calls 或错误。第二，用 `InMemorySaver` 作为 checkpointer，在测试中模拟多轮对话和状态持久化。这样，测试不需要 API key，不产生模型费用，也不受模型随机性影响。

Unit testing 的目标不是证明 Agent 在真实模型下表现完美，而是把工具、状态、消息、middleware 和多轮记忆这些确定性部分锁住。真实模型协作仍然要交给 integration tests 和 evals。

## 48.1 本章要解决的问题

Agent 系统里有很多逻辑不应该依赖真实模型来测试。例如：

- 工具函数收到参数后是否返回正确结果；
- 模型生成某个 tool call 后，Agent 是否能正确执行工具；
- 工具调用结果是否进入下一轮消息；
- checkpointer 是否让同一个 `thread_id` 保留历史；
- middleware 是否正确修改 prompt 或 tools；
- state-dependent behavior 是否按预期发生。

如果每个测试都调用真实模型，会有三个问题。

第一，成本高。每次测试都会消耗模型 API。第二，不稳定。真实模型可能因为采样、模型版本或服务状态而返回不同文本。第三，速度慢。大量 API 调用会让测试套件难以频繁运行。

Unit testing 的策略是：把真实模型换成 fake model，让模型行为完全由测试脚本控制。这样，测试关注的是 Agent 框架和你的业务逻辑如何处理这些响应，而不是模型本身是否聪明。

## 48.2 Unit Tests 在 Agent 测试体系中的位置

Unit tests 适合覆盖小而确定的逻辑。它们应该快、便宜、可重复。

| 测试层级 | 是否调用真实模型 | 主要回答的问题 |
| --- | --- | --- |
| Unit tests | 否 | 给定固定模型响应，Agent 代码是否按预期处理 |
| Integration tests | 是 | 真实模型和真实工具是否能协同 |
| Evals | 通常是 | 整体行为质量是否达标 |

这意味着 unit tests 的输入应尽量固定，断言应尽量明确。例如，fake model 第一次返回一个 `ToolCall(name="foo", args={"bar": "baz"})`，那么测试就可以断言工具 `foo` 被调用，参数是 `{"bar": "baz"}`，后续消息包含工具结果。

不要用 unit tests 评价自然语言回答是否“好”。那是 evals 的任务。Unit tests 更适合验证执行机制。

## 48.3 GenericFakeChatModel：脚本化模型响应

LangChain 提供 `GenericFakeChatModel` 用于 mock chat model。它接收一个 iterator，每次模型被调用时，从 iterator 中取出下一个响应。

官方示例：

```python
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.messages.tool import ToolCall

model = GenericFakeChatModel(messages=iter([
    AIMessage(
        content="",
        tool_calls=[
            ToolCall(
                name="foo",
                args={"bar": "baz"},
                id="call_1",
            )
        ],
    ),
    "bar",
]))

model.invoke("hello")
model.invoke("hello, again!")
```

第一次调用返回一个带 tool call 的 `AIMessage`；第二次调用返回字符串 `"bar"`。这个顺序完全由测试控制。

这种设计适合测试 Agent loop。例如：

1. 第一次模型调用返回 tool call。
2. Agent 执行工具。
3. 第二次模型调用读取工具结果并返回最终回答。

测试不需要真实模型做出工具选择，因为工具选择已经被 fake model 固定。

## 48.4 测试 tool calling：固定模型输出，验证执行路径

Unit test 中最常见的模式，是让 fake model 生成一个固定 tool call，然后断言 Agent 能正确处理。

例如，你有一个工具：

```python
def foo(bar: str) -> str:
    return f"received {bar}"
```

测试时可以让 fake model 第一轮调用 `foo`：

```python
model = GenericFakeChatModel(messages=iter([
    AIMessage(
        content="",
        tool_calls=[ToolCall(name="foo", args={"bar": "baz"}, id="call_1")],
    ),
    "done",
]))
```

然后创建 agent：

```python
agent = create_agent(model=model, tools=[foo])
result = agent.invoke({"messages": [{"role": "user", "content": "run foo"}]})
```

这类测试应关注：

- Agent 是否识别并执行了 tool call；
- 工具参数是否按 schema 传入；
- 工具返回值是否进入消息历史；
- 第二次模型调用是否发生；
- 最终结果是否包含预期内容。

这种测试比真实模型测试更稳定，因为“是否调用 foo”不是模型自由决定的，而是测试脚本指定的。

## 48.5 支持流式测试

官方文档指出，`GenericFakeChatModel` 支持 regular 和 streaming usage。这意味着你不仅可以测试普通 `invoke`，也可以测试流式执行逻辑。

流式测试适合验证：

- 应用是否正确消费 streaming chunks；
- UI 层或事件处理是否按顺序接收 token；
- tool call 前后的事件是否能被捕获；
- 自定义 callback 或 stream writer 是否正常工作。

不过，unit test 中的 streaming 仍然是 fake streaming。它不能证明真实 provider 的流式协议完全无误，但能验证你自己的事件消费和状态处理逻辑。

## 48.6 InMemorySaver：测试多轮状态

很多 Agent 行为依赖 thread state。比如第一轮用户说“我住在 Sydney”，第二轮问“我当地几点了”。如果没有 checkpointer，第二轮不会记得第一轮信息。

官方文档建议在测试中使用 `InMemorySaver`：

```python
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model,
    tools=[],
    checkpointer=InMemorySaver(),
)
```

调用时使用同一个 `thread_id`：

```python
agent.invoke(
    {"messages": [HumanMessage(content="I live in Sydney, Australia")]},
    config={"configurable": {"thread_id": "session-1"}},
)

agent.invoke(
    {"messages": [HumanMessage(content="What's my local time?")]},
    config={"configurable": {"thread_id": "session-1"}},
)
```

第二次调用可以访问第一次调用留下的消息。这样就能测试 state-dependent behavior，而不用连接真实数据库。

## 48.7 thread_id：多轮测试的关键锚点

使用 checkpointer 时，`thread_id` 是状态隔离的关键。测试多轮行为必须显式设置同一个 `thread_id`。如果第二次调用换了 thread ID，系统会认为这是另一个会话，历史不会延续。

因此，多轮 unit test 应至少覆盖两类情况：

| 测试场景 | 预期 |
| --- | --- |
| 同一个 `thread_id` 连续调用 | 第二轮能看到第一轮状态 |
| 不同 `thread_id` 分别调用 | 会话状态相互隔离 |

这对生产系统也有启示。很多“Agent 不记得上文”的问题，不一定是模型问题，而是 `thread_id` 没有正确传递或 checkpointer 没有正确配置。

## 48.8 Unit test 可以覆盖哪些 Agent 组件

虽然官方页面只展示 fake chat model 和 `InMemorySaver`，但这两种工具可以扩展到多种测试场景。

| 组件 | Unit test 思路 |
| --- | --- |
| Tool function | 直接调用函数，测试输入输出和错误 |
| Tool calling loop | fake model 返回 tool call，验证 Agent 执行 |
| Middleware | 固定 state/context，断言 request 被正确 override |
| Short-term memory | 用 `InMemorySaver` 测试跨轮 state |
| HITL | fake model 生成高风险 tool call，断言 interrupt 出现 |
| Router | fake model 或规则返回目标，断言 `Command` 或 `Send` |
| Long-term memory tool | 用 `InMemoryStore` 测试 namespace/key/value |
| Structured output | fake model 返回结构化内容，测试解析逻辑 |

关键原则是：只要测试目标是你的确定性代码，就应该用 fake 或 in-memory 依赖让它稳定运行。

## 48.9 不要用 Unit Test 证明真实模型能力

Unit tests 最大的边界是：它们不会验证真实 LLM 是否会按你希望的方式行动。

例如，fake model 可以返回你指定的 tool call，但真实模型可能：

- 根本不调用工具；
- 调用错误工具；
- 参数名写错；
- 忘记必要字段；
- 在同一轮调用多个不该调用的工具；
- 输出文本而不是结构化结果。

这些都不是 unit test 能覆盖的。它们属于 integration tests 或 evals。

因此，看到 unit tests 全绿，只能说明你的代码能处理预设响应。它不能说明 prompt、tool description 和真实模型协作良好。

这就是测试分层的意义：unit tests 保证内部机制，integration tests 验证真实协作，evals 评估整体质量。

## 48.10 测试数据与断言设计

好的 unit test 应该具备三个特点：输入明确、行为固定、断言具体。

推荐断言包括：

- 返回消息数量或最后一条消息类型；
- 是否存在指定 tool call；
- tool call 参数是否等于预期；
- `ToolMessage` 是否使用匹配的 `tool_call_id`；
- state 中某个字段是否更新；
- store 中某个 namespace/key 是否写入正确 JSON；
- 对非法输入是否抛出预期异常。

不推荐断言：

- 完整自然语言回答逐字相等；
- 真实模型是否“应该”选择某个工具；
- API 调用耗时；
- 外部服务返回内容。

Unit test 应该像显微镜，只看一个小机制是否可靠，而不是试图模拟整个世界。

## 48.11 示例：测试模型响应序列

`GenericFakeChatModel` 的 iterator 特性特别适合测试多步 Agent。

例如：

```python
model = GenericFakeChatModel(messages=iter([
    AIMessage(
        content="",
        tool_calls=[
            ToolCall(name="lookup_user", args={"user_id": "u1"}, id="call_1")
        ],
    ),
    AIMessage(content="The user is Alice."),
]))
```

第一轮固定为 tool call，第二轮固定为最终回答。这样可以测试：

1. Agent 收到用户输入后调用 `lookup_user`。
2. 工具执行并返回结果。
3. Agent 再次调用模型。
4. 最终返回 `"The user is Alice."`。

如果第三次又调用模型，而 iterator 没有第三个响应，测试会暴露执行次数超出预期。这对检测意外循环很有用。

## 48.12 示例：测试多轮持久状态

多轮测试可以用 `InMemorySaver` 和固定 `thread_id`。

测试目标不是让 fake model 真正理解“我住在 Sydney”，而是验证消息是否被保留下来，以及第二轮调用是否基于同一 thread。

你可以设计 fake model 响应：

```python
model = GenericFakeChatModel(messages=iter([
    "Noted.",
    "Your local time is GMT+10.",
]))
```

然后连续调用同一个 thread：

```python
config = {"configurable": {"thread_id": "session-1"}}

agent.invoke(
    {"messages": [HumanMessage(content="I live in Sydney, Australia")]},
    config=config,
)

result = agent.invoke(
    {"messages": [HumanMessage(content="What's my local time?")]},
    config=config,
)
```

断言第二轮返回 `"Your local time is GMT+10."` 只是最简单的验证。更细的测试可以检查 graph state 或消息历史是否包含第一轮消息。

## 48.13 与 Integration Testing 的衔接

Unit testing 后的下一步是 integration testing。官方页面在 Next steps 中也指向了 integration testing。

从单元测试过渡到集成测试时，通常保留同一批核心场景，但把 fake model 换成真实 provider，把 in-memory fake 换成更接近生产的依赖。

例如：

| Unit test | Integration test |
| --- | --- |
| Fake model 固定返回 `send_email` tool call | 真实模型是否会在邮件任务中调用 `send_email` |
| InMemorySaver 验证 thread state | 真实 checkpointer 或部署配置是否保留 state |
| Fake retriever 返回固定文档 | 真实 retriever 是否返回相关文档 |
| InMemoryStore 写入用户偏好 | PostgresStore 是否正确持久化 |

这个衔接能让测试体系既快又真实。日常开发跑 unit tests，关键提交或 CI 跑 integration tests，版本演进用 evals 比较整体质量。

## 48.14 实现检查表

为 LangChain Agent 写 unit tests 时，可以按下面顺序检查。

| 检查项 | 推荐判断 |
| --- | --- |
| 是否避免真实 API | 使用 `GenericFakeChatModel` 替代真实模型 |
| 模型响应是否脚本化 | 用 iterator 明确每次模型调用的返回 |
| 是否测试 tool call | 固定 `AIMessage.tool_calls`，断言工具执行路径 |
| 是否需要多轮状态 | 使用 `InMemorySaver` 和固定 `thread_id` |
| 是否测试 thread 隔离 | 不同 thread ID 不应共享状态 |
| 是否避免全文匹配 | 对结构、参数、状态做精确断言 |
| 是否覆盖错误路径 | 工具异常、非法参数、响应序列耗尽 |
| 是否只 mock 外部依赖 | 不要 mock 掉被测业务逻辑 |
| 是否与集成测试互补 | Unit test 只验证代码机制，不验证真实模型能力 |

Unit tests 的质量取决于边界是否清楚。你不是在测试模型智慧，而是在测试 Agent 框架和业务逻辑对模型响应的处理是否正确。

## 本章小结

Unit testing 用于在不调用真实 LLM API 的情况下，快速、免费、可重复地测试 Agent 的确定性部分。LangChain 提供 `GenericFakeChatModel` 来脚本化模型响应，包括文本、tool calls 和错误；提供 `InMemorySaver` 来在测试中模拟多轮状态持久化。

本章最重要的判断有三点。第一，unit tests 应聚焦小型确定性组件，例如 tools、middleware、state、memory 和 tool calling loop。第二，fake model 只能证明代码能处理预设响应，不能证明真实模型会做出正确选择。第三，多轮行为测试必须关注 `thread_id` 和 checkpointer，否则很容易把状态问题误判为模型问题。

读完这一章后，读者应该能为 LangChain Agent 写出无 API key、低成本、可重复的单元测试，并知道这些测试与 integration tests、evals 在职责上的边界。

## 参考资料

- LangChain Docs: Unit testing  
  https://docs.langchain.com/oss/python/langchain/test/unit-testing
- LangChain Docs: Test  
  https://docs.langchain.com/oss/python/langchain/test
- LangChain Docs: Integration testing  
  https://docs.langchain.com/oss/python/langchain/test/integration-testing
- LangChain Reference: GenericFakeChatModel  
  https://reference.langchain.com/python/langchain_core/language_models/fake_chat_models/#langchain_core.language_models.fake_chat_models.GenericFakeChatModel
- LangGraph Reference: InMemorySaver  
  https://reference.langchain.com/python/langgraph/checkpoint/memory/#langgraph.checkpoint.memory.InMemorySaver
