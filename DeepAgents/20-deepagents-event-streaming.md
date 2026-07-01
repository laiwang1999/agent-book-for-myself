# 第 20 章 Event Streaming：Deep Agent 运行过程的事件投影

## 导读

这一章对应 Deep Agents 官方文档中的 Event streaming 页面。普通聊天应用只需要显示模型最终回答，最多再流式显示 token。Deep Agent 不同：它可能有 coordinator、subagents、nested subagents、tool calls、filesystem operations 和最终状态。用户需要看到 Agent 正在做什么，开发者也需要知道失败发生在哪个层级。

Deep Agents 在 LangGraph streaming 之上增加了面向产品语义的 subagent projection。最重要的入口是 `stream.subagents`：它让你按每个 delegated `task` 调用获得独立 stream handle，并进一步读取该 subagent 的 messages、tool calls、values、nested subagents 和 output。

本章会把官方页面整理为一套事件流设计指南：先解释为什么 Deep Agent 需要 event streaming，再讲 `stream.subagents`、subagent fields、生命周期追踪、消息流、工具调用流、嵌套工作、并发消费，以及 `stream.subagents` 与 `stream.subgraphs` 的差异。

## 20.1 本章要解决的问题

Deep Agent 的运行过程通常不是线性的文本输出，而是一棵工作树：

- coordinator 接收用户请求；
- coordinator 调用工具；
- coordinator 委派 subagent；
- subagent 继续调用工具；
- subagent 可能再启动 nested subagent；
- 多个 subagent 的消息和工具调用交错发生；
- 最终结果由 coordinator 汇总。

如果前端只显示最终回答，用户会觉得系统“卡住了”。如果开发者只看最终 state，也很难知道哪一步失败。Event streaming 的目标就是把这些运行过程投影成可消费的事件流，让 UI、日志和调试系统能够按层级观察 Deep Agent 的工作。

## 20.2 与通用 LangChain Event Streaming 的关系

官方页面强调：这里讨论的是 Deep Agents 特有的 streaming 关注点，尤其是 delegated subagents 的 streaming。通用 agent streaming，例如 `stream.messages`、`stream.values`、tool calls 和 custom updates，属于 LangChain Event Streaming 的范围。

可以这样理解：

| 层级 | 关注点 |
| --- | --- |
| LangGraph Event Streaming | 底层 graph 执行事件和 subgraph 结构 |
| LangChain Event Streaming | 一般 agent message、tool call、values、custom updates |
| Deep Agents Event Streaming | coordinator 与 delegated subagents 的产品级投影 |

Deep Agents 的价值在于把底层 graph 事件整理成更接近用户理解的概念：subagent started、subagent messages、subagent tool calls、subagent output。

## 20.3 `stream.subagents`：按任务委派观察子 Agent

Deep Agents 在 LangGraph streaming 上增加了 `stream.subagents`。当 coordinator 调用 `task` tool 委派工作时，stream 会产生一个 subagent handle。

示例：

```python
stream = agent.stream_events(
    {"messages": [{"role": "user", "content": "Write me a haiku about the sea"}]},
    version="v3",
)

for subagent in stream.subagents:
    print(subagent.name, subagent.path, subagent.status)

    for message in subagent.messages:
        print(message.text)
```

`stream.subagents` 的重要特点是 lightweight projection。它会先发现 subagent tasks；只有当你访问某个 subagent handle 上的 `.messages`、`.tool_calls` 或 `.values` 时，才打开对应 stream。

这意味着你可以只追踪生命周期，不订阅所有详细消息；也可以在需要时进入某个 subagent 读取内部事件。

## 20.4 Subagent stream fields

每个 subagent stream 暴露与父 run 类似的投影：

| 字段 | 含义 |
| --- | --- |
| `name` | subagent 名称，来自 coordinator 调用 `task` 时选择的 `subagent_type` |
| `messages` | subagent 发出的消息 |
| `tool_calls` | subagent 作用域内的工具调用 |
| `values` | subagent 的 state/value updates |
| `subagents` | nested subagent invocations |
| `output` | delegated task 的最终状态或完成信号 |
| `path` | subagent stream 的 namespace path |
| `status` | 生命周期状态，例如 `started`、`completed`、`failed`、`interrupted` |

Python 使用 snake_case projection name，例如 `tool_calls`。

这些字段允许前端做出更丰富的界面：每个 subagent 可以是一张独立卡片，卡片中展示消息、工具调用、状态和最终输出。

## 20.5 追踪 subagent 生命周期

如果只需要展示“哪些 subagents 启动了、完成了、失败了”，不需要订阅 messages 或 tool calls。可以只消费 `stream.subagents`：

```python
stream = agent.stream_events(input, version="v3")

running = 0
completed = 0
failed = 0

for subagent in stream.subagents:
    running += 1
    print(f"{subagent.name}: started")

    try:
        _ = subagent.output
        running -= 1
        completed += 1
        print(f"{subagent.name}: completed")
    except Exception:
        running -= 1
        failed += 1
        print(f"{subagent.name}: failed")
```

这种模式适合前端进度条、任务卡片、运行中计数和失败统计。它的优势是事件量小，不会把所有内部 token 和工具输出都推给 UI。

## 20.6 Stream messages：区分 coordinator 与 subagent

Deep Agents 可以同时从 coordinator 和 delegated subagents 发出 messages。

顶层 messages 使用 `stream.messages`：

```python
stream = agent.stream_events(input, version="v3")

for message in stream.messages:
    print("[coordinator]", message.text)
```

Subagent messages 使用 `subagent.messages`：

```python
for subagent in stream.subagents:
    for message in subagent.messages:
        print(f"[{subagent.name}]", message.text)
```

前端上，这两个层级通常不应混在一个纯文本流里。Coordinator 的消息更接近用户对话主线；subagent 的消息更适合放在展开面板、任务卡片或调试视图中。

## 20.7 Stream tool calls：观察每一层的动作

工具调用也按层级投影。

Coordinator 工具调用：

```python
stream = agent.stream_events(input, version="v3")

for call in stream.tool_calls:
    print("[coordinator tool]", call.tool_name, call.input)
    print(call.completed, call.error)
```

Subagent 工具调用：

```python
for subagent in stream.subagents:
    for call in subagent.tool_calls:
        print(f"[{subagent.name} tool]", call.tool_name, call.input)

        for delta in call.output_deltas:
            print(delta, end="", flush=True)

        if call.completed and call.error is None:
            print(call.output)
        elif call.error is not None:
            print(call.error)
```

Tool call stream 适合展示 Agent 正在执行的具体动作，例如搜索、读取文件、运行命令、调用 API。对于长任务，这比只显示“正在思考”更有用。

## 20.8 Stream nested work：递归观察子任务树

Subagent 也可能继续启动 nested subagents。可以递归进入 `subagent.subagents`：

```python
stream = agent.stream_events(input, version="v3")

for subagent in stream.subagents:
    print(f"subagent {subagent.name}: {subagent.status}")

    for tool_call in subagent.tool_calls:
        print(f"{tool_call.tool_name}({tool_call.input})")
        for delta in tool_call.output_deltas:
            print(delta, end="", flush=True)

    for nested in subagent.subagents:
        print(f"nested subagent {nested.name}: {nested.status}")
```

这种模式适合复杂 multi-agent workflow。UI 可以把运行过程展示为树：

```mermaid
flowchart TD
    A["Coordinator"] --> B["researcher"]
    A --> C["coder"]
    B --> D["source-checker"]
    C --> E["test-runner"]
```

不要把 nested work 全部展开到主对话流。更好的做法是默认显示高层节点，允许用户或开发者展开查看细节。

## 20.9 并发消费：coordinator 与 subagent 输出会交错

Coordinator 和 subagent 输出经常交错。如果需要 live UI updates，应并发消费多个 projections。

Async 代码可以使用 `astream_events` 和 `asyncio.gather`：

```python
import asyncio

stream = await agent.astream_events(input, version="v3")

async def consume_coordinator():
    async for message in stream.messages:
        print("[coordinator]", await message.text)

async def consume_subagents():
    async for subagent in stream.subagents:
        async for message in subagent.messages:
            print(f"[{subagent.name}]", await message.text)

await asyncio.gather(consume_coordinator(), consume_subagents())
```

同步代码可以使用 `stream.interleave(...)`：

```python
stream = agent.stream_events(input, version="v3")

for name, item in stream.interleave("messages", "subagents"):
    if name == "messages":
        print("[coordinator]", item.text)
    else:
        for message in item.messages:
            print(f"[{item.name}]", message.text)
```

这个设计提醒我们：event stream 不是简单的顺序列表。不同投影有自己的消费节奏。如果前端需要实时性，应采用并发消费，而不是先等 coordinator 消息结束再看 subagents。

## 20.10 Raw protocol events：需要精确到达顺序时使用

如果你需要 coordinator 与所有 subagents 的精确 arrival order，可以直接迭代 raw protocol events，并用 `namespace` 识别来源。

示例逻辑：

```python
stream = agent.stream_events(input, version="v3")

for event in stream:
    if event.get("method") != "messages":
        continue

    payload = event["params"]["data"][0]
    if not isinstance(payload, dict):
        continue

    if payload.get("event") != "content-block-delta":
        continue

    block = payload.get("delta") or {}
    if block.get("type") == "text-delta":
        source = "subagent" if event["params"]["namespace"] else "coordinator"
        print(f"[{source}] {block['text']}")
```

Raw events 更底层，适合：

- 精确重放；
- 调试事件顺序；
- 构建自定义 streaming protocol；
- 统一 coordinator 与 subagent token timeline。

但对多数 UI 来说，使用高层 projections 更清晰。

## 20.11 `stream.subagents` 与 `stream.subgraphs`

官方页面特别区分了 `stream.subagents` 和 `stream.subgraphs`。

| Projection | 关注点 | 适合对象 |
| --- | --- | --- |
| `stream.subagents` | Deep Agents 的产品级 task delegation | 用户界面、任务卡片、subagent 进度 |
| `stream.subgraphs` | 底层 graph 执行结构 | 开发调试、图执行分析 |

`stream.subgraphs` 展示的是 graph execution structure，包含内部节点和执行细节。`stream.subagents` 展示的是用户和产品更容易理解的概念：某个 named subagent 被启动、运行、完成或失败。

因此，用户界面应优先使用 `stream.subagents`。开发者工具和底层执行调试可以使用 `stream.subgraphs`。

## 20.12 前端设计：把 subagent 当成任务卡片

Deep Agent 的前端不应把所有事件拼成一条长文本。更合理的结构是：

- 主对话流显示 coordinator messages；
- subagent 区域显示 task cards；
- 每张卡片显示 name、status、工具调用、摘要输出；
- tool calls 可折叠展开；
- failed/interrupted 状态醒目展示；
- nested subagents 可树形展开；
- 用户可点击查看完整 trace 或 artifact。

这种设计能让用户理解系统在做什么，同时避免被中间细节淹没。

长任务 UI 的目标不是展示所有 token，而是展示足够的状态：正在做什么、谁在做、是否失败、下一步是什么。

## 20.13 调试与观测建议

Event streaming 也服务于开发调试。建议在开发环境记录：

- coordinator messages；
- subagent name、path、status；
- subagent output；
- tool call name、input、completed、error；
- tool output 是否被截断；
- nested subagent 结构；
- raw event namespace；
- run ID 或 thread ID。

如果结果错误，可以按层级排查：

1. Coordinator 是否委派了正确 subagent？
2. Subagent 是否启动成功？
3. Subagent 调用了哪些工具？
4. 工具是否失败或返回错误？
5. Subagent output 是否足够精炼？
6. Coordinator 是否正确整合了结果？

这种分层调试比只看最终回答有效得多。

## 20.14 常见失败模式

**只消费 coordinator messages**

这样会看不到 delegated work 的进展。用户可能以为 Agent 卡住。应同时消费 `stream.subagents` 或在 UI 中展示任务状态。

**把所有 subagent messages 直接混进主对话**

这会让用户界面混乱。应把 subagent 内容放在独立卡片或可展开区域。

**没有并发消费**

如果先完整消费一个 projection，再消费另一个，live UI 会延迟。需要用 `asyncio.gather` 或 `interleave`。

**用 subgraphs 做用户 UI**

Subgraphs 暴露底层执行结构，不如 subagents 稳定和易懂。用户界面应使用 `stream.subagents`。

**不处理 failed/interrupted**

Subagent 状态可能是 `failed` 或 `interrupted`。前端必须展示失败原因或后续操作，而不是静默忽略。

## 20.15 设计检查表

设计 Deep Agent event streaming 时，可以使用下面清单：

| 问题 | 检查点 |
| --- | --- |
| 是否使用 v3 | 是否调用 `stream_events(..., version="v3")` |
| 是否展示 subagents | UI 是否消费 `stream.subagents` |
| 是否区分层级 | coordinator 与 subagent messages 是否分开展示 |
| 是否展示工具调用 | 是否显示 tool name、input、status、error |
| 是否支持 nested work | 是否能处理 `subagent.subagents` |
| 是否并发消费 | async 是否用 `asyncio.gather`，sync 是否用 `interleave` |
| 是否需要精确顺序 | 若需要，是否处理 raw protocol events 和 namespace |
| 是否处理失败 | failed/interrupted 是否可见 |
| 是否控制信息量 | 是否默认折叠详细 tool outputs |
| 是否方便调试 | 是否能关联 trace、thread 和 run |

## 本章小结

Event streaming 让 Deep Agent 的运行过程从黑盒变成可观察的工作树。通过 `stream.subagents`，应用可以按每个 delegated `task` 获得独立 stream handle，并观察 subagent messages、tool calls、nested subagents、output、path 和 status。通过并发消费和 raw events，也可以构建实时 UI 和精确事件回放。

本章最重要的结论是：Deep Agent 的 streaming 不应只是 token streaming。真正有价值的是把 coordinator、subagents、tools 和 nested work 分层呈现。用户界面应优先使用 `stream.subagents` 展示产品级任务进度，开发调试则可以结合 tool calls、raw protocol events 和 LangGraph subgraphs 观察底层执行。

## 参考资料

- [Event streaming](https://docs.langchain.com/oss/python/deepagents/event-streaming)
- [LangChain Event Streaming](https://docs.langchain.com/oss/python/langchain/event-streaming)
- [LangGraph Event Streaming](https://docs.langchain.com/oss/python/langgraph/event-streaming)
- [Subagents](https://docs.langchain.com/oss/python/deepagents/subagents)
- [Deep Agents Frontend Overview](https://docs.langchain.com/oss/python/deepagents/frontend/overview)
- [Subagent frontend streaming](https://docs.langchain.com/oss/python/deepagents/frontend/subagent-streaming)
