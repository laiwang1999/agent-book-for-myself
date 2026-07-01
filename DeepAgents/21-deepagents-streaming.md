# 第 21 章 Streaming：v2 Chunk 流与 Subgraph Namespace

## 导读

这一章对应 Deep Agents 官方文档中的 Streaming 页面。上一章介绍的是 Deep Agents v0.6 引入的 event streaming，也就是 `stream_events(version="v3")` 的 typed-projection API。官方在本页开头明确建议：新应用优先使用 event streaming，因为它把 subagents、messages、tool calls、values 拆成独立 iterator，避免开发者在不同 `stream_mode` chunk 中手动分支。

但本页仍然重要。它讲的是基于 `agent.stream(...)` 的 v2 streaming format：通过 `stream_mode`、`subgraphs=True` 和 `version="v2"`，开发者可以流式接收主 Agent 与 subagent 的 updates、messages、tool calls 和 custom updates。很多已有代码、示例和前端仍会使用这种 chunk stream。

本章会把官方页面整理为一套 v2 chunk streaming 指南：先解释它与 event streaming 的关系，再讲 subgraph streaming、namespace、updates、messages、tool calls、custom updates、多模式 streaming、subagent lifecycle 追踪和 v2 格式的结构。

## 21.1 本章要解决的问题

Deep Agent 运行时，开发者通常希望实时知道：

- 主 Agent 当前执行到哪个节点；
- subagent 是否启动、运行、完成；
- LLM token 正在从主 Agent 还是子 Agent 流出；
- 子 Agent 调用了哪些工具；
- 工具是否返回结果；
- 自定义工具如何发出进度事件；
- 前端如何区分主线与子任务输出。

`agent.stream(...)` 提供的是 chunk 级事件流。它不像 event streaming 那样给你 `stream.subagents` 这种 typed projection，而是把不同模式的数据统一包装成 chunk，开发者需要根据 `chunk["type"]`、`chunk["ns"]` 和 `chunk["data"]` 自己路由。

## 21.2 新应用优先用 Event Streaming

官方文档的第一条建议是：新应用优先使用 event streaming。原因是 event streaming 更适合复杂 Deep Agent UI：

| 能力 | Event streaming | v2 chunk streaming |
| --- | --- | --- |
| API | `stream_events(version="v3")` | `stream(..., version="v2")` |
| 消费方式 | typed projections，例如 `stream.subagents`、`stream.messages` | 根据 `chunk["type"]` 分支 |
| Subagent 表达 | 产品级 subagent handle | subgraph namespace |
| UI 友好度 | 更高 | 需要手动路由 |
| 适合场景 | 新前端、新 Agent UI、任务卡片 | 兼容旧代码、直接处理 LangGraph stream chunks |

因此，如果你正在新建前端，应优先读上一章 Event Streaming。本章更适合理解旧接口、维护现有代码，或需要直接消费 LangGraph stream chunks 的场景。

## 21.3 Enable subgraph streaming：打开子 Agent 事件

Deep Agents 使用 LangGraph 的 subgraph streaming 暴露 subagent 执行事件。要接收 subagent events，必须在 `agent.stream(...)` 中启用 `subgraphs=True`。

基本模式：

```python
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "Research quantum computing advances"}]},
    stream_mode="updates",
    subgraphs=True,
    version="v2",
):
    if chunk["type"] == "updates":
        if chunk["ns"]:
            print(f"[subagent: {chunk['ns']}]")
        else:
            print("[main agent]")
        print(chunk["data"])
```

如果没有 `subgraphs=True`，你只能看到主 Agent 的流式事件，subagent 内部执行不会作为独立 namespace 流出。

## 21.4 v2 chunk 的统一结构

官方文档说明，v2 streaming format 要求 LangGraph `>=1.1`。所有示例都使用 `version="v2"`。

每个 chunk 都是一个 dict，包含三个关键字段：

| 字段 | 含义 |
| --- | --- |
| `type` | stream mode，例如 `"updates"`、`"messages"`、`"custom"` |
| `ns` | namespace，标识事件来自主 Agent 还是 subgraph/subagent |
| `data` | 该模式下的 payload |

示例：

```python
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "Research quantum computing"}]},
    stream_mode=["updates", "messages", "custom"],
    subgraphs=True,
    version="v2",
):
    print(chunk["type"])
    print(chunk["ns"])
    print(chunk["data"])
```

v2 的价值是格式统一，不再需要根据不同 mode 做 nested tuple unpacking。

## 21.5 Namespaces：用 `ns` 区分来源

当 `subgraphs=True` 时，每个事件都会包含 namespace。Namespace 是一组 node names 和 task IDs，表示事件在 Agent 层级中的位置。

常见 namespace：

| Namespace | 来源 |
| --- | --- |
| `()` | 主 Agent |
| `("tools:abc123",)` | 主 Agent 的 `task` tool call `abc123` 启动的 subagent |
| `("tools:abc123", "model_request:def456")` | subagent 内部的 model request node |

判断一个 chunk 是否来自 subagent，可以检查 `chunk["ns"]` 中是否存在以 `tools:` 开头的 segment：

```python
is_subagent = any(
    segment.startswith("tools:")
    for segment in chunk["ns"]
)
```

如果需要提取 subagent 标识，可以从 `tools:<id>` 中拆出 id：

```python
tool_call_id = next(
    s.split(":")[1]
    for s in chunk["ns"]
    if s.startswith("tools:")
)
```

前端可以用 namespace 把事件路由到对应 UI 组件，例如主对话流或某个 subagent 卡片。

## 21.6 Subagent progress：用 updates 追踪步骤完成

`stream_mode="updates"` 用于追踪每个 graph step 完成后的状态更新。它适合展示 subagent 当前处于哪个节点，或哪些步骤已经完成。

示例逻辑：

```python
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "Write a short summary about AI safety"}]},
    stream_mode="updates",
    subgraphs=True,
    version="v2",
):
    if chunk["type"] != "updates":
        continue

    if not chunk["ns"]:
        for node_name, data in chunk["data"].items():
            if node_name == "tools":
                for msg in data.get("messages", []):
                    if msg.type == "tool":
                        print(f"Subagent complete: {msg.name}")
                        print(f"Result: {str(msg.content)[:200]}...")
            else:
                print(f"[main agent] step: {node_name}")
    else:
        for node_name, data in chunk["data"].items():
            print(f"[{chunk['ns'][0]}] step: {node_name}")
```

这个模式能看到类似：

```text
[main agent] step: model_request
[tools:call_abc123] step: model_request
[tools:call_abc123] step: tools
[tools:call_abc123] step: model_request
Subagent complete: task
```

这比只显示 token 更适合进度条、执行阶段和任务状态 UI。

## 21.7 LLM tokens：从主 Agent 和子 Agent 流 token

`stream_mode="messages"` 可以流式接收主 Agent 和 subagents 的 token。每个 message event 包含 token 和 metadata，同时 chunk namespace 标识来源。

基本判断：

```python
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "Research quantum computing advances"}]},
    stream_mode="messages",
    subgraphs=True,
    version="v2",
):
    if chunk["type"] == "messages":
        token, metadata = chunk["data"]
        is_subagent = any(s.startswith("tools:") for s in chunk["ns"])

        if is_subagent:
            source = next(s for s in chunk["ns"] if s.startswith("tools:"))
        else:
            source = "main"

        if token.content:
            print(f"[{source}] {token.content}", end="", flush=True)
```

前端上，不建议把所有 token 混成一条文本流。主 Agent token 适合进入主回答；subagent token 更适合展示在任务详情中，或只在开发模式显示。

## 21.8 Tool calls：工具调用也在 messages 流中

工具调用 chunks 会出现在 `stream_mode="messages"` 中。模型发起工具调用时，`token.tool_call_chunks` 会逐步流出；工具结果则以 tool message 返回。

示例：

```python
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "Research recent quantum computing advances"}]},
    stream_mode="messages",
    subgraphs=True,
    version="v2",
):
    if chunk["type"] != "messages":
        continue

    token, metadata = chunk["data"]
    is_subagent = any(s.startswith("tools:") for s in chunk["ns"])
    source = next((s for s in chunk["ns"] if s.startswith("tools:")), "main") if is_subagent else "main"

    if token.tool_call_chunks:
        for tc in token.tool_call_chunks:
            if tc.get("name"):
                print(f"[{source}] Tool call: {tc['name']}")
            if tc.get("args"):
                print(tc["args"], end="", flush=True)

    if token.type == "tool":
        print(f"[{source}] Tool result [{token.name}]: {str(token.content)[:150]}")
```

工具调用流适合展示 Agent 的行动透明度：它正在搜索、读取文件、运行命令，还是调用某个业务 API。

## 21.9 Custom updates：工具内部发出自定义进度

工具内部可以使用 `get_stream_writer()` 发出 custom progress events。这对长时间运行工具很有用，例如数据分析、批处理、爬取、构建或测试。

示例：

```python
import time
from langchain.tools import tool
from langgraph.config import get_stream_writer

@tool
def analyze_data(topic: str) -> str:
    """Run a data analysis on a given topic."""
    writer = get_stream_writer()

    writer({"status": "starting", "topic": topic, "progress": 0})
    time.sleep(0.5)

    writer({"status": "analyzing", "progress": 50})
    time.sleep(0.5)

    writer({"status": "complete", "progress": 100})
    return f'Analysis of "{topic}" complete.'
```

消费 custom stream：

```python
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "Analyze customer satisfaction trends"}]},
    stream_mode="custom",
    subgraphs=True,
    version="v2",
):
    if chunk["type"] == "custom":
        is_subagent = any(s.startswith("tools:") for s in chunk["ns"])
        if is_subagent:
            subagent_ns = next(s for s in chunk["ns"] if s.startswith("tools:"))
            print(f"[{subagent_ns}]", chunk["data"])
        else:
            print("[main]", chunk["data"])
```

Custom updates 适合展示百分比、阶段名称、当前处理对象、已完成数量等业务进度。

## 21.10 Stream multiple modes：组合 updates、messages、custom

可以把多个 stream modes 放在一个列表里，得到完整执行图景：

```python
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "Analyze the impact of remote work"}]},
    stream_mode=["updates", "messages", "custom"],
    subgraphs=True,
    version="v2",
):
    if chunk["type"] == "updates":
        ...
    elif chunk["type"] == "messages":
        ...
    elif chunk["type"] == "custom":
        ...
```

官方示例建议过滤掉不感兴趣的内部节点，只展示有意义的节点，例如：

```python
INTERESTING_NODES = {"model_request", "tools"}
```

组合多模式时要注意输出格式。Token stream 可能没有换行，updates 或 custom events 插入时应处理换行，否则终端或 UI 会混乱。

## 21.11 Track subagent lifecycle：用三阶段识别任务状态

在 v2 streaming 中，追踪 subagent lifecycle 通常需要自己维护状态表。官方示例将生命周期分成三阶段。

第一阶段，检测 subagent pending。当主 Agent 的 `model_request` 中出现 `task` tool call，说明将启动 subagent：

```python
if not chunk["ns"] and node_name == "model_request":
    for msg in data.get("messages", []):
        for tc in getattr(msg, "tool_calls", []):
            if tc["name"] == "task":
                active_subagents[tc["id"]] = {
                    "type": tc["args"].get("subagent_type"),
                    "description": tc["args"].get("description", "")[:80],
                    "status": "pending",
                }
```

第二阶段，检测 subagent running。当收到 `tools:<id>` namespace 的事件，说明某个 subagent 正在执行。注意 pregel task ID 与 tool call ID 不一定相同。

第三阶段，检测 subagent complete。当主 Agent 的 `tools` node 返回 tool message，说明 subagent 的结果已返回给 coordinator。此时可以把对应 tool_call_id 标为 complete，并展示结果 preview。

这个模式能在没有 typed `stream.subagents` projection 的情况下构建任务状态 UI。

## 21.12 v2 Streaming 与 Event Streaming 的迁移建议

如果你已经使用 v2 chunk streaming，可以按下面方式迁移到 event streaming：

| v2 chunk streaming | Event streaming |
| --- | --- |
| `stream_mode="updates"` + `subgraphs=True` | `stream.subagents`、`stream.values` |
| `stream_mode="messages"` | `stream.messages`、`subagent.messages` |
| tool call chunks in messages | `stream.tool_calls`、`subagent.tool_calls` |
| `stream_mode="custom"` | custom projection 或 raw events，视版本而定 |
| 手动解析 `ns` | subagent handle 的 `path`、`status`、`name` |

迁移的核心收益是减少手动分支和 namespace 解析。新 UI 可以按 projection 消费不同数据，而不是在一个循环里判断所有 chunk 类型。

## 21.13 前端设计建议

使用 v2 streaming 构建前端时，可以采用以下布局：

- 主对话区域：只展示主 Agent tokens；
- 任务侧栏：按 `tools:<id>` namespace 展示 subagent 状态；
- 任务详情：展示 subagent tokens、tool calls 和 custom updates；
- 工具调用区域：折叠展示 tool args 和 result preview；
- 日志视图：开发模式下显示 raw chunks。

不要直接把所有 chunks 转成一段文本。Deep Agent 的 streaming 本质上是结构化过程流，前端应该保留来源、层级和状态。

## 21.14 常见失败模式

**忘记 `subgraphs=True`**

结果是看不到 subagent 内部事件。只会收到主 Agent 的 stream。

**没有检查 namespace**

主 Agent 和 subagent 事件混在一起，UI 无法正确路由。应检查 `chunk["ns"]`。

**误把 pregel task ID 当成 tool call ID**

Namespace 中的 `tools:<id>` 与主 Agent tool call ID 不总是同一个概念。追踪 complete 时应使用返回的 tool message 的 `tool_call_id`。

**把 tool call chunks 当普通文本**

`token.tool_call_chunks` 代表模型正在构造工具调用，不应直接当回答展示给用户。

**多模式输出格式混乱**

`messages` token 无换行，`updates` 和 `custom` 插入时要处理换行和来源切换。

## 21.15 设计检查表

使用 v2 streaming 时，可以按下面清单检查：

| 问题 | 检查点 |
| --- | --- |
| 是否需要 v2 | 新应用是否应改用 event streaming |
| 是否启用 subgraphs | 是否设置 `subgraphs=True` |
| 是否使用 v2 | 是否设置 `version="v2"` |
| 是否区分来源 | 是否检查 `chunk["ns"]` |
| 是否区分类型 | 是否检查 `chunk["type"]` |
| 是否展示 updates | 是否处理 step progress |
| 是否展示 tokens | 是否处理 main/subagent token 来源 |
| 是否展示 tool calls | 是否处理 `tool_call_chunks` 和 tool messages |
| 是否需要 custom events | 工具是否用 `get_stream_writer()` |
| 是否组合多模式 | 是否处理输出换行和状态切换 |
| 是否追踪生命周期 | 是否维护 active_subagents 状态表 |

## 本章小结

Streaming 页面讲的是 Deep Agents 基于 LangGraph stream 的 v2 chunk streaming。通过 `agent.stream(..., stream_mode=..., subgraphs=True, version="v2")`，开发者可以接收主 Agent 和 subagent 的 updates、messages、tool calls 和 custom progress events。Namespace `chunk["ns"]` 是路由事件来源的关键。

本章最重要的结论是：v2 streaming 是兼容旧代码和直接消费 LangGraph chunk 的实用接口，但新应用应优先选择 event streaming。无论使用哪种接口，Deep Agent 的 streaming 都应该保留结构：主 Agent、subagent、工具调用和自定义进度应分层展示，而不是混成一条纯文本流。

## 参考资料

- [Streaming](https://docs.langchain.com/oss/python/deepagents/streaming)
- [Event streaming](https://docs.langchain.com/oss/python/deepagents/event-streaming)
- [LangGraph streaming docs](https://docs.langchain.com/oss/python/langgraph/streaming)
- [LangChain Event Streaming](https://docs.langchain.com/oss/python/langchain/event-streaming)
- [Subagents](https://docs.langchain.com/oss/python/deepagents/subagents)
- [Frontend streaming](https://docs.langchain.com/oss/python/deepagents/frontend/overview)
