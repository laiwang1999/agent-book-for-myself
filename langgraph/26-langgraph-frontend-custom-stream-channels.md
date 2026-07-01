# 第 26 章 Custom Stream Channels：把自定义服务端信号实时送到前端

## 导读

这一章对应 LangGraph 官方文档中的 Frontend Custom stream channels 页面。前两章已经讲过 Frontend Overview 和 Graph Execution UI：前端可以通过 `useStream` 读取 graph state、节点消息和 subgraph 执行状态。本章继续向下走一步：如果需要 stream 的不是消息、tool call 或 state，而是业务自定义信号，应该怎么办？

Custom stream channels 解决的就是这个问题。它允许服务端在标准 LangGraph 协议流之外，发布命名的结构化 side-channel 数据；前端再用 `useExtension` 或 `useChannel` 订阅这些数据。官方示例是一个客户支持 Agent：服务端在 stream 经过浏览器之前脱敏 PII，同时把脱敏统计实时推送到 `redaction-stats` channel，前端侧边栏实时显示这些统计。

## 26.1 本章要解决的问题

Agent 前端不总是只需要消息。有些信息不适合塞进聊天记录，也不适合写入 graph state：

- 当前处理进度百分比。
- 已脱敏的 PII 数量。
- 已检索到的 source 列表。
- token、latency、cost 的实时累计。
- 后端工具处理了多少文件。
- 策略命中次数、风控结果、合规告警。
- 前端侧边栏要显示的结构化事件。

如果把这些内容全部写成 assistant message，会污染用户对话；如果全部写进 state，可能会让 state schema 变得臃肿。Custom stream channels 提供第三种路径：它们是给前端的实时结构化 side signals。

## 26.2 Custom Channel 的双端模型

官方文档说明，一个 custom channel 有两端：

| 端 | 组件 | 职责 |
| --- | --- | --- |
| Server | `StreamTransformer` + `StreamChannel` | 检查、修改协议事件，并向命名 channel 推送 payload。 |
| Client | `useExtension` / `useChannel` | 订阅 `custom:<name>` channel，把 payload 变成前端 reactive state。 |

服务端的 `StreamTransformer.process(event)` 会对每个 protocol event 运行。它可以：

- 原地修改 event，例如脱敏。
- 统计 event 中的信息。
- 在有新数据时调用 `StreamChannel.push(...)`。
- 返回 `True` 保留事件继续传给客户端。

前端不需要知道 transformer 如何实现，只需要订阅约定好的 channel name。

## 26.3 版本要求

官方页面明确说明：`StreamTransformer` 和 `StreamChannel` 要求：

```text
langgraph>=1.2
```

前端 selector 则来自 v1 frontend SDK packages：

- `@langchain/react`
- `@langchain/vue`
- `@langchain/svelte`
- `@langchain/angular`

因此，使用 custom stream channels 前，要先确认后端 LangGraph 版本和前端 SDK 版本。否则代码看起来正确，但运行时可能找不到对应 API。

## 26.4 示例场景：PII Redaction Stats

官方文档的示例很有代表性：客户支持 Agent 需要在数据到达浏览器前清理敏感信息，例如：

- emails
- phone numbers
- SSNs
- card numbers
- IP addresses

服务端 transformer 做两件事：

1. 对所有 stream event 中的敏感信息做 in-place redaction。
2. 把每类脱敏命中的计数推送到 `redaction-stats` custom channel。

前端一边看到已脱敏后的正常 Agent 输出，一边在侧边栏看到脱敏统计，例如“本次对话已隐藏 2 个邮箱、1 个手机号”。

这说明 custom channel 不只是“额外事件流”，也可以承担安全、合规和产品反馈职责。

## 26.5 服务端：定义 `StreamTransformer`

官方示例的核心结构如下：

```python
import time

from langgraph.stream import ProtocolEvent, StreamChannel, StreamTransformer

class RedactionStatsTransformer(StreamTransformer):
    def __init__(self, scope: tuple[str, ...] = ()) -> None:
        super().__init__(scope)
        self.redaction_stats = StreamChannel("redaction-stats")
        self.counts = empty_counts()

    def init(self) -> dict[str, StreamChannel]:
        return {"redactionStats": self.redaction_stats}

    def process(self, event: ProtocolEvent) -> bool:
        delta = redact_in_place(event, self.counts)
        if delta:
            self.redaction_stats.push(
                {
                    "kind": "update",
                    "at": int(time.time() * 1000),
                    "delta": delta,
                    "counts": dict(self.counts),
                    "total": sum(self.counts.values()),
                }
            )
        return True

def create_redaction_stats_transformer() -> RedactionStatsTransformer:
    return RedactionStatsTransformer()
```

这里有几个关键点：

| 代码 | 含义 |
| --- | --- |
| `StreamChannel("redaction-stats")` | 创建名为 `redaction-stats` 的自定义 channel。 |
| `init()` | 暴露 transformer 提供的 channels。 |
| `process(event)` | 每个 protocol event 都会经过这里。 |
| `redact_in_place(...)` | 对 event 内容进行脱敏并统计命中。 |
| `push(...)` | 向前端发布结构化 payload。 |
| `return True` | 保留当前事件继续传给 client。 |

`process` 是核心拦截点。它既能改写流，也能发 side-channel payload。

## 26.6 把 Transformer 挂到 Agent 上

定义 transformer 后，需要在创建 agent 时传入：

```python
from langchain.agents import create_agent

agent = create_agent(
    model="anthropic:claude-haiku-4-5",
    tools=[...],
    transformers=[create_redaction_stats_transformer],
)
```

这意味着 transformer 成为 Agent stream pipeline 的一部分。每次 agent stream events 给前端时，事件都会经过 transformer。

工程上，transformer 应该保持轻量。它会处理每个 protocol event，如果逻辑过重，可能拖慢 streaming。适合放在 transformer 里的逻辑包括：

- 脱敏。
- 计数。
- 轻量分类。
- 结构化 side-channel 推送。

不适合放入：

- 慢速外部 API 调用。
- 大规模数据库查询。
- 长时间阻塞计算。

## 26.7 Payload Shape：前后端要有类型合同

官方示例中，前端读取的是这个 payload shape：

```ts
type PiiType =
  | "email"
  | "phone"
  | "ssn"
  | "credit_card"
  | "ip_address";

type RedactionStatsEvent = {
  kind: "update";
  at: number;
  delta: Partial<Record<PiiType, number>>;
  counts: Record<PiiType, number>;
  total: number;
};
```

这说明 custom channel 需要一个明确类型合同。后端 push 什么，前端就按什么解析。

建议：

- 给每个 channel 定义 payload type。
- 加 `kind` 或 `type` 字段支持未来扩展。
- 时间字段使用统一格式，例如 epoch milliseconds。
- 避免把不同结构混在同一个 channel 中。
- 如果要升级 payload schema，保留 backward-compatible 字段。

Custom channel 虽然不是 graph state，但对前端来说仍然是 API。

## 26.8 前端：先用 `useStream` 建立连接

Custom-channel selectors 需要同一个 `stream` handle。官方示例：

```tsx
import { useStream } from "@langchain/react";

const AGENT_URL = "http://localhost:2024";

export function RedactionChat() {
  const stream = useStream<typeof myAgent>({
    apiUrl: AGENT_URL,
    assistantId: "custom_stream_channel",
  });

  return <RedactionStatsPanel stream={stream} />;
}
```

这里和前几章一致：

| 配置 | 说明 |
| --- | --- |
| `apiUrl` | Agent Server 地址。 |
| `assistantId` | Graph ID / Agent ID。 |
| `stream` | 后续传给 `useExtension` 或 `useChannel`。 |

Custom channels 不是独立 websocket；它们挂在同一个 LangGraph frontend stream model 上。

## 26.9 `useExtension`：读取最新 Payload

如果 UI 只需要当前值，例如实时计数、进度百分比或状态徽章，使用 `useExtension`。

官方示例：

```tsx
import { useExtension } from "@langchain/react";

const latest = useExtension<RedactionStatsEvent>(
  stream,
  "redaction-stats",
);

// latest?.total
// latest?.counts.email
// latest?.delta
```

注意传入的是裸 channel name：

```text
redaction-stats
```

不是：

```text
custom:redaction-stats
```

`useExtension` 返回已经 unwrap 且 typed 的 payload。第一次 payload 到达前，返回值是 `undefined`。

## 26.10 不同前端框架中的返回值

官方文档说明，`useExtension` 的返回值遵守各框架自己的 reactivity model：

| 框架 | 返回方式 |
| --- | --- |
| React | plain value |
| Svelte | plain value |
| Vue | `Ref`，读取 `latest.value` |
| Angular | signal，读取 `latest()` |

这说明同一套 stream model 可以跨框架使用，但 UI 代码写法要符合框架习惯。不要把 React 示例原样搬到 Vue 或 Angular 中。

## 26.11 Scoped Subscription：给 `useExtension` 指定 Namespace

`useExtension` 支持可选第三个 `target` 参数，用于把订阅限定到某个 namespace。这和 `useMessages(stream, node)` 把消息限定到 graph node 的思路相同。

适合场景：

- 只读取某个 subgraph 的自定义 channel。
- 多个 node 都发布同名 channel，但前端只关心其中一个。
- 一个页面上展示多个执行区域，避免事件串线。

没有 namespace 时，订阅的是全局 channel。复杂 graph 中，如果 channel 名复用较多，应显式使用 target 保持边界。

## 26.12 `useChannel`：读取原始事件缓冲

如果 UI 需要历史事件、事件日志，或需要订阅多个 channel，就使用 `useChannel`。

官方示例：

```tsx
import { useChannel } from "@langchain/react";

const rawEvents = useChannel(stream, ["custom:redaction-stats"]);
```

注意这里传的是完整 channel id：

```text
custom:redaction-stats
```

`useChannel` 返回的是 raw protocol events，不是直接 payload。因此需要自己 unwrap：

```tsx
function parseRedactionStatsEvents(
  rawEvents: Event[],
): RedactionStatsEvent[] {
  const out: RedactionStatsEvent[] = [];

  for (const event of rawEvents) {
    const data = event.params?.data;
    const payload = data?.payload ?? data;
    if (payload?.kind === "update") {
      out.push(payload);
    }
  }

  return out;
}
```

这个 API 更底层，也更灵活，但代码更啰嗦。

## 26.13 控制 `useChannel` 的 Buffer

`useChannel` 支持 options：

```tsx
const rawEvents = useChannel(
  stream,
  ["custom:redaction-stats"],
  undefined,
  {
    bufferSize: 200,
    replay: true,
  },
);
```

两个选项含义：

| Option | Default | 作用 |
| --- | --- | --- |
| `bufferSize` | `"default"` | 最大缓冲事件数量；超过后旧事件会被丢弃。 |
| `replay` | `true` | selector mount 时是否回放已看到的事件。 |

如果要构建 event log、audit panel 或 timeline，`bufferSize` 很重要。否则长时间运行的 Agent 可能积累过多前端事件，造成内存压力。

## 26.14 `useExtension` 与 `useChannel` 的取舍

官方页面给出清晰对比：

| 维度 | `useExtension` | `useChannel` |
| --- | --- | --- |
| 返回内容 | 最新 payload，`T | undefined` | raw events buffer，`Event[]` |
| 数据形状 | 已 unwrap、typed | 原始 protocol events，需要手动解析 |
| 订阅方式 | 裸 channel name，如 `"redaction-stats"` | 完整 channel id，如 `["custom:redaction-stats"]` |
| 适用场景 | 当前值、计数、进度、状态徽章 | 历史记录、事件日志、多 channel、底层 escape hatch |
| Options | 无 | `bufferSize`、`replay` |

常见组合是：

- `useExtension` 驱动侧边栏 summary。
- `useChannel` 支撑滚动 event log。

例如同一个 `redaction-stats` channel，可以一边显示当前 total，一边在 log 中展示每次 update。

## 26.15 为什么优先用高层 Selector

官方文档建议：常见场景优先使用高层 selectors，例如：

- `useExtension`
- `useMessages`
- `useToolCalls`
- `useValues`

这些 selector 返回 typed、unwrapped values，并且只跟踪 UI 实际渲染的部分。

`useChannel` 是 escape hatch。它适合默认 selector 覆盖不了的场景，但使用者要承担：

- 原始事件解析。
- buffer 控制。
- channel id 管理。
- payload schema 判断。
- 多版本兼容。

因此，不要为了“更底层”就默认使用 `useChannel`。如果你只需要最新 progress 或 stats，用 `useExtension` 更清晰。

## 26.16 Custom Channel 的典型用途

官方页面列出的 use cases 包括：

| 用途 | 示例 |
| --- | --- |
| Compliance and redaction stats | 已 scrubbed PII 数量、blocked content、policy hits。 |
| Progress reporting | long-running tool 的百分比或 step labels。 |
| Live metrics | token usage、latency、cost 的累积。 |
| Sources and citations | 检索到的文档实时推送到 side panel。 |
| Domain events | 后端想展示但不想写进 message transcript 的结构化更新。 |

这些用途都有一个共同点：信息需要实时出现在 UI 中，但不一定属于对话内容。

## 26.17 与 Graph Execution UI 的关系

Graph execution UI 解决的是“按 node 展示执行过程”；custom stream channels 解决的是“额外业务信号如何实时进入前端”。

两者可以组合：

| Graph Execution | Custom Channel |
| --- | --- |
| `research` 节点正在运行 | `sources` channel 推送已检索文档。 |
| `transform_files` 节点执行中 | `progress` channel 推送文件处理百分比。 |
| `compliance_check` 节点运行 | `policy-hits` channel 推送命中规则。 |
| `generate_report` 节点运行 | `metrics` channel 推送 token / cost。 |

这让 UI 既能展示流程结构，又能展示流程中的实时指标。

## 26.18 与 Observability 和脱敏的关系

官方示例选择 PII redaction stats 很有意义。它说明 custom channel 可以承担“前端可见的安全反馈”。

但要区分：

- Observability anonymizer：避免敏感数据进入 traces。
- Stream transformer redaction：避免敏感数据进入浏览器 stream。
- Custom channel stats：告诉前端发生了哪些脱敏或策略命中。

这三者不是互相替代。一个生产系统可能同时需要：

1. 后端在 stream 出口处 redact。
2. LangSmith trace 写入前 anonymize。
3. 前端展示 redaction stats 或合规提示。

不要只因为前端不显示敏感数据，就认为 trace 或 raw stream 中没有敏感数据。

## 26.19 工程设计原则

设计 custom stream channels 时，建议遵守：

| 原则 | 说明 |
| --- | --- |
| Channel name 稳定 | 前端依赖 channel name，改名是 breaking change。 |
| Payload schema 明确 | 给每个 channel 定义 TypeScript type。 |
| 不要替代 state | 长期业务状态仍应进 state / store，channel 适合实时信号。 |
| 不要替代 message | 用户应该看到的对话内容仍应是 message。 |
| 控制事件频率 | 高频 push 会压垮前端或造成渲染抖动。 |
| 注意 buffer | 用 `useChannel` 时设置合理 `bufferSize`。 |
| 做好脱敏 | custom payload 也可能泄露敏感信息。 |
| Scope 清楚 | 多 node / subgraph 复用 channel 时用 target namespace。 |

Custom channel 是 UI API，不是随手打印日志的地方。

## 26.20 本章在整组资料中的位置

Custom Stream Channels 是 LangGraph frontend 能力中的扩展机制。

- Frontend Overview 说明前端可以消费 graph runtime concepts。
- Graph Execution UI 使用节点、状态和 scoped messages。
- Custom Channels 让后端发布 messages / tool calls / state 之外的结构化信号。
- Observability 负责 traces，custom channels 负责面向 UI 的实时 side signals。
- Streaming 提供底层事件流，custom channel 是它的命名扩展。

学完本章后，读者应该能判断：某个实时信息到底应该作为 message、state、trace，还是 custom channel。如果它是“前端需要实时显示，但不属于对话，也不该成为持久 state”的结构化信号，custom channel 通常是合适选择。

## 本章小结

Custom stream channels 允许服务端通过 `StreamTransformer` 和 `StreamChannel` 向前端发布命名的结构化 side-channel 数据。Transformer 的 `process(event)` 会处理每个 protocol event，可以原地修改事件，也可以在需要时向 channel `push(...)` payload。前端通过 `useExtension(stream, "channel-name")` 读取最新 typed payload，或通过 `useChannel(stream, ["custom:channel-name"])` 读取 raw event buffer。

工程上，优先用 `useExtension` 处理当前值、计数、进度和状态徽章；只有需要历史事件、日志或多 channel 时才用 `useChannel`。Channel name 和 payload schema 应作为前后端合同维护，不能把 custom channel 当作随意日志。它最适合承载进度、合规统计、实时指标、sources/citations 和领域事件这类不适合进入聊天消息、也不适合污染 graph state 的前端信号。

## 参考资料

- LangChain Docs: [Custom stream channels](https://docs.langchain.com/oss/python/langgraph/frontend/custom-stream-channels)
- LangChain Docs: [Frontend Overview](https://docs.langchain.com/oss/python/langgraph/frontend/overview)
- LangChain Docs: [Graph execution](https://docs.langchain.com/oss/python/langgraph/frontend/graph-execution)
- LangChain Docs: [Streaming](https://docs.langchain.com/oss/python/langgraph/streaming)
- LangChain Docs: [LangSmith Observability](https://docs.langchain.com/oss/python/langgraph/observability)
