# 第 19 章 Headless Tools：让 Agent 调用只能在浏览器执行的能力

## 导读

这一章对应 LangChain 官方文档中的 Headless tools 页面。上一章讲 Tool calling UI，重点是把后端工具调用渲染成状态化卡片。本章进入一个更特殊的场景：Agent 想调用一个工具，但这个工具的真实执行不能发生在服务器，而必须发生在用户的前端应用里。

这类工具包括 IndexedDB、`localStorage`、geolocation、clipboard、camera、file picker、canvas、audio，以及直接访问前端内存状态的 UI 操作。它们有一个共同点：后端 Agent 可以知道“有这个工具”和“这个工具需要哪些参数”，但不能直接执行。真正能访问浏览器 API 和本地数据的是客户端。

Headless tools 的设计正是把工具 schema 和工具实现分离：服务端注册工具名、描述和参数结构；工具被调用时立即 `interrupt()`；前端用相同的工具名和 schema 注册实现；当 Agent 发出匹配的 tool call，客户端执行真实动作，并把结果 resume 回 Agent。

## 19.1 本章要解决的问题

普通 LangChain 工具通常运行在服务器或 Agent runtime 所在环境里。但很多前端能力天然不应该或不能放到服务器：

| 场景 | 为什么要在客户端执行 |
| --- | --- |
| IndexedDB / `localStorage` | 数据只存在用户浏览器中 |
| Geolocation | 需要浏览器权限和设备位置能力 |
| Clipboard | 浏览器安全模型限制，必须由前端触发 |
| Camera / file picker | 用户设备和权限只在客户端可用 |
| Canvas / audio | 渲染和媒体状态在浏览器内 |
| 前端内存状态 | 当前 UI 选择、编辑器状态、临时草稿只在页面里 |
| 隐私敏感数据 | 数据不应上传到服务器，只返回必要摘要 |

如果强行把这些能力做成后端工具，要么做不到，要么会破坏隐私边界。Headless tools 提供了一种折中方式：Agent 仍然按普通 tool calling 方式思考和计划，但工具执行权交给客户端。

## 19.2 工作机制：Schema 在后端，Implementation 在前端

官方页面把 Headless tools 的流程拆成四步：

1. 在 Agent 端注册一个工具，这个工具马上调用 `interrupt()`，把执行交给前端。
2. 在前端定义同名工具，并保持相同参数字段。
3. 前端用 `.implement(...)` 绑定真实浏览器行为，并传入 `useStream({ tools: [...] })`。
4. Agent 调用匹配工具时，客户端执行该工具，然后把结果 resume 回中断的 run。

可以用这张图理解：

```mermaid
sequenceDiagram
    participant Agent as Server Agent
    participant Runtime as LangGraph Runtime
    participant Stream as useStream
    participant Browser as Browser API

    Agent->>Runtime: call tool(name,args)
    Runtime-->>Stream: interrupt({ type: "tool", tool_call })
    Stream->>Browser: run matching frontend implementation
    Browser-->>Stream: JSON-serializable result
    Stream-->>Runtime: resume interrupted run
    Runtime-->>Agent: tool result
```

这里最重要的是：Agent 仍然“认为”自己在调用普通工具。差异在于工具函数在服务器端不是执行真实业务，而是发出一个结构化中断。前端 SDK 识别这个中断，找到同名 client implementation，执行后再把结果送回 Agent。

这也解释了为什么 Headless tools 需要 checkpointer。只要运行会中断并等待客户端恢复，后端就必须能保存暂停状态。

## 19.3 服务端注册工具：用 interrupt 把执行权交给客户端

官方示例注册了三个工具：`memory_put`、`memory_get` 和 `geolocation_get`。它们在服务端都有正常的工具名称、描述和 Pydantic 参数模型，但实际函数体只是调用 `interrupt()`。

```python
from typing import Any

from langchain import create_agent
from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt
from pydantic import BaseModel


class MemoryPutInput(BaseModel):
    key: str
    value: Any


class MemoryGetInput(BaseModel):
    key: str


class GeolocationGetInput(BaseModel):
    save: bool = True


def _interrupt_for_client(
    tool_name: str,
    args: dict[str, Any],
    runtime: ToolRuntime,
) -> Any:
    return interrupt({
        "type": "tool",
        "tool_call": {
            "id": runtime.tool_call_id,
            "name": tool_name,
            "args": args,
        },
    })
```

随后，每个工具都调用这个 helper：

```python
@tool(
    "memory_put",
    description="Store a memory in the user's browser.",
    args_schema=MemoryPutInput,
)
def memory_put(key: str, value: Any, runtime: ToolRuntime) -> Any:
    return _interrupt_for_client(
        "memory_put",
        {"key": key, "value": value},
        runtime,
    )
```

最后创建 Agent：

```python
agent = create_agent(
    model="openai:gpt-5.5",
    tools=[memory_put, memory_get, geolocation_get],
    checkpointer=MemorySaver(),
)
```

这里的工具不是“空实现”，而是一种协议端点。它把工具调用转换成前端可处理的 interrupt payload。

## 19.4 Interrupt Payload：前后端对齐的最小协议

`_interrupt_for_client` 返回的 payload 包含三个核心字段：

| 字段 | 作用 |
| --- | --- |
| `type: "tool"` | 告诉前端这是一个 headless tool interrupt |
| `tool_call.id` | 与本次工具调用对应，resume 时用来关联 |
| `tool_call.name` | 前端查找同名实现 |
| `tool_call.args` | 前端执行工具所需参数 |

这个 payload 是 Headless tools 的协议边界。服务端不需要知道浏览器如何访问 IndexedDB；前端也不需要知道模型为什么选择这个工具。双方只需要在工具名和参数结构上达成一致。

因此，命名和 schema 一致性非常关键。如果服务端工具叫 `geolocation_get`，前端实现却叫 `get_location`，SDK 无法自动匹配。如果服务端参数是 `save: bool`，前端 schema 却缺少 `save`，就会出现类型或运行时不一致。

## 19.5 前端镜像工具定义：共享名字和参数结构

前端需要定义同名工具，镜像服务端的工具名和参数结构：

```ts
import * as z from "zod";
import { tool } from "langchain";

export const memoryPut = tool({
  name: "memory_put",
  description: "Store a memory in the user's browser.",
  schema: z.object({
    key: z.string(),
    value: z.unknown(),
  }),
});

export const memoryGet = tool({
  name: "memory_get",
  description: "Look up a memory stored in the user's browser.",
  schema: z.object({
    key: z.string(),
  }),
});

export const geolocationGet = tool({
  name: "geolocation_get",
  description: "Get the user's current location from the browser.",
  schema: z.object({
    save: z.boolean().optional(),
  }),
});
```

这里有一个重要设计原则：共享定义，分离实现。服务端和前端应该在工具名、描述和参数 schema 上保持一致，但浏览器 API 只能在前端加载。不要试图把 `navigator.geolocation`、IndexedDB 或 DOM 对象引入服务端。

在大型项目里，可以考虑从同一份 schema 生成 Python 和 TypeScript 定义，或至少用测试保证两端工具名与参数字段一致。

## 19.6 前端实现工具：用 `.implement(...)` 绑定浏览器行为

定义工具只是声明 schema，真正的客户端行为通过 `.implement(...)` 绑定。

```ts
import {
  geolocationGet as geolocationGetDefinition,
  memoryGet as memoryGetDefinition,
  memoryPut as memoryPutDefinition,
} from "./tools";

async function saveMemory(key: string, value: unknown) {
  localStorage.setItem(`agent-memory:${key}`, JSON.stringify(value));
}

async function getMemory(key: string) {
  const value = localStorage.getItem(`agent-memory:${key}`);
  return value ? JSON.parse(value) : null;
}

export const memoryPut = memoryPutDefinition.implement(async ({ key, value }) => {
  await saveMemory(key, value);
  return { success: true, key };
});

export const memoryGet = memoryGetDefinition.implement(async ({ key }) => {
  const value = await getMemory(key);
  return value === null ? { found: false, key } : { found: true, key, value };
});
```

`geolocation_get` 则调用浏览器 geolocation API：

```ts
export const geolocationGet = geolocationGetDefinition.implement(
  async ({ save = true }) => {
    const position = await new Promise<GeolocationPosition>((resolve, reject) =>
      navigator.geolocation.getCurrentPosition(resolve, reject),
    );

    const location = {
      latitude: position.coords.latitude,
      longitude: position.coords.longitude,
      accuracy: position.coords.accuracy,
    };

    if (save) {
      await saveMemory("user_location", location);
    }

    return location;
  },
);
```

这个实现展示了 Headless tools 的主要价值：Agent 可以请求位置，但位置读取和是否保存都发生在浏览器。后端只拿到前端返回的 JSON 结果。

## 19.7 接入 useStream：让 SDK 自动执行并恢复 Run

实现好的 headless tools 要传给 `useStream`：

```tsx
import { useStream } from "@langchain/react";

import { geolocationGet, memoryGet, memoryPut } from "./impl";
import type { AgentState } from "./types";

const AGENT_URL = "http://localhost:2024";

export function Chat() {
  const stream = useStream<AgentState>({
    apiUrl: AGENT_URL,
    assistantId: "headless_tools",
    tools: [memoryPut, memoryGet, geolocationGet],
  });

  return <ChatView messages={stream.messages} toolCalls={stream.toolCalls} />;
}
```

当 Agent 发出匹配的 tool call 时，`useStream` 会运行客户端实现，并为你恢复中断的 run。前端不需要手写“监听 interrupt、调用工具、resume run”的完整流程。

不过，这并不意味着前端可以忽略错误处理。浏览器 API 可能失败：用户拒绝权限、localStorage 满了、IndexedDB 被禁用、文件选择取消、网络或页面状态异常。Headless tool implementation 应该返回清晰的 JSON 错误结果，或者让 SDK 将其标记为工具错误，并由 UI 展示。

## 19.8 Inline 渲染工具活动

Headless tools 仍然是工具调用，因此前端可以复用上一章的 Tool calling UI。官方示例通过 `stream.toolCalls` 找到每条 AI message 触发的工具调用：

```tsx
function Message({
  message,
  toolCalls,
}: {
  message: AIMessage;
  toolCalls: ToolCallWithResult[];
}) {
  const messageToolCalls = toolCalls.filter((tc) =>
    message.tool_calls?.some((call) => call.id === tc.call.id),
  );

  return (
    <div>
      {message.text && <p>{message.text}</p>}
      {messageToolCalls.map((tc) => (
        <HeadlessToolCard key={tc.call.id} toolCall={tc} />
      ))}
    </div>
  );
}
```

对于 headless tools，工具卡片尤其重要。因为真实执行发生在用户设备上，用户应该明确知道应用正在访问什么能力：

| 工具 | UI 应展示 |
| --- | --- |
| `memory_put` | 正在保存哪个 key，是否成功 |
| `memory_get` | 正在读取哪个 key，是否找到 |
| `geolocation_get` | 正在请求位置权限，返回精度如何 |
| Clipboard | 正在读取或写入剪贴板 |
| File picker | 用户选择了哪些文件 |
| Camera | 是否正在访问摄像头 |

这里的 UI 既是可观察性，也是信任机制。用户需要知道 Agent 什么时候在本地执行动作。

## 19.9 适用场景：什么时候用 Headless Tools

官方页面列出的适用场景可以整理成四类。

第一类是本地存储。IndexedDB 和 `localStorage` 适合保存只属于用户浏览器的数据，例如本地记忆、偏好、草稿、临时上下文。Agent 可以通过 headless tool 读写这些数据，但不必把全部内容上传到服务器。

第二类是设备和浏览器 API。Geolocation、clipboard、camera、file picker、canvas、audio 等都依赖浏览器权限和运行环境。它们天然适合由前端执行。

第三类是隐私敏感数据。某些数据只应留在用户设备上，Agent 只需要最小结果。例如前端可以从本地文件中提取摘要、计数或用户确认后的片段，而不是把整个文件上传。

第四类是 UI 状态。当前页面选择、编辑器光标、表格筛选条件、画布对象、前端临时 store 等状态，后端并不知道，也不应该强行同步到 Agent runtime。Headless tools 可以让 Agent 查询或操作这些状态。

如果工具完全可以安全地在服务器执行，且不依赖客户端环境，就不需要用 Headless tools。普通 server-side tool 更简单、更易观测、更容易测试。

## 19.10 设计原则：小而类型化，不要开放任意浏览器代码

官方最佳实践中最重要的一条是：保持工具小而类型化。优先使用多个窄工具，而不是一个通用的 `run_browser_code`。

对比一下：

| 设计 | 问题 |
| --- | --- |
| `run_browser_code(code: string)` | Agent 可以尝试执行任意代码，权限边界模糊，安全风险极高 |
| `get_location(save?: boolean)` | 能力清晰，可控，可审计 |
| `memory_put(key, value)` | 范围明确，结果可序列化 |
| `pick_file(accept, multiple)` | 前端可做权限和 UI 提示 |

Headless tools 的安全性来自“能力边界清楚”。每个工具应该只开放一个明确动作，参数 schema 要足够窄，返回值要可序列化。不要把浏览器当作 Agent 的任意代码执行沙箱。

## 19.11 返回值必须 JSON-serializable

官方页面提醒：Headless tools 应返回 JSON-serializable results。不要返回 DOM nodes、file handles 或其它不能跨网络/stream 序列化的浏览器对象。

例如，文件选择工具不应直接返回 `File` 对象本身，而应返回：

```ts
{
  name: "report.pdf",
  size: 123456,
  type: "application/pdf",
  textPreview: "...",
}
```

地理位置工具不应返回完整浏览器对象，而应返回经整理的字段：

```ts
{
  latitude: 31.2304,
  longitude: 121.4737,
  accuracy: 42
}
```

这一原则不仅是技术限制，也是产品边界。返回最小必要数据，可以减少隐私暴露和上下文膨胀。

## 19.12 安全与人工审核

Headless tools 直接访问用户设备或本地数据，因此安全要求比普通工具更高。

需要重点处理：

| 风险 | 处理方式 |
| --- | --- |
| 权限敏感 API | 使用浏览器原生权限弹窗，并在 UI 中说明用途 |
| 本地数据泄漏 | 返回最小必要结果，不上传完整敏感内容 |
| 自动写入本地状态 | 对高风险写操作加入确认 |
| Agent 误调用工具 | 使用 narrow schema 和 clear description 限制选择 |
| 工具结果过大 | 前端摘要、分页或只返回引用 |

官方建议敏感客户端动作可以与 Human-in-the-loop pattern 配合。也就是说，即使执行发生在客户端，仍然可以让用户先审查工具参数，再决定是否执行或返回结果。

这类审核应区分风险等级。读取浏览器位置、访问剪贴板、读取文件、写入本地记忆、触发 UI 操作，都可能需要不同程度的用户确认。

## 19.13 与普通 Tool Calling 的区别

Headless tools 不是普通工具调用的 UI 版本，而是执行位置不同的一种工具模式。

| 维度 | 普通 Server-side Tool | Headless Tool |
| --- | --- | --- |
| 工具 schema | 服务端定义 | 服务端定义，并在前端镜像 |
| 真实执行位置 | Agent runtime / server | 用户浏览器 |
| 是否需要 interrupt | 通常不需要 | 需要，用于暂停并交给客户端执行 |
| 是否需要 checkpointer | 取决于应用 | 通常需要，因为 run 会暂停与恢复 |
| 可访问资源 | 服务端 API、数据库、内部系统 | 浏览器 API、本地存储、设备能力、前端状态 |
| 典型风险 | 服务器权限、外部服务副作用 | 用户隐私、浏览器权限、本地状态修改 |

上一章讲的是“如何显示工具调用”。本章讲的是“工具应该在哪里执行”。二者可以组合：Headless tool 执行发生在客户端，前端仍然用 Tool calling UI 展示它的状态。

## 19.14 实现检查表

构建 Headless tools 时，可以按以下清单检查：

| 检查项 | 要求 |
| --- | --- |
| 服务端工具已注册 | 名称、描述、Pydantic schema 清晰 |
| 工具函数调用 `interrupt()` | payload 包含 `type: "tool"`、`id`、`name`、`args` |
| Agent 配置 checkpointer | 中断后可恢复 |
| 前端工具同名 | name 与服务端完全一致 |
| 参数 schema 对齐 | Pydantic 与 zod 字段一致 |
| 使用 `.implement(...)` | 浏览器 API 只在前端实现中加载 |
| 传入 `useStream({ tools })` | SDK 能自动执行并 resume |
| 返回 JSON-serializable | 不返回 DOM、File handle、GeolocationPosition 原对象 |
| UI 展示 tool state | 使用 `stream.toolCalls` 显示 pending、success、error |
| 敏感动作有审核 | 必要时结合 Human-in-the-loop |

这份清单能帮助区分 Headless tools 与普通前端函数调用。关键不是“前端能执行一段代码”，而是这段能力被纳入 Agent tool calling 和 LangGraph interrupt/resume 机制中。

## 本章小结

Headless tools 让 Agent 可以调用只能在用户前端应用里执行的能力。服务端负责声明工具 schema，并在工具被调用时通过 `interrupt()` 暂停运行；前端镜像同名工具，用 `.implement(...)` 绑定浏览器行为，再通过 `useStream({ tools })` 自动执行并恢复 run。

本章最重要的工程结论是：Headless tools 是前后端协作协议，不是简单的客户端回调。它让 Agent 保持正常 tool calling 语义，同时尊重浏览器 API、设备权限、本地数据和隐私边界。设计时应保持工具小而类型化，返回可序列化结果，展示工具状态，并对敏感动作加入清晰审核。

## 参考资料

- LangChain Docs: Headless tools, https://docs.langchain.com/oss/python/langchain/frontend/headless-tools
- LangChain Docs: Tool calling, https://docs.langchain.com/oss/python/langchain/frontend/tool-calling
- LangChain Docs: Frontend overview, https://docs.langchain.com/oss/python/langchain/frontend/overview
- LangChain Docs: Human-in-the-Loop, https://docs.langchain.com/oss/python/langchain/frontend/human-in-the-loop
- LangChain Docs: Tools, https://docs.langchain.com/oss/python/langchain/tools
- LangChain Docs: Interrupts, https://docs.langchain.com/oss/python/langgraph/interrupts
- LangGraph Docs: Checkpointers, https://docs.langchain.com/oss/python/langgraph/checkpointers
