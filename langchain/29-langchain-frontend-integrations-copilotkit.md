# 第 29 章 CopilotKit Integration：把 LangGraph 接入完整 Copilot 运行时

## 导读

这一章对应 LangChain 官方文档中的 CopilotKit integration 页面。上一章讲 integrations overview，已经把 CopilotKit 定位为“完整 AI chat runtime + structured generative UI”的方案。本章展开它的具体架构：CopilotKit 不是一个简单消费 `useStream` 的消息组件库，而是在 React 前端和 LangGraph deployment 之间增加一层自定义 runtime endpoint。

在这个模式里，LangGraph deployment 仍然负责 graph execution、tools、middleware、checkpoint 和 agent state；CopilotKit 负责 chat-facing runtime contract；FastAPI 自定义 endpoint 把两者粘合起来；前端用 `CopilotKit` provider 指向这个 endpoint，再通过动态组件 registry 把 assistant response 渲染成 React UI。

本章重点讲清楚：CopilotKitMiddleware、CopilotKitState、LangGraphAGUIAgent、AG-UI bridge、自定义 `http.app`、`useAgentContext`、组件 registry 和 structured renderer 分别承担什么责任。

## 29.1 本章要解决的问题

如果你只是要把 `stream.messages` 渲染成聊天界面，AI Elements 或自写组件可能就够了。CopilotKit 适合更重的场景：

- 需要 ready-made chat runtime，而不想自己管理 `stream.messages`、transport 和 chat shell。
- 需要一个自定义 server endpoint，在 LangGraph deployment 旁边加入 provider-specific 行为。
- 需要 structured generative UI，让 assistant message 不是纯文本，而是受约束的 UI payload。
- 需要 CopilotKit 自身的 LangGraph features，例如 generative UI、HITL 和 shared state。
- 需要将 React 应用、LangGraph/Deep Agents 和 AG-UI wire protocol 连接起来。

因此，CopilotKit integration 的问题不是“怎么显示消息”，而是“如何让 LangGraph agent 以 CopilotKit runtime 能理解的协议工作”。

## 29.2 总体架构：React、CopilotKit endpoint、LangGraph graph

官方页面描述的高层流程是：

1. 正常部署 LangGraph graph，可以使用 LangSmith 或 LangGraph dev server。
2. 在同一个 deployment 中扩展一个 HTTP app，把 CopilotKit route 挂到 graph API 旁边。
3. 前端用 `CopilotKit` 包裹应用，并把 `runtimeUrl` 指向这个自定义 route。
4. 前端注册动态 UI components，并在渲染时把 assistant response 解析成这些组件。

可以用这张图理解：

```mermaid
flowchart LR
    R["React app"] --> CK["CopilotKit runtimeUrl"]
    CK --> F["FastAPI custom endpoint"]
    F --> AG["AG-UI bridge"]
    AG --> LG["LangGraph / LangChain / Deep Agent"]
    LG --> F
    F --> CK
    CK --> UI["CopilotChat + custom renderer"]
```

这条链路和普通 `useStream` 不同。普通 frontend SDK pattern 是 React 直接连 LangGraph stream API；CopilotKit pattern 是 React 连 CopilotKit runtime endpoint，这个 endpoint 再通过 AG-UI bridge 调用 LangGraph graph。

## 29.3 Python Server：四个关键组件

官方页面列出 CopilotKit 在 Python server 侧提供的关键组件：

| 组件 | 角色 |
| --- | --- |
| `CopilotKitMiddleware` | 把 CopilotKit/AG-UI state、requests、frontend tool calls 和 context 合并进 agent |
| `CopilotKitState` | 自定义 state 基类，让 `copilotkit` key 成为 graph state 的一部分 |
| `LangGraphAGUIAgent` | 把 compiled graph 包装成带 name 和 description 的 runtime agent |
| `add_langgraph_fastapi_endpoint` | 给 FastAPI app 挂载 CopilotKit-compatible HTTP endpoint |

这里的核心是 middleware 和 state。CopilotKit 需要与 Agent 共享一些 chat runtime 状态，例如 frontend context、UI schema、tool calls 和 AG-UI message events。`CopilotKitMiddleware` 负责把这些信息接入 Agent Loop；`CopilotKitState` 则确保 state schema 能容纳这部分状态。

如果要做 structured generative UI，还需要额外 middleware，把前端传来的 `output_schema` 映射到 LangChain 的 structured output strategy。

## 29.4 安装：后端和前端分别补齐依赖

官方页面给出两组安装命令。

后端 endpoint 需要：

```bash
uv add copilotkit ag-ui-langgraph fastapi uvicorn
```

如果使用 Deep Agents stack，并以 OpenAI 为模型示例：

```bash
pip install -U deepagents copilotkit langchain-openai
```

前端应用需要：

```bash
bun add @copilotkit/react-core @copilotkit/react-ui @hashbrownai/core @hashbrownai/react
```

这里要注意：CopilotKit integration 横跨后端、HTTP endpoint 和 React UI。只装前端包不会让 LangGraph graph 自动变成 CopilotKit runtime；只装 Python middleware 也不会自动得到动态 UI。两端都要配置。

## 29.5 Deep Agent 接入：把 CopilotKitMiddleware 放入 middleware list

如果使用 Deep Agents，最小接入方式是在 `create_deep_agent` 的 middleware list 中加入 `CopilotKitMiddleware()`：

```python
from deepagents import create_deep_agent
from copilotkit import CopilotKitMiddleware
from langgraph.checkpoint.memory import MemorySaver


def get_weather(location: str) -> str:
    """Return a simple weather string for a location."""
    return f"The weather in {location} is sunny."


agent = create_deep_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
    middleware=[CopilotKitMiddleware()],
    system_prompt="You are a helpful research assistant.",
    checkpointer=MemorySaver(),
)
```

这段代码说明 CopilotKit 不是替代 Deep Agent，而是作为 middleware 接入 Deep Agent。其它 middleware 仍然可以保留在同一个 list 中。

在工程上，middleware 顺序依然重要。CopilotKitMiddleware 负责 AG-UI、frontend tools 和 context；如果还有自定义 structured output、context normalization、guardrails，应明确它们相对 CopilotKitMiddleware 的位置。

## 29.6 自定义 LangGraph HTTP Endpoint

官方页面强调：LangGraph deployment 不只可以 serve graphs，也可以加载一个 HTTP app。你可以在 `langgraph.json` 中通过 `http.app` 指向自定义 app entrypoint。

```json
{
  "dependencies": ["."],
  "graphs": {
    "copilotkit_shadify": "./main.py:agent"
  },
  "http": {
    "app": "./main.py:app"
  }
}
```

然后在 Python 中创建 FastAPI app，并通过 `add_langgraph_fastapi_endpoint` 暴露 CopilotKit-aware endpoint：

```python
from typing import Any, TypedDict

from ag_ui_langgraph import add_langgraph_fastapi_endpoint
from copilotkit import CopilotKitMiddleware, CopilotKitState, LangGraphAGUIAgent
from fastapi import FastAPI
from langchain.agents import create_agent


class AgentState(CopilotKitState):
    pass


class AgentContext(TypedDict, total=False):
    output_schema: dict[str, Any]


agent = create_agent(
    model="openai:gpt-5.5",
    middleware=[
        normalize_context,
        CopilotKitMiddleware(),
        apply_structured_output_schema,
    ],
    context_schema=AgentContext,
    state_schema=AgentState,
    system_prompt=(
        "You are a helpful UI assistant. Build visual responses using the "
        "available components."
    ),
)

app = FastAPI()
add_langgraph_fastapi_endpoint(
    app=app,
    agent=LangGraphAGUIAgent(
        name="copilotkit_shadify",
        description="A UI assistant that returns structured component payloads.",
        graph=agent,
    ),
    path="/",
)
```

这段配置的意义是：同一个 LangGraph deployment 同时服务原 graph API 和 CopilotKit-compatible runtime route。前端的 `runtimeUrl` 应该指向这个自定义 route，而不是 raw graph REST surface。

## 29.7 Structured Generative UI：从 useAgentContext 到 ProviderStrategy

CopilotKit integration 支持 structured generative UI。前端通过 `useAgentContext` 把 UI schema 传给 agent；后端 middleware 把这个 schema 转成模型的 structured output configuration。

官方示例的 middleware 做两件事。

第一，`apply_structured_output_schema` 从 runtime context 或 `state["copilotkit"]["context"]` 中找到 `output_schema`，如果是 JSON 字符串就解析成 dict，然后用 `ProviderStrategy(schema=schema, strict=True)` 覆盖 request 的 `response_format`。

```python
import json
from collections.abc import Mapping

from langchain.agents.middleware import wrap_model_call
from langchain.agents.structured_output import ProviderStrategy


@wrap_model_call
async def apply_structured_output_schema(request, handler):
    schema = None
    runtime = getattr(request, "runtime", None)
    runtime_context = getattr(runtime, "context", None)

    if isinstance(runtime_context, Mapping):
        schema = runtime_context.get("output_schema")

    if schema is None and isinstance(getattr(request, "state", None), dict):
        copilot_context = request.state.get("copilotkit", {}).get("context")
        if isinstance(copilot_context, list):
            for item in copilot_context:
                if isinstance(item, dict) and item.get("description") == "output_schema":
                    schema = item.get("value")
                    break

    if isinstance(schema, str):
        try:
            schema = json.loads(schema)
        except json.JSONDecodeError:
            schema = None

    if isinstance(schema, dict):
        request = request.override(
            response_format=ProviderStrategy(schema=schema, strict=True),
        )

    return await handler(request)
```

第二，`normalize_context` 把 CopilotKit context 中可能是 Pydantic-like object 的项转成普通 dict，保证后续 middleware 可以稳定读取。

```python
from langchain.agents.middleware import before_agent


@before_agent
def normalize_context(state, runtime):
    copilotkit_state = state.get("copilotkit", {})
    context = copilotkit_state.get("context")

    if isinstance(context, list):
        normalized = [
            item.model_dump() if hasattr(item, "model_dump") else item
            for item in context
        ]
        return {"copilotkit": {**copilotkit_state, "context": normalized}}

    return None
```

这段设计体现了清晰分层：前端定义 UI schema；CopilotKit context 把 schema 传给后端；LangChain middleware 将 schema 应用到 model response format；模型返回结构化 payload；前端 renderer 再把 payload 变成 UI。

## 29.8 前端结构：CopilotKit Provider 与 useAgentContext

前端用 `CopilotKit` provider 包裹应用，并把 `runtimeUrl` 指向自定义 backend route。

```tsx
import { CopilotKit } from "@copilotkit/react-core";
import { CopilotChat, useAgentContext } from "@copilotkit/react-core/v2";
import { s } from "@hashbrownai/core";

import { useChatKit } from "@/components/chat/chat-kit";
import { chatTheme } from "@/lib/chat-theme";


export function App() {
  return (
    <CopilotKit runtimeUrl={import.meta.env.VITE_RUNTIME_URL ?? "/api/copilotkit"}>
      <Page />
    </CopilotKit>
  );
}


function Page() {
  const chatKit = useChatKit();

  useAgentContext({
    description: "output_schema",
    value: s.toJsonSchema(chatKit.schema),
  });

  return <CopilotChat {...chatTheme} />;
}
```

这里有两个关键点：

| 配置 | 含义 |
| --- | --- |
| `runtimeUrl="/api/copilotkit"` | 前端连 CopilotKit custom runtime，不是 raw LangGraph API |
| `useAgentContext({ description: "output_schema", ... })` | 把 UI schema 发送给 agent，让模型知道应返回什么结构 |

这与第 27 章 Generative UI 的 catalog 思想一致：模型不是任意生成 UI，而是在前端提供的 schema/registry 约束下生成结构化 payload。

## 29.9 动态组件 Registry：模型只能使用暴露出的组件

官方示例使用 Hashbrown 的 `useUiKit`、`exposeComponent` 和 `exposeMarkdown` 定义组件 registry。

```tsx
import { s } from "@hashbrownai/core";
import { exposeComponent, exposeMarkdown, useUiKit } from "@hashbrownai/react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { CodeBlock } from "@/components/ui/code-block";
import { Row, Column } from "@/components/ui/layout";
import { SimpleChart } from "@/components/ui/simple-chart";


export function useChatKit() {
  return useUiKit({
    components: [
      exposeMarkdown(),
      exposeComponent(Card, {
        name: "card",
        description: "Card to wrap generative UI content.",
        children: "any",
      }),
      exposeComponent(Row, {
        name: "row",
        props: {
          gap: s.string("Tailwind gap size") as never,
        },
        children: "any",
      }),
      exposeComponent(Column, {
        name: "column",
        children: "any",
      }),
      exposeComponent(SimpleChart, {
        name: "chart",
        props: {
          labels: s.array("Category labels", s.string("A label")),
          values: s.array("Numeric values", s.number("A value")),
        },
        children: false,
      }),
      exposeComponent(CodeBlock, {
        name: "code_block",
        props: {
          code: s.streaming.string("The code to display"),
          language: s.string("Programming language") as never,
        },
        children: false,
      }),
      exposeComponent(Button, {
        name: "button",
        children: "text",
      }),
    ],
  });
}
```

这套 registry 是 agent 和 UI 的 contract。模型不会生成任意 JSX，而是生成必须通过这些组件和 props 校验的结构化数据。

工程上应保持 registry 克制。只暴露你真的希望模型使用的组件和 props，不要把整个设计系统都暴露出去。组件越多，模型选择空间越大，输出稳定性越难保证。

## 29.10 自定义 Message Renderer：把 assistant payload 变成 React 组件

CopilotKit 处理 chat state 和 transport，但 assistant message 如何显示由 custom renderer 决定。官方示例中，assistant message 使用 `useJsonParser` 按 UI kit schema 解析，解析成功后调用 `kit.render(value)`。

```tsx
import type { AssistantMessage } from "@ag-ui/core";
import type { RenderMessageProps } from "@copilotkit/react-ui";
import { useJsonParser } from "@hashbrownai/react";
import { memo } from "react";

import { useChatKit } from "@/components/chat/chat-kit";


const AssistantMessageRenderer = memo(function AssistantMessageRenderer({
  message,
}: {
  message: AssistantMessage;
}) {
  const kit = useChatKit();
  const { value } = useJsonParser(message.content ?? "", kit.schema);

  if (!value) return null;

  return (
    <div className="group/msg mt-2 flex w-full justify-start">
      <div className="magic-text-output w-full px-1 py-1">
        {kit.render(value)}
      </div>
    </div>
  );
});


export function CustomMessageRenderer({ message }: RenderMessageProps) {
  if (message.role === "assistant") {
    return <AssistantMessageRenderer message={message} />;
  }

  return (
    <div className="flex w-full justify-end">
      <pre>
        {typeof message.content === "string"
          ? message.content
          : JSON.stringify(message.content, null, 2)}
      </pre>
    </div>
  );
}
```

这个 renderer pattern 体现了三层职责：

| 层次 | 职责 |
| --- | --- |
| CopilotKit | 处理 chat state、transport、runtime contract |
| Custom renderer | 决定 assistant/user message 如何显示 |
| Hashbrown UI kit | 把 validated structured data 渲染成 React elements |

用户消息通常保持普通 chat bubble。只有 assistant message 需要结构化 renderer，因为结构化 UI payload 来自模型输出。

## 29.11 关注点分离：不要让 Endpoint 复制业务逻辑

官方最佳实践第一条是 keep the custom endpoint thin。这个建议非常重要。

自定义 endpoint 的职责是：

- 把 CopilotKit runtime request 适配到 LangGraph graph。
- 暴露 AG-UI compatible route。
- 转发 frontend context，例如 `output_schema`。
- 安装必要 middleware 和 state bridge。

它不应该：

- 重写 graph 内已经存在的业务工具。
- 在 endpoint 中硬编码模型决策逻辑。
- 复制 Agent 的 memory、planning 或 workflow。
- 把 UI schema 逻辑和业务状态混在一起。

可以把边界总结为：

| 层次 | 应负责 |
| --- | --- |
| LangGraph graph | 业务工具、Agent state、middleware、checkpoint、核心执行 |
| CopilotKit endpoint | 协议适配、AG-UI bridge、runtime URL |
| React frontend | UI registry、message renderer、chat shell |

这个边界保持清楚，后续调试时才能知道问题出在 graph、bridge、runtime 还是 renderer。

## 29.12 与 useStream 集成模式的区别

CopilotKit 和前面很多前端 pattern 不同。前面大多数页面围绕 `useStream` 展开；CopilotKit 则使用自己的 runtime provider 和 chat components。

| 维度 | `useStream` patterns | CopilotKit integration |
| --- | --- | --- |
| 前端入口 | `useStream` | `CopilotKit` provider + `CopilotChat` |
| 后端入口 | LangGraph stream API | 自定义 CopilotKit runtime endpoint |
| UI 控制 | 应用自己渲染 messages/toolCalls | CopilotKit chat runtime + custom renderer |
| Generative UI | 可用 json-render 等自建 | 通过 CopilotKit + Hashbrown registry |
| 协议层 | LangGraph frontend SDK | AG-UI bridge |

因此，选择 CopilotKit 意味着接受一个更完整的 runtime 抽象。它的好处是少写 chat runtime 和 generative UI glue；代价是需要维护自定义 endpoint、middleware、runtime URL 和 renderer。

## 29.13 Best Practices：从官方建议到工程清单

官方页面列出的最佳实践可以整理为：

| 实践 | 工程含义 |
| --- | --- |
| Keep the custom endpoint thin | endpoint 只做适配，不复制业务逻辑 |
| Send the schema explicitly | 页面挂载时用 `useAgentContext` 发送 UI contract |
| Register a constrained component set | 只暴露模型应该使用的组件和 props |
| Treat rendering as parsing | assistant content 必须先按 schema parse，再 render |
| Keep user messages plain | 用户消息保持普通 chat bubble，assistant message 才走 structured renderer |

除此之外，还应补充：

| 补充实践 | 原因 |
| --- | --- |
| 记录 runtimeUrl 指向 | 很多错误来自前端连错 raw graph API |
| 给 structured renderer 做 fallback | schema parse 失败时显示安全错误或 plain text |
| 对组件 registry 做版本管理 | 前端 schema 变化会影响模型输出 |
| 测试 streaming structured output | `s.streaming.string` 这类字段需要真实流式测试 |
| 保留 LangGraph observability | CopilotKit runtime 不应遮蔽 graph trace |

## 29.14 实现检查表

构建 CopilotKit + LangGraph 集成时，可以按以下清单检查：

| 检查项 | 要求 |
| --- | --- |
| 后端安装依赖 | `copilotkit`、`ag-ui-langgraph`、`fastapi`、`uvicorn` |
| Agent 使用 `CopilotKitMiddleware` | 接入 AG-UI state、frontend tools 和 context |
| state 继承 `CopilotKitState` | graph state 能容纳 `copilotkit` key |
| `langgraph.json` 配置 `http.app` | custom endpoint 与 graph 同部署 |
| FastAPI 挂载 `add_langgraph_fastapi_endpoint` | 暴露 CopilotKit-compatible runtime route |
| 前端 `runtimeUrl` 指向 custom route | 不要指向 raw graph API |
| 使用 `useAgentContext` 发送 schema | 模型知道 structured output format |
| 前端注册 constrained component set | 模型只能使用暴露组件 |
| Assistant renderer 先 parse 再 render | 无效 payload 不直接渲染 |
| endpoint 保持薄 | 业务逻辑仍在 LangGraph graph 内 |
| 用户消息保持普通渲染 | 避免把用户输入当 structured UI |

这份清单能帮助定位 CopilotKit 集成最常见的问题：依赖只装了一端、runtimeUrl 指错、state schema 没包含 CopilotKitState、schema 没发送、renderer 没做 parse fallback。

## 本章小结

CopilotKit integration 把 LangGraph/Deep Agents 接入一个完整 React chat runtime。服务端通过 `CopilotKitMiddleware`、`CopilotKitState`、`LangGraphAGUIAgent` 和 `add_langgraph_fastapi_endpoint` 建立 AG-UI bridge；前端用 `CopilotKit` provider 指向自定义 runtime URL，用 `useAgentContext` 发送 UI schema，用动态 component registry 限制模型可生成的 UI，并通过 custom message renderer 把 assistant payload 渲染成 React components。

本章最重要的工程结论是：CopilotKit 是 runtime integration，不是普通组件库。LangGraph 仍然拥有 graph execution 和 persistence；CopilotKit 拥有 chat-facing runtime contract；custom endpoint 负责粘合；renderer 负责把结构化 assistant message 变成 UI。把这几层分清楚，才能既获得 CopilotKit 的完整体验，又保留 LangGraph Agent 的工程边界。

## 参考资料

- LangChain Docs: CopilotKit integration, https://docs.langchain.com/oss/python/langchain/frontend/integrations/copilotkit
- CopilotKit, https://www.copilotkit.ai
- CopilotKit Docs: LangGraph features, https://docs.copilotkit.ai
- Agent UI Protocol, https://docs.ag-ui.com
- LangChain Docs: Frontend integrations overview, https://docs.langchain.com/oss/python/langchain/frontend/integrations/overview
- LangChain Docs: Generative UI, https://docs.langchain.com/oss/python/langchain/frontend/generative-ui
- LangChain Docs: Structured output, https://docs.langchain.com/oss/python/langchain/structured-output
- LangGraph Deployment, https://docs.langchain.com/langgraph-platform/deploy
