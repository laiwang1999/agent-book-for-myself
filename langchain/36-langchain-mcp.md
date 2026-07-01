# 第 36 章 Model Context Protocol：把外部能力接入 LangChain Agent

## 导读

这一章对应 LangChain 官方文档中的 Model Context Protocol (MCP) 页面。前一章讲 Context Engineering，核心问题是“Agent 应该在什么时候看到什么上下文”。MCP 则进一步解决另一个工程问题：当工具、资源、提示词和外部系统不想直接写死在 Agent 代码里时，怎样用一个标准协议把它们暴露给 Agent 使用。

Model Context Protocol 可以理解为 Agent 与外部能力之间的一层协议边界。MCP server 负责暴露工具、资源和 prompt；LangChain 通过 `langchain-mcp-adapters` 把这些能力转换成 LangChain agent 可以直接使用的 Tools、Messages 和 Blobs。这样，Agent 代码不必关心某个能力来自本地 Python 函数、远程 HTTP 服务，还是另一个独立进程。

本章不把 MCP 讲成一个孤立概念，而是把它放回 LangChain Agent 的运行路径中：如何连接 server，如何选择 transport，如何处理 session，如何加载 tools/resources/prompts，以及如何用 interceptors 把 LangGraph runtime context、store 和 state 注入 MCP 工具执行过程。

## 36.1 本章要解决的问题

在没有 MCP 的 Agent 系统里，工具通常直接作为 Python 函数注册给 agent。这种方式简单，但当系统变大后会遇到几个明显问题。

首先，工具实现与 Agent 编排耦合在同一个代码边界里。一个数据库查询工具、一个浏览器自动化工具、一个内部 CRM API 工具，可能需要不同依赖、鉴权方式、部署权限和运行环境。如果全部塞进 Agent 进程，Agent 进程就会逐渐变成一个“什么都知道、什么都能做”的巨大服务。

其次，工具复用困难。同一个文件系统工具或业务查询工具，可能希望被 Claude Desktop、VSCode、内部 Agent 平台和 LangChain agent 同时使用。如果每个客户端都用自己的工具注册格式，就会产生重复适配。

再次，工具上下文并不总是固定的。一次调用可能需要当前用户 ID、API token、权限、偏好设置、当前会话状态，甚至需要在工具执行中向用户追问信息。单纯把工具定义为静态函数签名，并不能完整表达这些运行时需求。

MCP 在这里提供的是一种标准化连接方式。LangChain 的 MCP 支持重点不是重新发明工具系统，而是把 MCP server 暴露的能力转换成 LangChain 已有的 Agent 运行模型，让 Agent 可以像使用普通 LangChain tools 一样使用 MCP tools。

## 36.2 MCP 在 LangChain 中的位置

LangChain 文档给出的核心路径是：安装 `langchain-mcp-adapters`，创建 `MultiServerMCPClient`，从一个或多个 MCP servers 加载 tools，然后交给 `create_agent`。

可以把这条路径拆成四层：

| 层次 | 责任 | 典型对象 |
| --- | --- | --- |
| MCP server | 暴露工具、资源、prompt、日志、进度、elicitation 等协议能力 | FastMCP server、远程 HTTP MCP server、本地 stdio server |
| MCP client | 连接一个或多个 server，并管理 transport/session | `MultiServerMCPClient` |
| Adapter | 把 MCP 协议对象转换成 LangChain 对象 | `load_mcp_tools`、`load_mcp_resources`、`load_mcp_prompt` |
| LangChain agent | 把转换后的能力纳入 Agent loop | `create_agent` |

这意味着 MCP 不是替代 LangChain Agent，而是扩展 Agent 可用能力的边界。Agent 仍然负责模型调用、消息历史、工具选择和执行循环；MCP server 则负责把外部能力用协议化方式暴露出来。

一个最小的工程理解是：

```python
client = MultiServerMCPClient({
    "weather": {
        "transport": "http",
        "url": "http://localhost:8000/mcp",
    }
})

tools = await client.get_tools()
agent = create_agent("claude-sonnet-4-6", tools)
```

这段代码背后的关键不是语法，而是职责分离：`weather` server 可以独立开发和部署；LangChain agent 只需要知道“这里有一组可调用 tools”。

## 36.3 MultiServerMCPClient：一个 Agent 连接多个能力边界

`MultiServerMCPClient` 的价值在于同时连接多个 MCP servers。官方示例里，一个 agent 可以同时连接本地 `math` server 和远程 `weather` server。前者通过 `stdio` 启动本地子进程，后者通过 HTTP 访问远程服务。

这对 Agent 系统很重要。真实生产环境里的工具很少来自同一个地方：

| Server 类型 | 适合放什么能力 | 常见理由 |
| --- | --- | --- |
| 本地 stdio server | 文件操作、开发工具、需要本机环境的脚本 | 启动简单，适合本地开发和桌面集成 |
| 远程 HTTP server | 企业 API、云端检索、共享业务服务 | 便于集中部署、鉴权、审计和复用 |
| 多个独立 server | 按领域拆分的工具集 | 减少单一工具服务膨胀，便于权限隔离 |

默认情况下，`MultiServerMCPClient` 是 stateless 的：每次工具调用都会创建新的 MCP `ClientSession`，执行工具，然后清理会话。这个默认值适合大多数无状态工具，比如一次性查询天气、执行数学计算、调用普通 REST API。

但这也带来一个隐含限制：如果某个 MCP server 依赖跨调用的 session 状态，默认模式可能不符合预期。此时应该显式创建持久 session，这会在后文展开。

## 36.4 Transport：HTTP 与 stdio 的选择

MCP 支持不同 transport。LangChain 文档重点介绍 HTTP 和 stdio。选择 transport 时，不应该只看“哪个示例更短”，而要看能力部署在哪里、是否需要鉴权、是否需要持久连接、是否要被多个客户端复用。

### 36.4.1 HTTP：适合远程服务与共享能力

HTTP transport，也常被称为 streamable HTTP，适合远程 MCP server。它的典型配置是：

```python
client = MultiServerMCPClient({
    "weather": {
        "transport": "http",
        "url": "http://localhost:8000/mcp",
    }
})
```

HTTP 的优势是工程边界清楚：server 可以独立部署，多个客户端可以连接，企业可以在 HTTP 层做 TLS、网关、鉴权、限流、日志和审计。

当连接 HTTP MCP server 时，可以在配置中传入 headers，例如 `Authorization` 或自定义追踪头。对于更复杂的认证，`langchain-mcp-adapters` 底层使用官方 MCP SDK，因此也可以提供自定义 `httpx.Auth` 实现。

在工程上，HTTP 更适合这些场景：

- 工具需要访问企业内部服务或云端资源。
- 工具需要统一鉴权、审计和限流。
- 工具希望被多个 Agent 或客户端共享。
- 工具服务有自己的发布节奏，不希望与 Agent 代码一起部署。

### 36.4.2 stdio：适合本地工具与简单集成

`stdio` transport 会由 client 启动 MCP server 子进程，并通过标准输入输出通信。典型配置是：

```python
client = MultiServerMCPClient({
    "math": {
        "transport": "stdio",
        "command": "python",
        "args": ["/path/to/math_server.py"],
    }
})
```

它适合本地工具、开发环境工具、桌面客户端工具，或者不值得单独部署成 HTTP 服务的小型 server。

需要注意的是，stdio 连接本身天然带有进程生命周期：子进程会在 client 连接生命周期内存在。但在没有显式 session 管理的情况下，`MultiServerMCPClient` 仍然会按每次工具调用创建新 session 的默认方式工作。因此，不能简单地认为“用了 stdio 就自动获得跨调用状态”。如果工具需要跨调用上下文，仍然要关注 session 管理。

## 36.5 Stateful Session：什么时候需要持久会话

默认 stateless 模式的好处是简单、隔离、容易清理。每次工具调用独立执行，不容易把上一次调用的临时状态泄漏到下一次调用。

但有些 MCP server 天然是 stateful 的。例如：

- server 维护一个长连接上下文；
- 工具调用之间共享临时缓存；
- 第一次调用完成登录或初始化，后续调用复用会话；
- 资源、prompt 和 tools 需要在同一个 `ClientSession` 中协调加载。

这种情况下，可以使用 `client.session("server_name")` 显式创建持久 `ClientSession`，再把这个 session 传给 `load_mcp_tools`、`load_mcp_resources` 或 `load_mcp_prompt`。

```python
async with client.session("server_name") as session:
    tools = await load_mcp_tools(session)
    agent = create_agent("google_genai:gemini-3.5-flash", tools)
```

这里的关键判断是：状态到底应该放在哪里。如果状态属于一次 Agent 对话，通常应该放在 LangGraph state 或 short-term memory 中；如果状态属于用户长期偏好，应该放在 store 中；如果状态是 MCP server 协议连接本身必须维护的上下文，才更适合放进持久 MCP session。

## 36.6 Core Features：Tools、Resources 与 Prompts

MCP server 可以暴露三类核心能力：tools、resources 和 prompts。LangChain adapter 会分别把它们转换成 LangChain 中更熟悉的对象。

| MCP 能力 | LangChain 中的表现 | 适合承载什么 |
| --- | --- | --- |
| Tools | LangChain tools | 可执行动作，例如查数据库、调用 API、操作外部系统 |
| Resources | `Blob` 对象 | 可读取数据，例如文件、记录、API 响应、二进制内容 |
| Prompts | LangChain messages | 可复用 prompt 模板或对话片段 |

### 36.6.1 Tools：让 Agent 调用外部动作

MCP tools 是最常见的集成对象。通过 `client.get_tools()` 可以从 MCP servers 加载工具，再传给 `create_agent`。

工具执行失败时，LangChain adapter 的默认行为很值得注意：MCP 工具返回的执行错误默认会作为 `status="error"` 的 tool message 返回给模型，而不是直接抛异常。这样模型可以读取错误信息并尝试修正参数或换一种方式调用。

但这只适用于 MCP tool execution error，也就是 MCP 的 `CallToolResult(isError=True)` 一类错误。transport 失败、session 失败、内容转换失败仍然会抛异常。如果希望工具执行错误也抛异常，可以设置 `handle_tool_errors=False`。

这个区别在生产系统里很关键：

| 错误类型 | 默认表现 | 工程含义 |
| --- | --- | --- |
| 工具业务错误 | 返回给模型作为错误 tool message | 模型有机会自我修正 |
| transport 失败 | 抛异常 | 通信层不可用，通常需要重试或降级 |
| session 失败 | 抛异常 | 连接生命周期异常 |
| 内容转换失败 | 抛异常 | 协议内容无法映射到 LangChain 表示 |

### 36.6.2 Structured Content：机器可读结果不要只塞进文本

MCP tools 可以返回 `structuredContent`，也就是结构化数据。LangChain adapter 会把它包装进 `MCPToolArtifact`，并放在 `ToolMessage` 的 `artifact` 字段里。

这解决了一个常见问题：同一个工具结果既要给模型看，又要给程序继续处理。如果所有内容都混在自然语言里，后续代码就不得不解析文本；如果结构化内容放在 artifact 中，应用层可以直接读取机器可解析的数据。

例如，一个订单查询工具可以给模型返回“订单已支付，预计明天发货”的文本，同时在 artifact 中保留：

```json
{
  "order_id": "ord_123",
  "status": "paid",
  "eta_days": 1
}
```

如果希望结构化内容也进入对话历史，让模型可以直接看到，可以用 interceptor 把 structured content 追加到 tool result 的文本内容中。这样做要谨慎，因为它会增加上下文长度，也可能把不该暴露给模型的内部字段放进消息历史。

### 36.6.3 Multimodal Content：统一处理文本、图片与多模态结果

MCP tools 也可以返回多模态内容，例如文本加图片。LangChain adapter 会把多部分内容转换成 LangChain 标准 content blocks，应用可以通过 `ToolMessage.content_blocks` 用 provider-agnostic 的方式处理。

这对浏览器自动化、截图分析、图像生成、文档预览等工具特别重要。Agent 不应该依赖某个模型供应商特定的图片格式，而应该尽可能使用标准化 content block 表示。

### 36.6.4 Resources：把可读数据作为资源暴露

MCP resources 用来暴露可读取的数据，例如文件、数据库记录或 API 响应。LangChain 会把 MCP resources 转换为 `Blob` 对象，统一处理文本和二进制内容。

通过 `client.get_resources("server_name")` 可以加载某个 server 的全部资源，也可以按 URI 加载指定资源。

Resources 与 Tools 的区别在于：Tools 代表动作，Resources 代表可读取对象。查询数据库可以设计成 tool，也可以把某些记录以 resource 暴露。工程上常见的判断是：

- 如果需要参数、权限判断、业务逻辑或副作用，用 Tool。
- 如果主要是读取一个稳定对象，用 Resource。
- 如果资源读取本身需要复杂检索和过滤，可以先用 Tool 找到 URI，再用 Resource 读取内容。

### 36.6.5 Prompts：把可复用提示词交给 server 管理

MCP prompts 允许 server 暴露可复用 prompt 模板。LangChain adapter 会把这些 prompt 转换成 messages，使它们可以进入 chat-based workflow。

这适合把团队共享的 prompt 模板从 Agent 代码中移出。例如 `summarize`、`code_review`、`security_review` 这类 prompt，可能需要在多个 Agent 或客户端之间复用，并且希望由一个中心 server 管理版本。

## 36.7 Tool Interceptors：MCP 与 LangGraph Runtime 的桥梁

MCP server 通常是独立进程或远程服务，它本身无法直接访问 LangGraph runtime 里的 context、store 或 agent state。Interceptors 的作用，就是在 MCP tool 执行路径上提供一个中间层，让 LangChain agent 的运行时信息可以参与工具调用。

这也是整页文档最重要的工程部分。因为它把上一章的 Context Engineering 与本章的 MCP 集成连接起来。

Interceptor 可以做几类事情：

| 能力 | 例子 |
| --- | --- |
| 修改请求 | 给工具参数注入 `user_id`，动态添加 headers |
| 读取 runtime context | 读取 API key、权限、当前用户信息 |
| 读取 store | 根据用户偏好修改搜索语言或结果数量 |
| 读取 state | 根据当前认证状态阻止敏感工具 |
| 短路执行 | 不调用 MCP server，直接返回错误或 fallback |
| 修改响应 | 追加 structured content，统一格式化结果 |
| 控制流程 | 返回 `Command` 更新 state 或跳转节点 |

一个典型场景是用户上下文注入。Agent 调用 `search_orders` 工具时，模型不应该自己编造或显式传入用户 ID。更好的方式是：用户 ID 通过 `context_schema` 在 invocation 时进入 runtime，interceptor 再把它注入 MCP tool 参数。

这条路径的好处是安全边界更清楚：模型负责表达意图，runtime 负责提供可信上下文，interceptor 负责把可信上下文转成工具参数。

## 36.8 Interceptor 的洋葱模型

自定义 interceptor 是一个 async function，接收 `request` 和 `handler`。它可以在调用 `handler(request)` 之前修改请求，也可以在调用之后修改响应，还可以完全跳过 handler。

多个 interceptors 会按“洋葱模型”组合：列表中的第一个 interceptor 是最外层，最后一个 interceptor 更靠近实际工具执行。

执行顺序可以理解为：

```text
outer before
  inner before
    MCP tool execution
  inner after
outer after
```

这个模型适合处理横切逻辑，例如日志、鉴权、限流、重试、header 注入、参数标准化和错误降级。

在修改 request 时，文档推荐使用 `request.override()` 创建新的 request，而不是原地修改原对象。这是一个重要的工程信号：工具调用链应该尽量保持不可变风格，避免多个 interceptors 之间出现难以追踪的副作用。

## 36.9 错误处理、重试与降级

Interceptor 也可以用于错误处理。需要注意的是，MCP 工具业务错误默认不会抛异常，而是以错误 tool message 返回给模型。因此，用 `try/except` 包裹 handler 时，默认只能捕获 transport、runtime 或其他真正抛出的异常。

如果希望业务错误也进入异常路径，需要把 `handle_tool_errors=False` 配置到 `MultiServerMCPClient` 或 `load_mcp_tools`。

在生产环境里，可以把错误处理分成三层：

| 层次 | 处理方式 | 目标 |
| --- | --- | --- |
| 模型可修正的工具错误 | 返回给模型 | 让模型调整参数或解释失败 |
| 临时通信故障 | interceptor retry | 消除短暂网络或服务抖动 |
| 长期不可用 | fallback response 或降级工具 | 保持用户体验可控 |

重试逻辑通常适合 transport 失败、超时或可恢复服务错误，不适合所有工具一概重试。对于有副作用的工具，例如下单、扣款、发邮件，要先确认幂等性，否则重试可能造成重复操作。

## 36.10 Command：从工具调用反向影响 Agent 流程

Interceptors 不只能改参数和响应，还可以返回 LangGraph 的 `Command`。这意味着一次 MCP tool 调用完成后，可以更新 agent state，甚至控制图执行流。

例如，当 `submit_order` 工具调用完成后，interceptor 可以把 `task_status` 更新为 `completed`，并把执行流跳转到 `summary_agent`。如果某个工具表示任务已经完成，也可以返回 `goto="__end__"` 结束执行。

这类能力很强，但也需要克制使用。它把 MCP tool 执行结果与 LangGraph 控制流绑定起来，适合明确的状态转换，例如：

- 任务完成后进入总结节点；
- 用户取消后结束执行；
- 工具返回需要人工审核后跳转到 human-in-the-loop 节点；
- 某类安全检查失败后进入拒绝或解释流程。

不适合把大量业务分支都藏进 interceptor。否则图结构表面上很简单，真实控制流却分散在工具拦截逻辑里，后续调试会变困难。

## 36.11 Progress、Logging 与 Elicitation

MCP 不只是请求-响应式工具调用，它还支持一些运行时交互能力。

### 36.11.1 Progress notifications

长时间运行的 MCP tool 可以发送 progress updates。LangChain 可以通过 `Callbacks(on_progress=...)` 订阅这些进度通知。回调上下文会包含 server name，也可能包含正在执行的 tool name。

这适合文件处理、爬取、导出、批量查询、长时间计算等场景。对前端应用来说，progress 不是可有可无的装饰，而是让用户知道工具仍在工作的关键反馈。

### 36.11.2 Logging

MCP server 可以发送 logging notifications。LangChain 通过 callbacks 接收这些日志消息。工程上，这可以补充 LangSmith tracing 或应用日志，让 MCP server 内部发生了什么更容易观察。

日志要注意敏感信息边界。MCP server 可能处理 API token、用户数据或内部路径，发送日志时要避免把敏感内容暴露给前端或模型。

### 36.11.3 Elicitation

Elicitation 允许 MCP server 在工具执行过程中向用户请求额外输入。换句话说，工具不必要求所有参数一开始就完整提供；如果执行到某一步发现需要更多信息，可以通过协议向 client 发起请求。

服务端可以用类似 `ctx.elicit()` 的方式声明需要哪些输入；客户端则通过 `Callbacks(on_elicitation=...)` 处理请求，并返回三种 action 之一：

| Action | 含义 |
| --- | --- |
| `accept` | 用户提供了有效输入，内容放在 `content` 中 |
| `decline` | 用户选择不提供该信息 |
| `cancel` | 用户取消整个操作 |

Elicitation 与 human-in-the-loop 有重叠，但粒度不同。Human-in-the-loop 往往是 Agent 工作流层面的暂停、审批或人工决策；elicitation 更像工具执行过程中的参数补全或交互式询问。

## 36.12 如何设计一个 MCP Server

LangChain 文档推荐用 FastMCP 创建自定义 MCP server。一个 server 可以暴露多个 tool，例如 `add` 和 `multiply`。对于入门示例，这足够说明协议路径；但生产设计更需要关注边界。

设计 MCP server 时，可以从以下问题开始：

1. 这个 server 暴露的是哪个领域的能力？
2. 它是否需要访问敏感数据或执行有副作用动作？
3. 它应该通过 HTTP 部署给多个客户端，还是通过 stdio 只服务本地 Agent？
4. 它是否需要跨调用 session？
5. 它返回给模型的文本结果，与返回给程序的 structured content 是否应该分开？
6. 它是否需要 progress、logging 或 elicitation？
7. 它的鉴权应该放在 HTTP 层、MCP server 内部，还是 LangChain interceptor 中？

一个好的 MCP server 不应该只是“把所有函数都注册出去”。它应该像一个小型 API 服务：工具命名稳定，参数 schema 清楚，错误可读，权限边界明确，输出既适合模型理解，也适合程序继续处理。

## 36.13 与前面章节的关系

MCP 这一章与前面多个 LangChain 概念有关。

与 Tools 章节的关系是：MCP tools 最终会被转换成 LangChain tools。因此，工具描述、参数 schema、错误消息和副作用控制仍然遵循工具设计原则。

与 Runtime 章节的关系是：interceptors 可以访问 `ToolRuntime`，拿到 context、store、state 和 tool call ID。这让 MCP 工具虽然运行在外部 server 中，仍然可以被当前 Agent 运行上下文安全地约束。

与 Context Engineering 章节的关系是：MCP 扩展了“上下文来源”。上下文不只来自 messages、state 和 store，也可以来自外部 MCP resources、prompts 和 tools。但是否把这些内容放进模型上下文，仍然要由 Agent 设计来决定。

与 Guardrails 章节的关系是：MCP 工具可能执行真实外部动作，因此更需要鉴权、限流、敏感工具拦截、错误处理和人工确认。Interceptor 是实现这些控制点的自然位置之一。

## 36.14 实现检查表

把 MCP 接入 LangChain agent 时，可以按下面的顺序检查。

| 检查项 | 推荐判断 |
| --- | --- |
| 是否真的需要 MCP | 如果工具只在当前 Agent 内部使用，普通 LangChain tool 可能更简单 |
| server 边界是否清楚 | 按领域拆分，不要把无关工具塞进一个 server |
| transport 是否合适 | 本地工具优先 stdio，共享服务优先 HTTP |
| 鉴权在哪里做 | HTTP headers、`httpx.Auth`、server 内部权限、interceptor 各有职责 |
| session 是否需要持久 | 默认 stateless，只有明确需要跨调用状态时才使用 `client.session()` |
| 工具错误如何暴露 | 默认让模型看到业务错误；基础设施错误交给异常和重试 |
| structured content 是否保留 | 机器可读数据放 artifact，不要只写进自然语言 |
| 是否需要 interceptor | 用户上下文、权限、store、state、限流、重试都适合放在这里 |
| 是否有副作用工具 | 下单、删除、付款等动作要考虑幂等、审批和审计 |
| 是否可观测 | progress、logging、LangSmith tracing 和应用日志要配合使用 |

## 本章小结

MCP 为 LangChain Agent 提供了一种标准化接入外部能力的方式。通过 `langchain-mcp-adapters`，MCP server 暴露的 tools、resources 和 prompts 可以被转换成 LangChain agent 熟悉的对象，从而进入 Agent loop。

本章最重要的工程判断有三点。第一，MCP 是边界设计，不只是工具注册语法；它适合把可复用、可独立部署、需要权限隔离的能力移出 Agent 进程。第二，transport 与 session 决定了工具连接的生命周期：HTTP 适合共享服务，stdio 适合本地进程，默认 stateless，必要时才使用持久 `ClientSession`。第三，interceptors 是 MCP 与 LangGraph runtime 的连接点，可以把 context、store、state、tool call ID、权限和重试逻辑纳入工具执行路径。

读完这一章后，读者应该能判断：什么时候用普通 LangChain tool，什么时候把能力做成 MCP server；如何把多个 MCP servers 接入同一个 agent；以及如何用 interceptors 让外部工具既可复用，又不脱离当前 Agent 的上下文和控制边界。

## 参考资料

- LangChain Docs: Model Context Protocol (MCP)  
  https://docs.langchain.com/oss/python/langchain/mcp
- Model Context Protocol Documentation  
  https://modelcontextprotocol.io/
- langchain-mcp-adapters  
  https://github.com/langchain-ai/langchain-mcp-adapters
- FastMCP  
  https://gofastmcp.com/
