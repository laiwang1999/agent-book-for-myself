# 第 26 章 Sandbox：为 Coding Agent 构建 IDE-like 前端

## 导读

这一章对应 Deep Agents 官方文档中的 Frontend Sandbox 页面。前几章讨论了 Deep Agent 前端中的 subagent cards 和 todo list，它们分别解决“谁在工作”和“计划进度到哪里”的问题。本章进入更复杂也更接近真实产品的一类界面：sandbox-backed coding agent。

当 Agent 能够读写文件、修改代码、执行命令时，普通聊天窗口已经不够用了。用户不只想看 Agent 说了什么，还需要看到它改了哪些文件、当前目录结构是什么、diff 是否合理、命令执行是否影响了多个文件。换句话说，coding agent 的前端应该更接近 IDE：左侧文件树，中间代码或 diff，右侧聊天和工具调用上下文。

官方页面给出的核心模式是：Deep Agent 连接 sandbox backend 获得文件系统工具；自定义 FastAPI server 提供前端可调用的文件浏览 API；前端通过 `useStream` 与 Agent 对话，同时通过 `/sandbox/{thread_id}/...` 读取同一个 sandbox 中的文件。关键在于 thread-scoped sandbox：同一个 LangGraph thread、Agent backend、API server 和前端必须解析到同一个 sandbox。

## 26.1 本章要解决的问题

Sandbox UI 要解决的是 coding agent 的可见性和可审查性问题。对于一个会修改代码的 Agent，用户至少需要知道：

- Agent 当前连接的是哪个 sandbox；
- sandbox 生命周期如何与 thread 绑定；
- Agent backend 和前端文件 API 是否访问同一个环境；
- 文件树如何展示；
- 用户点击文件时如何读取内容；
- Agent 写入或编辑文件后，前端如何实时刷新；
- shell `execute` 可能影响多个文件时，前端如何处理；
- 如何检测 changed files；
- 如何默认展示 diff，而不是只展示最终文件内容；
- 生产环境中如何处理隔离、密钥、限流和隐私。

这些问题不是单个 React 组件能解决的。它们要求后端、运行环境、API、前端状态管理和安全边界共同设计。

## 26.2 整体架构

官方文档把这个方案拆成三部分：

| 部分 | 职责 | 关键接口 |
| --- | --- | --- |
| Deep agent with sandbox backend | 让 Agent 获得 `read_file`、`write_file`、`edit_file`、`execute` 等文件系统工具 | `create_deep_agent(..., backend=...)` |
| Custom API server | 给前端提供文件树和文件内容读取能力 | FastAPI + `http.app` |
| Three-panel frontend | 文件树、代码或 diff 视图、聊天面板 | `useStream` + sandbox API |

可以把它理解为一条双通道架构：

```mermaid
flowchart LR
    UI["IDE Frontend"] -->|useStream| Agent["Deep Agent"]
    UI -->|/sandbox/:threadId/tree<br/>/sandbox/:threadId/file| API["Custom API Server"]
    Agent -->|read/write/edit/execute| Sandbox["Sandbox"]
    API -->|list/read files| Sandbox
```

这里最容易出错的是：Agent 和 API server 分别连接了不同 sandbox。只要发生这种情况，用户就会在前端看到一套文件，而 Agent 实际修改的是另一套文件。因此，本章反复强调同一个原则：sandbox ID 必须通过 thread metadata 作为单一事实来源来解析。

## 26.3 Sandbox lifecycle：先决定环境如何存活

在写前端之前，必须先决定 sandbox 的生命周期。官方页面默认使用 thread-scoped sandboxes，也就是一个 LangGraph thread 对应一个 sandbox。

这种设计有几个好处：

- 每个对话拥有隔离的文件系统；
- 页面刷新后，只要 thread ID 保持不变，就能重新连接同一个 sandbox；
- Agent backend 和 API server 都可以通过 thread ID 找到 sandbox ID；
- 用户点击“new thread”时，可以自然创建新的环境；
- 生产环境中更容易做审计、清理和 TTL 管理。

基本流程如下：

```mermaid
sequenceDiagram
    participant FE as Frontend
    participant LG as LangGraph API
    participant HTTP as API Server
    participant SB as Sandbox

    FE->>LG: create thread
    LG-->>FE: threadId
    FE->>HTTP: GET /sandbox/:threadId/tree
    HTTP->>LG: read thread metadata
    alt no sandbox_id
        HTTP->>SB: create sandbox
        HTTP->>LG: save sandbox_id to thread metadata
    else existing sandbox_id
        HTTP->>SB: connect sandbox
    end
    FE->>LG: stream run with same threadId
    LG->>SB: agent resolves same sandbox
```

对于 multi-tenant 应用，sandbox 还需要按 user、organization 或 assistant 做隔离。对于一次性 demo，也可以用浏览器生成的 session ID，但它通常无法跨浏览器会话稳定恢复。

## 26.4 连接 Agent backend 与 API server

Deep Agent 连接 sandbox backend 后，会自动获得文件系统相关工具。因此，Agent 侧的重点不是手动注册 `read_file`、`write_file` 等工具，而是确保 backend 函数能从当前 thread 解析到正确 sandbox。

一个简化结构如下：

```python
from deepagents import create_deep_agent
from deepagents.backends.langsmith import LangSmithSandbox
from langgraph.config import get_config


def get_or_create_sandbox_for_thread(thread_id: str) -> LangSmithSandbox:
    if not thread_id:
        raise ValueError("thread_id is required")
    raise NotImplementedError("Look up or create sandbox from thread metadata.")


def get_thread_id_from_config() -> str:
    configurable = get_config().get("configurable", {})
    thread_id = configurable.get("thread_id")
    if not thread_id:
        raise ValueError("No thread_id, agent must run on a thread")
    return thread_id


def agent():
    return create_deep_agent(
        model="openai:gpt-5.5",
        backend=lambda _runtime: get_or_create_sandbox_for_thread(
            get_thread_id_from_config()
        ),
    )
```

这里的 `get_or_create_sandbox_for_thread` 是整个系统的关键函数。Agent backend 会调用它，API server 也会调用它。它应该从 LangGraph thread metadata 中读取 `sandbox_id`；如果不存在，就创建 sandbox，并把 `sandbox_id` 写回 thread metadata。

不要依赖进程内缓存来保存 sandbox 映射。生产环境中 API server、Agent worker 和部署实例可能不是同一个进程，缓存会导致路由不一致。thread metadata 更适合作为持久、共享的解析来源。

## 26.5 Seed project files：先给 Agent 一个真实工作区

Coding agent 需要一个可操作的项目，而不是空目录。官方文档建议在 Agent 运行前通过 `uploadFiles` 或 `upload_files` 上传 starter files，也可以用 sandbox snapshot 或 template 初始化环境。

常见 seed 内容包括：

- `package.json`、`pyproject.toml`、`requirements.txt` 等依赖描述；
- 初始源码；
- 测试文件；
- README 或任务说明；
- 与任务相关的 memory 或 skills；
- demo 所需的 fixtures。

如果上传了 `package.json`，官方建议在第一次 Agent turn 前执行类似 `sandbox.execute("cd /app && npm install")` 的命令，保证依赖已经准备好。否则 Agent 第一次运行测试或构建时，很容易把时间浪费在安装依赖上，也会让前端误以为 Agent 的主要工作是改代码。

## 26.6 添加文件浏览 API

Agent 能读写文件，并不意味着前端也能直接浏览 sandbox 文件系统。前端需要自己的 API，用来读取文件树和文件内容。官方建议添加 FastAPI server，并通过 `langgraph.json` 的 `http.app` 暴露自定义路由。

两个核心端点通常足够支撑基础 IDE UI：

| Endpoint | 用途 |
| --- | --- |
| `GET /sandbox/{thread_id}/tree?filePath=/app` | 列出目录树 |
| `GET /sandbox/{thread_id}/file?filePath=...` | 读取单个文件内容 |

简化版 FastAPI server 如下：

```python
from fastapi import FastAPI, Query, Path
from utils import get_or_create_sandbox_for_thread

app = FastAPI()


@app.get("/sandbox/{thread_id}/tree")
async def list_tree(
    thread_id: str = Path(...),
    filePath: str = Query("/app"),
):
    sandbox = await get_or_create_sandbox_for_thread(thread_id)
    result = await sandbox.aexecute(
        f"find {filePath} -printf '%y\\t%s\\t%p\\n' 2>/dev/null | sort"
    )
    entries = []
    for line in result.output.strip().split("\n"):
        if not line:
            continue
        type_char, size_str, full_path = line.split("\t")
        entries.append({
            "name": full_path.split("/")[-1],
            "type": "directory" if type_char == "d" else "file",
            "path": full_path,
            "size": int(size_str),
        })
    return {"path": filePath, "entries": entries, "sandboxId": sandbox.id}


@app.get("/sandbox/{thread_id}/file")
async def read_file(
    thread_id: str = Path(...),
    filePath: str = Query(...),
):
    sandbox = await get_or_create_sandbox_for_thread(thread_id)
    results = await sandbox.adownload_files([filePath])
    return {"path": filePath, "content": results[0].content.decode()}
```

这两个端点都把 `thread_id` 放进 URL path。这样前端请求文件时，不需要知道 sandbox ID；它只需要知道当前 thread ID。API server 会通过同一个解析函数找到正确 sandbox。

## 26.7 在 `langgraph.json` 中注册 API server

要让自定义 FastAPI routes 和 LangGraph API 在同一服务下可用，需要在 `langgraph.json` 中注册 `http.app`。

```json
{
  "graphs": {
    "deep_agent_ide": "./src/agents/my_agent.py:agent"
  },
  "env": ".env",
  "http": {
    "app": "./src/api/server.py:app"
  }
}
```

本地使用 `langgraph dev` 时，自定义路由会出现在同一个 host 下，例如 `http://localhost:2024/sandbox/{thread_id}/tree`。

需要注意的是，自定义 routes 的优先级可能高于默认 LangGraph routes。因此不要随意定义 `/threads`、`/runs` 等可能覆盖内置 API 的路径。将自定义接口放在 `/sandbox/...` 这样的命名空间下，是更稳妥的做法。

## 26.8 前端三栏布局

官方页面中的前端由三部分组成：

| Panel | 作用 |
| --- | --- |
| File tree sidebar | 展示 sandbox 中的目录和文件 |
| Code or diff viewer | 展示文件内容、变更 diff、修改摘要 |
| Chat panel | 展示用户与 Agent 对话，以及工具调用上下文 |

这个布局的重点是职责分离。聊天面板不应该承载完整文件内容；文件树不应该负责解释 Agent 为什么修改；diff viewer 不应该取代对话和任务上下文。三者协作，才能形成 IDE-like experience。

在生产部署中，`apiUrl` 应指向 LangSmith Deployment，并且每次 run 都要传入稳定的 `thread_id`。否则前端刷新、后端重启或用户重连时，可能无法回到同一个 sandbox。

## 26.9 Thread creation：让页面刷新后仍然回到同一个 sandbox

前端需要在页面加载时创建或恢复 LangGraph thread。官方示例使用 `sessionStorage` 保存 `threadId`。

```tsx
const THREAD_KEY = "sandbox-thread-id";

function IDEPreview() {
  const [threadId, setThreadId] = useState<string | null>(
    () => sessionStorage.getItem(THREAD_KEY),
  );

  const updateThreadId = useCallback((id: string | null) => {
    setThreadId(id);
    if (id) sessionStorage.setItem(THREAD_KEY, id);
    else sessionStorage.removeItem(THREAD_KEY);
  }, []);

  const stream = useStream<typeof myAgent>({
    apiUrl: AGENT_URL,
    assistantId: "deep_agent_ide",
    threadId,
    onThreadId: updateThreadId,
  });

  useEffect(() => {
    if (threadId) return;
    stream.client.threads.create().then((thread) => {
      updateThreadId(thread.thread_id);
    });
  }, [stream.client, threadId, updateThreadId]);

  const { tree, files } = useSandboxFiles(threadId);
}
```

当用户点击“new thread”时，可以清空保存的 ID，让下一次 mount 创建新的 thread 和新的 sandbox。

```tsx
function handleNewThread() {
  updateThreadId(null);
}
```

这不是简单的前端状态问题。`threadId` 决定了 Agent run、sandbox 文件 API、文件变更检测和页面恢复是否指向同一个会话。

## 26.10 文件状态管理

前端通常需要维护两份文件快照：

- original snapshot：Agent run 开始前的文件内容；
- current snapshot：Agent 执行过程中实时刷新的文件内容。

文件树和文件内容都通过 thread-scoped API 获取：

```ts
const AGENT_URL = "http://localhost:2024";

async function fetchTree(threadId: string): Promise<FileEntry[]> {
  const res = await fetch(
    `${AGENT_URL}/sandbox/${encodeURIComponent(threadId)}/tree?filePath=/app`,
  );
  const data = await res.json();
  return data.entries.filter((entry: FileEntry) => {
    return !entry.path.includes("node_modules");
  });
}

async function fetchFile(
  threadId: string,
  path: string,
): Promise<string | null> {
  const res = await fetch(
    `${AGENT_URL}/sandbox/${encodeURIComponent(threadId)}/file?filePath=${encodeURIComponent(path)}`,
  );
  const data = await res.json();
  return data.content ?? null;
}
```

过滤 `node_modules` 是一个务实细节。用户通常不需要浏览成千上万个依赖文件，展示它们只会拖慢 UI 并降低可读性。

## 26.11 实时文件同步

IDE-like UI 的关键不是“Agent 完成后刷新一次”，而是“Agent 工作时实时更新”。官方文档建议监听 `stream.messages` 中的 `ToolMessage`。当文件变更工具完成时，前端立即刷新相关文件。

文件变更工具可以先定义为：

```ts
const FILE_MUTATING_TOOLS = new Set([
  "write_file",
  "edit_file",
  "execute",
]);
```

然后在消息流中建立 tool call 映射，并处理对应的 tool result：

```tsx
const processedIds = useRef(new Set<string>());

useEffect(() => {
  const toolCallMap = new Map();

  for (const message of stream.messages) {
    if (!AIMessage.isInstance(message)) continue;
    for (const toolCall of message.tool_calls ?? []) {
      if (toolCall.id && FILE_MUTATING_TOOLS.has(toolCall.name)) {
        toolCallMap.set(toolCall.id, {
          name: toolCall.name,
          args: toolCall.args,
        });
      }
    }
  }

  for (const message of stream.messages) {
    if (!ToolMessage.isInstance(message)) continue;
    const id = message.id ?? message.tool_call_id;
    if (!id || processedIds.current.has(id)) continue;

    const call = toolCallMap.get(message.tool_call_id);
    if (!call) continue;
    processedIds.current.add(id);

    if (call.name === "write_file" || call.name === "edit_file") {
      refreshSingleFile(call.args.path ?? call.args.file_path);
    } else if (call.name === "execute") {
      refreshTreeAndFiles();
    }
  }
}, [stream.messages]);
```

这里区分 `write_file`、`edit_file` 与 `execute` 很重要。前两者通常能定位具体文件，可以刷新单个文件；`execute` 可能通过脚本、构建命令或 shell 重定向修改任意文件，因此应刷新整个树和相关文件快照。

`processedIds` 用于避免重复处理同一个 tool result。流式消息在前端多次 re-render 时可能被重复扫描，如果没有去重，文件刷新会被重复触发。

## 26.12 检测 changed files

前端需要告诉用户 Agent 修改了哪些文件。最直接的方式是比较 original snapshot 和 current snapshot。

```ts
function detectChanges(
  current: FileSnapshot,
  original: FileSnapshot,
): Set<string> {
  const changed = new Set<string>();

  for (const [path, content] of Object.entries(current)) {
    if (original[path] !== content) changed.add(path);
  }

  for (const path of Object.keys(original)) {
    if (!(path in current)) changed.add(path);
  }

  return changed;
}
```

这个函数同时覆盖了新增、修改和删除。检测到 changed files 后，当用户点击这些文件，前端应默认进入 diff view。因为用户真正关心的不是文件最终长什么样，而是 Agent 改了什么。

## 26.13 展示 diff 与变更摘要

官方页面建议根据不同前端框架选择合适的 diff library：

| Framework | Library | 组件思路 |
| --- | --- | --- |
| React | `@pierre/diffs` | `FileDiff` + `parseDiffFromFile` |
| Vue | `@git-diff-view/vue` | `DiffView` + `generateDiffFile` |
| Svelte | `@git-diff-view/svelte` | `DiffView` + `generateDiffFile` |
| Angular | `ngx-diff` | `ngx-unified-diff` |

React 示例可以简化为：

```tsx
import { FileDiff } from "@pierre/diffs/react";
import { parseDiffFromFile } from "@pierre/diffs";

function DiffPanel({ original, current, fileName }) {
  const diff = parseDiffFromFile(
    { name: fileName, contents: original },
    { name: fileName, contents: current },
  );

  return (
    <FileDiff
      fileDiff={diff}
      options={{
        theme: "github-dark",
        diffStyle: "unified",
        diffIndicators: "bars",
      }}
    />
  );
}
```

除了单文件 diff，还应该提供 changed files summary，类似轻量版 `git status`：列出所有变更文件，并展示增加和删除行数。这样用户可以先扫描 Agent 的影响范围，再决定逐个审查哪些文件。

## 26.14 使用场景

Sandbox UI 适合以下场景：

| 场景 | 为什么需要 sandbox UI |
| --- | --- |
| Coding agents | Agent 会创建、修改、运行代码，必须有文件和 diff 视图 |
| Code review workflows | 用户需要在接受修改前审查 diff |
| Tutorial or learning apps | 用户一边学习，一边看 Agent 如何逐步修改项目 |
| Prototyping tools | 用户用自然语言描述需求，实时观察 Agent 实现过程 |

这些场景的共同点是：最终答案不是唯一产物，文件系统中的变更才是核心产物。聊天只是交互入口，IDE-like UI 才是主要工作台。

## 26.15 前端最佳实践

第一，持久化 `threadId`。页面刷新后应连接回同一个 thread 和 sandbox，而不是创建全新环境。

第二，在每次相关 tool call 完成时同步文件，而不是等 run 完成。`write_file`、`edit_file` 和 `execute` 都应该触发刷新。

第三，changed files 默认展示 diff。用户点击被 Agent 修改的文件时，最关心的是改动本身。

第四，read-only 工具结果要简洁呈现。比如 `read_file` 可以在聊天里显示 `Read router.js L1-42`，不要把完整文件内容塞进 transcript。

第五，过滤 `node_modules`。依赖目录应该默认隐藏，必要时再提供显式开关。

## 26.16 Backend 与 sandbox 最佳实践

第一，生产应用应使用 thread-scoped sandboxes 或明确的 tenant-scoped sandboxes，不要让多个用户共享同一个文件系统。

第二，Agent backend 和 API server 必须共享 sandbox resolution。把 `sandbox_id` 放在线程 metadata 中，比进程内缓存更可靠。

第三，用真实项目 seed sandbox。空项目会让 Agent 缺少上下文，也让用户难以判断修改价值。

第四，不要把 secrets 直接放进 sandbox。应使用 sandbox auth proxy 等机制管理 API keys，而不是上传环境变量文件或明文密钥。

第五，上线前添加 guardrails。自主 coding agent 需要限流、错误处理、数据隐私和权限控制，否则 sandbox 只是隔离了运行环境，并没有完整控制产品风险。

## 26.17 常见失败模式

第一个失败模式是 Agent backend 和 API server 连接不同 sandbox。这会导致“前端看到的文件”和“Agent 修改的文件”不一致，是最严重的问题。

第二个失败模式是只在 run 结束后刷新文件。用户无法看到实时过程，IDE-like experience 会退化成“等结果页面”。

第三个失败模式是把完整工具输出全部塞进聊天。对于 coding agent，文件内容和 diff 应该在文件面板中展示，聊天只保留摘要和解释。

第四个失败模式是忽略 `execute` 的影响范围。shell 命令可能修改多个文件，不能只刷新某个显式路径。

第五个失败模式是没有 changed files summary。用户不知道 Agent 改动范围，就很难建立信任，也很难做审查。

## 26.18 与前面章节的关系

本章是第 17 章 Sandboxes 的前端落地。第 17 章主要解释 sandbox provider、安全模型和文件传输；本章解释如何把 sandbox 文件系统变成用户可操作、可审查的 UI。

它也延续第 23 章 Frontend Overview 的判断：Deep Agent 前端应该根据 Agent 的真实能力设计界面。对于 coding agent，真实能力是读写文件和执行命令，因此前端必须提供文件树、diff 和实时同步。

与第 25 章 Todo List 相比，todo list 展示计划进度，sandbox UI 展示产物变化。一个完整 coding agent 产品可以同时拥有 todo list、subagent cards、file tree、diff viewer 和 chat panel。

## 本章小结

Sandbox UI 的核心目标，是让 coding agent 的文件系统操作变得可见、可审查、可恢复。架构上，它由 sandbox-backed Deep Agent、自定义文件浏览 API 和三栏 IDE-like 前端组成。关键边界是 thread-scoped sandbox：同一个 thread 必须让 Agent backend 和 API server 解析到同一个 sandbox。

实现上，前端通过 `useStream` 处理 Agent 对话，通过 `/sandbox/{thread_id}/tree` 和 `/sandbox/{thread_id}/file` 读取文件，通过监听 `ToolMessage` 实时刷新变更，并通过 original/current snapshot 检测 changed files 和展示 diff。

读完本章后，读者应该理解：coding agent 的前端不是聊天 UI 加一点文件列表，而是一套围绕 sandbox、thread、文件同步和 diff 审查构建的工程界面。

## 参考资料

- https://docs.langchain.com/oss/python/deepagents/frontend/sandbox
- https://docs.langchain.com/oss/python/deepagents/frontend/overview
- https://docs.langchain.com/oss/python/deepagents/sandboxes
- https://docs.langchain.com/oss/python/deepagents/going-to-production
- https://docs.langchain.com/oss/python/langgraph/application-structure
- https://reference.langchain.com/javascript/langchain-react/index/useStream
