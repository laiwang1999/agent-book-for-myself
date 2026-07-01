# 第 25 章 Join & Rejoin Streams：让长任务在前端离开后继续运行

## 导读

这一章对应 LangChain 官方文档中的 Join & rejoin streams 页面。前一章讲 Message queues，解决的是 Agent 正在运行时如何继续接收后续输入。本章解决另一个长任务场景：如果用户刷新页面、切到后台、网络断开，或者从手机切到桌面，正在运行的 Agent 是否必须中断？

Join & rejoin 的答案是：不必。前端可以从 stream 断开，但服务端 Agent run 继续执行；用户回来时，只要用同一个 `threadId` 重新挂载 stream consumer，就可以重新接上正在运行的 stream，拿到离开期间生成的消息，并继续接收实时更新。

这个能力需要 LangGraph Agent Server。也就是说，需要本地用 `langgraph dev` 运行 Agent，或将 Agent 部署到 LangSmith。

## 25.1 本章要解决的问题

传统 streaming API 通常把客户端连接和服务端执行绑在一起。客户端断开，stream 就丢了；有些系统甚至会取消服务端任务。这对短回复影响不大，但对 Agent 长任务非常不友好。

长任务场景包括：

| 场景 | 问题 |
| --- | --- |
| 移动网络切换 | 用户从 Wi-Fi 切到蜂窝网络，连接短暂断开 |
| 页面导航 | 用户离开聊天页，稍后返回 |
| 手机后台 | 移动系统挂起浏览器或 WebView |
| 长时间研究任务 | Agent 运行数分钟，用户不想一直保持页面打开 |
| 多设备接力 | 用户在手机发起任务，之后在桌面继续查看 |

Join & rejoin 的目标是打破“前端连接”和“后端 run 生命周期”的强耦合。用户离开时，前端只停止接收 stream；服务端继续工作。用户回来时，前端再接上同一个 thread。

## 25.2 核心概念：threadId、onThreadId、disconnect、remount

官方页面把 Join & rejoin 拆成四个核心机制：

| 机制 | 作用 |
| --- | --- |
| `threadId` | 把 stream 绑定到要观察的 LangGraph thread |
| `onThreadId` | 新 thread 创建后保存 ID，方便后续重新连接 |
| `stream.disconnect()` | 客户端离开 stream，但服务端 run 继续 |
| 使用同一 `threadId` remount | 重新附着到该 thread 的当前状态和 in-flight run |

这四件事共同构成重连闭环：

```mermaid
sequenceDiagram
    participant UI as Frontend
    participant Store as Persistent Storage
    participant Server as Agent Server
    participant Agent as Agent Run

    UI->>Server: submit message
    Server-->>UI: onThreadId(threadId)
    UI->>Store: persist threadId
    Agent-->>UI: stream tokens/events
    UI->>Server: stream.disconnect()
    Note over Agent: Agent continues server-side
    UI->>Store: load threadId
    UI->>Server: remount useStream(threadId)
    Server-->>UI: missed messages + live stream
```

这个模型里，`threadId` 是重新连接的锚点。没有它，前端不知道应该接回哪个 thread，也就无法 rejoin。

## 25.3 最重要的边界：disconnect 不是 stop

官方页面特别强调：Join/rejoin 使用 `stream.disconnect()`，不是 `stream.stop()`。

这两者的差异非常关键：

| 方法 | 客户端连接 | 服务端 run |
| --- | --- | --- |
| `stream.disconnect()` | 断开 | 继续运行 |
| `stream.stop()` | 断开 | 默认取消 active run |
| `stream.stop({ cancel: false })` | 断开 | 继续运行，与 `disconnect()` 等价 |

因此，页面导航、App 进入后台、网络切换这类“用户暂时离开”场景，应使用 `disconnect()`。用户明确点击 Stop、Cancel、停止生成时，才应该使用 `stop()` 或底层 `client.runs.cancel`。

如果把这两个方法混用，后果会很明显：用户只是切走页面，Agent 却被取消；用户回来后，不是看到继续运行的结果，而是看到任务已经终止。

## 25.4 设置 useStream：持久保存 threadId

官方 React 示例的关键是同时保存 `threadId` 到组件状态和 `sessionStorage`：

```tsx
import { useStream } from "@langchain/react";
import { useCallback, useState } from "react";

function Chat() {
  const [connected, setConnected] = useState(true);
  const [mountKey, setMountKey] = useState(0);
  const [threadId, setThreadId] = useState<string | null>(
    () => sessionStorage.getItem("activeThreadId"),
  );

  const stream = useStream<typeof myAgent>({
    apiUrl: "http://localhost:2024",
    assistantId: "join_rejoin",
    threadId,
    onThreadId(id) {
      setThreadId(id);
      if (id) sessionStorage.setItem("activeThreadId", id);
    },
  });

  const disconnect = useCallback(() => {
    void stream.disconnect();
    setConnected(false);
  }, [stream]);

  const rejoin = useCallback(() => {
    setMountKey((key) => key + 1);
    setConnected(true);
  }, []);

  return (
    <div key={mountKey}>
      <ConnectionStatus connected={connected} />
      <MessageList messages={stream.messages} />
      <ChatControls
        stream={stream}
        threadId={threadId}
        connected={connected}
        onDisconnect={disconnect}
        onRejoin={rejoin}
      />
    </div>
  );
}
```

这里有三层状态：

| 状态 | 作用 |
| --- | --- |
| `threadId` | 指向当前 Agent thread |
| `connected` | UI 自己维护的连接展示状态 |
| `mountKey` | React 中强制 remount stream consumer |

`onThreadId` 负责在新 thread 创建后把 ID 保存下来。`sessionStorage` 只是示例；真实产品可以使用 URL 参数、localStorage、IndexedDB、后端用户会话或路由状态。

## 25.5 提交消息：普通 submit 就够了

提交消息时不需要特殊 API。只要 stream 绑定了 thread ID，后续 remount 就能接回同一个 conversation。

```ts
stream.submit({
  messages: [{ type: "human", content: text }],
});
```

这里的关键不是 submit 语法，而是 thread binding。第一次提交可能会创建新 thread，`onThreadId` 会拿到新 ID；之后前端重新加载时，把保存的 `threadId` 传回 `useStream`，就能连接到同一个 thread。

如果应用中用户可以打开多个会话，就不能只保存一个 `activeThreadId`。应把 threadId 与会话列表、路由或项目 ID 绑定，否则用户可能 rejoin 到错误的会话。

## 25.6 断开 stream：保留快照，服务端继续

调用：

```ts
await stream.disconnect();
```

等价于：

```ts
await stream.stop({ cancel: false });
```

调用后会发生几件事：

| 状态 | 变化 |
| --- | --- |
| `stream.isLoading` | 变为 `false` |
| 应用自己的 `connected` flag | 应设置为 `false` |
| message list | 保留断开前收到的消息 |
| 服务端 run | 继续处理 |
| 新消息 | 断开期间不会推送到当前客户端 |

这意味着断开后的 UI 不是“任务结束”，而是“当前页面正在看一个 snapshot”。因此界面上应该明确显示 disconnected 状态，例如“已断开实时更新，任务仍在服务器运行”。

如果不显示连接状态，用户看到 `isLoading=false` 可能误以为 Agent 已完成。

## 25.7 Rejoin：用同一个 threadId 重新挂载

Rejoin 的做法是重新挂载 stream consumer，并传入保存的 `threadId`。官方 React 示例通过增加 `mountKey` 实现：

```ts
setMountKey((key) => key + 1);
setConnected(true);
```

重新连接后：

| 状态 | 结果 |
| --- | --- |
| `connected` | 变为 `true` |
| 离开期间生成的消息 | 会被交付给前端 |
| 新 streaming 消息 | 恢复实时接收 |
| 如果 Agent 仍在运行 | `stream.isLoading` 变为 `true` |
| 如果 Agent 已结束 | 前端直接收到最终 state |

换句话说，rejoin 既适用于“任务还没做完”，也适用于“任务已经做完但用户错过了 stream”。前者会继续实时更新，后者会同步最终状态。

## 25.8 连接状态 UI：用户必须知道自己是不是 live

官方最佳实践要求显示清晰的 connection state。原因是 Join & rejoin 让前端可以处于两种不同状态：

| 状态 | 用户看到的内容 |
| --- | --- |
| Connected | 正在接收实时 stream |
| Disconnected | 只看到断开前快照，服务端可能仍在运行 |

一个简单 `ConnectionStatus` 可以这样设计：

```tsx
function ConnectionStatus({ connected }: { connected: boolean }) {
  return (
    <div className={connected ? "status-live" : "status-paused"}>
      {connected
        ? "Live updates connected"
        : "Disconnected. The agent may still be running."}
    </div>
  );
}
```

更成熟的 UI 可以加入：

| 信息 | 作用 |
| --- | --- |
| live / disconnected badge | 当前连接状态 |
| last updated time | 用户知道快照多久没更新 |
| reconnect button | 用户可手动 rejoin |
| stop button | 用户可显式取消服务端 run |
| thread id debug info | 开发或运维排查使用 |

不要只依赖 loading spinner。Join/rejoin 中，loading 和连接不是同一个概念：断开后 `isLoading=false`，但服务端 run 可能仍在运行。

## 25.9 自动 Rejoin：Page Visibility API

官方建议在页面重新可见时自动 rejoin。浏览器提供 Page Visibility API，可以监听 tab 是否从后台回到前台。

```ts
useEffect(() => {
  function handleVisibilityChange() {
    if (document.visibilityState === "visible" && !connected && threadId) {
      setMountKey((key) => key + 1);
      setConnected(true);
    }
  }

  document.addEventListener("visibilitychange", handleVisibilityChange);
  return () =>
    document.removeEventListener("visibilitychange", handleVisibilityChange);
}, [connected, threadId]);
```

自动 rejoin 适合移动端和长任务场景。用户不必记得手动点击 reconnect。需要注意的是，如果用户显式选择 disconnect 并希望保持离线，就不应马上自动 rejoin。产品可以区分：

| 断开原因 | 是否自动重连 |
| --- | --- |
| 页面进入后台 | 是 |
| 网络临时断开 | 是 |
| 用户点击 “Disconnect” | 可选，通常不要立即自动 |
| 用户点击 “Stop” | 不应自动 |

这要求应用保存一个断开原因，而不是只有单一 `connected` boolean。

## 25.10 Rejoin 超时与 History Fallback

官方最佳实践建议设置合理 timeout。如果 rejoin 尝试耗时过长，可以退回到 fetch thread history。

为什么需要 fallback？

- 服务端 run 可能已结束，但 stream reconnect 没成功。
- 网络恢复不完整，实时连接不可用。
- thread 已被清理或后端报告 unavailable。
- 用户只需要最终结果，不一定需要实时 stream。

可以采用策略：

| 阶段 | 行为 |
| --- | --- |
| 0-5 秒 | 尝试 rejoin stream |
| 超时后 | 显示 reconnect failed，并 fetch thread history |
| history 成功 | 展示最终或最近状态 |
| history 失败 | 提示 thread 不可用或已过期 |

这样即使实时连接恢复失败，用户也有机会拿到任务结果。

## 25.11 清理 Stale Threads

官方建议：当用户开始新会话，或后端报告 thread 不可用时，清理持久化的 thread ID。

示例：

```ts
function startOver() {
  sessionStorage.removeItem("activeThreadId");
  setThreadId(null);
  setConnected(true);
  setMountKey((key) => key + 1);
}
```

stale thread 可能来自：

| 来源 | 说明 |
| --- | --- |
| 后端数据清理 | thread 超过保留期被删除 |
| 用户切换账号 | 旧 thread 不属于当前用户 |
| 环境切换 | 本地 dev server 重启后内存 checkpoint 丢失 |
| 会话重置 | 用户明确开始新任务 |

如果不清理 stale threadId，用户每次打开页面都会尝试连接一个不存在的 thread，体验会很差。

## 25.12 多设备接力：threadId 的安全边界

Join & rejoin 支持多设备 handoff，但这也意味着 `threadId` 成为敏感会话定位信息。不要把它当作完全公开的随机字符串。

多设备设计时需要考虑：

| 问题 | 建议 |
| --- | --- |
| 设备间如何共享 threadId | 通过登录账号和后端会话列表，而不是让用户复制裸 ID |
| 用户是否有权限访问 thread | 后端必须校验 thread ownership |
| URL 中携带 threadId | 注意日志、截图、分享链接泄露 |
| 多设备同时连接 | 明确是否允许多个客户端同时观察同一 stream |
| 一个设备 stop run | 其它设备应看到 run 被取消 |

Join/rejoin 解决的是连接连续性，不替代权限系统。后端仍应确认当前用户是否能访问指定 thread。

## 25.13 与其它前端 Pattern 的关系

Join & rejoin 与前面章节关系密切：

| Pattern | 关系 |
| --- | --- |
| Message queues | 断开期间当前 run 继续，队列项也可能继续按序处理 |
| Tool calling UI | 重连后应恢复工具调用状态与结果 |
| Human-in-the-Loop | 如果断开期间 run 进入 interrupt，rejoin 后应显示待审批 UI |
| Branching chat | rejoin 的 thread path 决定当前 active branch |
| Structured output | 断开期间生成的结构化结果应在重连后同步 |
| Time travel | 如果 rejoin 失败，可用 checkpoint history 查看最终状态 |

这说明 Join & rejoin 是长任务 UX 的基础能力。没有它，工具调用、HITL、结构化输出和队列在移动端或长任务场景下都会变脆弱。

## 25.14 实现检查表

构建 Join & rejoin streams 时，可以按以下清单检查：

| 检查项 | 要求 |
| --- | --- |
| 使用 LangGraph Agent Server | 本地 `langgraph dev` 或 LangSmith 部署 |
| 保存 `threadId` | 使用 `onThreadId` 写入组件状态和持久存储 |
| remount 时传回 `threadId` | 重连同一个 thread |
| 离开用 `disconnect()` | 不要误用 `stop()` 取消 run |
| 显式 Stop 用 `stop()` | 用户取消执行时才取消服务端 run |
| UI 显示 connected/disconnected | 区分 live stream 与快照 |
| rejoin 后同步漏掉的消息 | 检查离开期间消息是否补齐 |
| 页面可见时自动 rejoin | 根据产品策略使用 Page Visibility API |
| 设置 rejoin timeout | 超时后 fallback 到 thread history |
| 清理 stale threadId | 新会话或 thread 不可用时清除 |
| 多设备权限校验 | 后端确认 thread ownership |

这份清单能避免最常见的错误：把断开连接误当成取消任务，或者没有保存 threadId 导致无法重连。

## 本章小结

Join & rejoin streams 让前端可以从正在运行的 Agent stream 断开，而不取消服务端 run。用户回来后，只要使用同一个 `threadId` 重新挂载 stream consumer，就能接收离开期间生成的消息，并继续实时 streaming。核心机制是保存 `threadId`、使用 `onThreadId` 持久化新 thread、用 `stream.disconnect()` 离开、用同一 `threadId` remount rejoin。

本章最重要的工程结论是：`disconnect()` 与 `stop()` 的边界必须非常清楚。页面导航、移动端后台、网络波动应断开但保留服务端执行；用户明确取消时才 stop。只有这个边界正确，长时间 Agent 任务才能在真实前端环境中可靠运行。

## 参考资料

- LangChain Docs: Join & rejoin streams, https://docs.langchain.com/oss/python/langchain/frontend/join-rejoin
- LangChain Docs: Frontend overview, https://docs.langchain.com/oss/python/langchain/frontend/overview
- LangChain Docs: Message queues, https://docs.langchain.com/oss/python/langchain/frontend/message-queues
- LangChain Docs: Time travel, https://docs.langchain.com/oss/python/langchain/frontend/time-travel
- LangChain Docs: Tool calling, https://docs.langchain.com/oss/python/langchain/frontend/tool-calling
- LangChain Docs: Human-in-the-Loop, https://docs.langchain.com/oss/python/langchain/frontend/human-in-the-loop
- LangGraph Agent Server, https://docs.langchain.com/langgraph-platform/langgraph-server
