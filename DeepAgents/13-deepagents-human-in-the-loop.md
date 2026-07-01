# 第 13 章 Human-in-the-loop：高风险动作的人工审批机制

## 导读

这一章对应 Deep Agents 官方文档中的 Human-in-the-loop 页面。Deep Agent 能读写文件、发送邮件、调用 API、运行命令、修改数据，也可能启动 subagent 或执行复杂 workflow。能力越强，越需要在关键动作前加入人工审批。Human-in-the-loop，简称 HITL，就是让 Agent 在执行敏感工具调用前暂停，把待执行动作交给人审查，再根据人的决定继续执行。

Deep Agents 基于 LangGraph 的 interrupt 能力实现 HITL。开发者可以通过 `interrupt_on` 配置哪些工具需要审批；当对应工具被调用时，Agent 暂停并返回 interrupt；应用展示待审批动作；人工选择 approve、edit、reject 或 respond；随后应用用同一个 thread 恢复执行。

本章会把官方页面整理为一套高风险动作审批机制：先解释基本配置和决策类型，再讲条件中断、恢复执行、多个工具调用、拒绝消息、编辑参数、subagent 中断、文件系统权限中断和最佳实践。

## 13.1 本章要解决的问题

Agent 系统中有些动作不应完全自动执行，例如：

- 删除文件；
- 覆盖配置；
- 发送邮件或消息；
- 修改数据库；
- 发起支付或退款；
- 部署到生产环境；
- 向外部系统提交数据；
- 写入 `/secrets/`、`/policies/` 这类敏感路径。

这些动作的共同点是：一旦执行，可能产生副作用、泄漏信息、造成损失或违反权限边界。Human-in-the-loop 的目标不是让所有动作都变慢，而是把人工判断放在风险最高的节点上。

在 Deep Agents 中，HITL 关注三个问题：

1. 哪些工具调用需要暂停？
2. 人可以对待执行动作做哪些决定？
3. Agent 如何在审批后从同一状态继续运行？

## 13.2 基础配置：`interrupt_on`

`interrupt_on` 是 Deep Agents 中配置 HITL 的主要入口。它是一个字典，把工具名映射到中断配置：

```python
from langchain.tools import tool
from deepagents import create_deep_agent
from langgraph.checkpoint.memory import MemorySaver

@tool
def remove_file(path: str) -> str:
    """Delete a file from the filesystem."""
    return f"Deleted {path}"

@tool
def fetch_file(path: str) -> str:
    """Read a file from the filesystem."""
    return f"Contents of {path}"

@tool
def notify_email(to: str, subject: str, body: str) -> str:
    """Send an email."""
    return f"Sent email to {to}"

checkpointer = MemorySaver()

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    tools=[remove_file, fetch_file, notify_email],
    interrupt_on={
        "remove_file": True,
        "fetch_file": False,
        "notify_email": {"allowed_decisions": ["approve", "reject"]},
    },
    checkpointer=checkpointer,
)
```

这里有三种配置方式：

| 配置 | 含义 |
| --- | --- |
| `True` | 启用默认审批行为，允许 approve、edit、reject、respond |
| `False` | 该工具不触发审批 |
| `InterruptOnConfig` 或字典 | 自定义审批行为，例如限制 allowed decisions 或添加条件 |

当设置 `interrupt_on` 后，`HumanInTheLoopMiddleware` 会加入默认 middleware stack。如果 run 在工具返回前被取消或中断，同一 stack 中的 `PatchToolCallsMiddleware` 会自动修复 message history，避免工具调用记录不完整。

## 13.3 Checkpointer 是必须条件

HITL 必须配置 checkpointer。原因很直接：中断发生时，Agent 的当前状态需要持久化；人工审批可能发生在几秒后，也可能发生在几分钟后；恢复执行时必须从中断点继续，而不是重新开始。

最小配置如下：

```python
from langgraph.checkpoint.memory import MemorySaver

checkpointer = MemorySaver()

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    tools=[...],
    interrupt_on={...},
    checkpointer=checkpointer,
)
```

在本地示例中可以使用 `MemorySaver`。生产环境中，应使用持久化 checkpointer，例如数据库或部署平台提供的 checkpointer。否则进程重启后，暂停中的审批状态会丢失。

## 13.4 决策类型：approve、edit、reject、respond

`allowed_decisions` 控制人工审查时可选的动作。

| Decision | 含义 | 适合场景 |
| --- | --- | --- |
| `approve` | 按 Agent 原始参数执行工具 | 邮件草稿无误，可以发送 |
| `edit` | 修改工具参数后再执行 | 收件人、文件路径、金额等需要修正 |
| `reject` | 跳过工具执行，并把拒绝反馈给 Agent | 拒绝删除文件、拒绝发消息 |
| `respond` | 把人的消息作为 synthetic tool result 返回，不执行工具 | `ask_user` 这类由人直接回答的工具 |

两个细节很重要。

第一，拒绝副作用工具时应使用 `reject`，不要用 `respond`。`respond` 会被模型当成工具成功返回的结果，可能让模型误以为动作已经完成。对于删除、发送、支付、写入等动作，拒绝就应该明确使用 `reject`。

第二，编辑参数要保守。大幅修改原始参数可能让模型重新评估计划，甚至多次调用同一工具或执行意外动作。`edit` 适合修正收件人、路径、标题、金额等局部参数，不适合把工具调用改成完全不同的业务动作。

不同工具应按风险配置不同决策：

```python
interrupt_on = {
    "delete_file": {"allowed_decisions": ["approve", "edit", "reject"]},
    "write_file": {"allowed_decisions": ["approve", "reject"]},
    "critical_operation": {"allowed_decisions": ["approve"]},
}
```

## 13.5 条件中断：只拦截真正危险的调用

默认情况下，只要工具名出现在 `interrupt_on` 中，该工具每次调用都会暂停。但有些工具只有在特定参数下才有风险。例如，写入 `/workspace/` 内部可以自动执行，写入外部路径才需要审批。

Deep Agents 支持在配置中添加 `when` predicate。该函数接收 `ToolCallRequest`，返回 `True` 表示需要中断，返回 `False` 表示自动通过。条件中断要求 `langchain>=1.3.3`。

```python
from deepagents import create_deep_agent
from langchain.agents.middleware import ToolCallRequest
from langgraph.checkpoint.memory import MemorySaver

def writes_outside_workspace(request: ToolCallRequest) -> bool:
    """Pause writes to paths outside the workspace directory."""
    path = request.tool_call["args"].get("file_path", "")
    return not path.startswith("/workspace/")

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    interrupt_on={
        "write_file": {
            "allowed_decisions": ["approve", "edit", "reject"],
            "when": writes_outside_workspace,
        },
    },
    checkpointer=MemorySaver(),
)
```

条件中断的价值是减少审批疲劳。低风险调用自动执行，高风险调用才进入人工审查。审批系统如果拦截太多低风险动作，用户会开始机械点击 approve，反而降低安全性。

## 13.6 处理中断：检查、展示、恢复

当中断触发时，Agent 暂停执行并返回 interrupt。应用需要检查 `result.interrupts`，提取待审批动作，展示给用户，然后用 `Command(resume=...)` 恢复执行。

关键点是：恢复时必须使用同一个 `thread_id`。

```python
from langchain_core.utils.uuid import uuid7
from langgraph.types import Command

config = {"configurable": {"thread_id": str(uuid7())}}

result = agent.invoke(
    {"messages": [{"role": "user", "content": "Delete the file temp.txt"}]},
    config=config,
    version="v2",
)

if result.interrupts:
    interrupt_value = result.interrupts[0].value
    action_requests = interrupt_value["action_requests"]
    review_configs = interrupt_value["review_configs"]

    config_map = {cfg["action_name"]: cfg for cfg in review_configs}

    for action in action_requests:
        review_config = config_map[action["name"]]
        print(f"Tool: {action['name']}")
        print(f"Arguments: {action['args']}")
        print(f"Allowed decisions: {review_config['allowed_decisions']}")

    decisions = [
        {
            "type": "reject",
            "message": "User rejected deleting temp.txt. Do not retry deletion.",
        }
    ]

    result = agent.invoke(
        Command(resume={"decisions": decisions}),
        config=config,
        version="v2",
    )
```

这个流程可以拆成四步：

1. 第一次 invoke 时带 `thread_id`；
2. 如果返回 interrupts，展示 `action_requests`；
3. 收集与每个 action 对应的 decision；
4. 用同一 config 调用 `Command(resume={"decisions": decisions})`。

## 13.7 多个工具调用：一个 interrupt 批量审批

当 Agent 同时调用多个需要审批的工具时，Deep Agents 会把这些请求合并到一个 interrupt 中。应用必须为每个 `action_request` 提供一个 decision，并且顺序必须一致。

```python
decisions = [
    {"type": "approve"},
    {
        "type": "reject",
        "message": "User rejected this action. Do not retry this tool call.",
    },
]
```

这意味着前端或审批界面必须支持批量展示，而不是假设一次只有一个工具调用。每个 action 都应显示：

- 工具名；
- 参数；
- 风险说明；
- 可选 decision；
- 人工输入的拒绝或编辑原因。

批量审批能减少来回交互，但也要求决策顺序严格匹配。更稳妥的前端实现，是把 action request 的顺序作为不可变列表保存，然后按原顺序生成 decisions。

## 13.8 拒绝消息：告诉 Agent 下一步怎么做

当人工选择 `reject` 时，Deep Agents 会跳过工具调用，并把拒绝反馈传回 Agent。如果不提供 `message`，系统会使用默认反馈，告诉模型工具没有执行，不要重复相同调用，除非用户要求。

对于高风险工具，建议提供领域化、明确的拒绝消息：

```python
decisions = [
    {
        "type": "reject",
        "message": (
            "User rejected deleting this file. "
            "Do not retry deletion. Ask which file to archive instead."
        ),
    }
]
```

好的拒绝消息应包含三类信息：

- 工具是否执行：明确没有执行；
- 不应做什么：不要重复同一危险调用；
- 替代方向：询问用户、选择安全替代方案或终止该分支。

如果只写“no”或“rejected”，模型可能不知道应该放弃、重试、修改参数还是询问用户。

## 13.9 编辑工具参数：保守修改待执行动作

当 `allowed_decisions` 中包含 `edit` 时，人工可以修改工具参数再执行。恢复时需要提供 `edited_action`，并包含工具名和新参数：

```python
decisions = [{
    "type": "edit",
    "edited_action": {
        "name": action_request["name"],
        "args": {
            "to": "team@company.com",
            "subject": "...",
            "body": "...",
        },
    },
}]
```

编辑适合修正局部错误。例如：

- 邮件收件人从全员改为团队；
- 文件路径从 `/secrets/` 改到 `/workspace/`；
- 消息内容修正敏感字段；
- 写入模式从覆盖改为追加。

不建议用 `edit` 把工具调用变成完全不同的操作。例如，把“删除文件 A”改成“部署生产环境”会让模型和审计系统都难以理解。重大方向变更更适合 reject 后让 Agent 重新规划。

## 13.10 Subagent interrupts：子 Agent 也可以审批

Subagents 中有两种 HITL 模式。

第一种是 subagent 的工具调用审批。每个 subagent 可以配置自己的 `interrupt_on`，并覆盖主 Agent 的设置：

```python
agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    tools=[delete_file, read_file],
    interrupt_on={
        "delete_file": True,
        "read_file": False,
    },
    subagents=[{
        "name": "file-manager",
        "description": "Manages file operations",
        "system_prompt": "You are a file management assistant.",
        "tools": [delete_file, read_file],
        "interrupt_on": {
            "delete_file": True,
            "read_file": True,
        },
    }],
    checkpointer=checkpointer,
)
```

在这个例子中，主 Agent 读取文件不需要审批，但 `file-manager` subagent 读取文件也需要审批。原因可能是该 subagent 专门处理敏感文件管理场景，因此更严格。

第二种是 subagent 内部的 tool 直接调用 `interrupt()`。这适合自定义 compiled subagent 或 LangGraph graph 内部需要主动请求批准的场景，例如部署前审批。此时工具会调用 LangGraph 的 `interrupt()` primitive，暂停执行并等待 `Command(resume=...)` 传回批准结果。

无论哪种模式，处理方式都相同：检查 `result.interrupts`，展示请求，用同一个 thread config resume。

## 13.11 Filesystem permission interrupts：保护敏感路径

除了 `interrupt_on`，Deep Agents 还支持通过文件系统权限规则触发中断。该能力要求 `deepagents>=0.6.8`。

当 built-in filesystem tools，例如 `write_file` 或 `edit_file`，匹配到 `mode="interrupt"` 的 `FilesystemPermission` 时，Deep Agents 会触发与工具审批相同的 HITL interrupt：

```python
from deepagents import FilesystemPermission, create_deep_agent
from langgraph.checkpoint.memory import MemorySaver

agent = create_deep_agent(
    model=model,
    permissions=[
        FilesystemPermission(
            operations=["write"],
            paths=["/secrets/**"],
            mode="interrupt",
        ),
    ],
    checkpointer=MemorySaver(),
)
```

这适合保护敏感路径，例如：

- `/secrets/**`；
- `/policies/**`；
- `/production/**`；
- `/billing/**`；
- `/legal/**`。

文件系统权限中断会与 `interrupt_on` 合并，因此一次审批可以同时覆盖 custom tool 和受保护文件路径。处理与恢复方式相同：运行到暂停，检查 action request，然后 resume with decision。

## 13.12 风险分层：不要把所有动作都拦截

官方最佳实践建议根据风险配置不同工具，而不是一刀切：

```python
interrupt_on = {
    "delete_file": {"allowed_decisions": ["approve", "edit", "reject"]},
    "send_email": {"allowed_decisions": ["approve", "edit", "reject"]},
    "write_file": {"allowed_decisions": ["approve", "reject"]},
    "read_file": False,
    "ls": False,
}
```

可以按风险分层：

| 风险等级 | 示例 | 建议配置 |
| --- | --- | --- |
| 高风险 | 删除、发送、支付、退款、部署 | approve/edit/reject |
| 中风险 | 写文件、更新记录、提交草稿 | approve/reject 或条件中断 |
| 低风险 | 读取公开信息、列目录、搜索 | 通常不拦截 |
| 特殊交互 | ask_user、人类回答问题 | respond |

过度拦截会造成审批疲劳，过少拦截会让高风险动作失控。合理配置的目标是：低风险自动化，高风险人工把关。

## 13.13 与前端审批界面的关系

HITL 需要应用层配合。Agent 返回 interrupt 后，前端或服务端必须把待审批动作展示给人。

一个合格的审批界面通常需要显示：

- 工具名称；
- 工具参数；
- Agent 为什么要执行这个动作；
- 允许的 decision；
- 编辑参数表单；
- 拒绝原因输入框；
- 批量审批顺序；
- 审批人身份；
- 审批时间；
- 审批后的执行结果。

对于高风险动作，界面不应只给一个“确认”按钮。它应该让审批人理解动作的副作用，例如删除哪个文件、发送给谁、写入哪个路径、金额是多少、是否会外发数据。

在生产系统中，审批日志也应进入审计系统，而不仅是对话历史。

## 13.14 常见失败模式

**恢复时使用了不同 thread ID**

HITL 依赖 checkpointer 和 thread state。恢复时如果使用新 `thread_id`，系统找不到中断点，无法继续。解决方式是保存并复用第一次 invoke 的 config。

**decisions 数量或顺序不匹配**

多个工具调用会合并到一个 interrupt。恢复时 decisions 必须一一对应 `action_requests` 顺序。前端应固定 action list，不要重新排序。

**用 respond 拒绝副作用工具**

`respond` 会被当成 synthetic tool result，模型可能误以为工具成功执行。拒绝删除、发送、写入、支付等动作时必须用 `reject`。

**拒绝消息不清楚**

如果拒绝消息没有告诉 Agent 下一步怎么做，模型可能再次尝试同一工具。高风险拒绝应明确“没有执行”“不要重试”“改为询问用户或选择安全替代方案”。

**没有持久化 checkpointer**

本地内存 checkpointer 在进程重启后会丢失暂停状态。生产系统应使用持久化 checkpointer。

## 13.15 设计检查表

设计 Deep Agent 的 HITL 机制时，可以使用下面清单：

| 问题 | 检查点 |
| --- | --- |
| 哪些工具需要审批 | 是否覆盖删除、发送、写入、支付、部署等动作 |
| 是否配置 checkpointer | 中断后能否跨请求恢复 |
| thread ID 是否稳定 | resume 是否使用同一个 config |
| 决策类型是否合适 | 每个工具是否只暴露必要 decision |
| 是否需要条件中断 | 是否只拦截危险参数 |
| 拒绝消息是否明确 | 是否告诉 Agent 不要重试和下一步 |
| 是否允许编辑 | 编辑是否可能改变动作语义 |
| 多工具审批是否支持 | 前端是否保持 action order |
| subagent 是否单独配置 | 高风险子 Agent 是否有更严格规则 |
| 文件路径是否保护 | 是否用 permission interrupt 保护敏感路径 |
| 审计是否完整 | 是否记录审批人、时间、动作和结果 |

## 本章小结

Human-in-the-loop 是 Deep Agent 生产化安全边界的重要组成部分。通过 `interrupt_on`，开发者可以让敏感工具调用在执行前暂停；通过 `allowed_decisions`，人工可以 approve、edit、reject 或 respond；通过 `Command(resume=...)` 和同一个 `thread_id`，Agent 可以从中断点继续执行。

本章最重要的结论是：HITL 不是把所有工具都交给人确认，而是按风险设计审批边界。高风险动作需要明确审批，低风险动作应保持自动化；拒绝副作用工具应使用 `reject`，不是 `respond`；文件系统敏感路径可以用 permission interrupt 保护；生产环境必须使用持久化 checkpointer 和完整审计日志。

## 参考资料

- [Human-in-the-loop](https://docs.langchain.com/oss/python/deepagents/human-in-the-loop)
- [LangChain human-in-the-loop](https://docs.langchain.com/oss/python/langchain/human-in-the-loop)
- [Deep Agents Permissions](https://docs.langchain.com/oss/python/deepagents/permissions)
- [Deep Agents Subagents](https://docs.langchain.com/oss/python/deepagents/subagents)
- [Deep Agents Going to Production](https://docs.langchain.com/oss/python/deepagents/going-to-production)
- [LangGraph Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
