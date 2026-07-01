# 第 11 章 Subagents：任务委派与上下文隔离

## 导读

这一章对应 Deep Agents 官方文档中的 Subagents 页面。Subagent 是 Deep Agent 的核心能力之一：主 Agent 不必把所有工具调用、检索结果和中间分析都塞进自己的上下文，而是可以把一段工作委派给一个子 Agent。子 Agent 在自己的上下文中完成任务，再把精炼结果返回给主 Agent。

这看起来像“多 Agent 协作”，但它首先解决的是上下文问题。长任务中，web search、file reads、database queries、代码扫描和文档分析会产生大量中间结果。如果这些内容都留在主 Agent 上下文里，主 Agent 很快会失去高层协调能力。Subagent 的作用就是 context quarantine：把重型工作隔离出去，只把最终结论带回主线。

本章会把官方页面整理为一套 subagent 设计指南：先说明什么时候使用 subagent，再讲默认 general-purpose subagent、自定义 subagent、compiled subagent、dynamic subagents、streaming、tracing、structured output、skills inheritance 和 troubleshooting。

## 11.1 本章要解决的问题

Deep Agent 在复杂任务中通常需要同时承担两类职责：

- 高层协调：理解目标、拆分任务、选择路径、整合结果；
- 细节执行：搜索、读取文件、查询数据库、分析数据、运行测试、检查代码。

如果主 Agent 同时承担这两类职责，它的上下文会迅速膨胀。越多中间工具调用进入上下文，越容易发生：

- 关键目标被淹没；
- 工具结果之间相互干扰；
- 上下文窗口接近限制；
- 模型开始复述原始数据而不是综合结论；
- 后续步骤无法区分哪些信息重要。

Subagent 的价值在于把细节执行隔离到子上下文。主 Agent 只收到一个结果摘要或结构化 JSON，从而继续保持高层协调角色。

## 11.2 什么时候使用 subagent

官方文档建议在以下场景使用 subagents：

| 场景 | 为什么适合 subagent |
| --- | --- |
| 多步骤任务会污染主上下文 | 中间工具调用留在子 Agent 内部 |
| 专业领域需要特殊指令或工具 | 子 Agent 可以有独立 system prompt 和 tool set |
| 子任务需要不同模型能力 | 子 Agent 可以覆盖主 Agent 的 model |
| 主 Agent 需要保持协调视角 | 主 Agent 只接收总结，不陷入细节 |

不适合使用 subagent 的情况也很明确：

- 简单单步任务；
- 需要主 Agent 保留所有中间上下文的任务；
- 子 Agent 启动和协调开销大于收益的任务。

判断标准可以简化为一句话：如果某个子任务会产生大量中间上下文，但主 Agent 只需要最终结论，就应该考虑 subagent。

## 11.3 Synchronous subagents：主 Agent 等待子 Agent 完成

本章讨论的主要是 synchronous subagents。它们通过 `task` tool 触发，主 Agent 会阻塞等待 subagent 完成，然后接收返回结果。

这种模式适合：

- 单次委派；
- 明确边界的研究任务；
- 需要先得到子结果再继续主流程的任务；
- 不需要中途取消或人工干预的子任务。

如果任务很长、需要并行工作流、中途 steering 或 cancellation，应查看 Async subagents。同步 subagents 更像函数调用：主 Agent 发起任务，子 Agent 完成后返回。

## 11.4 默认 general-purpose subagent

Deep Agents 默认会添加一个同步 `general-purpose` subagent，除非你已经提供了同名同步 subagent。它具备以下特点：

- 使用自己的默认 system prompt，并应用 profile overlays；
- 默认有 filesystem tools；
- 默认可以访问与主 Agent 相同的 tools；
- 默认使用与主 Agent 相同的 model，除非覆盖；
- 当主 Agent 配置 skills 时，它会继承主 Agent 的 skills。

`general-purpose` subagent 适合做“没有特别领域要求，但需要隔离上下文”的工作。例如，主 Agent 不想自己执行 10 次搜索，而是委派给 general-purpose subagent 完成调研并返回摘要。

要替换默认 general-purpose subagent，可以在 `subagents` 列表中提供 `name="general-purpose"` 的配置。这样默认版本不会再自动添加。

如果要完全禁用同步 subagent 和 `task` tool，需要两步：

1. 在 active harness profile 中设置 `general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)`；
2. 不向 `create_deep_agent` 的 `subagents=` 传入任何同步 subagents。

不要通过 `excluded_middleware` 移除 `SubAgentMiddleware`。官方文档明确指出这不是支持路径，并会导致 `ValueError`。

## 11.5 自定义 SubAgent：字典式配置

多数场景中，自定义 subagent 可以用字典定义。核心字段如下：

| 字段 | 是否必需 | 作用 |
| --- | --- | --- |
| `name` | 必需 | subagent 唯一标识，主 Agent 通过 `task()` 选择它 |
| `description` | 必需 | 主 Agent 判断何时委派的依据 |
| `system_prompt` | 必需 | 子 Agent 的行为、工具使用和输出格式指令 |
| `tools` | 可选 | 子 Agent 可用工具；指定后会完全覆盖继承工具 |
| `model` | 可选 | 覆盖主 Agent 的模型 |
| `middleware` | 可选 | 子 Agent 独立 middleware，追加到默认 subagent stack |
| `interrupt_on` | 可选 | 对特定工具启用 human-in-the-loop |
| `skills` | 可选 | 子 Agent 专属 skills |
| `response_format` | 可选 | 结构化输出 schema |
| `permissions` | 可选 | 子 Agent 文件权限规则 |

示例：

```python
import os
from typing import Literal

from deepagents import create_deep_agent
from tavily import TavilyClient

tavily_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

def internet_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = False,
):
    """Run a web search"""
    return tavily_client.search(
        query,
        max_results=max_results,
        include_raw_content=include_raw_content,
        topic=topic,
    )

research_subagent = {
    "name": "research-agent",
    "description": "Used to research more in depth questions",
    "system_prompt": "You are a great researcher",
    "tools": [internet_search],
    "model": "openai:gpt-5.5",
}

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    subagents=[research_subagent],
)
```

这段配置表达了三件事：主 Agent 使用 Gemini，研究子 Agent 使用 GPT；研究子 Agent 只拿到搜索工具；主 Agent 可以根据 description 决定是否委派。

## 11.6 字段继承规则：不要假设全部继承

Subagent 的字段继承规则很重要。错误理解继承关系，会导致工具过多、skills 缺失或权限不符合预期。

| 字段 | 继承行为 |
| --- | --- |
| `system_prompt` | 不继承，custom subagent 必须自定义 |
| `tools` | 默认继承主 Agent tools；一旦指定则完全覆盖 |
| `model` | 默认继承主 Agent model |
| `middleware` | 不继承主 Agent middleware，追加到默认 subagent stack |
| `interrupt_on` | 默认继承主 Agent 设置，subagent 值会覆盖 |
| `skills` | custom subagent 不继承；general-purpose 会继承 |
| `permissions` | 默认继承主 Agent permissions；指定后完全替换 |

这套规则背后的思想是：模型和工具可以复用，但行为提示、技能状态和部分 middleware 应尽量隔离。尤其是 skills，一旦 subagent 拥有自己的 skills，它会运行独立 `SkillsMiddleware`，父 Agent 的已加载 skills 不会传给子 Agent，子 Agent 的 skills 也不会回传给父 Agent。

## 11.7 CompiledSubAgent：复杂流程用预编译 graph

对于复杂 workflow，可以把一个已经编译好的 LangGraph graph 作为 `CompiledSubAgent` 提供给 Deep Agent：

```python
from deepagents import CompiledSubAgent, create_deep_agent
from langchain.agents import create_agent

custom_graph = create_agent(
    model=your_model,
    tools=specialized_tools,
    prompt="You are a specialized agent for data analysis...",
)

custom_subagent = CompiledSubAgent(
    name="data-analyzer",
    description="Specialized agent for complex data analysis tasks",
    runnable=custom_graph,
)

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    tools=[internet_search],
    system_prompt=research_instructions,
    subagents=[custom_subagent],
)
```

如果使用自定义 LangGraph graph，需要确保 graph 有名为 `"messages"` 的 state key。CompiledSubAgent 适合在子任务内部已经有复杂状态机、条件分支或多节点处理流程的场景。它比字典式 SubAgent 更重，但表达力更强。

## 11.8 Dynamic subagents：用代码调度批量子任务

默认情况下，主 Agent 通过 `task` tool 委派 subagents。它也可以在一轮中发起多个 `task` 调用。Dynamic subagents 则进一步允许 Agent 在 interpreter 中通过代码调度 subagents，例如循环、分支和批量并行分发。

适合 dynamic subagents 的场景包括：

- 审查目录中的每个文件；
- 批量处理一组工单；
- 对多个对象做同一类分析；
- 需要多视角评估；
- 需要递归或分阶段 fan-out 的任务。

启用方式是安装 QuickJS interpreter 并添加 `CodeInterpreterMiddleware`：

```bash
pip install -U "deepagents[quickjs]"
```

```python
from deepagents import create_deep_agent
from langchain_quickjs import CodeInterpreterMiddleware

agent = create_deep_agent(
    model="openai:gpt-5.5",
    subagents=[{
        "name": "reviewer",
        "description": "Reviews code for security issues, citing lines and severity",
        "system_prompt": (
            "You are a security-focused code reviewer. "
            "Report issues with line numbers and severity."
        ),
    }],
    middleware=[CodeInterpreterMiddleware()],
)
```

只要 Agent 同时有 subagents 和 interpreter middleware，dynamic dispatch 默认启用。可以用 `CodeInterpreterMiddleware(subagents=False)` 禁用代码路径中的 subagent dispatch，让委派只走普通 `task` tool。

需要注意，interpreter runtime 仍处于 beta，API 和生命周期行为可能变化。生产使用时应把 dynamic subagents 当作高级能力，配合权限、限流、trace 和可观测性设计。

## 11.9 如何触发 dynamic orchestration

Dynamic dispatch 不是通过每次调用的开关触发，而是由 Agent 根据任务形态决定。官方文档提到，“workflow” 这个词是一个有用触发器。内置 interpreter system prompt 会把 workflow 理解为需要组织代码调度的信号。

例如：

```python
result = await agent.ainvoke({
    "messages": [{
        "role": "user",
        "content": "Run a workflow that reviews every file in src/routes/ and summarizes the top risks.",
    }]
})
```

如果你希望 Agent fan out across many items，就可以明确把任务说成 workflow。如果只是希望一次简单委派，不需要强调 workflow。

LangChain 的终端 coding agent `dcode` 已内置 code interpreter，可以直接尝试 dynamic subagents。对代码审查这类批量任务，它会写 orchestration script，在 interpreter 中调用全局 `task()`，并在面板中展示动态产生的 subagents。

## 11.10 Streaming：同时观察 coordinator 与 subagents

Deep Agents 支持从 coordinator 和 delegated subagents 同时 stream updates。可以使用 `stream_events` 获得 typed projections，例如 subagents、messages、tool calls 和 values。

一个常见模式是迭代 `stream.subagents`，跟踪每个委派任务何时开始、运行和结束。每个 subagent handle 暴露：

- `.name`；
- `.messages`；
- `.tool_calls`；
- `.output`；
- `.status`。

这对前端很关键。长任务中，用户不应只看到主 Agent 的最终回答，还应该看到哪些 subagents 被启动、它们在做什么、是否完成以及输出摘要。

在工程上，subagent streaming 也是 debugging 工具。如果主 Agent 的最终结果不好，开发者可以观察是委派选择错了，还是某个 subagent 的工具调用失败了。

## 11.11 LangSmith tracing：用 `lc_agent_name` 定位子 Agent

Deep Agents 会把 coordinator 和 subagent 产生的 runs 都记录到 trace 中。每个 subagent run 会在 metadata 中包含 `lc_agent_name`，例如：

```python
{"lc_agent_name": "research-agent"}
```

这个 metadata 可以在 LangSmith UI 中用于过滤，也可以用 SDK 查询：

```python
from langsmith import Client

client = Client()

runs = client.list_runs(
    project_name="<your-project>",
    filter='has(metadata, \'{"lc_agent_name": "research-agent"}\')',
)

for run in runs:
    print(run.name, run.start_time, run.status)
```

如果要查看所有 subagent runs，可以筛选 metadata 中存在 `lc_agent_name` 的 runs。这个能力非常适合比较不同 subagent 的失败率、延迟、工具调用模式和输出质量。

## 11.12 Structured output：让子 Agent 返回可解析结果

Subagents 支持 structured output。只要在 subagent config 中设置 `response_format`，父 Agent 收到的就是 JSON-serialized structured data，而不是自由文本。该能力要求 `deepagents>=0.5.3`。

示例：

```python
from pydantic import BaseModel, Field

from deepagents import create_deep_agent

class ResearchFindings(BaseModel):
    """Structured findings from a research task."""
    summary: str = Field(description="Summary of findings")
    confidence: float = Field(description="Confidence score from 0 to 1")
    sources: list[str] = Field(description="List of source URLs")

research_subagent = {
    "name": "researcher",
    "description": "Researches topics and returns structured findings",
    "system_prompt": "Research the given topic thoroughly. Return your findings.",
    "tools": [web_search],
    "response_format": ResearchFindings,
}
```

Structured output 适合父 Agent 需要继续程序化处理子结果的场景，例如排序、过滤、合并、写数据库或传给下游工具。没有 `response_format` 时，父 Agent 接收 subagent 最后一条文本消息；有 `response_format` 时，父 Agent 可以依赖固定 schema。

## 11.13 Skills inheritance：默认子 Agent 与自定义子 Agent 不一样

当主 Agent 配置 skills 时，默认 `general-purpose` subagent 会自动继承这些 skills。但 custom subagents 不会自动继承。你必须在 subagent 配置中显式提供 `skills`：

```python
research_subagent = {
    "name": "researcher",
    "description": "Research assistant with specialized skills",
    "system_prompt": "You are a researcher.",
    "tools": [web_search],
    "skills": ["/skills/research/", "/skills/web-search/"],
}

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    skills=["/skills/main/"],
    subagents=[research_subagent],
)
```

这里的结果是：

- 主 Agent 和 general-purpose subagent 拿到 `/skills/main/`；
- `researcher` 子 Agent 只拿到自己的 research/web-search skills；
- 父子之间已加载 skill state 完全隔离。

这种隔离是好事。否则一个子 Agent 加载的临时专业技能可能污染父 Agent，或让另一个子 Agent 误用不相关能力。

## 11.14 Context propagation：runtime context 会传给所有子 Agent

当父 Agent 调用时传入 runtime context，这个 context 会自动传播到所有 subagents。任何 subagent 内部的 tool 都可以通过 `runtime.context` 读取同一份上下文。

示例：

```python
from dataclasses import dataclass

from deepagents import create_deep_agent
from langchain.tools import ToolRuntime, tool

@dataclass
class Context:
    user_id: str
    session_id: str

@tool
def get_user_data(query: str, runtime: ToolRuntime[Context]) -> str:
    """Fetch data for the current user."""
    user_id = runtime.context.user_id
    return f"Data for user {user_id}: {query}"

research_subagent = {
    "name": "researcher",
    "description": "Conducts research for the current user",
    "system_prompt": "You are a research assistant.",
    "tools": [get_user_data],
}

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    subagents=[research_subagent],
    context_schema=Context,
)
```

如果某个配置只属于特定 subagent，可以在 context type 中使用独立字段，例如 `researcher_max_depth` 或 `fact_checker_strict_mode`。也可以在 flat mapping 中使用命名空间 key，例如 `researcher:max_depth`。

当同一个工具被父 Agent 和多个 subagents 共享时，可以读取 `runtime.config.metadata["lc_agent_name"]` 来判断调用者是谁，并据此调整工具行为。

## 11.15 多个 specialized subagents 的常见模式

一个典型模式是让主 Agent 作为 coordinator，多个 subagents 分别处理不同阶段：

```python
subagents = [
    {
        "name": "data-collector",
        "description": "Gathers raw data from various sources",
        "system_prompt": "Collect comprehensive data on the topic",
        "tools": [web_search, api_call, database_query],
    },
    {
        "name": "data-analyzer",
        "description": "Analyzes collected data for insights",
        "system_prompt": "Analyze data and extract key insights",
        "tools": [statistical_analysis],
    },
    {
        "name": "report-writer",
        "description": "Writes polished reports from analysis",
        "system_prompt": "Create professional reports from insights",
        "tools": [format_document],
    },
]
```

流程通常是：

1. 主 Agent 制定高层计划；
2. 委派 data-collector 收集原始资料；
3. 委派 data-analyzer 提取洞察；
4. 委派 report-writer 生成最终报告；
5. 主 Agent 汇总并向用户交付。

每个 subagent 都在自己的干净上下文中工作。主 Agent 不需要背负所有搜索结果、计算过程和草稿。

## 11.16 Best practices：让 subagent 可选、可控、可观察

官方给出的实践建议可以整理为几条原则：

| 原则 | 说明 |
| --- | --- |
| 描述要清晰 | 主 Agent 依赖 `description` 决定是否调用 subagent |
| system prompt 要具体 | 写明工具使用方式、输出格式、长度约束和禁止事项 |
| 工具集要最小 | 子 Agent 只拿完成任务必要的工具，提升专注度和安全性 |
| 模型按任务选择 | 合同审查、金融分析、代码扫描可能适合不同模型 |
| 返回结果要简洁 | 子 Agent 不应把原始数据和中间工具输出全部返回 |

例如，研究子 Agent 的 system prompt 不应只写“你是研究员”，而应说明如何拆查询、如何使用搜索工具、如何引用来源、输出格式是什么、字数上限是多少。

工具集最小化同样重要。一个 email subagent 如果只负责发邮件，就不应该同时拿到 web search、database query 和 file upload。工具越多，误调用和越权风险越高。

## 11.17 Troubleshooting：常见失败模式

**Subagent 没有被调用**

主 Agent 可能尝试自己完成任务，而不是委派。常见原因是 subagent description 太模糊，或主 Agent 的 system prompt 没有强调复杂任务应使用 `task()`。解决方法是让 description 更具体、动作更清晰，并在主 prompt 中明确“复杂任务要委派”。

**上下文仍然膨胀**

使用 subagents 不等于自动保持主上下文干净。如果 subagent 返回长篇原始数据、搜索结果和工具输出，主 Agent 仍会被污染。解决方法是在 subagent system prompt 中要求只返回必要摘要，并把大数据写入文件系统。

**选错 subagent**

当多个 subagents 的 description 相似时，主 Agent 容易选择错误。解决方法是用互斥、具体的 description。例如区分 quick-researcher 与 deep-researcher：前者用于 1-2 次搜索的事实查询，后者用于需要多次搜索、综合和分析的复杂报告。

## 11.18 设计检查表

设计 subagent 系统时，可以按下面清单检查：

| 问题 | 检查点 |
| --- | --- |
| 是否真的需要 subagent | 子任务是否会产生大量中间上下文 |
| `description` 是否清楚 | 主 Agent 能否判断何时委派 |
| `system_prompt` 是否完整 | 是否包含工具使用和输出格式 |
| 工具是否最小化 | 是否只给必要工具 |
| 模型是否合适 | 是否需要为该任务覆盖 model |
| 是否需要 structured output | 父 Agent 是否要程序化处理结果 |
| 是否需要独立 skills | custom subagent 是否显式配置 skills |
| 权限是否合适 | permissions 是否继承或替换正确 |
| context 是否安全传播 | 所有 subagents 是否都能看到同一 runtime context |
| trace 是否可过滤 | subagent name 是否有意义，方便用 `lc_agent_name` 调试 |
| 输出是否精简 | 是否要求子 Agent 不返回 raw data |

## 本章小结

Subagents 是 Deep Agent 处理复杂任务和保持上下文清洁的重要机制。它们让主 Agent 专注于协调与整合，把搜索、文件读取、数据分析、代码检查等重型工作隔离到子上下文中。默认 `general-purpose` subagent 提供通用隔离能力，自定义 SubAgent 提供专业化行为，CompiledSubAgent 支持复杂 graph，dynamic subagents 则适合批量 fan-out workflow。

本章最重要的结论是：subagent 不是为了堆叠更多 Agent，而是为了管理上下文、职责和工具边界。好的 subagent 设计依赖清晰 description、详细 system prompt、最小工具集、合适模型、可观察 trace，以及简洁可解析的返回结果。

## 参考资料

- [Subagents](https://docs.langchain.com/oss/python/deepagents/subagents)
- [Async subagents](https://docs.langchain.com/oss/python/deepagents/async-subagents)
- [Deep Agents Context Engineering](https://docs.langchain.com/oss/python/deepagents/context-engineering)
- [Deep Agents Tools](https://docs.langchain.com/oss/python/deepagents/tools)
- [Deep Agents Skills](https://docs.langchain.com/oss/python/deepagents/skills)
- [Deep Agents Profiles](https://docs.langchain.com/oss/python/deepagents/profiles)
- [Deep Agents Event Streaming](https://docs.langchain.com/oss/python/deepagents/event-streaming)
