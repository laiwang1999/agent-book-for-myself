# Agent Book

Agent Book 是一个面向 Agent 工程学习的中文 Markdown 书稿仓库。它把 LangChain、LangGraph、Deep Agents 等官方文档和工程材料整理成连续章节，目标不是做零散摘要，而是形成可以按顺序阅读、复习和二次写作的知识底稿。

本仓库默认面向已经了解基础 LLM 概念、希望系统掌握 Agent 应用工程化路径的开发者。内容会保留关键英文术语，例如 Agent、LLM、Tool Calling、Memory、Workflow、Graph、MCP、Checkpoint、Streaming，避免为了中文化而牺牲技术精度。

## 当前规模

| 主题目录 | 章节数 | 阅读重点 |
| --- | ---: | --- |
| `langchain/` | 53 | LangChain 的 Agent harness、模型、消息、工具、middleware、memory、前端、多 Agent、测试、部署与观测 |
| `langgraph/` | 32 | LangGraph 的有状态图执行、checkpoint、persistence、streaming、interrupt、subgraph、API 选择与 Pregel |
| `DeepAgents/` | 35 | Deep Agents 的生产化 Agent、subagents、skills、sandbox、frontend、ACP、Deep Agents Code 配置与数据位置 |

## 仓库结构

```text
.
├── Agent.md                         # 给 AI Agent 的仓库级协作规则
├── claude.md                        # 给 Claude 类工具的仓库级协作规则
├── DeepAgents/                      # Deep Agents 与 Deep Agents Code 中文章节
├── langchain/                       # LangChain 中文章节
├── langgraph/                       # LangGraph 中文章节
├── skills/
│   └── agent-web-to-book/
│       ├── SKILL.md                 # 网页资料转中文书稿章节的主规范
│       └── references/
│           └── chapter-style.md     # 章节风格与拆分合并规则
└── README.md
```

## 主题地图

### LangChain

`langchain/` 适合作为 Agent 应用开发的入口层阅读。它覆盖：

- overview、install、quickstart、philosophy；
- agents、models、messages、tools；
- short-term memory、event streaming、streaming、structured output；
- middleware、guardrails、runtime、context engineering、MCP；
- frontend message rendering、tool calling、human-in-the-loop、branching chat、generative UI；
- multi-agent、subagents、handoffs、skills、router、custom workflow；
- retrieval、long-term memory、studio、test、unit testing、integration testing、evals、UI、deploy、observability。

### LangGraph

`langgraph/` 适合在你需要更可控的 Agent 运行时、状态管理和执行图时阅读。它覆盖：

- overview、install、quickstart、application structure、local server；
- thinking in LangGraph、workflows and agents；
- persistence、checkpointers、stores、fault tolerance；
- event streaming、streaming、interrupts、time travel、memory、subgraphs；
- test、backward compatibility、studio、UI、deploy、observability；
- frontend overview、graph execution、custom stream channels；
- choosing APIs、Graph API、Functional API、Pregel。

### Deep Agents

`DeepAgents/` 适合在你关心长任务 Agent、生产化运行和代码 Agent 时阅读。它覆盖：

- overview、quickstart、customization、comparison、going to production；
- models、tools、context engineering、multimodal、backends；
- subagents、async subagents、human-in-the-loop、permissions、memory、skills、sandboxes；
- dynamic subagents、profiles、event streaming、streaming、rubric；
- frontend overview、subagent streaming、todo list、sandbox、ACP；
- Deep Agents Code 的 overview、memory and skills、remote sandboxes、subagents、providers、configuration、MCP tools、data locations。

## 写作原则

本仓库中的章节按中文技术书稿而不是普通笔记来写：

- 每个来源链接通常生成一个独立 Markdown 文件，不把多个链接混在同一个章节里。
- 文件名使用两位数字前缀，保证排序就是阅读顺序，例如 `01-langchain-overview.md`。
- 章节标题使用 `# 第 N 章 ...`，内部小节使用 `## N.x ...`。
- 章节应包含导读、问题背景、核心概念、机制说明、工程启示和本章小结。
- API 名称、命令、JSON、配置项、类名和函数名保持原样。
- 对来源文档中较碎的内容进行重组，但不改写技术事实。
- 当内容涉及版本、配置、安全边界、失败模式或限制条件时，应明确写出来。

## 新增章节流程

新增网页文档章节时，先确认目标主题目录，然后按目录内下一个编号创建文件：

```text
langchain/54-xxx.md
langgraph/33-xxx.md
DeepAgents/36-xxx.md
```

推荐流程：

1. 读取 `Agent.md`、`claude.md` 和 `skills/agent-web-to-book/SKILL.md`。
2. 如果是长文档或需要判断拆分合并，继续读取 `skills/agent-web-to-book/references/chapter-style.md`。
3. 抓取或检查原始网页内容。
4. 以一个来源链接一个章节文件为默认粒度。
5. 写入编号文件，并保持 slug 简短、英文、小写、无空格。
6. 回读文件，确认 UTF-8、标题层级和编号连续性。

## AI 协作规则

这个仓库经常由 AI 助手继续整理章节。任何 AI 在修改 Markdown、配置或项目结构前，都必须先读取：

- `Agent.md`
- `claude.md`
- `skills/agent-web-to-book/SKILL.md`
- 必要时读取 `skills/agent-web-to-book/references/chapter-style.md`

这些文件定义了本仓库的核心约束：先读 skills，再修改文件；一条来源链接通常对应一个编号章节；中文优先；不覆盖无关改动；修改后必须验证 Markdown 可读。

## 版本与来源说明

本仓库是学习资料和书稿整理仓库，不是可直接运行的软件项目。章节内容依赖对应官方文档在整理时的状态。涉及具体 API、模型名称、配置项、部署命令或平台能力时，应以章节中的参考资料和当前官方文档为准。
