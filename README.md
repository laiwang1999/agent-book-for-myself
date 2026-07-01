# Agent Book

这是一个面向 Agent 工程学习与整理的中文 Markdown 书稿仓库。项目把 LangChain、LangGraph、Deep Agents 等相关官方文档、教程和工程材料整理成连续章节，重点不是做松散摘要，而是形成可以按顺序阅读的学习资料。

## 项目定位

本仓库适合用于：

- 系统学习 LangChain、LangGraph 和 Agent 工程实践。
- 把分散的英文文档整理成中文章节。
- 沉淀 Agent 框架、运行时、工具调用、记忆、流式输出、前端集成、多 Agent 和部署观测等主题的学习笔记。
- 作为后续写作、培训、方案设计或项目落地时的知识底稿。

这些内容默认面向有基础 LLM 概念、希望理解 Agent 系统工程化路径的开发者。

## 目录结构

```text
.
├── DeepAgents/                 # Deep Agents 相关章节，当前预留
├── langchain/                  # LangChain 中文章节
├── langgraph/                  # LangGraph 中文章节
├── skills/
│   └── agent-web-to-book/      # 将 Agent 网页资料整理为中文书稿章节的工作规范
└── README.md
```

## 阅读路径

建议按下面顺序阅读：

1. `langchain/01-langchain-overview.md`
   先理解 LangChain 当前的 Agent harness 定位，以及 `create_agent` 的基本入口。
2. `langchain/02-langchain-install.md` 到 `langchain/15-langchain-middleware-custom.md`
   逐步掌握模型、消息、工具、结构化输出、middleware、guardrails 等核心能力。
3. `langgraph/01-langgraph-overview.md`
   理解 LangGraph 作为有状态 Agent 编排运行时要解决的问题。
4. `langgraph/02-langgraph-install.md` 到 `langgraph/18-langgraph-test.md`
   学习图、节点、状态、持久化、checkpoint、streaming、interrupt、subgraph 和测试。
5. `langchain/16-langchain-frontend-overview.md` 之后的前端、多 Agent、部署与观测章节
   用于补齐真实应用中的交互、协作、测试、部署和可观测性。
6. `langgraph/24-langgraph-frontend-overview.md` 之后的 API 与前端章节
   适合在需要更底层控制图执行、前端流式通道或 Functional API 时阅读。

## 内容规范

章节文件遵循以下约定：

- 使用中文解释主体内容，关键技术词保留英文，例如 Agent、LLM、Tool Calling、Memory、Workflow、Graph、MCP。
- 每个来源通常整理成一个 Markdown 章节文件。
- 文件名使用两位数字前缀，保证阅读顺序稳定，例如 `01-langchain-overview.md`。
- 章节结构倾向于包含导读、核心概念、机制说明、示例、工程启示和小结。
- 重要 API 名称、命令、配置项和代码示例应保持准确，不为了中文化而改写标识符。
- 当内容来自不同版本或不同抽象层，需要在章节中说明差异来源。

## 维护方式

新增章节时建议：

1. 先确认目标目录：`langchain/`、`langgraph/`、`DeepAgents/` 或新的主题目录。
2. 按当前阅读顺序选择下一个编号。
3. 使用简短、英文、无空格的 slug 命名文件。
4. 保持章节标题中的编号与文件顺序一致。
5. 更新 README 中的阅读路径或目录说明，如果新增内容改变了整体学习顺序。

如果要从网页、官方文档或教程继续整理章节，可以参考：

```text
skills/agent-web-to-book/SKILL.md
```

该规范定义了如何把 Agent 相关资料整理成中文书稿章节，包括来源处理、章节结构、文件命名和写作标准。

## 当前主题覆盖

### LangChain

`langchain/` 当前覆盖：

- overview、安装与 quickstart
- agents、models、messages、tools
- short-term memory、streaming、event streaming
- structured output、middleware、guardrails、runtime、context engineering、MCP
- frontend integrations
- human-in-the-loop、多 Agent、retrieval、long-term memory
- studio、testing、deployment、observability

### LangGraph

`langgraph/` 当前覆盖：

- overview、安装与 quickstart
- application structure、local server
- thinking in LangGraph、workflows and agents
- persistence、checkpointers、stores、fault tolerance
- event streaming、streaming、interrupts、time travel、memory、subgraphs
- testing、backward compatibility、studio、UI、deployment、observability
- frontend execution、自定义 stream channels
- Graph API、Functional API、Pregel

## 版本说明

本仓库是学习资料和书稿整理仓库，不是可直接运行的软件项目。章节内容可能依赖对应官方文档的版本和发布时间。涉及具体 API、模型名称、部署命令或平台能力时，应以章节中标注的来源和当前官方文档为准。
