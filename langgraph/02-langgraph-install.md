# 第 2 章 安装 LangGraph：从运行时到模型集成

## 导读

这一章对应 LangGraph 官方文档中的 Install 页面。它本身很短，但在学习路径中很重要，因为它揭示了 LangGraph 的一个关键设计：LangGraph 负责 Agent 的编排运行时，而模型访问、工具定义和 provider 集成通常由其他包配合完成。

因此，安装 LangGraph 不是简单地执行一条命令，而是在搭建一个分层的 Agent 开发环境：先安装 orchestration runtime，再根据需要安装 LangChain 和具体模型供应商的集成包。

## 2.1 本章要解决的问题

学习 LangGraph 时，很多人会自然地期待“安装一个包就能完成所有事情”。但 LangGraph 的定位决定了它不会把所有模型供应商、工具生态和上层 Agent 抽象都打包进一个库里。

这一章要解决的问题是：

| 问题 | 回答 |
| --- | --- |
| 最基础需要安装什么 | 安装 `langgraph`。 |
| 为什么文档还安装 `langchain` | 文档示例通常用 LangChain 来访问 LLM 和定义 tools。 |
| Python 版本有什么要求 | 安装 LangChain 时文档提示需要 Python 3.10+。 |
| 具体模型 provider 怎么接入 | 需要额外安装对应 provider package，并参考 integrations 页面。 |
| 这说明 LangGraph 的什么定位 | LangGraph 是编排运行时，不是把所有模型和工具集成塞在一起的全家桶。 |

## 2.2 安装基础 LangGraph 包

官方文档给出的基础安装命令是：

```bash
pip install -U langgraph
```

这里的 `-U` 表示 upgrade，即安装或升级到可用的新版本。对于刚开始学习 LangGraph 的读者，这一步提供的是 LangGraph 的核心能力：构建 graph、定义 state、编排节点和边，并使用 LangGraph 的运行时能力来执行 Agent 流程。

在工程上，可以把这一步理解为安装“执行图运行时”。它让你能够写 LangGraph 程序，但并不意味着你已经完成了所有模型、工具和外部服务的集成。

## 2.3 为什么通常还要安装 LangChain

官方文档接着说明：使用 LangGraph 时，通常还需要访问 LLM 并定义 tools。你可以用任何自己认为合适的方式完成这件事，但文档示例会使用 LangChain。

安装 LangChain 的命令是：

```bash
pip install -U langchain
# Requires Python 3.10+
```

这句话背后的工程含义是：LangGraph 和 LangChain 是分层互补的关系。LangGraph 负责编排和状态流转，LangChain 则提供大量模型、工具和 Agent 相关组件。

可以这样理解二者职责：

| 包 | 主要职责 | 在 Agent 系统中的位置 |
| --- | --- | --- |
| `langgraph` | 定义和运行有状态 graph | 编排运行时层 |
| `langchain` | 访问 LLM、定义 tools、使用常见 LLM 应用组件 | 模型与工具组件层 |

这种分层让 LangGraph 可以保持底层、可控和通用，而不是被某一种模型调用方式绑定。

## 2.4 Provider 包需要单独安装

如果要使用具体的 LLM provider，比如 OpenAI、Anthropic、Google、Azure 或其他模型服务，通常还需要安装对应的 provider package。官方文档没有在 Install 页面列出所有 provider，而是让读者参考 integrations 页面。

这点对工程实践很重要，因为 provider 集成经常有自己的依赖、认证方式、环境变量和版本变化。把这些集成都塞进 `langgraph` 本体，会让安装变重，也会增加不必要的依赖冲突。

更合理的安装思路是按需添加：

```text
基础运行时：langgraph
通用组件层：langchain
具体 provider：按模型供应商选择安装
```

这样做的好处是：

- 项目依赖更清晰。
- 没有用到的 provider 不会进入依赖树。
- 模型供应商变更时，可以更局部地调整集成层。
- LangGraph 的运行时逻辑不会和某个 provider 强绑定。

## 2.5 工程上的安装建议

如果这是一个真实项目，而不是临时试验，建议不要只在全局 Python 环境里直接安装。更稳妥的方式是为项目创建独立虚拟环境，并把依赖写入项目依赖文件。

一个典型流程可以是：

```bash
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

pip install -U langgraph langchain
```

如果你后续确定要使用某个模型供应商，再安装对应 provider 包。这样可以保持初始环境足够小，也方便排查依赖问题。

在团队项目中，还应该把 Python 版本、依赖版本和环境变量要求写清楚。尤其是 provider API key、LangSmith tracing 配置、代理网络设置等，不应该只停留在个人机器的 shell 历史里。

## 2.6 本章在整组资料中的位置

Overview 章节解释了 LangGraph 为什么存在：它要解决长时间运行、有状态、可恢复、可观察的 Agent 编排问题。本章则进入实践入口：如何把 LangGraph 放进 Python 环境。

但它仍然只是入口。安装完成后，下一步应该进入 Quickstart，通过最小示例理解 `StateGraph`、node、edge、state 和 `invoke` 等基础概念。也就是说，本章的目标不是让读者掌握 LangGraph，而是让读者建立正确的依赖边界：

- `langgraph` 提供 graph runtime。
- `langchain` 常用于模型和工具集成。
- provider package 按实际模型服务单独安装。

## 本章小结

安装 LangGraph 的基础命令是 `pip install -U langgraph`。在官方文档的学习路径中，通常还会安装 `langchain`，因为示例会用它来访问 LLM 和定义 tools。具体模型供应商的包不包含在基础安装里，需要根据 integrations 页面按需安装。

这套安装方式反映了 LangGraph 的架构定位：它是 Agent 的 orchestration runtime，而不是模型供应商集成包合集。理解这个边界，有助于后续学习时把“运行时编排”“模型访问”“工具定义”“provider 配置”分开看待。

## 参考资料

- LangChain Docs: [Install LangGraph](https://docs.langchain.com/oss/python/langgraph/install)
- LangChain Docs: [Integrations](https://docs.langchain.com/oss/python/integrations)
