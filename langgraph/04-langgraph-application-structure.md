# 第 4 章 LangGraph 应用结构：从图代码到可部署项目

## 导读

这一章对应 LangGraph 官方文档中的 Application structure 页面。前面的 Quickstart 解决的是“如何写出一个能运行的 LangGraph Agent”，而本章解决的是另一个工程问题：当这个 Agent 要进入部署环境时，项目应该如何组织，平台如何知道要加载哪个 graph，依赖从哪里安装，环境变量从哪里读取。

LangGraph 应用不是只有一段 graph 代码。一个可部署应用通常由 graph 实现、配置文件、依赖声明和环境变量组成。理解这些文件之间的关系，是把本地实验推进到 LangSmith Deployment 或其他部署环境的前提。

## 4.1 本章要解决的问题

当 Agent 还只是本地脚本时，开发者可以直接运行 Python 文件。但一旦要部署，运行平台需要明确知道：

| 问题 | 需要提供的信息 |
| --- | --- |
| 应用有哪些 graph | 在 `langgraph.json` 的 `graphs` 字段中声明。 |
| graph 代码在哪里 | 指向 Python 文件和变量，或指向构造 graph 的函数。 |
| 运行需要哪些依赖 | 通过 `requirements.txt`、`pyproject.toml` 等文件声明，并在配置中列出依赖。 |
| 运行需要哪些环境变量 | 本地可通过 `.env` 指定，生产环境通常由部署平台配置。 |
| 是否需要系统级依赖 | 可通过 `dockerfile_lines` 等配置补充。 |

因此，本章的重点不是某个算法，而是应用边界。它告诉读者：一个 LangGraph 项目进入生产时，必须把代码、依赖、配置和环境变量显式化。

## 4.2 LangGraph 应用由哪些部分组成

官方文档把一个 LangGraph 应用概括为四类组成部分：

| 组成部分 | 典型文件 | 作用 |
| --- | --- | --- |
| Graph 实现 | `my_agent/agent.py`、`nodes.py`、`state.py`、`tools.py` | 实现 Agent 的业务逻辑、状态、节点和工具。 |
| LangGraph 配置 | `langgraph.json` | 告诉运行平台依赖、graph 入口和环境变量位置。 |
| 依赖声明 | `requirements.txt` 或 `pyproject.toml` | 声明 Python 包依赖。 |
| 环境变量 | `.env` 或部署环境变量配置 | 提供 API key、服务地址、运行配置等外部参数。 |

这四类文件分别回答不同问题：代码做什么，平台如何加载，依赖如何安装，运行时参数从哪里来。

可以把它理解成一条部署链路：

```mermaid
flowchart LR
  A["Graph 代码\nnodes/state/tools/agent"] --> B["langgraph.json\n声明 graph 入口"]
  C["依赖文件\nrequirements.txt 或 pyproject.toml"] --> B
  D["环境变量\n.env 或部署平台配置"] --> B
  B --> E["LangSmith Deployment\n加载、运行、扩展 Agent"]
```

## 4.3 推荐的目录结构

官方文档给出两种常见目录结构，一种使用 `requirements.txt`，另一种使用 `pyproject.toml`。二者核心代码目录基本相同，差异主要在依赖管理文件。

一个典型项目结构可以写成：

```text
my-app/
├── my_agent/
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── tools.py
│   │   ├── nodes.py
│   │   └── state.py
│   ├── __init__.py
│   └── agent.py
├── .env
├── requirements.txt
└── langgraph.json
```

如果使用 `pyproject.toml`，结构则通常是：

```text
my-app/
├── my_agent/
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── tools.py
│   │   ├── nodes.py
│   │   └── state.py
│   ├── __init__.py
│   └── agent.py
├── .env
├── langgraph.json
└── pyproject.toml
```

这套结构传达了一个清晰的工程边界：

- `tools.py` 放工具函数。
- `nodes.py` 放 graph node 函数。
- `state.py` 放 graph state 定义。
- `agent.py` 放 graph 构建和导出逻辑。
- `langgraph.json` 放部署平台需要读取的配置。

这种拆分不是强制唯一结构，但它适合生产项目，因为每个文件职责明确，后续测试、维护和部署都更容易。

## 4.4 `langgraph.json` 的作用

`langgraph.json` 是 LangGraph 应用部署结构的核心。它是一个 JSON 配置文件，用于声明部署应用所需的依赖、graph、环境变量以及其他运行设置。

LangGraph CLI 默认会在当前目录查找名为 `langgraph.json` 的配置文件。这意味着当项目进入部署或本地服务运行阶段时，`langgraph.json` 就成为运行平台识别应用的入口。

官方示例展示了一个最小配置：

```json
{
  "dependencies": ["langchain_openai", "./your_package"],
  "graphs": {
    "my_agent": "./your_package/your_file.py:agent"
  },
  "env": "./.env"
}
```

这个配置可以拆成三部分理解：

| 字段 | 含义 |
| --- | --- |
| `dependencies` | 指定运行应用需要安装或加载的依赖，例如外部包和本地包。 |
| `graphs` | 声明部署后可用的 graph 名称，以及对应的 Python 路径和变量。 |
| `env` | 指定本地环境变量文件的位置。 |

最重要的是 `graphs` 字段。它把一个名字映射到一个 graph 入口，例如 `my_agent` 对应 `./your_package/your_file.py:agent`。这告诉平台：当用户请求这个 graph 时，应该从哪个文件加载哪个对象。

## 4.5 依赖声明：Python 包与系统依赖

LangGraph 应用通常依赖其他 Python 包。官方文档强调，依赖设置通常需要三类信息：

1. 项目目录中的依赖文件，例如 `requirements.txt`、`pyproject.toml` 或 `package.json`。
2. `langgraph.json` 中的 `dependencies` 字段，用于声明运行 LangGraph 应用所需的依赖。
3. 如果需要额外二进制文件或系统库，可以通过 `dockerfile_lines` 字段指定。

这一点对生产环境很重要。很多 Agent 示例只展示 Python 代码，但真实应用经常依赖：

- LLM provider SDK，例如 `langchain_openai`。
- 数据库客户端。
- 向量数据库 SDK。
- 内部业务包。
- 系统级库或命令行工具。

如果这些依赖没有被明确声明，应用在本地能跑，部署后却可能失败。Application structure 页面实际上是在提醒开发者：部署不是复制代码，部署需要完整描述运行环境。

## 4.6 Graph 入口：让平台知道要运行什么

`graphs` 字段用于声明部署应用中有哪些 graph 可用。每个 graph 都需要一个唯一名称，以及一个指向 graph 的路径。

官方文档说明，路径可以指向两类内容：

- 已经编译好的 graph。
- 一个用于创建 graph 的函数。

这给了开发者两种组织方式。如果 graph 构建过程简单，可以直接导出一个已编译对象。如果 graph 构建需要根据配置、环境变量或依赖初始化，可以导出一个函数，让运行时调用它来创建 graph。

工程上，graph 入口应该保持稳定。部署平台、测试代码和客户端可能都会依赖这个名称。如果随意改名或移动路径，就会造成部署配置失效。

因此，建议把 graph 入口集中在 `agent.py` 这样的文件里，并让 `langgraph.json` 指向这个稳定位置。

## 4.7 环境变量：本地与生产的分界

Application structure 页面提到：如果在本地使用部署版 LangGraph 应用，可以通过 `langgraph.json` 的 `env` 字段配置环境变量文件。生产部署时，通常应该在部署环境中配置环境变量。

这背后的原则是：`.env` 适合本地开发，不适合直接作为生产秘密管理方式。真实项目中的 API key、数据库连接串、模型 provider key、LangSmith 配置等都应该由部署平台或秘密管理系统提供。

可以这样划分：

| 场景 | 推荐方式 |
| --- | --- |
| 本地开发 | 使用 `.env`，并在 `langgraph.json` 中通过 `env` 指定。 |
| CI 测试 | 使用 CI secret 或测试环境变量。 |
| 生产部署 | 在部署环境中配置环境变量，不把敏感信息提交进仓库。 |

这也意味着 `.env` 应该通常被加入 `.gitignore`，仓库里可以提供 `.env.example` 来说明需要哪些变量，但不应该提交真实密钥。

## 4.8 从 Quickstart 到可部署应用的结构变化

Quickstart 中的 calculator agent 可以写在一个文件里，因为它的目标是教学。但当应用走向生产，结构应该发生变化。

可以把演进过程理解为：

| 阶段 | 代码组织 | 适合场景 |
| --- | --- | --- |
| 单文件脚本 | 所有工具、节点、状态和 graph 构建写在一起 | 入门学习、临时实验 |
| 模块化应用 | `tools.py`、`nodes.py`、`state.py`、`agent.py` 分离 | 可维护项目、团队协作 |
| 可部署应用 | 增加 `langgraph.json`、依赖文件、环境变量配置 | LangSmith Deployment 或生产运行 |

这个演进过程很自然。先用 Quickstart 理解机制，再用 Application structure 把机制整理成可部署项目。

## 4.9 本章在整组资料中的位置

前面几章分别讲了 LangGraph 的定位、安装和第一个 Agent。到本章为止，读者开始进入生产工程视角：一个 Agent 不只是能运行，还要能被部署平台识别、加载、安装依赖、读取环境变量，并在部署环境中运行。

本章为后续 Test、Backward compatibility、LangSmith Studio、Deployment 和 Observability 铺路。因为这些主题都依赖一个前提：项目结构清晰，配置入口明确，graph 和依赖能够被平台稳定发现。

## 本章小结

LangGraph 应用通常由 graph 代码、`langgraph.json`、依赖文件和环境变量组成。`langgraph.json` 是部署配置的核心，它声明 dependencies、graphs 和 env 等信息；graph 入口告诉平台要加载哪个 Agent；依赖文件保证运行环境可复现；环境变量则把 API key 和运行配置从代码中分离出来。

从工程角度看，Application structure 页面真正强调的是可部署性。只有当代码、依赖、配置和环境变量都被明确表达时，LangGraph Agent 才能从本地示例变成可运行、可维护、可部署的应用。

## 参考资料

- LangChain Docs: [Application structure](https://docs.langchain.com/oss/python/langgraph/application-structure)
- LangChain Docs: [Deployment](https://docs.langchain.com/oss/python/langgraph/deployment)
- LangChain Docs: [LangGraph configuration file reference](https://langchain-ai.github.io/langgraph/cloud/reference/cli/#configuration-file)
