# 第 41 章 Skills：让单 Agent 按需加载专业能力

## 导读

这一章对应 LangChain 官方文档中的 Multi-agent / Skills 页面。前两章分别讲了 Subagents 和 Handoffs：前者把专门 Agent 包装成工具，由主 Agent 统一调度；后者通过状态变量切换当前阶段或活跃 Agent。Skills 则更轻量。它不一定引入多个 Agent，而是让一个 Agent 在需要时加载专门 prompt、领域知识、schema、模板或资源说明。

Skills 模式的核心是 progressive disclosure，中文可以理解为“渐进式披露”。Agent 一开始不需要把所有专业知识都放进上下文窗口，而是在任务需要某个专业能力时，通过 tool call 加载对应 skill。加载后，skill 的 prompt 和上下文进入当前对话，帮助同一个 Agent 以更专业的方式完成任务。

因此，Skills 的定位很清楚：它比普通 prompt 更结构化，比完整 subagent 更轻；它适合一个 Agent 拥有很多可能的专门能力，但每次只需要其中一小部分的场景。

## 41.1 本章要解决的问题

一个通用 Agent 往往需要处理多种任务：写 SQL、审法律合同、改 Python、生成营销文案、分析报表、读产品文档。如果把所有能力说明、格式要求、示例、注意事项都写进 system prompt，Agent 的上下文会迅速膨胀。

上下文膨胀会带来几个问题。

首先是 token 成本。每次模型调用都要处理大量本轮任务并不需要的说明。其次是注意力污染。模型可能在不相关的规则之间摇摆，或者把法律审查规则误用到 SQL 编写任务。再次是维护困难。不同团队维护的能力说明混在一个巨大 prompt 中，很难独立更新和测试。

Skills 模式解决的是这个问题：把专门能力打包成可调用 skill，只在需要时加载。

可以把它理解为 Agent 的“按需说明书”。Agent 先知道有哪些 skill 可用；当任务需要某个能力时，它调用 `load_skill`，拿到该 skill 的详细 prompt 和上下文；然后再基于这些信息继续完成任务。

## 41.2 Skills 的关键特征

LangChain 文档列出了 Skills 的几个关键特征，可以整理如下。

| 特征 | 含义 | 工程影响 |
| --- | --- | --- |
| Prompt-driven specialization | Skill 主要由专门 prompt 定义 | 它不是完整 Agent，而是行为说明和知识包 |
| Progressive disclosure | 根据上下文或用户需求按需加载 | 减少初始上下文，提高相关性 |
| Team distribution | 不同团队可以独立维护 skills | 适合组织级能力库 |
| Lightweight composition | 比 full sub-agent 更轻 | 调用成本低，结构简单 |
| Reference awareness | Skill 可以引用脚本、模板和资源 | 大文件和资产不必一开始进入上下文 |

这些特征共同说明：Skill 的主要价值不是执行工具，而是组织上下文。它让 Agent 知道“我可以在需要时读取某种专业能力说明”，而不是让模型一开始背下所有细节。

## 41.3 Skills 与 Subagents、Handoffs 的区别

Skills 常被放在 multi-agent 章节里，但它并不一定是多 Agent 架构。它更像单 Agent 能力扩展机制。

| 模式 | 控制权 | 是否新增 Agent | 主要解决什么 |
| --- | --- | --- | --- |
| Skills | 同一个 Agent 保持控制 | 通常不新增 | 按需加载专业 prompt 和知识 |
| Subagents | 主 Agent 委托子 Agent | 是 | 上下文隔离、专家执行、集中合成 |
| Handoffs | 当前阶段或活跃 Agent 切换 | 可以是单 Agent 或多 Agent | 多阶段对话、直接用户互动 |
| Router | 先分类再分发 | 可以是多个处理器 | 清晰分类、并行分发 |

如果你只是需要让一个 Agent 在写 SQL 时知道 SQL 规范，在审合同时知道审查清单，Skills 就足够。没有必要创建 SQL subagent 和 legal subagent。

如果这些能力需要独立工具、独立记忆、复杂内部流程或并行执行，就可能需要 Subagents。如果用户会持续与某个专家状态交互，就可能需要 Handoffs。

## 41.4 基本实现：用 load_skill 按需加载能力

LangChain 文档给出的基础实现是创建一个 `load_skill` tool。这个工具接收 `skill_name`，返回对应 skill 的 prompt 和上下文。

```python
from langchain.tools import tool
from langchain.agents import create_agent

@tool
def load_skill(skill_name: str) -> str:
    """Load a specialized skill prompt.

    Available skills:
    - write_sql: SQL query writing expert
    - review_legal_doc: Legal document reviewer

    Returns the skill's prompt and context.
    """
    # Load skill content from file/database
    ...

agent = create_agent(
    model="gpt-5.5",
    tools=[load_skill],
    system_prompt=(
        "You are a helpful assistant. "
        "You have access to two skills: "
        "write_sql and review_legal_doc. "
        "Use load_skill to access them."
    ),
)
```

这段代码的关键不在 `load_skill` 函数本身，而在能力披露方式。Agent 初始 system prompt 只知道有两个 skill：`write_sql` 和 `review_legal_doc`。真正的 SQL 写作规则或法律审查清单不会预先塞进上下文，只有当模型判断需要时才加载。

这就是 progressive disclosure 的最小形态：先披露目录，再按需披露内容。

## 41.5 Skill 应该包含什么

一个好的 skill 不只是几句 prompt。它应该让 Agent 在加载后立刻知道如何完成某类任务。

常见内容包括：

| 内容类型 | 作用 |
| --- | --- |
| 任务定义 | 这个 skill 适合处理什么问题 |
| 使用边界 | 什么时候应该使用，什么时候不应该使用 |
| 行为规则 | 加载后 Agent 应遵循的专业要求 |
| 输入要求 | 用户或上下文需要提供哪些信息 |
| 输出格式 | 最终结果应怎样组织 |
| 示例 | 典型输入输出或反例 |
| 资源引用 | 相关脚本、模板、schema、文档路径 |
| 失败处理 | 信息不足、权限不足、风险过高时怎么办 |

例如，一个 `write_sql` skill 不应只写“你是 SQL 专家”。它应该说明目标数据库类型、表结构获取方式、安全限制、是否允许写操作、如何处理模糊需求、如何返回 SQL 与解释、是否需要先询问澄清问题。

Skill 的目标是让一个通用 Agent 在加载后短暂变成某个领域的专业操作者。

## 41.6 Progressive Disclosure：先目录，后内容，再资源

Skills 模式与 Agent Skills、`llms.txt` 的思想一致：不要把所有文档一次性喂给模型，而是先给模型一个可发现目录。模型根据任务需要，逐步读取更具体的内容。

在 Skills 中，可以把 progressive disclosure 设计成三层。

| 层级 | 披露内容 | 示例 |
| --- | --- | --- |
| Skill index | 有哪些 skill，每个 skill 何时使用 | `write_sql`、`review_legal_doc` |
| Skill prompt | 某个 skill 的详细说明 | SQL 生成规则、合同审查清单 |
| Skill references | skill 提到的脚本、模板、schema 或长文档 | `schema.sql`、`review_template.md` |

这样的好处是上下文更经济。模型一开始只看到 skill 名称和简短描述；当任务真的需要 SQL 时，才加载 SQL skill；如果 SQL skill 又提到数据库 schema，模型再根据需要读取 schema。

这比把所有说明塞进 system prompt 更可控，也更适合大型知识库和团队维护的能力库。

## 41.7 Team Distribution：让团队独立维护能力

LangChain 文档把 team distribution 列为 Skills 的关键特征。原因很直接：企业里的能力往往由不同团队维护。

例如：

- 数据团队维护 SQL 和报表分析 skill。
- 法务团队维护合同审查 skill。
- 安全团队维护安全评审 skill。
- 客服团队维护工单处理 skill。
- 前端团队维护 UI 设计与组件规范 skill。

如果所有规则写在一个巨大的 prompt 中，每次修改都需要协调整个 Agent 配置。Skills 让每个团队可以独立维护自己的 skill 文件、模板和引用资源。主 Agent 只需要知道这些 skills 的名称、描述和加载方式。

这也带来治理要求。组织级 skills 应该有版本、owner、测试样例和变更记录。否则 skill 库越大，越容易出现重复、冲突和过期说明。

## 41.8 Reference Awareness：Skill 不必把所有资源直接放进 prompt

Reference awareness 是 Skills 模式中很实用的一点。每个 skill 只有一个 prompt，但这个 prompt 可以引用其他资产的位置，并告诉 Agent 什么时候应该使用这些资产。

例如，一个 `frontend_design` skill 可以写：

```text
When implementing dashboard layouts, read references/dashboard-layout.md.
When generating Tailwind classes, use templates/component-patterns.md.
When checking accessibility, run scripts/check-a11y.js if available.
```

这些引用的文件不需要在加载 skill 时全部进入上下文。Skill 只告诉 Agent：这些资源存在，什么时候该读。只有当任务真的需要相关资源时，Agent 再读取它们。

这对大型项目很重要。脚本、模板、schema、示例输出、长规范文档都可能很大。Reference awareness 让 skill 成为入口，而不是把整个知识库复制进一次模型调用。

## 41.9 Dynamic Tool Registration：加载 skill 后改变可用工具

文档提到，自定义实现可以把 progressive disclosure 与 state management 结合，在加载 skill 后动态注册新 tools。

例如，加载 `database_admin` skill 时，不仅返回数据库管理 prompt，还可以让 Agent 获得 `backup`、`restore`、`migrate` 等数据库专用工具。这样，工具集也可以随着 skill 加载而改变。

这与 Handoffs 章节中的状态驱动能力切换有相似之处：工具调用更新 state，middleware 根据 state 改变 Agent 的可用 tools。

一个可能的设计是：

1. `load_skill("database_admin")` 返回数据库管理说明。
2. 同时通过 `Command(update=...)` 把 `active_skills=["database_admin"]` 写入 state。
3. Middleware 读取 `active_skills`，为后续模型调用暴露数据库管理 tools。
4. 当任务结束或切换 skill 时，从 state 中移除相关能力。

这种设计比静态暴露所有 tools 更安全。Agent 只有在明确进入某个 skill 后，才看到对应的高风险工具。

## 41.10 Hierarchical Skills：把大型能力库组织成树

如果 skill 数量很多，可以使用 hierarchical skills。也就是一个高层 skill 再暴露下级 skill。

例如：

```text
data_science
  - pandas_expert
  - visualization
  - statistical_analysis
```

用户问“帮我分析这个 CSV 并画趋势图”时，Agent 可能先加载 `data_science`，得到数据科学任务的总体方法；随后根据具体需要加载 `pandas_expert` 处理数据清洗，再加载 `visualization` 生成图表。

层级结构的好处是减少初始搜索空间。Agent 不需要一开始看到几十个细粒度 skill，而是先看到几个大类。进入大类后，再发现更具体的能力。

但层级也会带来路由复杂度。Skill 目录要清楚，否则模型可能在父 skill 和子 skill 之间反复加载，或者加载过多不必要内容。设计层级时，应让每一级都有明确职责。

## 41.11 Skills 的状态与上下文生命周期

加载 skill 后，skill 内容通常会进入当前对话上下文。这带来一个问题：skill 什么时候失效？

如果用户连续做同类任务，保留 skill 是有价值的。例如用户先说“帮我写一个查询订单的 SQL”，再说“再按国家分组”，`write_sql` skill 仍然相关。

但如果用户从 SQL 切换到法律合同审查，旧 skill 可能变成干扰。模型可能把 SQL 输出格式或安全规则误用到新任务中。

因此，Skills 系统需要考虑 skill 生命周期：

| 策略 | 适合场景 | 风险 |
| --- | --- | --- |
| 永久保留已加载 skill | 同一会话聚焦一个领域 | 上下文累积，跨领域污染 |
| 按任务清理 | 明确任务边界的工作流 | 需要判断任务是否结束 |
| 用 state 标记 active skills | 多阶段或多领域系统 | 需要 middleware 管理 |
| 每次按需重新加载 | 成本较低、技能内容短 | 重复加载带来额外调用 |

工程上可以把 skill 视为短期上下文，而不是长期记忆。它用于当前任务或当前领域阶段，任务结束后应当能被清理、摘要或失活。

## 41.12 Skills 的安全边界

Skills 看起来只是 prompt，但它们会影响 Agent 行为，因此也需要安全治理。

第一，skill 来源要可信。如果 skill 可以被任意用户上传，它就可能成为 prompt injection 的入口。第二，skill 不能越权暴露工具。加载某个文案写作 skill，不应该顺带获得数据库删除工具。第三，skill 引用资源时要注意路径和权限，避免让 Agent 读取不该读取的文件。

对于高风险 skill，例如数据库管理、生产运维、法务审核、财务操作，建议配合这些措施：

- skill 文件有 owner 和 review 流程；
- tool registration 受权限控制；
- 高风险工具配合 Human-in-the-loop；
- skill 加载和工具调用都记录审计日志；
- 引用资源路径限制在允许目录；
- skill 内容有测试样例，防止变更后行为漂移。

Skills 不是安全机制本身。它只是组织能力和上下文的方式。安全仍然需要 Guardrails、Runtime 权限、HITL、工具层校验和审计日志共同承担。

## 41.13 Skills 适合与不适合的场景

Skills 适合：

- 一个 Agent 需要很多可能的专门知识，但每次只用一部分。
- 专门能力主要是 prompt、规则、schema、模板和参考资料。
- 不同团队需要独立维护能力说明。
- 任务不需要强制流程约束。
- 不需要并行执行多个专家。
- 想用比 subagent 更轻的方式扩展能力。

Skills 不适合：

- 每个领域需要独立记忆、独立工具循环和复杂内部推理。
- 多个领域需要并行执行后合成结果。
- 用户需要与某个专家持续对话并保留活跃 Agent 状态。
- 业务流程有强顺序约束，必须用状态机保证。
- 加载 skill 后必须执行高风险动作但没有权限控制。

可以记住一个简单判断：如果你要加载的是“如何做某类任务的说明”，用 Skills；如果你要调用的是“一个会独立完成复杂任务的执行者”，用 Subagents；如果你要切换“当前和用户对话的阶段或角色”，用 Handoffs。

## 41.14 实现检查表

设计 Skills 系统时，可以按下面顺序检查。

| 检查项 | 推荐判断 |
| --- | --- |
| 是否适合 Skill | 专业能力主要是 prompt、知识和资源引用，而不是复杂执行流程 |
| Skill 名称是否清晰 | 名称要短、稳定、可路由 |
| Skill 描述是否准确 | 明确何时使用、何时不使用 |
| Skill 内容是否完整 | 包含任务定义、行为规则、输入要求、输出格式和失败处理 |
| 是否需要引用资源 | 大文档、脚本、模板只写引用，不直接塞进 prompt |
| 是否需要层级结构 | skill 数量多时用父子层级降低发现成本 |
| 是否需要动态工具 | 加载后才暴露领域专用 tools |
| 生命周期是否明确 | 任务结束后 skill 是否保留、清理或失活 |
| 是否有 owner | 组织级 skill 应有人维护和评审 |
| 是否有安全控制 | 高风险 skill 要配合权限、HITL 和审计 |
| 是否可测试 | 每个 skill 应有典型任务和预期输出样例 |

Skills 的价值来自“轻量但可治理”。如果 skill 只是随手写的一段 prompt，它很快会变成不可维护的提示词碎片；如果 skill 有清晰边界、引用资源、测试样例和加载策略，它就可以成为 Agent 系统中稳定复用的能力单元。

## 本章小结

Skills 是一种让单 Agent 按需加载专业能力的模式。它主要通过 prompt-driven specialization 和 progressive disclosure 工作：Agent 一开始只知道有哪些 skills，可在任务需要时调用 `load_skill`，把具体 prompt、领域知识、schema、模板或资源说明加载进上下文。

本章最重要的判断有三点。第一，Skills 不是完整 subagent，它更适合轻量专业化和上下文组织。第二，Skills 的核心价值是渐进式披露：先让 Agent 看到能力目录，再按需加载具体说明和引用资源。第三，Skills 也需要工程治理，包括动态工具注册、层级结构、生命周期管理、权限控制和测试样例。

读完这一章后，读者应该能判断什么时候用 Skills 而不是 Subagents 或 Handoffs，也能设计一个可维护的 skill：名称清晰、描述准确、内容完整、资源按需引用，并且在安全和生命周期上有明确边界。

## 参考资料

- LangChain Docs: Skills  
  https://docs.langchain.com/oss/python/langchain/multi-agent/skills
- Agent Skills  
  https://agentskills.io/
- llms.txt  
  https://llmstxt.org/
- LangChain Skills repository  
  https://github.com/langchain-ai/langchain-skills
- LangChain Docs: Multi-agent  
  https://docs.langchain.com/oss/python/langchain/multi-agent
- LangChain Docs: Subagents  
  https://docs.langchain.com/oss/python/langchain/multi-agent/subagents
- LangChain Docs: Handoffs  
  https://docs.langchain.com/oss/python/langchain/multi-agent/handoffs
