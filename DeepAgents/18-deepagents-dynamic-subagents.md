# 第 18 章 Dynamic Subagents：用代码调度子 Agent 的工作流模式

## 导读

这一章对应 Deep Agents 官方文档中的 Dynamic subagents 页面。前面两章分别讲了同步 subagents 和 async subagents：前者像一次阻塞式委派，后者像后台任务管理。本章讨论第三种形态：让 Agent 在 interpreter 中写代码，通过全局 `task()` 函数动态创建和调度 subagents。

Dynamic subagents 适合批量、循环、递归、分支和 fan-out/fan-in 工作流。主 Agent 不需要手工发出一个个 `task` tool call，而是可以生成一段 JavaScript orchestration code，在代码中遍历文件、任务、URL 或实体列表，按需启动多个 subagent，并把结果聚合回来。

需要注意，官方文档把 interpreter runtime 标记为 beta。Dynamic subagents 很强，但也更接近程序化编排系统：你需要考虑执行环境、权限、限流、审批、trace、错误恢复和上下文膨胀。本章会把页面内容整理成一套可落地的设计指南。

## 18.1 本章要解决的问题

普通 subagent 委派适合一两个明确子任务。但有些任务天然需要程序化调度：

- 审查目录中的每个文件；
- 对 50 个客户工单逐个分类；
- 对多个候选方案分别做研究，再统一比较；
- 对一组 URL 做并行分析；
- 对仓库中的模块递归扫描；
- 按任务结果继续扩展下一批子任务。

如果让主 Agent 手动发起每个子任务，工具调用会非常冗长，主上下文也会混入大量中间调度信息。Dynamic subagents 把调度逻辑放进 interpreter 代码中，让主 Agent 用程序表达 workflow。

## 18.2 Dynamic subagents 的核心机制

Dynamic subagents 依赖两个前提：

1. Agent 配置了 subagents；
2. Agent 配置了 `CodeInterpreterMiddleware`。

当这两个条件同时满足时，Deep Agents 会在 interpreter runtime 中暴露一个全局 `task()` 函数。Agent 可以写 JavaScript 代码调用 `task()`，动态创建 subagent execution。

简化理解：

```mermaid
flowchart LR
    User["用户请求 workflow"] --> Agent["主 Agent"]
    Agent --> Code["生成 orchestration code"]
    Code --> Interpreter["QuickJS interpreter"]
    Interpreter --> Task["全局 task()"]
    Task --> Sub1["Subagent A"]
    Task --> Sub2["Subagent B"]
    Task --> SubN["Subagent N"]
    Sub1 --> Results["结果集合"]
    Sub2 --> Results
    SubN --> Results
    Results --> Agent
    Agent --> Answer["综合回答"]
```

这和普通 `task` tool 的关键差异是：普通委派由模型逐次发工具调用；dynamic 模式由模型写代码，让代码在 interpreter 内进行批量调度。

## 18.3 启用方式

首先安装 QuickJS 支持：

```bash
pip install -U "deepagents[quickjs]"
```

然后创建 Agent，添加 subagents 和 `CodeInterpreterMiddleware`：

```python
from deepagents import create_deep_agent
from langchain_quickjs import CodeInterpreterMiddleware

agent = create_deep_agent(
    model="openai:gpt-5.5",
    subagents=[
        {
            "name": "reviewer",
            "description": "Reviews code for security issues, citing lines and severity",
            "system_prompt": (
                "You are a security-focused code reviewer. "
                "Report issues with line numbers and severity."
            ),
        }
    ],
    middleware=[CodeInterpreterMiddleware()],
)
```

只要同时存在 subagents 和 interpreter middleware，dynamic subagent dispatch 默认启用。

如果你想保留 code interpreter，但禁止在代码中调度 subagents，可以显式关闭：

```python
middleware=[
    CodeInterpreterMiddleware(subagents=False),
]
```

这种开关适合安全敏感场景：允许 Agent 执行局部计算，但不允许它在 interpreter 内批量 fan out 子任务。

## 18.4 `task()` 的语义

Dynamic subagents 在 interpreter 中暴露的 `task()` 是一个全局函数。它的作用是启动指定 subagent，并把任务说明传给它。

概念上可以理解为：

```javascript
const result = await task("reviewer", "Review src/auth.py for security issues");
```

真实参数形式应以当前版本文档和 runtime 为准，因为 interpreter runtime 仍处于 beta。重要的不是具体语法细节，而是它的语义：

- 从代码中选择 subagent；
- 传入任务说明；
- 等待子 Agent 完成；
- 返回子 Agent 的结果；
- 允许在循环、条件、聚合逻辑中使用。

这让 Agent 可以写类似下面的 orchestration 逻辑：

```javascript
const files = ["src/auth.py", "src/api.py", "src/db.py"];
const results = [];

for (const file of files) {
  const result = await task("reviewer", `Review ${file} for security issues`);
  results.push({ file, result });
}

return results;
```

这段代码表达了一个批量文件审查流程。主 Agent 不需要在对话上下文中展开每个工具调用的细节，只需要拿到聚合结果。

## 18.5 为什么 “workflow” 是触发信号

官方文档提到，“workflow” 这个词是一个有用触发器。原因是 interpreter prompt 会把 workflow 理解为需要程序化编排的信号。

例如，用户说：

```text
Run a workflow that reviews every file in src/routes/ and summarizes the top risks.
```

相比 “review this code”，这个请求更明确地表示：

- 需要遍历一组对象；
- 每个对象要执行相似步骤；
- 需要聚合结果；
- 可能适合用代码控制流程。

因此，如果你希望 Agent 使用 dynamic subagents，可以在用户指令或 system prompt 中明确使用 workflow、batch、for each、fan out、parallel review、aggregate 等词。

如果你不希望使用 dynamic subagents，应避免用这类词，或在 system prompt 中要求只使用普通工具调用。

## 18.6 典型模式一：批量文件审查

动态子 Agent 最自然的场景是批量文件处理。例如安全审查：

1. 主 Agent 用 `glob` 找出目标文件；
2. interpreter 代码循环文件列表；
3. 对每个文件调用 `task("reviewer", ...)`；
4. 收集结果；
5. 主 Agent 综合高风险问题。

这种模式的优势是上下文干净。每个 reviewer 子 Agent 可以读取自己的文件、分析细节、返回摘要。主 Agent 只看到每个文件的结论，而不是所有文件的全文和中间推理。

适合批量审查的子 Agent system prompt 应包含：

- 检查范围；
- 是否允许读取相关文件；
- 输出格式；
- 风险等级定义；
- 必须引用文件路径和行号；
- 不要返回完整源码。

## 18.7 典型模式二：多来源研究

研究任务也适合 dynamic subagents。例如，用户要求比较多个框架或供应商时，可以让多个 researcher 子 Agent 并行收集资料：

```javascript
const topics = ["LangGraph", "CrewAI", "AutoGen", "OpenAI Agents SDK"];
const results = [];

for (const topic of topics) {
  const report = await task(
    "researcher",
    `Research ${topic}. Focus on architecture, use cases, and limitations.`
  );
  results.push({ topic, report });
}

return results;
```

主 Agent 随后负责 cross-topic synthesis，而不是自己承担所有搜索。这样能减少检索上下文污染，也能让每个子任务聚焦在一个主题上。

需要注意，研究类 dynamic subagents 很容易产生大量文本结果。应要求 subagent 返回结构化摘要、引用来源和未确定点，而不是返回所有搜索结果。

## 18.8 典型模式三：分支探索与方案评估

有些任务需要对多个方案进行独立探索，再统一评估。例如：

- 三种架构方案比较；
- 多个 bug 根因假设验证；
- 几个支付 provider 集成方案评估；
- 多条 prompt 改写策略对比。

Dynamic subagents 可以让每个子 Agent 探索一个方向，互不污染上下文：

```javascript
const hypotheses = [
  "The issue is caused by stale cache",
  "The issue is caused by auth token refresh failure",
  "The issue is caused by database migration mismatch",
];

const analyses = [];
for (const h of hypotheses) {
  analyses.push(await task("investigator", `Evaluate this hypothesis: ${h}`));
}

return analyses;
```

主 Agent 最后比较证据强弱，选择最可能方案。这种模式避免一个假设的上下文影响另一个假设。

## 18.9 与同步 subagents 的区别

Dynamic subagents 底层仍然使用同步 subagent execution，但调度发生在 interpreter 代码中。

| 维度 | 普通同步 subagent | Dynamic subagent |
| --- | --- | --- |
| 调用方式 | 模型直接调用 `task` tool | 模型写代码，在 interpreter 中调用 `task()` |
| 适合任务 | 单个或少量明确子任务 | 批量、循环、递归、fan-out/fan-in |
| 调度逻辑 | 对话中的工具调用序列 | JavaScript 程序 |
| 可读性 | 工具调用易追踪 | 需要查看代码和子任务 trace |
| 风险 | 较低 | 更高，需要控制代码执行和任务数量 |

因此，dynamic subagents 不是替代普通 subagents，而是处理批量编排的高级模式。

## 18.10 与 async subagents 的区别

Dynamic subagents 和 async subagents 都能处理多个子任务，但目标不同。

| 维度 | Dynamic subagents | Async subagents |
| --- | --- | --- |
| 生命周期 | 通常在一次 interpreter 执行中完成 | 后台运行，可跨用户回合 |
| 用户交互 | 主 Agent 等待 workflow 结果 | 启动后返回 task ID，可稍后检查 |
| 中途 steering | 不适合 | 支持 update/cancel/check |
| 适合场景 | 批量处理、代码式编排 | 长时间后台任务 |
| 状态管理 | 主要在当前 run/interpreter 中 | 独立 thread 和 run |

如果任务需要用户稍后检查或取消，使用 async subagents。如果任务只是需要在当前 run 中批量 fan out 并聚合，使用 dynamic subagents。

## 18.11 Beta 限制与版本风险

官方文档明确说明，interpreter runtime 仍处于 beta，API 可能变化。生产使用时需要谨慎。

这意味着：

- 不应把未测试的动态编排直接暴露给高风险工作流；
- 应在 eval 中覆盖 interpreter + subagents 的实际行为；
- 不应依赖未文档化的 `task()` 参数细节；
- 应固定依赖版本，避免自动升级破坏 runtime；
- 应准备禁用 `CodeInterpreterMiddleware(subagents=False)` 的回退路径。

Dynamic subagents 特别适合内部工具、受控任务和需要高效率批量处理的场景。面向外部用户时，应先设计权限、限流和审计。

## 18.12 安全边界：代码解释器 + 子 Agent 是高权限组合

Dynamic subagents 同时引入两种能力：代码执行和子 Agent 调度。两者叠加后，风险比普通工具调用更高。

需要重点控制：

- interpreter 能否访问网络；
- interpreter 能否读取或写入文件；
- `task()` 能启动哪些 subagents；
- 单次 workflow 能启动多少 subagent；
- 子 Agent 能访问哪些 tools 和 paths；
- 子 Agent 是否能再启动其他 subagents；
- 输出是否会泄漏敏感信息；
- 高风险工具是否需要 HITL。

建议做法：

- 为子 Agent 配置最小工具集；
- 为文件访问配置 permissions；
- 对危险写入和外发工具配置 `interrupt_on`；
- 对 dynamic workflow 设置任务数量上限；
- 对大结果要求写入文件并返回摘要；
- 用 trace 监控每个子任务。

## 18.13 可观测性：不仅看最终回答，还要看编排代码

Dynamic subagents 的调试不能只看最终答案。你需要观察三类信息：

1. Agent 生成的 orchestration code；
2. `task()` 调用了哪些 subagents、多少次、传入什么任务；
3. 每个 subagent 的 trace、工具调用和返回结果。

如果结果不好，原因可能有很多：

- Agent 生成的循环条件错了；
- 文件列表不完整；
- 同一个子 Agent 被错误复用；
- 子任务说明太模糊；
- 子 Agent 返回过长，主 Agent 无法综合；
- 某个子 Agent 中途失败；
- interpreter 执行报错。

因此，dynamic workflow 的 trace 应展示代码、任务分发和子任务结果。否则很难定位问题。

## 18.14 输出聚合：不要让子 Agent 返回原始洪流

Dynamic subagents 常常一次启动多个子 Agent。如果每个子 Agent 都返回长篇原始内容，主 Agent 的上下文仍会膨胀。

每个子 Agent 的 system prompt 应要求：

- 返回 concise summary；
- 使用固定字段；
- 给出 confidence 或 severity；
- 引用关键来源、文件或行号；
- 大型证据写入文件；
- 不返回完整原始数据。

如果需要程序化聚合，可以让 subagent 使用 structured output。这样 interpreter 代码可以对 JSON 结果排序、过滤或汇总，再交给主 Agent。

## 18.15 设计检查表

设计 dynamic subagents 时，可以使用下面清单：

| 问题 | 检查点 |
| --- | --- |
| 是否真的需要动态编排 | 是否存在批量、循环、递归、fan-out/fan-in |
| 是否已安装 QuickJS | 是否安装 `deepagents[quickjs]` |
| 是否配置 interpreter | 是否添加 `CodeInterpreterMiddleware()` |
| 是否需要禁用 | 安全场景是否设置 `subagents=False` |
| 子 Agent 描述是否清晰 | `description` 是否能指导选择 |
| 子 Agent 工具是否最小 | 是否避免过宽工具集 |
| 是否有限流 | 单次 workflow 的任务数量是否受控 |
| 是否有权限边界 | filesystem permissions 和 HITL 是否覆盖高风险路径 |
| 结果是否紧凑 | 子 Agent 是否返回摘要而非原始数据 |
| trace 是否完整 | 是否能看到代码、task calls 和 subagent traces |
| 是否有 beta 回退 | 依赖版本是否固定，是否能退回普通 task tool |

## 18.16 何时不要用 dynamic subagents

不建议使用 dynamic subagents 的场景包括：

- 只有一个简单子任务；
- 用户需要后台运行、稍后检查或取消；
- workflow 中涉及高风险写入但没有审批系统；
- 子 Agent 会访问敏感文件或外部网络，但权限未设计；
- 团队还没有 trace 和 eval 覆盖 interpreter 行为；
- 任务逻辑可以用普通 tool 或同步 subagent 清晰表达。

在这些场景中，普通 tools、同步 subagents 或 async subagents 可能更清楚、更安全。

## 本章小结

Dynamic subagents 让 Deep Agent 可以在 interpreter 中用代码调度子 Agent。它适合批量文件审查、多来源研究、分支探索、方案评估和其他 fan-out/fan-in workflow。通过 `CodeInterpreterMiddleware` 和全局 `task()`，Agent 可以把复杂编排写成 JavaScript，而不是在对话中逐个发起工具调用。

本章最重要的结论是：dynamic subagents 是高级编排能力，不是默认委派方式。它结合了代码执行和子 Agent 调度，因此需要清晰的子 Agent 设计、最小工具集、任务数量上限、权限和 HITL、紧凑输出、完整 trace，以及对 beta runtime 的版本治理。

## 参考资料

- [Dynamic subagents](https://docs.langchain.com/oss/python/deepagents/dynamic-subagents)
- [Subagents](https://docs.langchain.com/oss/python/deepagents/subagents)
- [Async subagents](https://docs.langchain.com/oss/python/deepagents/async-subagents)
- [Deep Agents Tools](https://docs.langchain.com/oss/python/deepagents/tools)
- [Deep Agents Permissions](https://docs.langchain.com/oss/python/deepagents/permissions)
- [Human-in-the-loop](https://docs.langchain.com/oss/python/deepagents/human-in-the-loop)
