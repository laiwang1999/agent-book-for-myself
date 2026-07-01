# Chapter Style Guide

Use this reference for multi-source or long-form Agent documentation rewriting. Each source link normally becomes one numbered Markdown chapter file. Inside that file, use subsections such as `## 1.1 ...`; do not create multiple book chapters from one link unless the user asks.

## File Planning

Start from the reader's path:

1. What problem makes the topic necessary?
2. What concepts must be understood first?
3. What mechanism or architecture explains the topic?
4. What implementation pattern makes it concrete?
5. What tradeoffs or failure modes should the reader remember?

Use this order even when the source pages are ordered differently.

## Link-To-File Rules

Default rule:

- One source link equals one numbered Markdown file.
- The file's H1 is the chapter title, such as `# 第 1 章 LangGraph：面向有状态 Agent 的编排运行时`.
- H2 headings are subsections inside the chapter, such as `## 1.1 本章要解决的问题`.
- Do not write `## 第 1 章`, `## 第 2 章`, or multiple chapter blocks inside one file for a single link.

## Exceptional Merge And Split Rules

Merge sources into one chapter when:

- The user asks for merging.
- They explain the same Agent component at different depths.
- One source is conceptual and another source is an implementation example.
- Multiple short docs only make sense as one workflow.
- The reader would otherwise see repeated definitions or fragmented context.

Keep sources as separate chapters when:

- They cover different layers, such as theory, framework API, deployment, and evaluation.
- They target different reader tasks.
- Their assumptions conflict enough that merging would hide an important distinction.

Split one source into multiple chapters when:

- The user asks for splitting.
- It mixes architecture, code usage, evaluation, and operations.
- It contains a tutorial plus broader design principles.
- A single chapter would become a list of unrelated facts.

## Useful Chapter File Archetypes

### Concept Chapter

Use for topics like Agent, Tool Calling, Memory, Planning, Reflection, Context Engineering.

Recommended sections:

- 1.x 本章要解决的问题
- 1.x 核心定义
- 1.x 它在 Agent 系统中的位置
- 1.x 与相邻概念的区别
- 1.x 常见误解
- 本章小结

### Mechanism Chapter

Use for runtime flows, graph execution, planner-executor patterns, tool invocation, or memory retrieval.

Recommended sections:

- 1.x 输入与输出
- 1.x 执行流程
- 1.x 关键组件职责
- 1.x 状态如何传递
- 1.x 失败模式
- 1.x 工程启示

### Framework Chapter

Use for LangChain, LangGraph, OpenAI Agents SDK, AutoGen, CrewAI, MCP, or similar systems.

Recommended sections:

- 1.x 框架解决的问题
- 1.x 核心抽象
- 1.x 最小可用路径
- 1.x 适合的场景
- 1.x 不适合的场景
- 1.x 与其他框架的差异

### Case Study Chapter

Use when the source is a real project, tutorial, example app, or production architecture.

Recommended sections:

- 1.x 场景背景
- 1.x 需求拆解
- 1.x 架构选择
- 1.x 关键实现
- 1.x 可以迁移的经验
- 1.x 风险与改进方向

## Language Rules

- Prefer "首先 / 因此 / 这意味着 / 换句话说 / 在工程上" to build logical transitions.
- Avoid overusing "简单来说"; use it only when genuinely simplifying a hard concept.
- Use "可以理解为" for analogies, but return quickly to the technical mechanism.
- Do not translate code identifiers, class names, product names, protocol names, or API names.
- Keep a neutral technical voice. Avoid exaggerated phrases such as "革命性", "颠覆性", or "非常强大" unless the source evidence supports the claim.

## Tables And Diagrams

Use tables for:

- Concept comparison
- Component responsibility mapping
- Source-to-chapter mapping
- Framework capability comparison
- Pros, cons, and use cases

Use Mermaid for:

- Agent execution loops
- Planner/Executor flows
- Tool calling request paths
- Memory or retrieval pipelines
- Multi-agent coordination

Do not add diagrams as decoration. Add them only when they reduce explanation burden.

## Final Review

Read the draft as a book editor:

- Does the first paragraph tell readers why the chapter matters?
- Can a reader explain the core mechanism after each chapter?
- Are repeated source fragments consolidated?
- Are missing prerequisites named?
- Are limitations and tradeoffs visible?
- Are references traceable?
- Does each source link map to one file unless there is an explicit reason to merge or split?
