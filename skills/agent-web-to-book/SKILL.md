---
name: agent-web-to-book
description: Turn Agent-related web pages, docs, articles, tutorials, papers, or pasted source material into clear Chinese Markdown book-style chapter files. Use when the user asks to read, summarize, rewrite, reorganize, merge, or present Agent/LLM/AI engineering web content as a coherent Chinese book, notes, study chapter, learning material, or documentation collection. Each source link should normally become one numbered Markdown chapter file.
---

# Agent Web To Book

## Purpose

Use this skill to transform Agent-related source material into coherent Chinese book chapter files, not loose summaries. Preserve technical accuracy, reorganize confusing source order inside each chapter file, and make the reader's learning path explicit.

The user may provide URLs, copied text, local Markdown/HTML files, screenshots with readable text, or a mix of sources. When URLs or web pages are involved, fetch or inspect the current source content before writing unless the user explicitly supplies all needed text.

## Workflow

1. Identify the source set: title, URL/path, author or project if available, publication/update date if visible, and the main idea of each source.
2. Extract the reusable knowledge: concepts, mechanisms, workflows, API or architecture details, design tradeoffs, examples, limitations, and prerequisites.
3. Build a file plan before writing:
   - Treat each source link as one chapter file by default.
   - Do not turn one link into multiple `第 N 章` sections inside the same file.
   - Use headings inside the file as subsections of that one chapter.
   - Merge multiple links into one file only when the user asks for merging or when several links are clearly parts of the same short document and separating them would hurt understanding.
   - Split one link into multiple files only when the user asks or when the source is very large and covers independent book-level chapters.
   - Order files by reader comprehension, not by URL order, when multiple links are provided.
4. Write in Chinese with a book-like structure:
   - Use professional, precise Chinese.
   - Keep established terms in English when translation would reduce clarity, such as Agent, LLM, Tool Calling, Planner, Memory, Reflection, RAG, Context, Token, Workflow, Graph, MCP.
   - Introduce important English terms once with a short Chinese explanation.
5. Add connective tissue that source docs often omit: transitions, why this matters, how pieces relate, and what assumptions the reader should carry forward.
6. Separate source-backed facts from your synthesis. If a claim is inferred by connecting multiple sources, phrase it as synthesis rather than direct source content.
7. Produce one Markdown file per source link unless the user asks for a different granularity.
8. When saving files, use numbered filenames so chapter files sort in reading order.

## Output Shape

Default to this structure unless the user gives a target format:

```markdown
# 第 1 章 章节标题

## 导读

说明这个链接对应的文档解决什么问题、适合什么读者、在整组资料中的位置。

## 1.1 本章要解决的问题

## 1.2 核心概念

## 1.3 工作机制或实现路径

## 1.4 示例与应用场景

## 1.5 工程启示

## 本章小结

## 参考资料
```

For short inputs, use fewer sections. For long source files, include a table of contents near the top of that file. Do not create multiple `第 N 章` headings inside one file for a single source link.

Read [references/chapter-style.md](references/chapter-style.md) when the task involves multiple sources, file ordering decisions, exceptional merging/splitting decisions, or a long-form output.

## File Naming

When writing Markdown files to the project, use a stable numeric prefix:

```text
01-langgraph-overview.md
02-langgraph-quickstart.md
03-langgraph-state-and-graphs.md
```

Use two digits by default. Continue the next available number inside the target topic directory, such as `langgraph/`, `langchain/`, or `DeepAgents/`. One source link normally maps to one numbered file. If a source is inserted before existing chapters, choose the number that preserves reading order and rename only files you created for this book workflow unless the user explicitly asks to renumber everything.

Keep the slug short, lowercase, and descriptive. Prefer English slugs for technical docs because they match source names and remain filesystem-friendly. Do not use spaces in filenames.

## Source Handling

- Keep the source's technical meaning intact; do not simplify away constraints, failure modes, or edge cases.
- Do not copy long passages. Paraphrase, compress, and reorganize.
- Preserve code, commands, JSON, config, and API names when they are central to understanding. Translate surrounding explanation, not identifiers.
- If source material conflicts, call out the conflict and explain the likely reason: version difference, framework difference, abstraction level, or author opinion.
- If a source is outdated or version-sensitive, mark the date or version basis.
- When source content is thin, add a "读者应补足的背景" section rather than pretending the source is complete.

## Writing Standards

- Write for a serious technical reader who wants clarity, not marketing.
- Prefer paragraphs that explain causality: why a component exists, what it receives, what it produces, and how it fails.
- Use tables for comparisons, component responsibilities, timelines, or source mapping.
- Use diagrams only when relationships are easier to understand visually; Mermaid is preferred for architecture or flow.
- Avoid bullet-only output for core teaching content. Bullets are useful for lists, but book chapters need explanation and transitions.
- Avoid empty labels such as "概述" repeated everywhere; make headings carry meaning.
- End each major chapter with a short "本章小结" that states what the reader should now understand.

## Questions To Ask Sparingly

Ask at most two clarifying questions only when they materially change the output. Useful questions:

- "这份书稿更偏入门教程、架构分析，还是工程落地手册？"
- "你希望输出保存为项目中的 Markdown 文件，还是先在对话中给出草稿？"
- "目标读者是 Agent 初学者、应用开发者，还是需要做系统设计的工程师？"

When the user does not answer, default to an engineering-oriented Chinese book draft for developers who know basic LLM concepts but need Agent system understanding.

## Completion Checklist

Before finalizing, check:

- The output is Chinese-first, with English terms retained only where useful.
- Every chapter file has a clear learning purpose.
- Each source link normally becomes one chapter file, not multiple chapters inside one file.
- Related sources are merged only when that improves understanding and does not violate the user's requested granularity.
- The file order helps readers build concepts progressively.
- Important tradeoffs, limitations, and implementation implications are present.
- References are listed with URLs or file paths when available.
- Saved Markdown filenames use numeric prefixes that preserve reading order.
