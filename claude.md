# Claude Instructions

## Read Skills First

Before changing any code, Markdown, configuration, or project files, Claude must first inspect this repository's `skills/` directory and read the relevant skill instructions.

Required workflow:

1. List the contents of `skills/`.
2. Choose the relevant skill for the task.
3. Read the selected skill's `SKILL.md` from start to finish.
4. Read any referenced instruction files, such as files under `references/`, when the skill requires them.
5. Only then make edits.

For this project, when converting Agent, LangChain, LangGraph, or LLM documentation into Chinese book-style Markdown chapters, use:

- `skills/agent-web-to-book/SKILL.md`

## Repository Conventions

- Each documentation link should normally become one independent numbered Markdown chapter file.
- Keep filenames numbered so they sort in reading order.
- Write Chinese-first content; keep English technical terms when they improve precision.
- Follow the existing `langchain/`, `langgraph/`, and `DeepAgents/` chapter style.
- Avoid unrelated refactors or formatting churn.

## Verification

Before finishing, verify the edited files:

- are saved in the intended directory;
- follow the required numbering and naming convention;
- have appropriate Markdown heading structure;
- can be read back as UTF-8.
