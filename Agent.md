# Agent Instructions

## Required Skill Loading

Before modifying code, Markdown, configuration, or project structure in this repository, an AI agent must inspect the `skills/` directory and read the relevant skill instructions.

Minimum required steps:

1. List `skills/`.
2. Identify the skill or skills relevant to the requested work.
3. Read each relevant `SKILL.md` completely before making changes.
4. If a selected skill references files under `references/`, read the required reference files before acting.
5. Apply the skill rules while planning, editing, validating, and reporting changes.

For this repository, documentation rewriting and chapter generation tasks should use:

- `skills/agent-web-to-book/SKILL.md`

## Editing Rules

- Preserve the existing numbered chapter-file convention.
- Do not merge multiple source links into one file unless the user explicitly asks for merging or a skill says it is appropriate.
- Prefer small, focused edits that follow the existing repository structure.
- Do not overwrite unrelated user changes.
- Verify changed Markdown files can be read as UTF-8.

## Completion Expectations

After making changes, report:

- Which files were created or modified.
- Which skill files were read and applied.
- What validation was performed.
