# Issue tracker: GitHub

Specs and implementation tasks for this repository live in GitHub Issues. Create the
repository first (`gh repo create`), then replace `YOUR_ORG/Classification` below with its
real `nameWithOwner`. Use the `gh` CLI from the repository root.

## Conventions

- Verify the target with `gh repo view --json nameWithOwner` before creating issues.
- Create: `gh issue create --title "..." --body-file <file>`.
- Read: `gh issue view <number> --json number,title,body,labels,comments`.
- List: `gh issue list --state open --json number,title,labels,assignees`.
- Discuss: `gh issue comment <number> --body-file <file>`.
- Label: `gh issue edit <number> --add-label <label>` or `--remove-label <label>`.
- Claim: `gh issue edit <number> --add-assignee @me`.
- Close: `gh issue close <number>` after the acceptance criteria are met.

## Task shape

Each task should name its role (0–4), the files it may touch, the command that verifies it,
and the expected artefact under `outputs/`. Example:

```text
标题：<角色> <动作> <对象>          例：2号 随机森林调参与对比
范围：experiments/<算法目录>/、docs/analysis/<算法>.md、docs/model-selection.md 第3节
验证：python -m classification.experiments.<目录>.run --variants baseline optimized
产出：outputs/<目录>/{baseline,optimized}/metrics.json + comparison.png
验收：数字与 analysis 篇一致；算法已登记；与另一候选共用同一划分
```

## Dependencies

A task is ready when every blocking issue is closed. Express dependencies with GitHub's native
`blocked by` relation when available; otherwise put `Blocked by: #<number>` in the body.
Link a child task to a parent spec with `gh issue create --parent <parent>` when supported,
otherwise put `Part of #<parent>` in the body.

## Pull requests as a triage surface

PRs as a request surface: no. This team commits directly to `main`. Do not treat a PR as an
incoming feature request for `/triage`.

## Skill operations

When a skill says "publish to the issue tracker", create a GitHub issue. When it says "fetch
the relevant ticket", read that issue and its comments. For `/wayfinder`, use a parent issue
labelled `wayfinder:map`, child issues for decision tickets, blocking relations for
dependencies, and assignment to claim work. Record each resolved decision in its ticket
before closing it.
