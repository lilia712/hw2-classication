# Triage labels

Use the default triage states; do not invent new ones. If a skill defines its own label
vocabulary, the skill wins and this table should be updated.

| Label | Meaning | Who moves it |
| --- | --- | --- |
| `needs-triage` | Newly filed, not yet sized or assigned | 0 号 |
| `spec` | A decision or design question that must be settled before code | 0 号 |
| `task` | Independently verifiable work with a command and an expected artefact | owner |
| `blocked` | Waiting on another issue; the blocking issue is named in the body | owner |
| `needs-review` | Done, waiting for the 0 号 number check against `outputs/` | 0 号 |
| `wontfix` | Explicitly out of scope for this assignment | 0 号 |

Every `task` must name its role (0–4), the files it may touch, the verification command and
the artefact it produces. A task is closed only when the command has been run and the number
in `docs/analysis/` matches the number in `outputs/`.
