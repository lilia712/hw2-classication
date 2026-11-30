# Domain docs

This repository has one domain context. Before exploring or modifying a concept, read the
root `GLOSSARY.md` and the relevant records under `docs/`.

Use glossary terms consistently in issue titles, tests, code discussions and review findings.
Three facts drive most decisions and must not be contradicted silently:

1. The positive class is the **defaulting** listing (`target = 1`), 7.33 % of the table.
2. `Master_Test_Set.csv` has **no target**, so the independent test set is carved out of the
   labelled training table (70 / 15 / 15, `seed = 42`).
3. Row-local event aggregates are safe; cross-row statistics (frequency encoding, target
   encoding, imputation learned on the full table) are leakage unless fitted inside the
   training fold.

If a proposed change conflicts with the folder rules or hard conventions in `docs/README.md`,
or with a decision recorded in `docs/model-selection.md` or `docs/reuse.md`, name the document
and explain why it should be revisited before changing code.
