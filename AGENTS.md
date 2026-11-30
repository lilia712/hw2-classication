## Agent skills

### Issue tracker

Specs and implementation tasks are tracked in GitHub Issues. See `docs/agents/issue-tracker.md`.

### Triage labels

Use the default triage states. See `docs/agents/triage-labels.md`.

### Domain docs

This is a single-context repository. See `docs/agents/domain.md`.

### Experiment code

Before adding an experiment or changing shared code, read `docs/README.md` for the folder rules,
the three hard conventions and the leakage rules. A change to `data.py`, `features.py`,
`experiment.py` or `runner.py` must update `docs/README.md` in the same commit.

### Data policy

`dataset_risk/` is read-only. The course data is desensitised but still course-internal: the
CSVs are committed to this repository, yet must not be redistributed outside the course. No
figure or report may contain raw personal fields.
