# Documentation guide

Start with the root [README](../README.md) for setup, commands, the code map,
and the project's scope. The documents below are grouped by their role; the
experiment log is the canonical record of submitted and completed runs.
Contributor requirements are in [`AGENTS.md`](../AGENTS.md).

## Project and experiment records

- [Project direction](./PROJECT.md) explains the research questions, hypotheses,
  implemented methods, and limitations.
- [Experiment record](./EXPERIMENTS.md) tracks run names, jobs, configurations,
  split provenance, outputs, results, and known gaps. Update it when a job is
  submitted and again when it completes, fails, or is canceled.
- [Study closeout](./TODO.txt) records completed analyses, whether further
  experiment runs are in scope, and remaining literature-review and writing
  work.
- [Course project proposal](./CS674_Final_Project_Proposal.pdf) is the original
  proposal that motivated the work.

## Methods and analysis protocols

- [Hospital-context control](./HOSPITAL_CONTEXT_CONTROL.md) describes the
  same-hospital donor control.
- [Mechanism experiment](./MECHANISM_EXPERIMENT.md) and
  [mechanism performance](./MECHANISM_PERFORMANCE.md) document the
  representation/context analyses.

## Writing and references

- [Paper outline](./PAPER_OUTLINE.md) is the manuscript scaffold.
- [References](./references.bib) is the bibliography source.

## Reproducibility conventions

- Keep generated datasets, checkpoints, logs, predictions, and analysis outputs
  outside the Git repository; record their exact paths in
  [the experiment log](./EXPERIMENTS.md).
- Distinguish completed runs from proposed or unrun work, and record missing
  outputs as gaps rather than treating them as results.
- Treat run-level configuration and split provenance as part of the result;
  single-seed or single-hospital findings do not establish population-level
  variability.
