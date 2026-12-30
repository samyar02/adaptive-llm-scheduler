# Coding agent instructions

## Project goal and source of truth

Read `project_description_en.md`, `README.md`, and `docs/PLAN.md` before changing implementation. This is a research prototype for deadline-aware adaptive LLM inference. Preserve the evaluation requirements in the project description.

Only Phase 1 is currently authorized for implementation. Read `docs/REQUIREMENTS.md` and `docs/BOARD.md` for coverage, task order, and ownership. Samyar02 owns A1–A6; B1–B6 are reserved for Arian-Akbari. Do not claim or implement reserved tasks without an explicit ownership change. Do not start Phase 2 scheduler or workload-evaluation work. During Phase 1, the research-integrity rules below apply to available static options; adaptive/load comparisons remain deferred.

## Working practices

- Inspect the current code and Git status before editing; preserve unrelated user changes.
- Complete focused tasks with clear acceptance criteria. Update the plan when a milestone is completed.
- Keep code under `src/adaptive_llm_scheduler/` and use the Python standard library unless a dependency is justified by the task.
- Keep model backends separate from scheduling policies and metrics.
- Record consequential backend and measurement decisions in `docs/ARCHITECTURE.md`.
- Do not silently substitute unsupported precisions or approximation methods. Report unsupported options explicitly.
- Never fabricate benchmark results. Label simulated measurements and distinguish them from hardware measurements.
- Do not commit credentials, model weights, downloaded datasets, private prompts, or raw experiment artifacts.
- Keep units explicit: seconds for durations, bytes for memory, joules for energy. Use a monotonic clock for deadlines.

## Validation and handoff

Run `python -m unittest discover -s tests -v` for behavioral changes and add focused tests for new behavior. GPU tests must be optional and clearly identified. Report which checks ran, which did not, and why. Include changed behavior, remaining limitations, and the next actionable step in handoffs.

## Research integrity

Compare default execution, fixed precision, fixed approximation, and adaptive scheduling under comparable workloads and seeds. Report output quality, latency percentiles, deadline miss rate, throughput of on-time completions, memory, and energy where measurable. Keep validation and final evaluation datasets separate; document quality thresholds and measurement boundaries before interpreting results.
