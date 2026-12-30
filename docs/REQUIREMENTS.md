# Requirements coverage

Source: [project description](../project_description_en.md). Preserve the complete project scope while limiting current implementation to Phase 1. See [issue index](ISSUES.md) for issue codes.

| Source requirement | Phase 1 coverage | Deferred work |
| --- | --- | --- |
| Select model and dataset | A1 model/hardware/backend; A2 dataset, revisions, splits | None |
| Define quality metric | A2 metric, direction, threshold, reference outputs; A5 instrumentation | Quality/completion tradeoff under load |
| Implement available options and measure each option's latency and quality | A3–A5 infrastructure; B1–B5 controls and profiles; B6 report | Adaptive use of profiles |
| FP16, FP6, INT8, INT4 | A1 investigates each exact format; B1 implements each available mode with support evidence | No substitution or silent omission; scope changes need explicit disposition |
| Reduce attention cost by limiting its window | A1 feasibility; B2 configurable window and checks; B5 measurements | Dynamic selection |
| Drop tokens early or reduce processed tokens | A1 feasibility; B3 reduction with method/counts; B5 measurements | Dynamic selection |
| Exit early when quality criterion holds | A2 criterion; B4 intermediate output and criterion; B5 measurements | Budget-aware exit selection |
| Per-request budget and layer/stage decisions using remaining time, resources, remaining cost | A3 exposes supported boundaries/capabilities; A5 records layer/stage timings where supported | Runtime scheduler and adaptive remaining-cost estimates |
| Preserve quality and increase on-time completion probability | A2 quality definition; A5 raw timing records | Adaptive optimization and completion probabilities |
| Default model baseline | A3 default inference; A6 measured baseline; B5 comparison | Workload-level evaluation |
| Fixed precision baseline | B1 configurations; B5 profiles | Load and budget comparisons |
| Fixed approximation baseline | B2–B4 configurations; B5 profiles | Load and budget comparisons |
| Adaptive approximation baseline | A3 preserves backend interfaces | Implement and compare adaptive policy |
| Quality versus latency budget plot | B6 per-option quality/latency profiles as groundwork | Actual budget sweep and plot |
| Latency distributions and response-time percentiles; mean alone insufficient | A5 raw samples/timing boundaries; B5/B6 distributions, p50/p90/p95/p99, sample counts | Queueing and end-to-end distributions under load |
| Deadline miss rate versus incoming request rate | A5 extensible timing/outcome schema | Arrival generator, deadlines, rate sweep and plot |
| Number completed within deadline | A5 preserves failure/outcome status | Budgeted workloads and on-time counts |
| Memory and energy versus approximation level | A5 instrumentation feasibility; B5/B6 measurements/plots where measurable, unavailable values explained | Workload-level resource comparison |
| Proposed method versus baselines under different workloads | B5 matched inputs/seeds/options as profiling groundwork | Multiple workload/load evaluation |
| Phase 1 selection, implementation, latency/quality measurement | A1–A6 + B1–B6 | None |
| Phase 2 scheduler, selection policy, load evaluation, quality/completion analysis | Explicitly out of current scope | Entire Phase 2 |
| Final scheduler, evaluation results, quality/latency/resource report | B6 Phase 1 results and report only | Final scheduler and integrated report |

## Support decisions

The [A6 source-requirement audit](handoff-phase1.md) maps every Phase 1 option and deferred Phase 2 result to its current disposition. A1–A5 implementation does not imply successful full baseline evaluation: [the report](baseline-report.md) is currently blocked by memory admission, and teammate review is pending. Those requirements remain open rather than waived.

For every named approximation, record native implementation, emulation, or unsupported status; model/backend/hardware constraints; evidence; layer/stage granularity; quality implications; and next action. Label emulation and do not claim native acceleration from it. Never replace FP6 with FP8 without a documented scope decision. Unsupported options remain in the matrix and report rather than being treated as implemented. Any required-scope deviation must be surfaced for course review, not assumed approved.
