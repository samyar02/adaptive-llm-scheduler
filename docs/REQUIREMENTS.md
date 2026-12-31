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

The [A6 source-requirement audit](handoff-phase1.md) maps every Phase 1 option and deferred Phase 2 result to its current disposition. The [full A6 baseline](baseline-report.md) and [fixed-option report](phase1-report.md) now contain selected-Windows hardware measurements. All nine fixed options were attempted; eight completed 256 unique quality examples, eight warmups and three timing repeats with all outcomes and RSS. INT8 failed during preparation because the pinned build exposes only onednn and the adapter requires x86/fbgemm; its metrics are unavailable and its empirical requirement remains open. Energy is unavailable without a validated meter. FP6/INT4 are reference emulations. A6 teammate acceptance is still pending. Early-exit calibration was explicitly stopped at the user's request; B4 qualification and its B5 result remain open, not waived or silently omitted. No conclusion about all 16 candidate gates is claimed. See [run provenance](windows-empirical-run.md) and [aggregate validation](evidence/windows-empirical-validation.json).

For every named approximation, record native implementation, emulation, or unsupported status; model/backend/hardware constraints; evidence; layer/stage granularity; quality implications; and next action. Label emulation and do not claim native acceleration from it. Never replace FP6 with FP8 without a documented scope decision. Unsupported options remain in the matrix and report rather than being treated as implemented. Any required-scope deviation must be surfaced for course review, not assumed approved.

## Open FP6 timing result

Clean FP6 timing remains open: the original full profile includes a 128.499590 s standby interval. A fresh full retry was deferred before model loading with 3,488,296,960 bytes available versus 6,442,450,944 required. The original observations remain starred in the report; no samples or memory thresholds were altered. INT4 has a successful full fresh profile, with its original standby-affected attempt retained. Eight complete records therefore do not mean eight uncontaminated latency profiles or full Phase 1 completion.
