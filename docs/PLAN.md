# Phase 1 implementation plan

Only Phase 1 is active: select the model and dataset, define the quality metric, implement available approximation options, and measure latency and quality for each option.

Track execution on the [GitHub board](https://github.com/users/samyar02/projects/3). See [requirements coverage](REQUIREMENTS.md) and [ownership/workflow](BOARD.md). Full issue specifications and the issue index are in `phase1-issues.json` and `ISSUES.md`.

## First half — samyar02 — 30 estimated points

- [x] A1: Select model, hardware, and backend; investigate every required control (5). [Feasibility audit](feasibility.md) complete; teammate review pending. Runtime validation belongs to A3/B1–B4.
- [x] A2: Select dataset, quality metric, splits, and quality criterion (5). [Protocol](evaluation-protocol.md), configuration and tested scorer complete; teammate review pending. Calibration/model runs remain later tasks.
- [x] A3: Implement backend contract and default inference (8). [Backend guide](backend.md), CPU checkpoint smoke, repeatability check and 12 passing tests complete; teammate review pending.
- [x] A4: Implement reproducible offline experiment runner (5). [Runner guide](experiments.md), deterministic manifests, request journaling and failure tests complete; teammate review pending. The earlier smoke was memory-deferred; the fresh full A6 dataset profile subsequently passed the unchanged gate.
- [x] A5: Implement profiling records and measurement instrumentation (5). [Profiling guide](profiling.md), CPU timing/RSS readers, diagnostic stage hooks, repeated-run aggregates and failure tests complete; teammate review pending. Actual model profiling subsequently completed in A6 and the fixed-option Windows suite; earlier deferred evidence is historical.
- [ ] A6: Validate baseline and publish teammate handoff (2). [Package published](handoff-phase1.md); [full baseline report](baseline-report.md) is validated on the selected Windows CPU: 256 calibration examples, eight warmups, three repeats, zero failures. Arian's acceptance remains pending, so A6 stays open. B ownership remains Arian's; the user explicitly authorized measuring his already-merged code.

## Second half — Arian-Akbari — 30 estimated points

- [ ] B1: Implement and validate available precision modes (8). Arian's merged FP16 and explicitly labelled FP6/INT4 references completed Windows profiles. INT8 preparation failed: pinned Torch exposes only onednn, whereas the adapter requires x86/fbgemm. INT8 and clean FP6 timing remain open: FP6's original timing includes standby, and its fresh retry was memory-deferred. No engine, precision or threshold was substituted.
- [x] B2: Implement attention-window approximation (5). Merged 128/256-token paths completed matched Windows profiles; dense prefill limitations remain explicit.
- [x] B3: Implement token reduction (5). Merged suffix retention 50%/75% paths completed matched Windows profiles.
- [ ] B4: Implement quality-controlled early exit (5). Code and functional tests are merged; empirical calibration was interrupted at the user's explicit request. No setting is qualified, and no all-candidates-failed conclusion is claimed.
- [ ] B5: Measure every available option using matched runs (5). All nine fixed options were attempted. Eight completed 256 evaluation examples × three repeats, eight warmups, zero request failures/mismatches. INT8 is preparation-blocked; clean FP6 timing is memory-deferred, and early-exit calibration/evaluation remain open; see [measured profiles](phase1-report.md).
- [x] B6: Produce Phase 1 report and reproducibility bundle (2). The scoped report includes eight measured options and explicit INT8 failure evidence, three plots, the Persian PDF and a validated local reproducibility bundle. Clean FP6 timing, early-exit qualification, INT8 measurements and A6 teammate acceptance remain open; full Phase 1 completion is not claimed.

These are relative estimates, not hours. Re-estimate after feasibility work, preserving balanced effort. Ownership stays unchanged. B code is already merged, and the user authorized its Windows measurements without supplying Arian's A6 acceptance. Technical completion here is not a claim of teammate review or a replacement for the board's acceptance workflow.

## Completion gate

Every named precision and approximation family must have an explicit support decision. Every available option must be executable with measured latency and quality. Unsupported options retain evidence, reasons, and an explicit follow-up disposition; technical limitations do not constitute an approved scope waiver. Include default and fixed-option baselines, raw timing samples, latency distributions/percentiles, repeat counts, variability, quality scores, environment/configuration references, and a reproducible Phase 1 report. Measure memory/energy where available; explain unavailable measurements.

## Full-project roadmap (reference only)

The original roadmap below remains as context. Sections 1–2 form Phase 1. Sections 3–4 are deferred Phase 2 work; they are not active implementation tasks.

## 1. Establish an executable baseline

- [x] Select a model, dataset, quality metric, hardware target, and inference backend.
- [x] Verify which layer/stage controls the backend actually exposes.
- [ ] Establish support for FP16, FP6, INT8, INT4, attention-window reduction, token reduction, and early exit. Document unsupported methods and any proposed scope changes.
- [x] Implement default execution and a small reproducible workload.
- [x] Record model revision, dataset split, hardware, software versions, and random seeds.

Acceptance: a documented command produces real baseline quality and latency measurements on the selected hardware.

## 2. Profile approximation options

- [x] Implement feasible controls through the backend interface. Native INT8 engine support and early-exit empirical qualification remain open.
- [ ] Profile quality, latency, memory, and available energy measurements.
- [x] Implement fixed precision and fixed approximation baselines. Eight fixed profiles are measured; INT8 failed at preparation and early exit remains unqualified.
- [ ] Define a quality threshold and calibrate estimates using validation data.

Acceptance: reproducible option profiles describe measurement uncertainty and unavailable measurements.

## 3. Implement adaptive scheduling

- [ ] Define request deadlines, arrival handling, and admission behavior.
- [ ] Estimate remaining compute cost and resource availability.
- [ ] Select settings at supported layer or stage boundaries.
- [ ] Handle expired budgets and unsupported actions explicitly.
- [ ] Test policy decisions deterministically with a simulated clock and backend.

Acceptance: deterministic tests cover budget changes, expired requests, and quality constraints; a real inference run records policy decisions.

## 4. Evaluate and report

- [ ] Sweep latency budgets and incoming request rates.
- [ ] Compare all baselines and the adaptive scheduler using matched workloads.
- [ ] Plot quality versus budget, latency distributions/percentiles, deadline misses versus arrival rate, on-time completions, memory, and energy versus approximation level.
- [ ] Report repeats, uncertainty, limitations, and quality/completion tradeoffs.

Acceptance: saved configuration and a documented command reproduce every reported figure from recorded measurements.

## Open FP6 timing result

Clean FP6 timing remains open: the original full profile includes a 128.499590 s standby interval. A fresh full retry was deferred before model loading with 3,488,296,960 bytes available versus 6,442,450,944 required. The original observations remain starred in the report; no samples or memory thresholds were altered. INT4 has a successful full fresh profile, with its original standby-affected attempt retained. Eight complete records therefore do not mean eight uncontaminated latency profiles or full Phase 1 completion.
