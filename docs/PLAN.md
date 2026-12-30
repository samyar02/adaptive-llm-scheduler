# Phase 1 implementation plan

Only Phase 1 is active: select the model and dataset, define the quality metric, implement available approximation options, and measure latency and quality for each option.

Track execution on the [GitHub board](https://github.com/users/samyar02/projects/3). See [requirements coverage](REQUIREMENTS.md) and [ownership/workflow](BOARD.md). Full issue specifications and the issue index are in `phase1-issues.json` and `ISSUES.md`.

## First half — samyar02 — 30 estimated points

- [x] A1: Select model, hardware, and backend; investigate every required control (5). [Feasibility audit](feasibility.md) complete; teammate review pending. Runtime validation belongs to A3/B1–B4.
- [x] A2: Select dataset, quality metric, splits, and quality criterion (5). [Protocol](evaluation-protocol.md), configuration and tested scorer complete; teammate review pending. Calibration/model runs remain later tasks.
- [x] A3: Implement backend contract and default inference (8). [Backend guide](backend.md), CPU checkpoint smoke, repeatability check and 12 passing tests complete; teammate review pending.
- [x] A4: Implement reproducible offline experiment runner (5). [Runner guide](experiments.md), deterministic manifests, request journaling and failure tests complete; teammate review pending. Real dataset smoke deferred by the unchanged 6 GiB memory gate; rerun when resources permit.
- [x] A5: Implement profiling records and measurement instrumentation (5). [Profiling guide](profiling.md), CPU timing/RSS readers, diagnostic stage hooks, repeated-run aggregates and failure tests complete; teammate review pending. Actual model profile deferred by A1's memory admission gate; no model benchmark claimed.
- [ ] A6: Validate baseline and publish teammate handoff (2). [Package published](handoff-phase1.md); [full baseline report](baseline-report.md) remains deferred by insufficient RAM, and Arian's acceptance is pending. A6 is not complete and B work remains reserved.

## Second half — Arian-Akbari — 30 estimated points

- [ ] B1: Implement and validate available precision modes (8).
- [ ] B2: Implement attention-window approximation (5).
- [ ] B3: Implement token reduction (5).
- [ ] B4: Implement quality-controlled early exit (5).
- [ ] B5: Measure every available option using matched runs (5).
- [ ] B6: Produce Phase 1 report and reproducibility bundle (2).

These are relative estimates, not hours. Re-estimate after feasibility work, preserving balanced effort. Reserved work stays reserved after it becomes unblocked. Shared interfaces may be discussed earlier; B implementation begins after A6.

## Completion gate

Every named precision and approximation family must have an explicit support decision. Every available option must be executable with measured latency and quality. Unsupported options retain evidence, reasons, and an explicit follow-up disposition; technical limitations do not constitute an approved scope waiver. Include default and fixed-option baselines, raw timing samples, latency distributions/percentiles, repeat counts, variability, quality scores, environment/configuration references, and a reproducible Phase 1 report. Measure memory/energy where available; explain unavailable measurements.

## Full-project roadmap (reference only)

The original roadmap below remains as context. Sections 1–2 form Phase 1. Sections 3–4 are deferred Phase 2 work; they are not active implementation tasks.

## 1. Establish an executable baseline

- [ ] Select a model, dataset, quality metric, hardware target, and inference backend.
- [ ] Verify which layer/stage controls the backend actually exposes.
- [ ] Establish support for FP16, FP6, INT8, INT4, attention-window reduction, token reduction, and early exit. Document unsupported methods and any proposed scope changes.
- [ ] Implement default execution and a small reproducible workload.
- [ ] Record model revision, dataset split, hardware, software versions, and random seeds.

Acceptance: a documented command produces real baseline quality and latency measurements on the selected hardware.

## 2. Profile approximation options

- [ ] Implement feasible controls through the backend interface.
- [ ] Profile quality, latency, memory, and available energy measurements.
- [ ] Implement fixed precision and fixed approximation baselines.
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
