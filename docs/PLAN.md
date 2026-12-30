# Implementation plan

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
