# Architecture and measurement decisions

This document describes intended boundaries. The initial scaffold does not implement these components.

## Components

- **Workload runner:** generates arrivals, request budgets, seeds, and workload identifiers.
- **Inference backend:** loads a model, exposes supported controls, executes stages, and reports measurements.
- **Profiler:** estimates remaining cost and quality impact from calibration data.
- **Policy:** chooses a supported action from the remaining budget, resource state, and quality constraints.
- **Evaluator:** compares policies and writes metrics and figures from recorded request outcomes.

Scheduling decisions must use backend capabilities rather than assume that arbitrary per-layer precision switching is available.

## Measurement contract to finalize

Record arrival, service start, completion, deadline, output-quality score, selected actions, and failure status for each request. End-to-end latency should include queueing; also report service time separately. Define whether warmup and model loading are excluded. Synchronize asynchronous accelerators when timing device work.

Deadline misses must include failed and unfinished requests; define the observation window and treatment of outstanding requests. Record offered load separately from achieved throughput. Report energy only when measured with a documented method; mark unavailable values as unavailable.

## Open decisions

- Model, dataset, backend, and hardware.
- Supported approximation controls and granularity.
- Quality metric, threshold, and calibration procedure.
- Queueing, concurrency, admission, and cancellation behavior.
- Measurement schema and energy instrumentation.
