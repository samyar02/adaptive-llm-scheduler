# Architecture and measurement decisions

The baseline inference backend and backend-independent quality scorer are implemented. The other components below describe intended boundaries for subsequent tasks.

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

## A1 selection — 2026-12-30

Select the pinned SmolLM2-135M model with CPU eager PyTorch 2.9.1 and Transformers 4.57.3 under Python 3.11.9. See [feasibility audit](feasibility.md) and [selection record](../configs/backend-selection.json) for revision, hardware, memory envelope, capability matrix and pending runtime checks. This is a source-backed selection, not an inference implementation.

Keep the full-depth/full-attention loader-default FP32 baseline distinct from BF16 checkpoint storage. Prepare static precision variants outside request timing. Native FP6 is unavailable locally; INT4 arithmetic and trained early exit are unestablished. Custom/emulated paths must be labelled and do not waive requirements. Preserve decoder boundaries, cache and position metadata for later controls; Phase 2 policy stays deferred.

## A2 evaluation contract

Use pinned English LAMBADA with custom, disjoint 256-example calibration/evaluation subsets; this is not a full official benchmark score. See [evaluation protocol](evaluation-protocol.md) and [configuration](../configs/evaluation-protocol.json). Last-word reference extraction, first-generated-word exact-match scoring and content-hash subset selection are backend-independent in `evaluation.py`. References stay outside inference inputs. Frozen thresholds allow 0.02 absolute accuracy loss and require 0.95 baseline agreement for early-exit calibration. Actual exit calibration and model measurements are pending B4/B5.

## A3 baseline backend

`backend.py` provides the `InferenceBackend` protocol, explicit capability metadata, static execution options, prompt-only request and generated-result types, and a pinned CPU FP32 loader. `named_stages()` exposes actual decoder, attention, MLP, normalization and head modules for later adapters and instrumentation. Baseline inference uses eager attention, eval/inference mode, explicit masks, greedy decoding and a finite-logit check. Unsupported approximations raise rather than falling back. Scoring, timing, resource admission and scheduling remain outside this backend.

The real pinned checkpoint ran on the selected CPU and passed repeated-output validation. All 12 tests passed with model tests enabled. See [backend instructions](backend.md), [validation evidence](evidence/a3-validation.json) and [teammate handoff](TEAMMATE_HANDOFF.md). A3 validates only the default FP32 path; A1's other feasibility classifications remain unimplemented/unverified. The selected RSS/available-memory budget is a future runner/profiler responsibility, not an OS-enforced backend limit.

## A4 experiment runner

`experiments.py` implements offline preparation and a single static-configuration pass. It verifies the pinned dataset checksum and frozen A2 protocol, reconstructs manifests before runs, blocks accidental held-out execution, and journals outputs/failures while keeping references outside backend requests. Run snapshots include seeds, effective backend, dependency/hardware metadata, Git/source identity and manifest digest. Resource admission checks A1's 6 GiB available-memory threshold; the actual smoke attempt was deferred and is not a completed benchmark. See [runner guide](experiments.md).

## A5 CPU profiling

A5 provides [CPU profiling](profiling.md): monotonic service timings, optional diagnostic model/layer hooks, sampled current and lifetime-peak RSS, matched warmups/repetitions, quality and percentile aggregates. CPU-only profiling rejects other devices rather than timing unsynchronized accelerators. Energy is explicitly unavailable without validated instrumentation. The RSS budget is cooperatively checked after requests, not an OS cap. The full A6 calibration baseline subsequently passed the unchanged admission gate; see baseline-report.md. Earlier deferred records and implementation tests remain distinct from the completed hardware benchmark.

## B1–B6 Phase 1 implementation

`backend.py` now prepares one resident precision configuration before inference. FP16 casts the full model; INT8 dynamically quantizes decoder Linear modules with an x86/fbgemm engine; FP6 E3M2 and symmetric groupwise INT4 round decoder Linear weights and dequantize them to FP32. The latter two are numerical reference implementations: they have no packed-weight memory reduction or native arithmetic speedup. The attention-window path masks every decoder layer and evicts older KV entries; token reduction keeps the latest prompt tokens before prefill and reindexes positions contiguously. These controls are static per run.

The early-exit path evaluates the shared head after adjacent decoder depths; a failed confidence test rebuilds full-depth cache for the actual emitted prefix. Calibration uses only the calibration split and rejects candidates with failures. The selected depth and threshold, if any, are tied to protocol and manifest hashes before evaluation. `suite.py` runs every static option through A5's shared `experiments profile` path, including its request timing, RSS sampling, and explicit energy unavailability. A completed suite is required before `reporting.py` can generate a Phase 1 report and figures. Eight fixed-option selected-hardware profiles and the explicit ninth-option INT8 preparation failure are now validated; see phase1-report.md and windows-empirical-run.md. INT8 measurements and early-exit qualification remain open; the latter was deferred by explicit user decision. Local synthetic tests remain functional evidence rather than benchmark measurements.

## Open decisions

- A6 full hardware baseline is validated; teammate acceptance remains pending.
- Eight fixed-option Windows profiles are complete. Native INT8 is blocked by the pinned build exposing only onednn while the adapter requires x86/fbgemm; no substitution was made (B1). Early-exit hardware qualification remains open (B4).
- Eight fixed-option quality measurements are complete; INT8 measurements and early-exit calibration/qualified evaluation remain open (B1/B4/B5).
- Queueing, concurrency, admission, and cancellation behavior.
- Validated CPU energy instrumentation, if available on the selected hardware.

## Windows empirical scope and provenance

The user requested execution of Arian's merged Phase 1 controls on the selected i7-13620H Windows host. The 6 GiB free-memory gate and 4 GiB cooperative RSS budget are unchanged. The A6 baseline uses calibration samples; fixed-option comparisons use the separate held-out evaluation samples. Each uses eight warmups and three timing repetitions; quality has 256 unique observations, not 768 independent observations.

The unfinished early-exit calibration was explicitly stopped at the user's request. The current suite therefore contains only the nine prespecified fixed options, without a calibration file or selected early-exit configuration. Qualification of the 16 depth/threshold pairs remains open; no failed-candidate conclusion follows from interruption. No model, manifest, scorer, precision adapter, seed, or timing boundary was changed to accelerate the run. Reporting-only changes accept legacy default-option records and place plot labels outside overlapping measured points. Exact source hashes accompany the aggregate evidence.

## Open FP6 timing result

Clean FP6 timing remains open: the original full profile includes a 128.499590 s standby interval. A fresh full retry was deferred before model loading with 3,488,296,960 bytes available versus 6,442,450,944 required. The original observations remain starred in the report; no samples or memory thresholds were altered. INT4 has a successful full fresh profile, with its original standby-affected attempt retained. Eight complete records therefore do not mean eight uncontaminated latency profiles or full Phase 1 completion.
