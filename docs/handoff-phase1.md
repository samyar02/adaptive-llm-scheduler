# First-half handoff: samyar02 → Arian-Akbari

Status: **full Windows baseline validated; A6 teammate acceptance pending**. A1–A5 implementation and the complete A6 hardware profile are available. B1–B6 remain owned by Arian; his merged code is being measured on the selected Windows machine at the user's explicit request. This does not supply Arian's acceptance or authorize Phase 2 work.

## Evidence and readiness

| A6 acceptance item | Current evidence | Status |
| --- | --- | --- |
| Default inference on target hardware | [A3 evidence](evidence/a3-validation.json): pinned model, real CPU FP32 output and repeatability | Functional inference validated; not a dataset benchmark |
| Default baseline quality, latency distribution/percentiles and resources | [Baseline report](baseline-report.md), [A6 evidence](evidence/a6-validation.json) | Validated: 256 calibration examples, eight warmups, three repeats; zero failures |
| Pinned environment, model/dataset and commands | This handoff, [backend guide](backend.md), [runner guide](experiments.md), [profiling guide](profiling.md) | Published |
| Complete source-requirement coverage | [Requirements matrix](REQUIREMENTS.md), audit below | A-side mapping checked; B code merged, empirical scope recorded separately |
| Teammate review and handoff acceptance | Reviewer: Arian-Akbari; checklist below | Pending; no review approval inferred from commits or invitation |

The earlier attempt was blocked at **2,860,974,080 bytes** of available memory versus **6,442,450,944 bytes** required by A1. A fresh run subsequently passed the unchanged admission gate and completed under `results/windows-phase1-20261230T210621Z/a6-baseline`. Quality was **6/256**, mean service latency **0.696443 s**, p99 **1.138957 s**, and maximum sampled request RSS **1,153,257,472 bytes**. All 776 requests succeeded, including eight warmups and 768 timed requests. Earlier deferred artifacts remain historical evidence and were not overwritten.

## Reproduce from the repository root

1. Use Python 3.11.9 on the selected Windows x86-64 CPU host. Install with `py -3.11 -m venv .venv`, then `.\.venv\Scripts\python.exe -m pip install -r requirements/backend-cpu-windows.lock.txt -e .`. The [resolved pins](../requirements/backend-cpu-windows.lock.txt) include PyTorch 2.9.1+cpu and Transformers 4.57.3. They are package pins, not a hash-complete cross-platform lock.
2. Follow [backend setup](backend.md) once to cache the pinned model/tokenizer. Model: `HuggingFaceTB/SmolLM2-135M`, revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. CPU is i7-13620H, 10 cores/16 logical processors, approximately 16 GB physical RAM; no NVIDIA adapter was observed. The model's BF16 checkpoint storage is loaded as FP32 for the default baseline.
3. Follow [dataset preparation](experiments.md) to cache English LAMBADA revision `900124bf3b8235c6daf21033af9948b3f07346c4`, then prepare the manifest. SHA-256 and tokenizer eligibility are checked automatically. There are 5,151 unique eligible examples: 256 calibration, 256 evaluation and 4,639 reserve. Never resample or change the manifest for an approximation option.
4. Ensure at least 6 GiB free system RAM. Do not lower the admission threshold to make a blocked run look validated. The process RSS budget remains 4 GiB and is cooperatively checked; it is not an OS allocation cap.
5. Run the commands below. The checked-in output directory has a deferred local artifact on the development host; choose a new output directory in a copied config before retrying there. Existing run directories are never overwritten.

```powershell
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe -m adaptive_llm_scheduler.experiments prepare --config configs/experiment.baseline.json
.\.venv\Scripts\python.exe -m adaptive_llm_scheduler.experiments profile --config configs/experiment.baseline.json
.\.venv\Scripts\python.exe -m adaptive_llm_scheduler.handoff --run-dir results/a6-baseline
```

If the config uses a different output directory, pass that same directory to `handoff --run-dir`. The last command updates `docs/baseline-report.md` and `docs/evidence/a6-validation.json`, exporting aggregates only. It preserves missing/deferred states and validates the pinned backend, protocol, manifest IDs, full calibration coverage, repeat counts and summary consistency before publishing metrics. It **never** marks teammate review or A6 acceptance complete.

This full baseline uses **256 calibration** examples, not held-out evaluation: eight warmups, three timing repeats (768 measured requests; 776 total), four intra-op threads, one inter-op thread, batch 1, greedy decoding and 16 generated tokens maximum. Do not run held-out evaluation to tune the first-half handoff. Output failures remain in denominators; successful latency alone is not sufficient. RSS and energy availability follow the profiling contract; no calibrated energy reader is configured.

## Interfaces and shared definitions

- Backend: [backend.py](../src/adaptive_llm_scheduler/backend.py), `InferenceRequest`, `GenerationResult`, `ExecutionOptions`, `capabilities`, `named_stages()`. Requests have no reference-answer field. A3 supplied default FP32/full-depth/full-attention/no-reduction; Arian's merged B implementation adds the static controls documented in [phase1-b.md](phase1-b.md). Unsupported options raise explicitly.
- Dataset/quality: [evaluation-protocol.json](../configs/evaluation-protocol.json), [evaluation protocol](evaluation-protocol.md), [evaluation.py](../src/adaptive_llm_scheduler/evaluation.py). First generated word exact match is case/punctuation sensitive. Failures score zero. Custom splits are not an official full LAMBADA benchmark.
- Early exit: A2 defines two-layer top-1/probability agreement and calibration-only selection over fixed depth/threshold candidates, with at most 0.02 absolute accuracy loss and at least 0.95 baseline word agreement. This is an uncalibrated contract, not a proven quality guarantee. B4 implements and validates actual exits/fallbacks.
- Measurements: [profiling.py](../src/adaptive_llm_scheduler/profiling.py), schema `phase1-profile-v1`. Non-stage service measurements and hook diagnostics remain separate. Warmups are excluded; quality uses unique first-repeat samples. Never sum overlapping stage durations or treat process-lifetime peak RSS as a resettable request peak.
- Tests: `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`. The real checkpoint check is opt-in with `RUN_MODEL_TESTS=1`; backend fixtures/Linear instrumentation tests are labelled synthetic or tiny-model functional checks, not benchmark results.

## Source requirements audit and reserved work

| Requirement | A-side disposition | Arian's reserved follow-up |
| --- | --- | --- |
| Select model, data, metric | A1/A2 revisions, splits and score fixed | Use unchanged inputs/settings for all comparisons |
| Implement available approximations; measure latency and quality | A3 baseline API, A4 runner, A5 profiler; full calibration baseline validated | B1–B5 merged controls; matched hardware measurements tracked separately |
| FP16, FP6, INT8, INT4 | Complete [feasibility matrix](feasibility.md); none implemented as an A-side approximation | B1 validates each exact format. Native CPU FP6 unavailable; INT4 route/emulation requires explicit labelling. Do not substitute FP8/NF4 silently |
| Attention window and token reduction | Adapter boundaries and counts available | B2/B3 preserve masks/positions, demonstrate effective processed lengths and measure quality |
| Quality-controlled early exit | Criterion defined, trained exits unavailable/unvalidated | B4 validate criterion and cache-safe fallback or record the blocker and proposed remedy |
| Default/fixed precision/fixed approximation baselines | Only default execution implemented in A | B1–B5 supply static variants; adaptive baseline remains Phase 2 |
| Latency distribution, percentiles, quality and resources | A5 schema/aggregator supplied; A6 real report validated | B5/B6 repeat matched measurements; unavailable energy remains explicit |
| Budget/resource-aware layer scheduling and workload/load plots | Preserved in [full requirements matrix](REQUIREMENTS.md), not implemented | Phase 2: budget/quality, misses versus arrival rate, on-time counts, adaptive-versus-baseline comparisons |
| Final scheduler/results/analytical report | A-side package only; no final-project completion claim | B6 Phase 1 report, then separately authorized Phase 2 work |

Known risks: the small base model has low measured first-word quality; early-exit confidence can be misleading without trained exits; masks alone do not reduce dense attention FLOPs; emulated low-bit weights do not establish native acceleration; CPU sampling/hooks add overhead. The 6 GiB admission gate and 4 GiB RSS budget are unchanged. Technical limitations do not waive project requirements or constitute approved scope changes. The user explicitly deferred early-exit calibration in the current empirical run; its quality qualification remains open.

## Reviewer acceptance checklist — Arian-Akbari

- [ ] Review A1–A5 changes and reproduce environment, offline model inference and manifest preparation.
- [ ] Rerun the full calibration baseline with enough RAM and inspect all 776 outcome records, raw timing samples, failures, repeated-output consistency and aggregate distributions.
- [ ] Confirm report provenance, 256 unique quality examples, 768 measured requests, memory-method limitations and explicit energy unavailability.
- [ ] Agree on backend/control interfaces, quality criterion and measurement boundaries before B implementations.
- [ ] Record review/acceptance in the repository review workflow. Only then update the A6 checkbox and readiness state; no acceptance has been supplied yet.

Raw datasets, prompts, generated outputs, model weights and per-request performance records stay in ignored `data/`, `models/` and `results/`. Commit curated aggregates and source/configuration references only.

## Open FP6 timing result

Clean FP6 timing remains open: the original full profile includes a 128.499590 s standby interval. A fresh full retry was deferred before model loading with 3,488,296,960 bytes available versus 6,442,450,944 required. The original observations remain starred in the report; no samples or memory thresholds were altered. INT4 has a successful full fresh profile, with its original standby-affected attempt retained. Eight complete records therefore do not mean eight uncontaminated latency profiles or full Phase 1 completion.
