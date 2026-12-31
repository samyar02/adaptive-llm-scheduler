# Selected-machine Phase 1 empirical run

This record covers real CPU measurements on the selected Windows i7-13620H
machine. A6 uses the calibration split; the fixed-option suite uses the separate
held-out evaluation split. Earlier macOS ARM functional checks and the earlier
memory-blocked Windows attempt are not mixed with these measurements.

## Scope and remaining acceptance

The user explicitly requested stopping the unfinished early-exit calibration and
running the nine prespecified fixed options at 256 examples × three timing
repeats, with eight warmups per option. No selected depth/threshold was produced.
The interrupted implementation did not persist a completed-candidate count; no
claim that all 16 candidates were checked or that none qualified is made.
Early-exit calibration and its qualified evaluation remain open. Any future
selection must use calibration only and be frozen before a fresh evaluation;
held-out results must not be used to choose a threshold.

B1–B6 ownership remains Arian-Akbari's. These are measurements of his merged code,
performed locally at the user's request. **A6 teammate acceptance remains
pending**; this run does not approve it on Arian's behalf.

## Machine, software and fixed protocol

- Intel Core i7-13620H: 10 physical cores, 16 logical processors; physical RAM
  **16,857,817,088 bytes**. Windows 11 Home x64, version **10.0.26300**. Python's
  platform string identifies the kernel as `Windows-10-10.0.26300-SP0`.
- CPU inference only; Intel UHD Graphics driver 32.0.101.7076 was detected but
  not used. Four intra-op threads, one inter-op thread, batch size one.
- Python **3.11.9**, Torch **2.9.1+cpu**, Transformers **4.57.3**; dependencies from
  [the Windows pins](../requirements/backend-cpu-windows.lock.txt). Matplotlib
  **3.10.1** generates plots. No model, dataset or core backend pin was changed.
- Model `HuggingFaceTB/SmolLM2-135M`, revision
  `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`; eager attention, greedy decoding,
  full 30-layer FP32 default, at most 16 generated tokens.
- Dataset `EleutherAI/lambada_openai`, English, revision
  `900124bf3b8235c6daf21033af9948b3f07346c4`; input SHA-256
  `4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226`.
  Of 5,153 rows, two duplicates are removed: 5,151 eligible unique examples,
  256 calibration, 256 evaluation and 4,639 reserve, seed **42**.
- Protocol SHA-256
  `4bbb52c9dae5983bba86336c06e575a2f84059001a4bb7564c3b488cd539ab09`.
  The manifest hash and exact source hashes are exported in the
  [aggregate validation evidence](evidence/windows-empirical-validation.json).
- The **6 GiB** free-memory admission gate and **4 GiB** cooperative process RSS
  budget are unchanged. Earlier insufficient-memory artifacts were preserved;
  successful runs use fresh directories.

The source base is commit `dfa46b3689166b9fd2d854afecc61eda3e914857` with two
reporting-only corrections: legacy baseline records may omit the new optional
exit threshold, and plot labels are separated from overlapping measured points.
The inference, dataset selection, scorer and timing implementations are unchanged.
Each run records its source file hashes. The reporting module's subsequent
explicit-failure export requires an exact original-source snapshot and permits
only `reporting.py` to differ from those hashes. The archive preserves both the
profiled source and report-generation source, with separate hash maps in
`reporting-provenance.json`. Documentation edits made while profiling do not
change the inference code.

## Results and interpretation

The [A6 baseline report](baseline-report.md) and
[A6 evidence](evidence/a6-validation.json) record the full calibration baseline:
**6/256** exact matches; **0.696443 s** mean, **0.674586 s** p50,
**0.851125 s** p90, **0.904358 s** p95, **1.138957 s** p99, and
**1,153,257,472 bytes** maximum sampled request RSS. All 776 requests succeeded.
The accuracy Wilson 95% interval is **[0.010785, 0.050181]**.

The separate [fixed-option report](phase1-report.md) contains the held-out
per-option measurements and measured figures; the
[Persian PDF](../report/main.pdf) explains their comparisons. Its FP32 reference
must be used for B comparisons rather than the A6 calibration accuracy.
Quality is first-generated-word exact match, case- and punctuation-sensitive,
over **256 unique examples**. Three repeated timings do not create 768
independent quality observations. Failures score zero and remain in denominators.
The low base-model accuracy and small subset limit generalization; differences
of a few correct examples do not establish statistical superiority.

FP16 is a full-model dtype cast. The INT8 adapter requires x86/fbgemm for native
dynamic quantization of decoder Linear modules, but the pinned Windows
Torch 2.9.1+cpu build exposes **only `['onednn']`**. This is a real engine-support
blocker; no engine, precision or Torch version is substituted, and the INT8
empirical result remains open. The exact suite initialization failure and attempted
request count are retained in the report and evidence. FP6-reference and INT4-reference
round decoder weights and execute FP32 arithmetic; they do not demonstrate
native low-bit acceleration or packed-weight memory savings. Window sizes
128/256 and suffix token retention 50%/75% are fixed before evaluation. Window
prefill remains dense, so a shorter window does not guarantee lower latency.

## Measurement boundaries and validation

Each profile has eight calibration warmups and three repeats of the same 256
evaluation examples: **776 total requests, 768 timed requests**. Sequential option
processes avoid concurrent benchmark interference. A monotonic service timer
includes input token selection/tokenization, generation, checks/fallback where
applicable, and output decoding. It excludes model loading/precision preparation,
warmups, quality scoring and file journaling. Diagnostic stage hooks are disabled.
Preparation and process-lifetime peak RSS remain available in local run records.

Request RSS is sampled at **0.01 s** intervals using Windows
`GetProcessMemoryInfo`. Brief peaks may be missed; this is whole-process resident
memory, not isolated model allocations. Process-lifetime peak RSS includes
preparation and must not be interpreted as a resettable request peak. No validated
joule meter was used, so energy is **unavailable**, with no estimate substituted.

Suite validation inspects `suite.json`, every `run.json`,
`profile-summary.json` and request journal. It checks the exact option list,
manifest/protocol/model/source identities, all request outcomes, warmup and
repeat counts, requested versus effective options, repeat output consistency,
256 unique quality examples and latency aggregates recomputed from the samples.
Any failed option must remain visible and be investigated; retries require fresh
output directories and must not silently replace failed evidence.

The latency boxplots suppress outlier markers for readability; all samples,
including tails, remain in the reported mean and percentiles and local records.
Runs are sequential in one machine session, not randomized interleaved trials;
background activity, thermal state and option order can affect comparisons.
No deadline-miss, arrival-rate, on-time completion, quality-versus-budget or
adaptive-scheduler measurements are claimed. Those remain **Phase 2** work.

## Local artifacts and reproduction

Fresh artifact root: `results/windows-phase1-20261230T210621Z/`:

- `a6-baseline/`: original baseline run, summary and request journal.
- `phase1-calibration/`: interrupted calibration attempt; no completed selection.
- `early-exit-scope-change.json`: explicit omission reason and open status.
- `phase1-suite/`: nine option directories, suite record, report, three plots and
  `phase1-reproducibility.zip`.
- `archive-verification/`: isolated extraction used to regenerate report/figures.
- Wrapper stdout/stderr retain errors and subprocess return codes.

Use `.venv/Scripts/python.exe` and `HF_HUB_OFFLINE=1`. The copied configs in that
root record the actual output paths. To rerun, copy configs to new output paths;
never overwrite these artifacts. Commands are in
[the A6 handoff](handoff-phase1.md) and [the B run guide](phase1-b.md).
The default B reporting command rejects failed suites. To report completed
measurements together with explicit failed-option evidence, use
`python -m adaptive_llm_scheduler.reporting <suite-directory> --allow-failed-options --profiled-source <original-source-snapshot>`.
This does not label the suite successful, infer missing metrics or remove the
failed option. The snapshot is verified against recorded source hashes; changes
to inference, scoring, profiling or other source files are rejected.

The reproducibility archive contains configs, environment snapshots, source,
manifest, summaries and sanitized timing/score records. Its SHA-256 and validation
results are in the aggregate evidence. Extract it, put its `src/` on `PYTHONPATH`,
and use the command in `reporting-provenance.json` to regenerate the report and
figures, including the explicit failure evidence.
The archive and all raw per-request material stay local under ignored `results/`.
Only reviewed aggregate evidence, figures, documentation and report sources/PDF
are committed. Model weights, downloaded data, prompts and generated text are
excluded from Git.

## Standby investigation, fresh retries and submission checkpoints

Windows Kernel-Power events 506/507 corroborated Modern Standby intervals during
the original FP6/INT4 profiles. Their recorded maximum service times were
128.499590 s and 1,065.078319 s; original means were 0.803647 s and 1.998196 s.
These original measurements were preserved without trimming. After the original
suite finished, INT4 was repeated completely in fresh `int4-retry-awake/` with
eight warmups and 256 examples × three repeats. The fresh `fp6-retry-awake/`
attempt was deferred before loading: 3,488,296,960 bytes available versus
6,442,450,944 required; zero requests were attempted. Its original timing remains
starred and clean FP6 timing stays open. A temporary SYSTEM_REQUIRED wake request prevented
idle sleep, without changing the display or power plan, and was released afterward.
INT4 outputs and scores were checked to match across the original and fresh attempts.

The reported `phase1-suite-reviewed/` comparison selects the full fresh INT4
profile and preserves its original under `prior-attempts/`. FP6's deferred attempt
is preserved under `deferred-attempts/` with its exact blocker.
`comparison-provenance.json` records original/selected run IDs, complete aggregate
timings and corroborating power events. This is a transparent assembly of actual
recorded profiles, not a claim of one uninterrupted replacement suite. All nine
original options were attempted; INT8's failure is retained. Primary tables have
eight complete records (6,208 requests, 6,144 measured), including starred FP6;
including the preserved prior INT4 attempt, nine successful profiles contain 6,984 requests. The
additional repeats do not create new independent quality examples.

The user's submission deadline was handled with immutable, explicitly interim
`submission-snapshot/` and `submission-snapshot-v2/` packages while experiments
continued. V2 contains seven complete profiles, pending 75% token retention,
blocked INT8 and openly labelled standby-affected FP6/INT4 timings. These local
checkpoints were not overwritten by the later reviewed report.

Final repository validation: 44 tests, 43 passed and one opt-in model test skipped;
real checkpoint inference is covered separately by the hardware experiments.
INT8-specific conditional test branches cannot execute without x86/fbgemm, so
the passing test count is not native INT8 validation. Dependency checks passed.
