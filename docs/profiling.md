# A5 CPU profiling contract

Implementation: [profiling.py](../src/adaptive_llm_scheduler/profiling.py), integrated into the [offline runner](experiments.md). Schema identifier: `phase1-profile-v1` in `run.json`. This instruments static configurations only. It implements no adaptive policy, arrival generator or deadline scheduler.

## Run

Use A3's environment and cached model plus A4's verified dataset/manifest:

```powershell
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe -m adaptive_llm_scheduler.experiments profile --config configs/experiment.profile.json
```

The profile uses a fresh `results/a5-profile-smoke` directory. For retries or another configuration, copy the config and change `output_dir`; never overwrite a completed, failed or deferred run. Use `subset: calibration` for all 256 examples. Held-out evaluation still requires `--allow-evaluation` after freezing settings.

The A2 protocol supplies eight calibration warmups, three timing repetitions and seed 42. Each repetition gets a deterministic `Random(seed + repeat)` permutation shared across configurations. Smoke profiles use eight measured calibration IDs, not a full benchmark. Warmups precede all measured requests; a warmup failure is journaled and stops the run. Quality uses only measurement repeat zero, so three repeats do not turn 256 examples into 768 independent quality samples.

For detailed stage diagnostics, run the same command with `--stages` and a **different output directory**. Stage hooks alter runtime and must not be pooled with non-stage service runs. `aggregate()` rejects mixed instrumentation modes. The ordinary `run` action remains a single untimed quality pass for backward compatibility.

## Timing boundaries

- Service time is `perf_counter_ns()` immediately around `backend.generate()`, converted to seconds. It includes seed setup, tokenization, model computation, output selection, finite-logit checks and decoding; it excludes scoring, journal writes, model loading, manifest creation and hook installation/removal.
- A5 uses CPU only. CPU operations are synchronous; no accelerator synchronization is necessary. The profiler rejects a backend reporting another device. A future accelerator adapter must add and validate synchronization rather than reusing these CPU timestamps as kernel durations.
- Memory reads at request boundaries are outside the service interval. The 10 ms background RSS sampler runs during generation and can perturb scheduling. Non-stage service timing therefore has sampling overhead; it is not claimed to have zero instrumentation cost.
- One-time initialization/admission/loading/identity inspection is recorded separately as `model_initialization_seconds` on successful load. It does not enter request latency distributions. Warmup and diagnostic times are also kept distinct.
- Diagnostic `model_forward` hooks classify the first forward call in a request as prefill and subsequent calls as decode, including one-token prompts. The root forward includes the head but excludes generation logic outside forward. Summed root prefill/decode time need not equal service time.
- This phase classification is validated for A3's single-prefill cached decode. A future adapter that rebuilds caches, re-prefills or makes extra verification forwards must supply/revalidate phase tagging before using these diagnostic labels. Service wall timing still includes all such work; call order alone does not identify fallback work correctly.
- Decoder, attention, MLP, embedding, normalization and head samples are inclusive and nested. **Do not sum overlapping stages.** Hooks are removed even if generation fails. CPU-only stage timings must not be interpreted as asynchronous GPU timings.

## Request record schema

Base records retain `run_id`, `sample_id`, request index, seed, requested options, effective settings, original/processed input counts, generated IDs/count (length of IDs), completion, reference, score, status and error fields. Unknown effective settings/token counts on failure are null. Ground truth remains evaluator-only. Generated text and references stay in ignored local journals.

`phase` is `warmup` or `measurement`; `repeat` is -1 for warmups, otherwise zero-based. Profile records add `measurement`:

| Field | Unit / semantics |
| --- | --- |
| `start_monotonic_ns`, `completion_monotonic_ns` | Integer process-local monotonic nanoseconds, not UTC or comparable across machines |
| `service_seconds` | Nonnegative wall duration, including elapsed time for failed requests |
| `arrival_monotonic_ns`, `deadline_monotonic_ns` | Null placeholders for later workload evaluation; no deadline behavior implemented |
| `instrumentation` | `sampled_rss` or `stages_and_sampled_rss` |
| `sample_interval_seconds` | 0.01, a requested polling interval, not a guaranteed sampling frequency |
| `sampled_request_peak_rss_bytes` | Maximum observed current RSS among initial, periodic and final reads; may miss brief spikes |
| `process_lifetime_peak_rss_bytes` | OS high-water RSS since process startup; may reflect model loading or previous requests, never labelled a resettable per-request peak |
| `memory_samples`, `memory_method`, `memory_errors` | Successful sample count, reader description and observed reader errors; unavailable peaks are null |
| `energy_joules`, `energy_unavailable_reason` | Null and explicit reason: no calibrated CPU energy reader configured. No TDP-based estimate |
| `stage_samples` | Null in service-only mode; otherwise stage name, prefill/decode tag and inclusive duration in seconds |
| `prefill_model_forward_seconds`, `decode_model_forward_seconds` | Diagnostic root-forward totals; null when hooks are disabled, with a reason |

Windows memory uses `GetProcessMemoryInfo` current working set and peak working set. Linux uses `/proc/self/status` VmRSS/VmHWM. Other platforms explicitly report unavailability until a reader is validated. No memory delta is substituted for peak usage.

The selected 4 GiB process budget is checked after loading and against sampled current-RSS peaks after each request, including warmups. A breach preserves that request as a failed record and stops subsequent requests. This is a **cooperative sampled limit**, not an OS allocation cap: a single operation can overshoot before it returns or be killed by the OS. A1's separate 6 GiB available-memory gate still controls admission; it is unchanged.

## Summary and failures

`profile-summary.json` contains all-outcome and success-only service-time distributions, per-repeat distributions, counts, mean, sample standard deviation, min/max and p50/p90/p95/p99. Percentiles use linear interpolation at `(n - 1) * p`; a singleton has zero dispersion, and empty groups have null statistics. Sorted `ecdf_samples` support plotting cumulative distributions at ranks `i/n`. Keep raw per-request timing records for traceability and paired comparisons. Small smoke-run p99 values are descriptive, not robust tail estimates.

Quality includes the first repetition's unique request count, correct count, accuracy and Wilson 95% interval. Failed requests remain score zero in the denominator. Repeat output mismatches are counted separately; nondeterministic repeats are not averaged into a larger quality sample. Failure counts remain visible even when success-only latency appears better. No paired significance or cross-option quality claim is implied by marginal intervals.

Summaries include run lifecycle status and a quality-coverage flag. Incomplete or deferred runs are not final quality results. Missing timing samples are counted explicitly. Diagnostic and non-stage timing samples cannot be pooled. Raw samples remain in ignored `results/`; do not commit prompts, outputs, weights, manifests or request journals as benchmark artifacts.

## Validation and limits

Functional tests cover hand-checked percentile values, failures retaining elapsed time, missing memory/energy semantics, matched permutations, repeat-independent quality counts, hook cleanup and sampled-RSS stopping. Diagnostic hooks were exercised on a real tiny Torch Linear module; fixtures used for runner/failure scenarios are explicitly synthetic and are not model benchmarks. The actual Windows reader and monotonic wall timer were also probed without model inference.

The real pinned-model profile was **deferred** by the unchanged memory admission rule: 2,300,964,864 bytes available versus 6,442,450,944 required. No model profiling requests ran and no LLM latency/quality/energy result is claimed. [Curated validation evidence](evidence/a5-validation.json) records this distinction. Retry with a new output directory when sufficient memory is available. A6 must still run/validate the full baseline and obtain teammate handoff review; B1–B6 remain reserved for Arian-Akbari.

Subsequent hardware evidence: that A5 attempt remains a historical deferred
record. A fresh [A6 full calibration profile](baseline-report.md) now has 776
successful requests and validated quality, latency percentiles and sampled RSS;
the admission gate and RSS budget were not lowered. A6 teammate acceptance
remains pending. Arian's merged B code uses the same profiler for the
[selected-machine fixed-option experiment](windows-empirical-run.md); no
functional-test or macOS timings are pooled into its Windows measurements.
