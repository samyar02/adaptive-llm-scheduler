# Phase 1 — static approximation profiles

**Open empirical limitation:** starred profiles contain a corroborated standby interruption. Their recorded observations are retained, but clean compute-latency results remain unavailable. The fresh retry was deferred by the unchanged 6 GiB memory gate.

Protocol SHA-256: `4bbb52c9dae5983bba86336c06e575a2f84059001a4bb7564c3b488cd539ab09`.  Manifest SHA-256: `5f93023207fb655cedf348108a713651f944f6a5bb7520d50e7fd1aaf6d64b4a`.

Quality is exact match on the first generated word over 256 held-out requests. Each option uses identical requests and seeds, eight calibration warmups, and three timing repetitions. Model preparation is outside request latency.

| Option | Accuracy | Drop vs FP32 | Mean (s) | p50 (s) | p90 (s) | p95 (s) | p99 (s) | Repeat-mean SD (s) | Max sampled RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fp32 | 0.0156 | +0.0000 | 0.6042 | 0.5862 | 0.6532 | 0.7003 | 0.8487 | 0.0192 | 1069.7 |
| fp16 | 0.0156 | +0.0000 | 1.9733 | 1.7107 | 2.5266 | 4.1067 | 4.8271 | 0.3824 | 1428.5 |
| fp6-reference* | 0.0039 | +0.0117 | 0.8036 | 0.5823 | 0.6622 | 0.7756 | 2.1175 | 0.2602 | 1104.9 |
| int4-reference | 0.0117 | +0.0039 | 1.6478 | 1.7544 | 3.0044 | 3.2777 | 3.8945 | 0.6492 | 1333.7 |
| window-128 | 0.0156 | +0.0000 | 0.5878 | 0.5695 | 0.6533 | 0.6930 | 0.8595 | 0.0023 | 1070.1 |
| window-256 | 0.0156 | +0.0000 | 0.5978 | 0.5812 | 0.6611 | 0.7113 | 0.8552 | 0.0089 | 1063.7 |
| tokens-50pct | 0.0078 | +0.0078 | 0.5551 | 0.5381 | 0.6128 | 0.6505 | 0.7659 | 0.0022 | 1048.0 |
| tokens-75pct | 0.0078 | +0.0078 | 0.6359 | 0.5677 | 0.7059 | 0.9393 | 1.9919 | 0.0979 | 1082.3 |
| int8 (FAILED) | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |

## Failed configurations — empirical results remain open

8 configurations have complete measurements; 1 failed. No failed configuration is replaced or assigned fabricated quality or latency.

### int8

Status: `failed`; return code: `1`; attempted requests: `0`.

```text
No supported x86 dynamic INT8 engine: ['onednn']
```


## Standby-contaminated attempts and fresh retries

Windows power events corroborated Modern Standby during original profiles. Successful full retries below used fresh directories with a temporary system-sleep guard. No timing samples were subtracted, trimmed or overwritten. Selection was based on the recorded standby interruption, not held-out quality. The table and plots use the successful full fresh profiles; replaced originals remain in `prior-attempts/` with their recorded outcomes.

| Option | Original mean (s) | Original max (s) | Fresh mean (s) |
| --- | ---: | ---: | ---: |
| int4-reference | 1.9982 | 1065.0783 | 1.6478 |

This is an explicitly assembled comparison of recorded profiles, not a claim that every selected run came from one uninterrupted suite. Each fresh profile again has eight warmups and 256 examples × three repeats. Outputs were checked across attempts; repeated held-out examples are not new independent quality observations. See `comparison-provenance.json` for original/selected run IDs and power events.

## Incomplete clean timing — deferred retries remain open

- fp6-reference: zero attempted requests; `Available memory 3488296960 bytes below required 6442450944 bytes`.

The original starred profile is retained with its full recorded statistics. Its standby-affected mean is not a valid isolated compute-cost claim. No memory threshold was lowered, and no result was fabricated.


![Quality and latency](../report/figures/measured-quality-latency.png)

![Latency distribution](../report/figures/measured-latency-distribution.png)

## Early-exit qualification remains open

The user explicitly requested stopping the unfinished calibration and evaluating only the fixed options. No depth/threshold was selected or evaluated. No conclusion that all 16 candidates failed is claimed.

See `early-exit-scope-change.json` for the recorded scope decision.

![Memory](../report/figures/measured-request-memory.png)

## Measurement limits

FP6 and INT4 use FP32 arithmetic after decoder-weight rounding; they are reference emulations, not native accelerated formats. RSS is sampled during each request, so a brief peak may be missed. CPU energy is unavailable without a validated joule meter. No arrival-rate or deadline results are claimed in Phase 1.

Raw measurements, process-lifetime peak RSS and environment snapshots are in each option directory. Recreate this report with `python -m adaptive_llm_scheduler.reporting <suite-directory>` with `--allow-failed-options` and `--profiled-source <snapshot-directory>`.

The exact profiled source is preserved in `profiled-source/`. Only the reporting module changed after measurement, to render explicit failure evidence; all inference source hashes are unchanged.

## Run scope and validation

8 fixed options completed: 776 successful requests each (eight warmups plus 768 timed requests), zero failures and zero repeated-output mismatches. 1 requested option(s) failed and remain explicit in the report. Quality uses 256 unique held-out examples per measured option. Raw generated token IDs, text and scores were checked across all three repeats.

The user explicitly requested stopping the unfinished early-exit calibration to accelerate this run. No depth/threshold was selected or evaluated, and no claim that all 16 candidates failed is made. Early-exit qualification remains open. A6 teammate acceptance also remains pending.

See [Windows provenance and validation](windows-empirical-run.md) and [aggregate evidence](evidence/windows-empirical-validation.json). The local reproducibility archive was CRC-checked, its source hashes and sanitized records were verified, and its report and three plots regenerated byte-identically in an isolated extraction. Raw records and the archive are excluded from Git.

The original FP6 latency contains a 128.499590 s standby observation. A clean full retry was deferred before model loading: 3,488,296,960 bytes available versus 6,442,450,944 bytes required. The recorded FP6 mean remains visible with an asterisk; clean FP6 timing remains open. Only INT4 has a successful fresh profile selected after the standby investigation.

## Observed comparisons

fp16: 4/256 correct, 3.27× FP32 mean latency; fp6-reference*: 1/256 correct, clean latency unavailable (recorded mean includes standby); int4-reference: 3/256 correct, 2.73× FP32 mean latency.

window-128: 4/256 correct, 0.97× FP32 mean latency; window-256: 4/256 correct, 0.99× FP32 mean latency.

tokens-50pct: 2/256 correct, 0.92× FP32 mean latency; tokens-75pct: 2/256 correct, 1.05× FP32 mean latency.

These are descriptive matched-subset comparisons, not statistical superiority claims. FP16 casting does not guarantee CPU acceleration. FP6/INT4 timings measure FP32 reference arithmetic after rounding. Window prefill remains dense; suffix retention removes context before prefill. The memory plot compares whole-process sampled RSS, not isolated weight storage. Low accuracy, sequential option order and background/thermal variability limit generalization.
