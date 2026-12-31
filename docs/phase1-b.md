# Phase 1 approximation runs

Run from the repository root on the selected Windows CPU with the pinned Python,
Torch, and Transformers versions in `requirements/backend-cpu-windows.lock.txt`.
Keep model and dataset files local under ignored `models/` and `data/`. The A4
manifest must already exist and match the pinned dataset checksum.

## Measured evidence

The full A6 baseline and eight Windows profiles are validated; the ninth option,
INT8, has a preserved preparation failure and no measured result. See the
[measured report](phase1-report.md), [run provenance](windows-empirical-run.md)
and [aggregate audit](evidence/windows-empirical-validation.json). Each completed
option has 776 successful requests (eight warmups, 768 measurements), with
zero failures and repeated-output mismatches. The local archive regenerated the
report and plots byte-identically after extraction. Early exit and A6 teammate
acceptance remain open. INT8 is blocked by the pinned Torch build exposing only
onednn while the merged adapter requires x86/fbgemm; no engine was substituted.

The default reporting command rejects the failed suite. To export complete
measurements alongside explicit failure evidence, use
`python -m adaptive_llm_scheduler.reporting <suite-directory> --allow-failed-options --profiled-source <original-source-snapshot>`.
The exact source snapshot must match the run hashes; only reporting.py may differ
after measurement. The archive preserves both versions and its provenance record
gives the exact regeneration command.

## Current empirical scope

The user explicitly requested skipping the incomplete early-exit calibration to
accelerate the selected-hardware run. Run the **nine fixed options** with all
256 held-out examples, eight warmups and three timing repeats. Early exit remains
open: no selected depth/threshold or conclusion that all candidates failed is
claimed. This is a deferred requirement, not a quality-gate waiver.

For this fixed-only scope, copy the evaluation config to a fresh output path and
run `python -m adaptive_llm_scheduler.suite --config <fresh-config.json> --allow-evaluation`
without `--calibration`. Do not tune settings using the held-out results. The
original complete-calibration workflow below remains the required path before
any future early-exit evaluation; use a separate output directory for it.

## Complete calibration workflow (early exit deferred in the current run)

1. Prepare and verify the manifest:
   `python -m adaptive_llm_scheduler.experiments prepare --config configs/phase1-calibration.json`
2. Calibrate early exit on the 256 calibration requests:
   `python -m adaptive_llm_scheduler.experiments calibrate --config configs/phase1-calibration.json`
3. Freeze the selected pair in `results/phase1-calibration/early-exit-calibration.json`.
   If `selected` is null, early exit is omitted from the suite. The suite
   verifies all 16 candidate quality gates and checks that calibration used
   the pinned Windows backend and current source. Calibration timing is
   unwarmed diagnostic wall time, not a B5 profile.
4. Run matched held-out profiles, including the selected exit if eligible:
   `python -m adaptive_llm_scheduler.suite --config configs/phase1-evaluation.json --allow-evaluation --calibration results/phase1-calibration/early-exit-calibration.json`
5. Install the optional plotting dependency, then build the report:
   `python -m pip install -r requirements/report.txt`
   `python -m adaptive_llm_scheduler.reporting results/phase1-suite`

Use a fresh `output_dir` for retries. A nonzero suite exit means at least one
configuration failed; inspect `suite.json`, each `run.json` and each
`profile-summary.json`. Report
generation rejects incomplete or unmatched profiles. Request latency excludes
model preparation but includes token selection, exit checks, and fallback.
Diagnostic `--stages` hooks are for the standard forward path; manual window
and early-exit paths use only service-level timing.
The A5 profiler samples request RSS and records process-lifetime peak RSS;
the latter includes preparation. Energy remains unavailable without a validated
CPU joule meter. FP6/INT4 references are FP32 execution after weight rounding.
The report and raw measurements stay under ignored `results/`; publish only
reviewed aggregate artifacts, with their environment and protocol identities.
`phase1-reproducibility.zip` contains the report, figures, selected dataset
manifest, calibration evidence, configurations,
environment summaries, and timing/score records with prompt and reference text
removed. Extract it and rerun the reporting command to recreate the figures.

## Open FP6 timing result

Clean FP6 timing remains open: the original full profile includes a 128.499590 s standby interval. A fresh full retry was deferred before model loading with 3,488,296,960 bytes available versus 6,442,450,944 required. The original observations remain starred in the report; no samples or memory thresholds were altered. INT4 has a successful full fresh profile, with its original standby-affected attempt retained. Eight complete records therefore do not mean eight uncontaminated latency profiles or full Phase 1 completion.
