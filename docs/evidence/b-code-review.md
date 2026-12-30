# Phase 1 B code review — 2026-12-30

Scope: B1–B6 changes against `origin/main`, including the real flow from configuration and pinned data through backend inference, A5 request profiling, calibration, suite validation, reporting, and the reproducibility bundle. This is a single-process offline experiment, not a concurrent request service.

## Resolved findings

1. **Early-exit selection could bypass the quality gate.** The suite previously checked only protocol and manifest identities before accepting a `selected` depth/threshold. It now recomputes eligibility for every candidate, requires the first eligible pair, and checks pinned Windows backend and source provenance before held-out evaluation. A test confirms an unqualified artifact is rejected before any profile starts.
2. **Calibration timing was missing.** The protocol requires a latency record for each candidate. Calibration now records mean wall time for every candidate and the baseline, labelled as unwarmed diagnostic timing so it cannot be mistaken for the B5 profile.
3. **The report bundle omitted calibration evidence.** The suite now copies the validated record into its output. Reporting checks that a selected early-exit profile matches it and includes it in the bundle. The bundle extraction test covers this path.
4. **The report bundle omitted the selected dataset manifest.** The suite now copies the manifest, reporting checks its digest and evaluation IDs against every profile, and the bundle includes it. This lets a reviewer audit which examples the reported measurements used without distributing raw text.

## Checks

- Input validation, unsupported-mode errors, prompt/reference separation, cache fallback, token counts, fixed-seed measurement matching, raw-to-summary consistency, and source/protocol identity were reviewed.
- `38` automated tests passed; `1` real-model test was skipped because this Mac does not match the pinned Windows runtime.
- A one-request profile with the pinned checkpoint completed through the shared A5 profiler on macOS. It is functional integration evidence only.
- PDF source was compiled with XeLaTeX and all rendered pages were inspected.

## Remaining evidence

The full 256-request calibration and matched profiles on the selected Windows CPU have not run. Consequently, FP16/INT8 behavior on that machine, actual quality/latency/memory results, and the final empirical B6 report remain unverified. No performance or energy claim is made from the Mac checks.
