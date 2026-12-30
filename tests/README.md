# Tests

`test_handoff.py` validates aggregate-only report export, missing/deferred states, pinned model/protocol/manifest coverage, sample/repeat counts and rejection of smoke runs as full baselines. Its completed-artifact fixtures are synthetic, never model performance evidence. The generator always leaves human teammate review pending.

`test_profiling.py` checks CPU timing/resource semantics, percentile calculations, repeat-independent quality counts, matched permutations, failed samples, diagnostic-hook cleanup and cooperative RSS stopping. Its real Torch hook test uses a tiny Linear module; this is instrumentation validation, not an LLM benchmark. Energy remains unavailable without calibrated instrumentation.

`test_experiments.py` checks offline preparation, duplicates/exclusions, manifest/protocol validation, held-out opt-in, failure journaling, reference isolation and interrupted/deferred initialization using synthetic fixtures. These tests require no downloaded dataset or model.

Run standard-library tests from the repository root after the editable install with `python -m unittest discover -s tests -v`. `test_evaluation.py` checks hand-verified exact-match scores, reference withholding, input validation, reproducible selection, duplicate handling and split isolation. It uses synthetic text and needs neither a model nor downloaded data.

`test_backend.py` covers configuration rejection and input envelopes without optional dependencies. With the pinned backend installed, it also runs a tiny random Llama offline to check deterministic generation, new-token decoding, stage hooks, eval/no-grad behavior and failure on nonfinite logits. These are functional tests, not quality measurements.

`test_backend_model.py` is opt-in with `RUN_MODEL_TESTS=1`, loads the real pinned checkpoint from cache only, and checks repeated outputs and actual model metadata. See [backend instructions](../docs/backend.md) for setup, prefetch and commands. It uses CPU and a synthetic prompt, not held-out dataset examples. The real-model test remains skipped in routine CI; the Windows backend job runs tiny-model tests without downloading weights.
