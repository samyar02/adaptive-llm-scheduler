# A4 offline experiment runner

The runner prepares reproducible manifests and executes one named static configuration. It records quality inputs/outputs, failures and provenance. A5 adds the optional [CPU profiling mode](profiling.md) with repeated timings, summaries and memory instrumentation; the ordinary `run` mode remains untimed. Energy is explicitly unavailable without a calibrated reader. Approximation adapters remain B tasks. No scheduler, arrival generator or budget sweep is implemented.

## Preparation and smoke command

Use the installed [A3 environment](backend.md) and cached model/tokenizer. Download the pinned dataset once into ignored `data/` (the following PowerShell command requires network access):

```powershell
New-Item -ItemType Directory -Force data | Out-Null
Invoke-WebRequest 'https://huggingface.co/datasets/EleutherAI/lambada_openai/resolve/900124bf3b8235c6daf21033af9948b3f07346c4/data/lambada_test_en.jsonl' -OutFile data/lambada_test_en.jsonl
```

The runner verifies the full A2 SHA-256 and row count before parsing; it never downloads a different revision or executes a remote dataset script. After caching the data and A3 tokenizer/model, both commands are offline:

```powershell
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe -m adaptive_llm_scheduler.experiments prepare --config configs/experiment.smoke.json
.\.venv\Scripts\python.exe -m adaptive_llm_scheduler.experiments run --config configs/experiment.smoke.json
```

`prepare` creates `data/phase1-manifest.json`. It does not overwrite an existing differing manifest; compare protocol/source changes and choose a new path explicitly. `run` regenerates preparation and requires exact equality with that manifest before inference. Unknown experiment fields, changed A2 protocol, invalid selection or unsupported options fail explicitly. A2's canonical protocol fingerprint locks every generation, scoring and selection field; implementing another protocol requires an explicit new version and validator update, not silent ignored fields.

Config paths resolve from the repository working directory. `experiment.smoke.json` runs the first eight calibration examples using A2's 16-token greedy cap. `experiment.example.json` is the same runnable schema with a different output directory. The older illustrative adaptive-policy/budget fields have been replaced; Phase 2 requirements remain in REQUIREMENTS.md.

## Manifest and matching

Preparation uses the cached pinned tokenizer with no added special tokens. It excludes malformed/empty/overlong prompts rather than truncating, deduplicates whitespace-normalized content IDs, selects deterministic representatives and applies the seeded A2 hash ordering. The manifest stores source/protocol/tokenizer identity, selection settings, exclusion counts, all partition IDs and input-token counts; it contains no prompt/reference text. Its canonical digest is included in each run.

To compare static configurations later, use the same source, protocol, manifest, subset, seed and generation cap, with a distinct `configuration_name` and new `output_dir`. Unsupported controls currently fail through A3's capability validation. References are reconstructed for the evaluator but are never present in `InferenceRequest`.

Use `subset: calibration` for all 256 calibration requests. Held-out `subset: evaluation` requires `--allow-evaluation` after freezing configurations; merely preparing its IDs does not run inference on evaluation examples. A4 validation uses only calibration smoke examples. The custom split is not an official full LAMBADA result.

## Run artifacts and failure semantics

Each run creates a new output directory and refuses to overwrite one that exists. For another run, copy the config and change `output_dir`. Artifacts are:

- `run.json`: unique run ID, UTC creation time, config/protocol snapshots, manifest digest/counts, requested IDs, effective backend, environment, installed versions, Git revision/dirty status, Python source hashes, counters and lifecycle status.
- `manifest.json` and `backend-selection.json`: exact preparation and backend snapshots.
- `requests.jsonl`: incrementally flushed records with stable sample ID/order, evaluator-only prompt/reference, requested controls, seed, completion, generated IDs, effective settings, scores and exceptions.

Ordinary per-request exceptions become failed records with score zero and stay in the denominator; execution continues. Completed runs distinguish `completed` from `completed_with_failures`. Initialization failures mark the run failed; interrupts preserve the journal and mark it interrupted. Requested IDs and attempted counters identify remaining requests; interrupted runs are not assigned a completed accuracy or silently resumed. An OS kill/power loss can leave `running` metadata, so inspect journal/counters before analysis. Files are flushed per request and metadata is replaced atomically; this is not a transactional database.

Before loading the model, the CLI enforces A1's 6 GiB available-system-memory admission threshold. Below it, the run is deferred with an explicit error and `run.json` status `deferred`, with zero attempted requests. Choose a new output directory when retrying after freeing memory. This is not an OS reservation or a 4 GiB process-RSS limit. A5 now adds cooperative RSS-budget checks and profiling via the separate `profile` action. The original A4 `run` action remains untimed; see profiling.md for exact measurement semantics.

Raw artifacts contain dataset text and outputs and must stay under ignored `data/` and `results/`; do not commit them. Only aggregate validation evidence belongs in docs. No credentials or environment-variable dump is recorded.

## Validation

Tests cover deterministic reordered inputs, duplicate isolation, exclusions, checksum/protocol/config errors, manifest tampering, evaluation opt-in, no reference field in backend requests, failure retention, initialization/interrupt/deferred status and overwrite refusal. Backend test doubles are explicitly labelled synthetic.

Real preparation verified 5,153 rows, removed two duplicates, and selected 256 calibration, 256 evaluation and 4,639 reserve IDs. No prompts were malformed, empty or over the token limit. The real eight-request smoke was correctly deferred before model loading: available memory was 2,380,455,936 bytes against the required 6,442,450,944 bytes. Zero model requests were attempted, and no dataset quality result is claimed. A3 previously validated the model itself; an end-to-end dataset run must be retried when enough memory is available. See [curated validation evidence](evidence/a4-validation.json). The A6 teammate review and full baseline handoff remain pending.

Subsequent hardware evidence: the historical A4 deferred attempt above is
preserved. The fresh [full A6 baseline](baseline-report.md) passed the unchanged
memory gate and completed all 776 calibration requests. Its dataset measurements
supersede the need to retry that smoke for empirical coverage; A6 teammate
acceptance remains pending. Current fixed-option scope and exact blockers are
recorded in [Windows provenance](windows-empirical-run.md).
