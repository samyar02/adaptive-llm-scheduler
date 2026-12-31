# A3 CPU baseline backend

A3 supplied one-prompt, full-depth FP32 inference for the pinned SmolLM2-135M model. Arian's merged B implementation extends the same backend with static precision, attention-window, suffix-token and early-exit controls. Dataset preparation, experiment orchestration and profiling aggregation remain separate components; no adaptive scheduler is implemented. See [the teammate handoff](TEAMMATE_HANDOFF.md), [B run guide](phase1-b.md) and [selected-machine provenance](windows-empirical-run.md).

## Setup and run

From the repository root on the selected Windows machine:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/backend-cpu-windows.lock.txt -e .
$env:HF_HUB_DOWNLOAD_TIMEOUT = '120'
$env:HF_HUB_ETAG_TIMEOUT = '30'
.\.venv\Scripts\python.exe -m adaptive_llm_scheduler --prompt "The capital of France is" --max-new-tokens 8
```

The first invocation downloads the pinned tokenizer and safetensors into ignored `models/huggingface/`. Subsequent offline invocation:

```powershell
.\.venv\Scripts\python.exe -m adaptive_llm_scheduler --prompt "The capital of France is" --max-new-tokens 8 --local-files-only
```

The resolved Windows pins include the official `torch==2.9.1+cpu` build, fetched from PyTorch's CPU index. The shorter direct requirements remain available for fresh dependency resolution, but do not reproduce every transitive version. The longer first-download timeout accommodates the observed CDN connection delay and does not change model settings. No Windows security or developer-mode setting is required; the Hugging Face cache can copy files when symlinks are unavailable.

The JSON output contains backend identity, effective controls, completion text, input count, generated token IDs and stop reason. Only the new continuation is decoded. Prompt/reference pairs, scoring and timing belong outside the backend. This synthetic smoke prompt is not an evaluation sample or a quality benchmark.

## Interface and extension points

`InferenceBackend` defines `capabilities`, `named_stages()` and `generate(request, options)`. `TorchCPUBackend.load(BackendConfig.from_selection(...))` is the production construction path. The component constructor also accepts a model/tokenizer for local tiny-model tests; injected components do not establish pinned-checkpoint provenance.

`InferenceRequest` contains prompt, output cap and seed; there is deliberately no reference-answer field. `GenerationResult` carries generated IDs, completion, token count, effective settings and EOS/length status. Exceptions represent failed requests; A4 must preserve them as failure records rather than silently omitting requests.

`ExecutionOptions` is the static control surface. Its defaults remain FP32, full attention, all prompt tokens and full depth. The merged B adapters add FP16 casting, FP6/INT4 reference weight rounding with FP32 arithmetic, dynamic INT8 decoder Linear conversion when x86/fbgemm is present, bounded attention windows, suffix token retention and intermediate-head early exit with cache fallback. Only one precision is prepared per resident backend; unsupported configurations raise explicitly. The actual pinned Windows Torch build exposes only onednn, so the current INT8 adapter is blocked; no engine substitution is made. Early exit requires calibration qualification before evaluation and remains unqualified in the user-revised empirical scope. Ownership remains Arian-Akbari's. A1 capability research alone does not establish runtime support.

`named_stages()` exposes actual modules through a read-only mapping: `embedding`, `decoder.1` through `decoder.30`, each decoder's `.attention` and `.mlp`, `final_norm`, and `output_head`. A5 may register removable forward hooks on those modules; approximation adapters can build on the boundaries later. Exposing a boundary does not implement custom masks, intermediate exits, cache rebuilding or dynamic switching.

## Execution contract

- Pinned tokenizer/model revision, safetensors only, remote code disabled, CPU FP32, eager attention, model eval mode, `torch.inference_mode()` and explicit attention mask.
- Greedy generation, one beam, cache enabled, EOS/pad ID 0, no special-token insertion or prompt truncation, at most 512 input and 64 output tokens. A2 uses 16 output tokens for experiments.
- Four intra-op and one inter-op CPU threads, configured before other parallel Torch work. The backend rejects conflicting package versions and unsupported selection settings. Python 3.11.9 is the recorded target; other platforms are not claimed to reproduce its timings.
- Torch, Python and available NumPy RNGs are seeded per request. Repeated greedy output is checked on the pinned model; this does not promise bitwise reproducibility across hardware or library versions. Instances are not thread-safe and must not be used concurrently.
- A per-token logits processor rejects NaN/Inf values rather than repairing them. Its overhead is part of this baseline and must be retained or explicitly controlled in comparisons. Effective output records expose that check.
- Loading, tokenization and generation errors propagate. No automatic model/dtype/device substitution or text truncation occurs. EOS-only output can legitimately decode to an empty continuation and scores zero in A2.

A1's 4 GiB RSS budget and 6 GiB available-RAM gate are operational experiment limits, not OS-enforced memory limits in this backend. A4/A5 must enforce/record run admission and peak memory; A3 enforces token envelopes only. No latency, memory or energy benchmark is claimed by the smoke command.

## Checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
$env:RUN_MODEL_TESTS = '1'
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_backend_model.py -v
Remove-Item Env:RUN_MODEL_TESTS
```

The default suite uses a tiny randomly initialized Llama and synthetic tokenizer without fetching model files. It checks deterministic continuation shape, eval/no-grad execution, stage access, token bounds, static approximation controls and nonfinite-logit failure. INT8-specific branches run only if the required quantization engine exists; a passing test count does not prove that branch ran on this build. Without optional dependencies, tiny-model tests skip while configuration/scoring tests still run. Real model tests are opt-in, CPU-only, and cache-only; prefetch using the smoke command above. No GPU test is required for this CPU baseline.

Validation completed on the selected machine: all 12 tests passed with `RUN_MODEL_TESTS=1`, including the cached real checkpoint and repeated-output check; `pip check` passed. The smoke request produced a nonempty continuation with 5 input and 8 generated tokens. Its actual CPU/FP32 model had 30 layers and 134,515,008 parameters. The downloaded safetensors SHA-256 matched the official LFS metadata. See [curated validation evidence](evidence/a3-validation.json) and [resolved Windows package versions](../requirements/backend-cpu-windows.lock.txt). Raw outputs and weights remain ignored.

The historical A3 smoke validates the functional baseline only. The later [full A6 dataset baseline](baseline-report.md) and [fixed-option evidence](windows-empirical-run.md) are separate hardware experiments; neither the A3 smoke nor tiny-model tests replace them. Early-exit empirical qualification remains open.
