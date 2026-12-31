# A1 — model, hardware and backend feasibility

Status: research and selection complete, awaiting teammate review. Checked 2026-12-30. This is a source/documentation audit. No dependencies were installed, weights downloaded, model inference run, or approximation implemented. Runtime support must be verified in A3/B1–B4 before it is advertised as operational.

Subsequent A3 update: the [CPU FP32 backend](backend.md) has now been implemented and functionally validated on the pinned checkpoint. This does not validate the approximation paths below; the original A1 source-audit evidence remains historical.

Current empirical update: the full [A6 calibration baseline](baseline-report.md)
is validated, and eight of Arian's merged static controls have complete profiles on the selected
Windows host; the ninth option, INT8, has explicit preparation-failure evidence; see [run provenance](windows-empirical-run.md). The original matrix
below is an A1 feasibility audit, not a current support claim. The pinned
Torch 2.9.1+cpu build exposes only `['onednn']`, while the INT8 adapter requires
`x86`/`fbgemm`; that configuration is blocked rather than replaced. FP6/INT4
remain FP32 reference emulations. Early-exit qualification remains open after
the user explicitly stopped its unfinished calibration.

## Selection

Use `HuggingFaceTB/SmolLM2-135M` at revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, including the tokenizer at that revision. Load safetensors with `trust_remote_code=False`. Select CPython 3.11.9, PyTorch 2.9.1 and Transformers 4.57.3, Windows x86-64 CPU eager execution. Published Python 3.11 Windows wheels were verified; joint runtime compatibility has not been tested. See [selection configuration](../configs/backend-selection.json), [direct dependency pins](../requirements/backend-cpu.txt), and [retrieved upstream evidence](evidence/a1-upstream.json).

The baseline is full depth, full causal attention, no token reduction, cache enabled, batch size 1. Explicit FP32 loading reproduces the pinned loader's default dtype path (S3). The checkpoint stores BF16 weights; a `dtype="auto"` checkpoint-dtype reference must be labelled BF16 and kept distinct from the loader-default baseline. Record the effective dtype and attention implementation in all results.

Start with at most 512 input tokens and 64 new tokens, four intra-op CPU threads, one inter-op thread, and one resident configuration. These are conservative profiling limits, not optimal settings or dataset preprocessing decisions. A2 must define task-preserving handling of overlong examples and generation settings. Cap process RSS at 4,294,967,296 bytes (4 GiB) and require at least 6 GiB available system RAM before starting; defer runs if insufficient. A5 must measure actual peaks.

## Observed hardware

Read-only Windows CIM queries found an Intel Core i7-13620H (10 cores, 16 logical processors), 16,857,817,088 bytes physical RAM, Windows 11 Home x64 build 10.0.26300, and Intel UHD Graphics driver 32.0.101.7076. The display adapter reports 2,147,479,552 bytes; this is not a verified dedicated GPU memory budget. No NVIDIA adapter was reported and `nvidia-smi` was absent from PATH. Select CPU execution without assuming CUDA or Intel XPU support for the integrated graphics.

Python 3.11.9 is installed. The shell defaults to Python 3.14.0, so use `py -3.11` explicitly. [Environment evidence](evidence/a1-environment.json) records observations without personal paths. Available memory is transient and must be checked at run time.

## Candidate comparison

| Candidate | Hardware/control tradeoff | Decision |
| --- | --- | --- |
| SmolLM2-135M + eager PyTorch/Transformers | 134,515,008 parameters, 30 Llama decoder layers, ordinary linear projections, safetensors and Apache-2.0; affordable repeated CPU profiling with inspectable masks/layer loop | Selected, subject to runtime validation |
| Qwen2.5-0.5B + same backend | Official metadata reports 494,032,768 parameters and BF16 safetensors; about 3.7 times the selected parameters without solving local FP6 or trained early exit | Reserve for a later scale check |
| OPT-125M + same backend | Similar size; official repository lists a separate noncommercial model license and a legacy PyTorch checkpoint; no compelling control advantage here | Not selected |
| SmolLM2 + OpenVINO/Optimum Intel | Official source documents INT8/INT4 weight compression and compiled inference; promising CPU alternative, but export/compilation complicates custom masks and layer exits | Optional B1 investigation for accelerated weight-only INT4; not an interchangeable backend |

The selected model is a small base continuation model, not an instruction/chat model. Affordable mechanism research does not establish that findings generalize to larger models. Dataset and quality metric remain A2 decisions.

Candidate sources: [pinned SmolLM2 config](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/config.json), [model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/README.md), [Qwen metadata](https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B/revision/060db6499f32faf8b98477b0a26969ef7d8b9987), [OPT metadata](https://huggingface.co/api/models/facebook/opt-125m/revision/27dcfa74d334bc871f3234de431e71c6eeba5dd6), OpenVINO source S6.

## Complete capability matrix

**Documented native** means an upstream operator/dtype path exists, not that it has run locally or is accelerated on this CPU. **Custom** requires backend work. **Emulated** means low-bit rounding with higher-precision arithmetic. All seven requirements remain tracked; none is declared implemented by this audit.

| Option | Support and numerical meaning | Granularity and switching constraints | Evidence / next action |
| --- | --- | --- | --- |
| FP16 | Documented floating dtype loading; end-to-end CPU operator coverage and performance unverified. Internal normalization may use FP32 | Whole-model mode first; per-layer changes require casts and cache dtype handling. Account for conversion if done during a request | S1/S3. B1 tests finite outputs and reports actual module dtypes; slower-than-FP32 is a valid result |
| FP6 | Native accelerated FP6 unavailable in selected CPU stack. A custom E3M2 weight rounding/dequantization reference with floating activations is possible, not implemented | Linear weights; define scale, rounding, saturation and subnormal rules. Prepare outside request timing and report preparation separately | S5's Floatx kernel is CUDA-oriented; no compatible NVIDIA GPU observed. B1 proposes labelled emulation or a compatible-GPU experiment; retain the unresolved native-compute requirement |
| INT8 | Documented CPU dynamic quantized Linear: packed integer weights, dynamic input quantization within supported operators, floating module inputs/outputs; remaining operations stay floating | Select decoder linear modules by name; initially retain tied embedding/output head in floating point. Quantize before requests. Arbitrary cache-compatible hot switching is unestablished | S4. B1 checks supported engines, confirms converted modules and validates outputs; fail explicitly if no engine exists |
| INT4 | Native INT4 arithmetic unestablished in selected backend. Custom signed four-bit weight rounding/dequantization with FP32 arithmetic is a reference-only option; NF4/FP4 are not INT4 | Linear weights; specify group size, scale and zero point. Dequantized FP32 weights do not justify packed-memory or acceleration claims | S6 offers separate OpenVINO weight compression, not all-INT4 compute. B1 validates that route separately or labels emulation and preserves the kernel limitation |
| Attention-window restriction | Custom mask accepted through eager attention/4D-mask path; masking dense scores alone does not reduce dense attention FLOPs | Initially one fixed window across layers; per-layer masks require an adapter. Preserve causal/padding masks and RoPE positions. Restrict actual K/V tensors/cache to reduce decode work | S1/S2. B2 tests full-window equivalence and actual K/V length reduction. Prefill may remain dense; measure and report this |
| Token reduction | Custom input-token selection before prefill is feasible through IDs, masks and positions; checkpoint supplies no learned pruning policy | Input-stage reduction satisfies the alternative of reducing processed tokens. Mid-layer dropping needs extra cache/position logic and is not assumed | S1. B3 preserves special/task-critical tokens and records original/retained counts and quality effects. Reduced output length alone is insufficient |
| Quality-controlled early exit | No documented trained early-exit capability in checkpoint. Intermediate final-norm + shared-head predictions are constructible but quality is unvalidated; confidence is not a quality guarantee | A custom decoder loop must skip later layers; collecting hidden states after full inference saves no work. Begin with fixed maximum depth and coherent caches; variable per-token depth needs additional cache logic | S1/S7. A2 defines calibration criterion; B4 validates exits and full-depth fallback. Failed quality gates must be reported, with training/checkpoint changes proposed for review |

Do not silently replace FP6 with FP8, INT4 with NF4, masked dense attention with sparse compute, or self-speculative verification with quality-degrading early exit. A hardware limitation does not waive a requirement. Keep unresolved native-format and early-exit requirements visible for course review, with evidence and next actions.

## Resource signals and remaining-cost groundwork

Every option needs effective configuration, monotonic elapsed time, token counts, process RSS, failures and environment. Windows available-memory counters and CPU load sampling provide resource observations, not reservations or deadline guarantees. CPU energy instrumentation has not been validated; A5 must find and validate a method or mark energy unavailable. Do not equate thermal design power with measured energy.

| Controls | Resource signals | Profiling hooks and cost conditioning |
| --- | --- | --- |
| FP16/FP6/INT8/INT4 | Actual module dtype/packing, available RAM, peak RSS, thread count | Decoder-block, attention and MLP timings by sequence length, batch and precision. Include casts/dequantization; separate preparation cost |
| Attention window | Query/K/V lengths and cache bytes at affected stages | Prefill/decode timings by window; distinguish dense masking from actual K/V restriction |
| Token reduction | Original/retained token counts and positions | Selection overhead plus prefill/decode timings conditioned on retained length |
| Early exit | Checked/exit layer, criterion, threshold, cache state and fallback | Executed block timings plus intermediate norm/head/criterion costs, including full-depth fallback |

S1 exposes `model.layers`, decoder attention/MLP modules, final normalization and `lm_head`. A3 can expose these boundaries through the backend; A5 can instrument them with pre/post forward hooks or explicit loop timers using `time.perf_counter_ns()` on CPU. Hooks add overhead, requiring separate uninstrumented end-to-end measurements. Phase 1 produces profiles. Runtime resource/budget decisions and prediction algorithms remain Phase 2.

## Memory feasibility

The parameter count implies 538,060,032 bytes at FP32 or 269,030,016 bytes at two bytes per parameter, before allocator overhead, temporary conversions, activations and caches. These are arithmetic estimates, not measured allocations. Count tied weights once.

For batch 1, total sequence 576, 30 layers, 3 KV heads and head dimension 64, a conventional cache uses `2 * 30 * 576 * 3 * 64 * bytes_per_value`: 26,542,080 bytes at FP32 or 13,271,040 bytes at FP16/BF16. Dense attention scores and vocabulary logits add temporary allocations. This motivates the initial short-sequence, one-configuration envelope and 4 GiB cap. Fitting and latency still require real runs. The configured 8192-token context is not a guarantee of affordable CPU profiling at that length.

## Reproduction and follow-up

Future setup commands: `py -3.11 -m venv .venv`, then `.venv\Scripts\python -m pip install -r requirements/backend-cpu.txt`. These were not run for A1. A3 must record resolved transitive dependencies/builds and validate model loading with pinned revision, safetensors, remote code disabled, CPU and eager attention. No backend runner exists yet.

A3/B1 must check finite default/FP16 outputs, quantized engines, tied weights, caches and configuration rejection. B2–B4 verify custom-control correctness; B5 measures latency/quality. A2 owns dataset, quality metric, tolerated degradation and calibration. B work remains reserved for the teammate after A6. This task implements neither approximations nor a scheduler.

## Audited upstream sources

[a1-upstream.json](evidence/a1-upstream.json) records retrieved-content hashes, model facts and published wheel metadata. Hashes identify retrieved content, not a full dependency lock or runtime validation. Two documentation endpoints failed; their official GitHub sources were retrieved instead without disabling certificate validation.

- S1: [Transformers 4.57.3 Llama source](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama/modeling_llama.py): decoder boundaries, forward inputs and eager attention.
- S2: [4.57.3 masking source](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/masking_utils.py): custom 4D masks and window helpers. A helper's existence does not make Llama automatically use windowed attention.
- S3: [4.57.3 loading source](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/modeling_utils.py): dtype selection and default FP32 path.
- S4: [PyTorch 2.9.1 quantization source](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/ao/quantization/quantize.py): qint8/float16 API and per-module selection. This legacy API is deliberately pinned; migration requires revalidation.
- S5: [torchao 0.14.1 Floatx documentation](https://github.com/pytorch/ao/blob/v0.14.1/torchao/dtypes/floatx/README.md): FP6 formats and CUDA constraints. Investigated, not selected as a dependency.
- S6: [OpenVINO 2025.0 compression source](https://github.com/openvinotoolkit/openvino/blob/2025.0.0/docs/articles_en/openvino-workflow/model-optimization-guide/weight-compression.rst): INT8/INT4 weight compression and mixed/backup precisions; not locally executed.
- S7: [4.57.3 generation strategies](https://huggingface.co/docs/transformers/v4.57.3/generation_strategies): trained early-exit/self-speculation and verification; not evidence of calibrated SmolLM2 exits.
- [PyTorch release metadata](https://pypi.org/pypi/torch/2.9.1/json), [Transformers release metadata](https://pypi.org/pypi/transformers/4.57.3/json): wheel availability only.
