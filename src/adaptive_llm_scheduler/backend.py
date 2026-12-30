"""CPU baseline backend. Approximation adapters and scheduling are separate tasks."""

from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import random
from types import MappingProxyType
from typing import Any, Mapping, Protocol


MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
MODEL_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"


class UnsupportedConfiguration(ValueError):
    """Requested execution is not implemented; never silently substitute it."""


@dataclass(frozen=True)
class ExecutionOptions:
    precision: str = "float32"
    attention_window: int | None = None
    token_keep_ratio: float = 1.0
    exit_depth: int | None = None
    exit_threshold: float | None = None

    def validate(self) -> None:
        if self.precision not in {"float32", "float16", "fp6", "int8", "int4"}:
            raise UnsupportedConfiguration(f"Unknown precision: {self.precision}")
        if (type(self.token_keep_ratio) not in (int, float)
                or not math.isfinite(self.token_keep_ratio)
                or not 0 < self.token_keep_ratio <= 1):
            raise ValueError("token_keep_ratio must be in (0, 1]")
        if self.attention_window is not None and (
                type(self.attention_window) is not int or self.attention_window < 2):
            raise ValueError("attention_window must be an integer of at least 2 tokens")
        if self.exit_depth is None:
            if self.exit_threshold is not None:
                raise ValueError("exit_threshold requires exit_depth")
        elif (type(self.exit_depth) is not int or self.exit_depth not in {10, 15, 20, 25}
              or type(self.exit_threshold) not in (int, float)
              or not math.isfinite(self.exit_threshold)
              or self.exit_threshold not in {0.80, 0.90, 0.95, 0.99}):
            raise ValueError("Use an A2 exit depth and threshold")
        if self.exit_depth is not None and self.attention_window is not None:
            raise UnsupportedConfiguration("Early exit and sliding window cannot be combined")


@dataclass(frozen=True)
class BackendConfig:
    model_id: str = MODEL_ID
    revision: str = MODEL_REVISION
    max_input_tokens: int = 512
    max_new_tokens: int = 64
    intra_op_threads: int = 4
    inter_op_threads: int = 1

    def __post_init__(self) -> None:
        if self.model_id != MODEL_ID or self.revision != MODEL_REVISION:
            raise UnsupportedConfiguration("Use the A1-pinned model and revision")
        for name, maximum in [("max_input_tokens", 512), ("max_new_tokens", 64)]:
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"{name} must be an integer in [1, {maximum}]")
        for name in ["intra_op_threads", "inter_op_threads"]:
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")

    @classmethod
    def from_selection(cls, path: str | Path) -> "BackendConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        model, backend, envelope = data["model"], data["backend"], data["initial_envelope"]
        required = {
            "device": "cpu", "attention_implementation": "eager",
            "baseline_dtype": "float32", "torch_compile": False,
            "torch": "2.9.1", "transformers": "4.57.3",
            "python": "3.11.9",
        }
        if any(backend.get(k) != v for k, v in required.items()):
            raise UnsupportedConfiguration("Selection differs from the A3 CPU baseline")
        if (model.get("tokenizer_revision") != model["revision"]
                or model.get("trust_remote_code") is not False
                or model.get("use_safetensors") is not True
                or envelope.get("batch_size") != 1 or envelope.get("use_cache") is not True):
            raise UnsupportedConfiguration("Unsupported loading or generation settings")
        return cls(model["id"], model["revision"], envelope["max_input_tokens"],
                   envelope["max_new_tokens"], backend["intra_op_threads"],
                   backend["inter_op_threads"])


@dataclass(frozen=True)
class InferenceRequest:
    prompt: str
    max_new_tokens: int = 16
    seed: int = 42

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be a nonempty string")
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be a 32-bit unsigned integer")


@dataclass(frozen=True)
class Capability:
    name: str
    supported: bool
    implementation: str
    granularity: str
    reason: str


@dataclass(frozen=True)
class GenerationResult:
    completion: str
    input_token_count: int
    generated_token_ids: tuple[int, ...]
    finish_reason: str
    seed: int
    effective_settings: Mapping[str, Any]


class InferenceBackend(Protocol):
    @property
    def capabilities(self) -> tuple[Capability, ...]: ...

    def named_stages(self) -> Mapping[str, Any]: ...

    def generate(self, request: InferenceRequest,
                 options: ExecutionOptions = ExecutionOptions()) -> GenerationResult: ...


class _FiniteScores:
    def __init__(self, torch: Any):
        self.torch = torch

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        if not self.torch.isfinite(scores).all().item():
            raise FloatingPointError("Nonfinite generation logits; no fallback applied")
        return scores


class TorchCPUBackend:
    """Single-request, greedy, full-depth inference with explicit extension points.

    Instances are not thread-safe: runtime thread configuration and RNG are global.
    Dataset references, scoring, timing and scheduling do not enter this backend.
    """

    def __init__(self, model: Any, tokenizer: Any, config: BackendConfig, *,
                 precision: str = "float32"):
        import torch
        if model.config.model_type != "llama":
            raise UnsupportedConfiguration("Expected Llama decoder architecture")
        if any(p.device.type != "cpu" or p.dtype != torch.float32
               for p in model.parameters()):
            raise UnsupportedConfiguration("Model parameters must be CPU FP32")
        if model.config._attn_implementation != "eager":
            raise UnsupportedConfiguration("Expected eager attention")
        self._model = model.eval()
        self._tokenizer = tokenizer
        self.config = config
        self._checkpoint_loaded = False
        self._precision = precision
        from .precision import prepare_precision
        self._precision_details = prepare_precision(self._model, precision)

    @classmethod
    def load(cls, config: BackendConfig | None = None, *,
             cache_dir: str | Path = "models/huggingface",
             local_files_only: bool = False,
             precision: str = "float32") -> "TorchCPUBackend":
        config = config or BackendConfig()
        for package, expected in [("torch", "2.9.1"), ("transformers", "4.57.3")]:
            if version(package).split("+")[0] != expected:
                raise UnsupportedConfiguration(f"Install {package}=={expected}")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(config.intra_op_threads)
        if torch.get_num_interop_threads() != config.inter_op_threads:
            try:
                torch.set_num_interop_threads(config.inter_op_threads)
            except RuntimeError as error:
                raise RuntimeError("Configure this backend before other Torch work") from error
        shared = dict(revision=config.revision, cache_dir=str(cache_dir),
                      local_files_only=local_files_only, trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(config.model_id, **shared)
        model = AutoModelForCausalLM.from_pretrained(
            config.model_id, **shared, use_safetensors=True, dtype=torch.float32,
            attn_implementation="eager",
        ).to("cpu")
        if len(model.model.layers) != 30:
            raise UnsupportedConfiguration("Pinned model must have 30 decoder layers")
        backend = cls(model, tokenizer, config, precision=precision)
        backend._checkpoint_loaded = True
        return backend

    @property
    def capabilities(self) -> tuple[Capability, ...]:
        import torch
        int8_available = bool({"x86", "fbgemm"} & set(torch.backends.quantized.supported_engines))
        unavailable = []
        precision = (
            Capability("float32", True, "native", "full_model", "A3 baseline"),
            Capability("float16", True, "native_dtype", "full_model", "CPU operator support must be checked at runtime"),
            Capability("fp6", True, "emulated_e3m2_weights", "decoder_linear_weights", "FP32 arithmetic; no native FP6 kernel"),
            Capability("int8", int8_available, "native_dynamic_linear" if int8_available else
                       "unsupported_engine", "decoder_linear_modules",
                       "Floating embeddings and output head" if int8_available else
                       "No x86 or fbgemm dynamic quantization engine"),
            Capability("int4", True, "emulated_symmetric_weights", "decoder_linear_weights", "FP32 arithmetic; no packed INT4 kernel"),
        )
        return precision + (
            Capability("token_reduction", True, "suffix_selection", "input_before_prefill",
                       "Retains latest context and final task token"),
            Capability("attention_window", True, "eager_sliding_cache", "all_decoder_layers",
                       "Window measured in tokens; prefill remains dense"),
            Capability("early_exit", True, "intermediate_head_with_fallback", "decoder_depth",
                       "Requires calibration; confidence is not a quality guarantee"),
        ) + tuple(
            Capability(name, False, status, "decoder_stage", reason)
            for name, status, reason in unavailable
        )

    def named_stages(self) -> Mapping[str, Any]:
        stages = {"model_forward": self._model, "embedding": self._model.model.embed_tokens}
        for index, layer in enumerate(self._model.model.layers, start=1):
            stages[f"decoder.{index}"] = layer
            stages[f"decoder.{index}.attention"] = layer.self_attn
            stages[f"decoder.{index}.mlp"] = layer.mlp
        stages["final_norm"] = self._model.model.norm
        stages["output_head"] = self._model.lm_head
        return MappingProxyType(stages)

    def describe(self) -> dict[str, Any]:
        import torch
        return {
            "model_id": self.config.model_id, "revision": self.config.revision,
            "pinned_checkpoint_loaded": self._checkpoint_loaded,
            "device": "cpu", "dtype": self._precision_details["effective_dtype"],
            "precision": self._precision, "precision_details": self._precision_details,
            "attention": "eager",
            "decoder_layers": len(self._model.model.layers),
            "parameter_count": sum(p.numel() for p in self._model.parameters()),
            "torch": torch.__version__, "transformers": version("transformers"),
            "python": platform.python_version(), "platform": platform.platform(),
            "intra_op_threads": torch.get_num_threads(),
            "inter_op_threads": torch.get_num_interop_threads(),
            "capabilities": [asdict(item) for item in self.capabilities],
        }

    def generate(self, request: InferenceRequest,
                 options: ExecutionOptions = ExecutionOptions()) -> GenerationResult:
        options.validate()
        if options.precision != self._precision:
            raise UnsupportedConfiguration(
                f"Backend prepared for {self._precision}; requested {options.precision}"
            )
        if request.max_new_tokens > self.config.max_new_tokens:
            raise ValueError("Requested output exceeds configured token envelope")
        import torch
        from transformers import GenerationConfig, LogitsProcessorList
        encoded = self._tokenizer(request.prompt, return_tensors="pt",
                                  add_special_tokens=False, return_attention_mask=True)
        input_ids = encoded["input_ids"].to("cpu")
        attention_mask = encoded["attention_mask"].to("cpu")
        original_count = input_ids.shape[1]
        if input_ids.shape[0] != 1 or not 1 <= original_count <= self.config.max_input_tokens:
            raise ValueError("Prompt outside batch-one/input-token envelope; no truncation")
        count = max(1, math.ceil(original_count * options.token_keep_ratio))
        if count < original_count:
            input_ids = input_ids[:, -count:]
            attention_mask = attention_mask[:, -count:]
        torch.manual_seed(request.seed)
        random.seed(request.seed)
        # Greedy inference has no sampling; still seed NumPy if installed.
        try:
            import numpy as np
            np.random.seed(request.seed)
        except ImportError:
            pass
        self._model.eval()
        generation = GenerationConfig(
            do_sample=False, num_beams=1, use_cache=True,
            max_new_tokens=request.max_new_tokens, eos_token_id=0, pad_token_id=0,
            bos_token_id=self._model.config.bos_token_id,
        )
        max_cached = None
        exit_metrics = None
        if options.exit_depth is not None:
            from .early_exit import generate_with_early_exit
            ids, exit_metrics = generate_with_early_exit(
                self._model, input_ids, attention_mask, request.max_new_tokens,
                options.exit_depth, options.exit_threshold,
            )
        elif options.attention_window is None:
            with torch.inference_mode():
                sequence = self._model.generate(
                    input_ids=input_ids, attention_mask=attention_mask,
                    generation_config=generation,
                    logits_processor=LogitsProcessorList([_FiniteScores(torch)]),
                )
            if (sequence.ndim != 2 or sequence.shape[0] != 1
                    or not torch.equal(sequence[:, :count], input_ids)):
                raise RuntimeError("Generation returned an invalid prompt prefix/shape")
            ids = tuple(sequence[0, count:].tolist())
        else:
            from .window import generate_windowed
            ids, max_cached = generate_windowed(
                self._model, input_ids, attention_mask, request.max_new_tokens,
                options.attention_window,
            )
        if not 1 <= len(ids) <= request.max_new_tokens:
            raise RuntimeError("Generation returned an invalid output length")
        if ids[-1] != 0 and len(ids) != request.max_new_tokens:
            raise RuntimeError("Generation stopped without EOS or reaching the token cap")
        completion = self._tokenizer.decode(
            list(ids), skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )
        settings = MappingProxyType({
            **asdict(options), "device": "cpu", "attention": "eager",
            "precision_details": self._precision_details,
            "original_input_token_count": original_count,
            "processed_input_token_count": count,
            "token_selection": "latest_suffix_before_prefill",
            "position_policy": "contiguous_reindex_after_selection",
            "attention_window_unit": "tokens" if options.attention_window is not None else None,
            "max_cached_kv_tokens": max_cached,
            "early_exit_metrics": exit_metrics,
            "model_id": self.config.model_id, "revision": self.config.revision,
            "do_sample": False, "num_beams": 1, "use_cache": True,
            "max_new_tokens": request.max_new_tokens, "finite_logits_check": True,
        })
        return GenerationResult(completion, count, ids,
                                "eos" if ids[-1] == 0 else "length",
                                request.seed, settings)
