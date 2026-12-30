"""CPU baseline backend. Approximation adapters and scheduling are separate tasks."""

from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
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

    def validate(self) -> None:
        if self != ExecutionOptions():
            raise UnsupportedConfiguration(
                "A3 supports only FP32, full attention, all input tokens and full depth. "
                "Approximation controls belong to B1-B4."
            )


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

    def __init__(self, model: Any, tokenizer: Any, config: BackendConfig):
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

    @classmethod
    def load(cls, config: BackendConfig | None = None, *,
             cache_dir: str | Path = "models/huggingface",
             local_files_only: bool = False) -> "TorchCPUBackend":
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
        backend = cls(model, tokenizer, config)
        backend._checkpoint_loaded = True
        return backend

    @property
    def capabilities(self) -> tuple[Capability, ...]:
        unavailable = [
            ("fp16", "native_dtype_not_implemented", "B1 operator validation pending"),
            ("fp6", "native_unavailable", "No selected CPU FP6 kernel; B1 reference path pending"),
            ("int8", "not_implemented", "B1 quantized Linear adapter pending"),
            ("int4", "not_implemented", "B1 kernel/reference-path validation pending"),
            ("attention_window", "not_implemented", "B2 mask/KV adapter pending"),
            ("token_reduction", "not_implemented", "B3 selection adapter pending"),
            ("early_exit", "not_implemented", "B4 custom exit and quality validation pending"),
        ]
        return (Capability("float32", True, "native", "full_model", "A3 baseline"),) + tuple(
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
            "device": "cpu", "dtype": "float32", "attention": "eager",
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
        if request.max_new_tokens > self.config.max_new_tokens:
            raise ValueError("Requested output exceeds configured token envelope")
        import torch
        from transformers import GenerationConfig, LogitsProcessorList
        encoded = self._tokenizer(request.prompt, return_tensors="pt",
                                  add_special_tokens=False, return_attention_mask=True)
        input_ids = encoded["input_ids"].to("cpu")
        attention_mask = encoded["attention_mask"].to("cpu")
        count = input_ids.shape[1]
        if input_ids.shape[0] != 1 or not 1 <= count <= self.config.max_input_tokens:
            raise ValueError("Prompt outside batch-one/input-token envelope; no truncation")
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
        if not 1 <= len(ids) <= request.max_new_tokens:
            raise RuntimeError("Generation returned an invalid output length")
        if ids[-1] != 0 and len(ids) != request.max_new_tokens:
            raise RuntimeError("Generation stopped without EOS or reaching the token cap")
        completion = self._tokenizer.decode(
            list(ids), skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )
        settings = MappingProxyType({
            **asdict(options), "device": "cpu", "attention": "eager",
            "model_id": self.config.model_id, "revision": self.config.revision,
            "do_sample": False, "num_beams": 1, "use_cache": True,
            "max_new_tokens": request.max_new_tokens, "finite_logits_check": True,
        })
        return GenerationResult(completion, count, ids,
                                "eos" if ids[-1] == 0 else "length",
                                request.seed, settings)
