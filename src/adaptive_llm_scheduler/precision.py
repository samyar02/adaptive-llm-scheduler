"""Static CPU precision adapters for decoder weights and modules."""


def _decoder_linears(model):
    import torch
    for name, module in model.model.layers.named_modules():
        if isinstance(module, torch.nn.Linear):
            yield name, module


def _round_e3m2(weight):
    import torch
    peak = weight.abs().max()
    if not torch.isfinite(peak).item():
        raise ValueError("Nonfinite FP6 source weights")
    if peak.item() == 0:
        return weight.clone()
    scale = peak / 28.0
    magnitude = weight.abs() / scale
    subnormal = torch.round(magnitude / 0.0625) * 0.0625
    exponent = torch.floor(torch.log2(magnitude.clamp_min(0.25)))
    step = torch.exp2(exponent - 2)
    normal = torch.round(magnitude / step) * step
    rounded = torch.where(magnitude < 0.25, subnormal, normal).clamp(max=28.0)
    return weight.sign() * rounded * scale


def _round_int4(weight, group_size=64):
    import torch
    rows, columns = weight.shape
    padding = (-columns) % group_size
    padded = torch.nn.functional.pad(weight, (0, padding))
    groups = padded.reshape(rows, -1, group_size)
    scale = groups.abs().amax(dim=-1, keepdim=True) / 7.0
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    quantized = torch.round(groups / scale).clamp(-8, 7)
    return (quantized * scale).reshape(rows, -1)[:, :columns]


def prepare_precision(model, precision):
    """Prepare one resident configuration; return effective numerical semantics."""
    import torch
    if precision == "float32":
        return {"implementation": "native", "effective_dtype": "float32",
                "weights": "float32", "activations": "float32", "preparation": "none"}
    if precision == "float16":
        model.to(dtype=torch.float16)
        return {"implementation": "native_dtype", "effective_dtype": "float16",
                "weights": "float16", "activations": "float16",
                "preparation": "one_time_model_cast", "cpu_operator_validation": "per_request"}
    linears = list(_decoder_linears(model))
    if not linears:
        raise ValueError("No decoder Linear modules found")
    if precision in {"fp6", "int4"}:
        transform = _round_e3m2 if precision == "fp6" else _round_int4
        with torch.no_grad():
            for _, module in linears:
                module.weight.copy_(transform(module.weight))
        return {"implementation": "emulated_weight_rounding", "effective_dtype": "float32",
                "weights": "e3m2_dequantized_float32" if precision == "fp6" else
                           "symmetric_int4_dequantized_float32",
                "activations": "float32", "arithmetic": "float32",
                "affected_modules": len(linears), "group_size": 64 if precision == "int4" else None,
                "preparation": "one_time_weight_rounding", "packed_memory": False,
                "native_acceleration": False}
    if precision == "int8":
        engines = torch.backends.quantized.supported_engines
        engine = next((value for value in ("x86", "fbgemm") if value in engines), None)
        if engine is None:
            raise ValueError(f"No supported x86 dynamic INT8 engine: {engines}")
        torch.backends.quantized.engine = engine
        torch.ao.quantization.quantize_dynamic(
            model.model.layers, {torch.nn.Linear}, dtype=torch.qint8, inplace=True,
        )
        converted = sum(isinstance(module, torch.ao.nn.quantized.dynamic.Linear)
                        for module in model.model.layers.modules())
        if converted != len(linears):
            raise RuntimeError(f"Only {converted}/{len(linears)} decoder Linear modules quantized")
        return {"implementation": "native_dynamic_linear", "effective_dtype": "mixed_float32_int8",
                "weights": "packed_qint8_decoder_linear", "activations": "dynamic_quantized_linear_input",
                "remaining_ops": "float32", "affected_modules": converted, "engine": engine,
                "preparation": "one_time_dynamic_quantization"}
    raise ValueError(f"Unknown precision: {precision}")
