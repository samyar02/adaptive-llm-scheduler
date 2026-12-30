"""Offline static-configuration experiments and CPU profiling; no scheduling."""

import argparse
from collections import Counter
import ctypes
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import subprocess
import uuid
import time

from .backend import BackendConfig, ExecutionOptions, InferenceRequest, TorchCPUBackend
from .evaluation import exact_match, prepare_example, select_subsets
from .profiling import RequestMeasurement, ResourceLimitExceeded, aggregate, process_memory, schedule


PROTOCOL_SHA256 = "4bbb52c9dae5983bba86336c06e575a2f84059001a4bb7564c3b488cd539ab09"
DATASET_SHA256 = "4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226"


class RunDeferred(RuntimeError):
    """The run was not admitted; no model request was executed."""


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    keys = {"configuration_name", "protocol", "backend_selection", "dataset_path",
            "manifest_path", "output_dir", "subset", "execution_options"}
    if set(config) != keys:
        raise ValueError("Experiment fields missing or unknown")
    for name in keys - {"execution_options"}:
        if not isinstance(config[name], str) or not config[name].strip():
            raise ValueError(f"{name} must be a nonempty string")
    if config["subset"] not in {"smoke", "calibration", "evaluation"}:
        raise ValueError("Unknown subset")
    options = ExecutionOptions(**config["execution_options"])
    options.validate()
    protocol = json.loads(Path(config["protocol"]).read_text(encoding="utf-8"))
    if digest(protocol) != PROTOCOL_SHA256:
        raise ValueError("Unsupported or modified protocol; explicitly version protocol changes")
    backend = BackendConfig.from_selection(config["backend_selection"])
    return config, protocol, backend, options


def prepare_records(rows, token_count, *, calibration_size=256, evaluation_size=256,
                    seed=42, max_prompt_tokens=512):
    """Pure preparation core; caller verifies dataset revision/digest first."""
    counts = Counter(source_rows=len(rows), malformed=0, empty_tokens=0, overlong=0)
    eligible = []
    lengths = {}
    for row in rows:
        try:
            example = prepare_example(row["text"])
        except (ValueError, KeyError, TypeError):
            counts["malformed"] += 1
            continue
        length = token_count(example.prompt)
        if length < 1:
            counts["empty_tokens"] += 1
        elif length > max_prompt_tokens:
            counts["overlong"] += 1
        else:
            eligible.append(example)
    groups = select_subsets(eligible, calibration_size=calibration_size,
                            evaluation_size=evaluation_size, seed=seed)
    for group in groups.values():
        for example in group:
            lengths[example.sample_id] = token_count(example.prompt)
    counts["eligible_rows"] = len(eligible)
    counts["unique_eligible"] = sum(len(group) for group in groups.values())
    counts["duplicates"] = len(eligible) - counts["unique_eligible"]
    return {"counts": dict(counts), "splits": {
        key: [e.sample_id for e in group] for key, group in groups.items()
    }, "input_token_counts": lengths}, groups


def prepare(config, protocol, token_count):
    raw = Path(config["dataset_path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATASET_SHA256:
        raise ValueError("Dataset checksum differs from pinned A2 evidence")
    lines = [line for line in raw.splitlines() if line.strip()]
    if len(lines) != protocol["dataset"]["expected_source_rows"]:
        raise ValueError("Dataset source row count changed")
    rows = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except (ValueError, UnicodeDecodeError):
            rows.append({})
    selection = protocol["selection"]
    manifest, groups = prepare_records(
        rows, token_count, calibration_size=selection["calibration_size"],
        evaluation_size=selection["evaluation_size"], seed=selection["seed"],
        max_prompt_tokens=selection["max_prompt_tokens"],
    )
    manifest.update(protocol_sha256=digest(protocol), dataset_sha256=DATASET_SHA256,
                    dataset=protocol["dataset"], tokenizer=protocol["tokenizer"],
                    selection=selection)
    return manifest, groups


def verify_manifest(path, expected):
    actual = json.loads(Path(path).read_text(encoding="utf-8"))
    if actual != expected:
        raise ValueError("Manifest differs from deterministic preparation; regenerate explicitly")


def available_memory_bytes():
    """Run admission only; peak/RSS/energy instrumentation belongs to A5."""
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in
                ["total", "available", "page_total", "page_available", "virtual_total",
                 "virtual_available", "extended"]]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("Cannot query available system memory")
        return status.available
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def environment():
    def git(*args):
        try:
            result = subprocess.run(["git", *args], capture_output=True, text=True)
        except OSError:
            return None
        return result.stdout.strip() if result.returncode == 0 else None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "machine": platform.machine(), "cpu": platform.processor(),
            "logical_cpus": os.cpu_count(), "git_commit": git("rev-parse", "HEAD"),
            "git_status": git("status", "--porcelain"),
            "packages": {d.metadata["Name"]: d.version for d in distributions()},
            "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in Path(__file__).parent.glob("*.py")}}


def execute(config, protocol, options, manifest, examples, backend_factory, *,
            profile=False, stage_timings=False, warmups=()):
    """Journal every attempted request. References never enter backend requests."""
    if not examples:
        raise ValueError("At least one request is required")
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=False)
    run_id = uuid.uuid4().hex
    run = {"run_id": run_id, "created_utc": datetime.now(timezone.utc).isoformat(),
           "status": "initializing", "config": config, "protocol": protocol,
           "manifest_sha256": digest(manifest), "manifest_counts": manifest["counts"],
           "requested_ids": [e.sample_id for e in examples],
           "environment": environment(), "attempted": 0, "correct": 0, "failures": 0,
           "measurement_scope": "single_pass_quality_functional_run_no_latency_or_resource_profile"}
    write_json(output / "run.json", run)
    write_json(output / "manifest.json", manifest)
    write_json(output / "backend-selection.json", json.loads(
        Path(config["backend_selection"]).read_text(encoding="utf-8")))
    records = []
    budget = json.loads(Path(config["backend_selection"]).read_text())["initial_envelope"]["max_process_rss_bytes"]
    run.update(profiling=profile, stage_timings=stage_timings, profiling_schema="phase1-profile-v1")
    if profile:
        run["measurement_scope"] = "CPU service wall time with sampled RSS; stage hooks diagnostic only"
        run["planned_warmup_requests"] = len(warmups)
        run["expected_measurement_requests"] = len(examples) * protocol["measurement"]["timing_repetitions"]
    try:
        loading_start = time.perf_counter_ns()
        backend = backend_factory()
        run["backend"] = backend.describe()
        if profile:
            run["model_initialization_seconds"] = (time.perf_counter_ns()-loading_start)/1e9
            if run["backend"].get("device") != "cpu":
                raise ValueError("CPU-only profiler; accelerator backend requires synchronized timing")
            current = process_memory()["rss_bytes"]
            if current is not None and current > budget:
                raise ResourceLimitExceeded("RSS budget exceeded after loading")
        run["status"] = "running"
        write_json(output / "run.json", run)
        with (output / "requests.jsonl").open("x", encoding="utf-8") as journal:
            plan = (schedule(examples, warmups, protocol["measurement"]["timing_repetitions"],
                             protocol["measurement"]["repeat_order_seed"]) if profile else
                    (("measurement", 0, e) for e in examples))
            for index, (phase, repeat, example) in enumerate(plan):
                record = {"run_id": run_id, "index": index, "sample_id": example.sample_id,
                          "reference": example.reference, "prompt": example.prompt,
                          "seed": protocol["generation"]["seed"], "completion": None,
                          "effective_settings": None, "input_token_count": None,
                          "generated_token_ids": None, "finish_reason": None,
                          "score": 0, "status": "failed", "requested_options": asdict(options)}
                record.update(phase=phase, repeat=repeat)
                record["original_input_token_count"] = manifest.get("input_token_counts", {}).get(example.sample_id)
                meter = (RequestMeasurement(stages=backend.named_stages() if stage_timings else None)
                         if profile else None)
                try:
                    with meter if meter is not None else nullcontext():
                        result = backend.generate(InferenceRequest(
                            example.prompt, max_new_tokens=protocol["generation"]["max_new_tokens"],
                            seed=protocol["generation"]["seed"]), options)
                    record.update(status="success", completion=result.completion,
                                  input_token_count=result.input_token_count,
                                  generated_token_ids=result.generated_token_ids,
                                  finish_reason=result.finish_reason,
                                  effective_settings=dict(result.effective_settings),
                                  score=exact_match(result.completion, example.reference))
                except Exception as error:
                    record.update(error_type=type(error).__name__, error_message=str(error))
                if meter is not None:
                    record["measurement"] = meter.metrics
                    peak = meter.metrics.get("sampled_request_peak_rss_bytes")
                    record["rss_budget_exceeded"] = peak is not None and peak > budget
                    if record["rss_budget_exceeded"]:
                        record.update(status="failed", score=0, error_type="ResourceLimitExceeded")
                journal.write(json.dumps(record, ensure_ascii=True) + "\n")
                journal.flush()
                run["attempted"] += 1
                if phase == "measurement" and repeat == 0:
                    run["correct"] += record["score"]
                run["failures"] += record["status"] == "failed"
                write_json(output / "run.json", run)
                if profile:
                    records.append(record)
                    if record["rss_budget_exceeded"]:
                        raise ResourceLimitExceeded("Sampled RSS budget exceeded; remaining requests stopped")
                    if phase == "warmup" and record["status"] == "failed":
                        raise RuntimeError("Warmup failed; no measured requests admitted")
        run["accuracy"] = run["correct"] / len(examples)
        run["status"] = "completed_with_failures" if run["failures"] else "completed"
    except BaseException as error:
        status = ("deferred" if isinstance(error, RunDeferred) else
                  "interrupted" if isinstance(error, KeyboardInterrupt) else "failed")
        run.update(status=status, error_type=type(error).__name__, error_message=str(error))
        raise
    finally:
        if profile:
            summary = aggregate(records)
            summary["run_status"] = run["status"]
            summary["quality"]["complete"] = summary["quality"]["unique_requests"] == len(examples)
            summary["timing_complete"] = summary["measured_requests"] == run["expected_measurement_requests"]
            write_json(output / "profile-summary.json", summary)
        write_json(output / "run.json", run)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "profile", "calibrate"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--allow-evaluation", action="store_true")
    parser.add_argument("--stages", action="store_true", help="Diagnostic hooks; not comparable with service-only runs")
    args = parser.parse_args()
    config, protocol, backend_config, options = load_config(args.config)
    if args.stages and args.action != "profile":
        parser.error("--stages requires profile")
    if args.stages and (options.attention_window is not None or options.exit_depth is not None):
        parser.error("Stage hooks cannot classify manual attention-window or early-exit paths")
    if args.action != "prepare" and config["subset"] == "evaluation" and not args.allow_evaluation:
        parser.error("Held-out evaluation requires explicit --allow-evaluation after freezing settings")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        backend_config.model_id, revision=backend_config.revision,
        cache_dir="models/huggingface", local_files_only=True, trust_remote_code=False)
    manifest, groups = prepare(config, protocol, lambda prompt: len(
        tokenizer.encode(prompt, add_special_tokens=False)))
    if args.action == "prepare":
        target = Path(config["manifest_path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            verify_manifest(target, manifest)
        else:
            write_json(target, manifest)
        print(json.dumps(manifest["counts"]))
        return
    verify_manifest(config["manifest_path"], manifest)
    examples = (groups["calibration"][:protocol["selection"]["smoke_size_from_calibration"]]
                if config["subset"] == "smoke" else groups[config["subset"]])
    admission = json.loads(Path(config["backend_selection"]).read_text())["initial_envelope"]
    def load_admitted():
        available = available_memory_bytes()
        required = admission["minimum_available_system_memory_bytes"]
        if available < required:
            raise RunDeferred(f"Available memory {available} bytes below required {required} bytes")
        return TorchCPUBackend.load(backend_config, local_files_only=True,
                                    precision=options.precision)
    if args.action == "calibrate":
        if config["subset"] != "calibration" or options != ExecutionOptions():
            raise ValueError("Calibration requires the full calibration split and FP32 baseline")
        from .calibration import calibrate_early_exit
        backend = load_admitted()
        result = calibrate_early_exit(examples, backend, protocol)
        result["protocol_sha256"] = digest(protocol)
        result["manifest_sha256"] = digest(manifest)
        result["calibration_ids"] = [example.sample_id for example in examples]
        result["backend"] = backend.describe()
        result["environment"] = environment()
        output = Path(config["output_dir"])
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "early-exit-calibration.json", result)
        print(json.dumps({"selected": result["selected"],
                          "baseline_accuracy": result["baseline_accuracy"]}))
        return
    run = execute(config, protocol, options, manifest, examples, load_admitted,
                  profile=args.action == "profile", stage_timings=args.stages,
                  warmups=groups["calibration"][:protocol["measurement"]["warmup_requests_from_calibration"]])
    print(json.dumps({k: run[k] for k in ["run_id", "status", "attempted", "failures", "correct", "accuracy"]}))


if __name__ == "__main__":
    main()
