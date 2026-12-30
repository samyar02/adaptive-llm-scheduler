"""Matched, static-option Phase 1 request profiling."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

from .backend import ExecutionOptions, InferenceRequest, TorchCPUBackend
from .evaluation import exact_match
from .experiments import (available_memory_bytes, digest, environment, load_config,
                          prepare, verify_manifest, write_json)


def peak_rss_bytes():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("page_faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in
                ("peak_working_set", "working_set", "quota_peak_paged_pool",
                 "quota_paged_pool", "quota_peak_nonpaged_pool", "quota_nonpaged_pool",
                 "pagefile_usage", "peak_pagefile_usage")]
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),
                                          ctypes.byref(counters), counters.cb):
            raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")
        return int(counters.peak_working_set)
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if platform.system() == "Darwin" else peak * 1024)


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def profile(config, protocol, options, manifest, examples, warmups, backend_factory,
            rss_limit_bytes=None):
    if not examples or len(warmups) != protocol["measurement"]["warmup_requests_from_calibration"]:
        raise ValueError("Expected nonempty examples and exact protocol warmups")
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=False)
    run = {"status": "initializing", "config": config, "protocol_sha256": digest(protocol),
           "manifest_sha256": digest(manifest), "environment": environment(),
           "requested_options": asdict(options), "requested": len(examples),
           "requested_ids": [example.sample_id for example in examples],
           "timing_repetitions": protocol["measurement"]["timing_repetitions"],
           "warmup_requests": len(warmups),
           "measurement": "monotonic_per_request_wall_time_seconds",
           "energy_joules": None, "energy_reason": "No validated CPU energy meter"}
    write_json(output / "profile.json", run)
    latencies = []
    correct = failures = 0
    try:
        start = time.perf_counter_ns()
        backend = backend_factory()
        run["preparation_seconds"] = (time.perf_counter_ns() - start) / 1e9
        run["backend"] = backend.describe()
        run["status"] = "warming_up"
        write_json(output / "profile.json", run)
        for example in warmups:
            backend.generate(InferenceRequest(example.prompt,
                                             protocol["generation"]["max_new_tokens"],
                                             protocol["generation"]["seed"]), options)
        run["status"] = "running"
        write_json(output / "profile.json", run)
        with (output / "samples.jsonl").open("x", encoding="utf-8") as journal:
            for repetition in range(protocol["measurement"]["timing_repetitions"]):
                order = list(range(len(examples)))
                random.Random(protocol["measurement"]["repeat_order_seed"] + repetition).shuffle(order)
                for index in order:
                    example = examples[index]
                    request = InferenceRequest(example.prompt,
                                               protocol["generation"]["max_new_tokens"],
                                               protocol["generation"]["seed"])
                    record = {"repetition": repetition, "sample_id": example.sample_id,
                              "status": "failed", "requested_options": asdict(options)}
                    started = time.perf_counter_ns()
                    try:
                        result = backend.generate(request, options)
                        elapsed = (time.perf_counter_ns() - started) / 1e9
                        if any(result.effective_settings.get(key) != value
                               for key, value in asdict(options).items()):
                            raise RuntimeError("Effective settings differ from requested options")
                        record.update(status="success", completion=result.completion,
                                      input_token_count=result.input_token_count,
                                      generated_token_ids=result.generated_token_ids,
                                      effective_settings=dict(result.effective_settings))
                        if repetition == 0:
                            score = exact_match(result.completion, example.reference)
                            record["score"] = score
                            correct += score
                    except Exception as error:
                        elapsed = (time.perf_counter_ns() - started) / 1e9
                        record.update(error_type=type(error).__name__, error_message=str(error))
                        failures += 1
                        if repetition == 0:
                            record["score"] = 0
                    record["latency_seconds"] = elapsed
                    if record["status"] == "success":
                        latencies.append(record["latency_seconds"])
                    journal.write(json.dumps(record, ensure_ascii=True) + "\n")
                    journal.flush()
        peak = peak_rss_bytes()
        run.update(status=("resource_limit_exceeded" if rss_limit_bytes is not None
                           and peak > rss_limit_bytes else
                           "completed_with_failures" if failures else "completed"),
                   quality_correct=correct, quality_denominator=len(examples),
                   quality_accuracy=correct / len(examples), failures=failures,
                   successful_timing_samples=len(latencies),
                   latency_seconds={"mean": sum(latencies) / len(latencies) if latencies else None,
                                    "p50": percentile(latencies, 0.5),
                                    "p90": percentile(latencies, 0.9),
                                    "p95": percentile(latencies, 0.95),
                                    "p99": percentile(latencies, 0.99)},
                   peak_rss_bytes=peak, max_process_rss_bytes=rss_limit_bytes)
    except BaseException as error:
        run.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                   error_type=type(error).__name__, error_message=str(error))
        raise
    finally:
        write_json(output / "profile.json", run)
    return run


def run_suite(config_path, *, allow_evaluation=False, calibration_path=None):
    config, protocol, _, _ = load_config(config_path)
    if config["subset"] == "evaluation" and not allow_evaluation:
        raise ValueError("Held-out evaluation requires explicit --allow-evaluation")
    calibration = None
    if calibration_path is not None:
        calibration = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
        manifest = json.loads(Path(config["manifest_path"]).read_text(encoding="utf-8"))
        if (calibration.get("protocol_sha256") != digest(protocol)
                or calibration.get("manifest_sha256") != digest(manifest)
                or calibration.get("sample_count") != protocol["selection"]["calibration_size"]
                or calibration.get("calibration_ids") != manifest["splits"]["calibration"]):
            raise ValueError("Early-exit calibration does not match this protocol and manifest")
    base = Path(config["output_dir"])
    base.mkdir(parents=True, exist_ok=False)
    variants = json.loads((Path(__file__).resolve().parents[2] / "configs/phase1-options.json").read_text(encoding="utf-8"))
    if calibration is not None:
        if calibration["selected"] is not None:
            variants.append({"name": "early-exit", **calibration["selected"]})
    configurations = base / "configurations"
    configurations.mkdir()
    outcomes = []
    expected_names = [variant["name"] for variant in variants]
    if len(set(expected_names)) != len(expected_names):
        raise ValueError("Duplicate phase-one option names")
    write_json(base / "suite.json", {"status": "running", "expected_names": expected_names,
                                     "outcomes": outcomes})
    for variant in variants:
        name = variant["name"]
        options = ExecutionOptions(**{key: value for key, value in variant.items()
                                      if key != "name"})
        options.validate()
        selected = dict(config, configuration_name=name,
                        output_dir=str(base / name), execution_options=asdict(options))
        path = configurations / f"{name}.json"
        write_json(path, selected)
        command = [sys.executable, "-m", "adaptive_llm_scheduler.profiling",
                   "--config", str(path)]
        if allow_evaluation:
            command.append("--allow-evaluation")
        result = subprocess.run(command, capture_output=True, text=True)
        outcomes.append({"name": name, "returncode": result.returncode,
                         "profile": str(base / name / "profile.json"),
                         "error": result.stderr[-2000:] if result.returncode else None})
        write_json(base / "suite.json", {"status": "running",
                                         "expected_names": expected_names, "outcomes": outcomes})
    write_json(base / "suite.json", {"status": "completed_with_failures" if any(
        item["returncode"] != 0 for item in outcomes) else "completed",
                                     "expected_names": expected_names, "outcomes": outcomes})
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--allow-evaluation", action="store_true")
    parser.add_argument("--suite", action="store_true")
    parser.add_argument("--calibration")
    args = parser.parse_args()
    if args.suite:
        outcomes = run_suite(args.config, allow_evaluation=args.allow_evaluation,
                             calibration_path=args.calibration)
        print(json.dumps({"completed": sum(item["returncode"] == 0 for item in outcomes),
                          "total": len(outcomes)}))
        if any(item["returncode"] != 0 for item in outcomes):
            raise SystemExit(1)
        return
    config, protocol, backend_config, options = load_config(args.config)
    if config["subset"] == "evaluation" and not args.allow_evaluation:
        parser.error("Held-out evaluation requires explicit --allow-evaluation after freezing settings")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        backend_config.model_id, revision=backend_config.revision,
        cache_dir="models/huggingface", local_files_only=True, trust_remote_code=False)
    manifest, groups = prepare(config, protocol, lambda prompt: len(
        tokenizer.encode(prompt, add_special_tokens=False)))
    verify_manifest(config["manifest_path"], manifest)
    examples = (groups["calibration"][:protocol["selection"]["smoke_size_from_calibration"]]
                if config["subset"] == "smoke" else groups[config["subset"]])
    admission = json.loads(Path(config["backend_selection"]).read_text())["initial_envelope"]
    if available_memory_bytes() < admission["minimum_available_system_memory_bytes"]:
        raise RuntimeError("Insufficient available memory for profiling")
    def load_backend():
        return TorchCPUBackend.load(backend_config, local_files_only=True,
                                    precision=options.precision)
    warmups = groups["calibration"][:protocol["measurement"]["warmup_requests_from_calibration"]]
    result = profile(config, protocol, options, manifest, examples, warmups,
                     load_backend, admission["max_process_rss_bytes"])
    print(json.dumps({k: result[k] for k in
                      ["status", "quality_accuracy", "failures", "latency_seconds", "peak_rss_bytes"]}))
    if result["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
