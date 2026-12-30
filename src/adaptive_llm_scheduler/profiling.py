"""CPU profiling with explicit timing boundaries and missing-resource semantics."""

from collections import defaultdict
import ctypes
import math
import os
from pathlib import Path
import random
import statistics
import threading
import time


class ResourceLimitExceeded(RuntimeError):
    pass


def process_memory():
    """Current RSS and OS process-lifetime high-water RSS, in bytes."""
    if os.name == "nt":
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in
                ["peak_rss", "rss", "peak_paged", "paged", "peak_nonpaged",
                 "nonpaged", "pagefile", "peak_pagefile"]]
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return {"rss_bytes": counters.rss, "process_peak_rss_bytes": counters.peak_rss,
                "method": "Windows GetProcessMemoryInfo"}
    if Path("/proc/self/status").exists():
        fields = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
        return {"rss_bytes": int(fields["VmRSS"].split()[0]) * 1024,
                "process_peak_rss_bytes": int(fields["VmHWM"].split()[0]) * 1024,
                "method": "Linux proc self status"}
    return {"rss_bytes": None, "process_peak_rss_bytes": None,
            "method": "unavailable: no validated platform memory reader"}


class StageTimer:
    """Diagnostic hooks. Nested stage times overlap and must not be summed."""
    def __init__(self, stages, clock=time.perf_counter_ns):
        if "model_forward" not in stages:
            raise ValueError("Backend must expose model_forward for prefill/decode classification")
        self.stages, self.clock = stages, clock
        self.handles = []
        self.samples = []
        self.pending = defaultdict(list)
        self.calls = 0
        self.phase = None

    def __enter__(self):
        try:
            for name, module in self.stages.items():
                def before(module, args, name=name):
                    if name == "model_forward":
                        self.phase = "prefill" if self.calls == 0 else "decode"
                        self.calls += 1
                    self.pending[name].append((self.clock(), self.phase))
                def after(module, args, output, name=name):
                    if self.pending[name]:
                        start, phase = self.pending[name].pop()
                        self.samples.append({"stage": name, "phase": phase,
                                             "seconds": (self.clock() - start) / 1e9})
                self.handles.append(module.register_forward_pre_hook(before))
                self.handles.append(module.register_forward_hook(after, always_call=True))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()


class RequestMeasurement:
    """Wall time around generate(); sampled RSS is not an exact request peak."""
    def __init__(self, *, stages=None, memory=process_memory, clock=time.perf_counter_ns,
                 sample_interval_seconds=0.01):
        self.memory, self.clock = memory, clock
        self.interval = sample_interval_seconds
        self.stage_timer = StageTimer(stages, clock) if stages is not None else None
        self.stop = threading.Event()
        self.metrics = {}
        self.observations = []
        self.errors = []

    def sample(self):
        try:
            self.observations.append(self.memory())
        except Exception as error:
            self.errors.append(type(error).__name__)

    def poll(self):
        while not self.stop.wait(self.interval):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()
        try:
            if self.stage_timer:
                self.stage_timer.__enter__()
        except BaseException:
            self.stop.set()
            self.thread.join()
            raise
        self.metrics["start_monotonic_ns"] = self.clock()
        return self

    def __exit__(self, *args):
        end = self.clock()
        self.metrics.update(completion_monotonic_ns=end,
                            service_seconds=(end - self.metrics["start_monotonic_ns"]) / 1e9,
                            arrival_monotonic_ns=None, deadline_monotonic_ns=None,
                            instrumentation="stages_and_sampled_rss" if self.stage_timer else "sampled_rss",
                            sample_interval_seconds=self.interval,
                            energy_joules=None,
                            energy_unavailable_reason="No calibrated CPU energy reader configured",
                            prefill_model_forward_seconds=None, decode_model_forward_seconds=None,
                            stage_unavailable_reason=None if self.stage_timer else "Diagnostic stage hooks disabled",
                            accelerator_synchronization="not_applicable_cpu_only")
        self.stop.set()
        self.thread.join()
        self.sample()
        if self.stage_timer:
            self.stage_timer.__exit__(*args)
        rss = [s["rss_bytes"] for s in self.observations if s["rss_bytes"] is not None]
        peaks = [s["process_peak_rss_bytes"] for s in self.observations if s["process_peak_rss_bytes"] is not None]
        self.metrics.update(sampled_request_peak_rss_bytes=max(rss, default=None),
                            process_lifetime_peak_rss_bytes=max(peaks, default=None),
                            memory_samples=len(rss), memory_errors=self.errors,
                            memory_method=self.observations[0]["method"] if self.observations else "unavailable",
                            stage_samples=self.stage_timer.samples if self.stage_timer else None)
        if self.stage_timer:
            for phase in ["prefill", "decode"]:
                self.metrics[phase + "_model_forward_seconds"] = sum(
                    s["seconds"] for s in self.stage_timer.samples
                    if s["stage"] == "model_forward" and s["phase"] == phase)


def schedule(examples, warmups, repeats, seed):
    for example in warmups:
        yield "warmup", -1, example
    for repeat in range(repeats):
        ordered = list(examples)
        random.Random(seed + repeat).shuffle(ordered)
        for example in ordered:
            yield "measurement", repeat, example


def distribution(samples):
    values = sorted(samples)
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Timing samples must be finite and nonnegative")
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p90": None, "p95": None,
                "p99": None, "stddev": None, "min": None, "max": None, "ecdf_samples": []}
    def percentile(p):
        index = (len(values) - 1) * p
        lower = int(index)
        return values[lower] + (values[math.ceil(index)] - values[lower]) * (index - lower)
    return {"count": len(values), "mean": statistics.fmean(values),
            "stddev": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": values[0], "max": values[-1],
            **{f"p{p}": percentile(p / 100) for p in [50, 90, 95, 99]},
            "ecdf_samples": values}


def aggregate(records):
    measured = [r for r in records if r["phase"] == "measurement"]
    modes = {r["measurement"]["instrumentation"] for r in measured
             if "instrumentation" in r["measurement"]}
    if len(modes) > 1:
        raise ValueError("Do not pool diagnostic and non-stage timings")
    first = [r for r in measured if r["repeat"] == 0]
    if len({r["sample_id"] for r in first}) != len(first):
        raise ValueError("Repeated first-pass sample IDs would inflate quality count")
    correct, count = sum(r["score"] for r in first), len(first)
    interval = None
    if count:
        z, p = 1.959963984540054, correct / count
        center = (p + z*z/(2*count)) / (1 + z*z/count)
        half = z * math.sqrt(p*(1-p)/count + z*z/(4*count*count)) / (1 + z*z/count)
        interval = [max(0, center-half), min(1, center+half)]
    timings = lambda rows: distribution([r["measurement"]["service_seconds"] for r in rows
                                         if "service_seconds" in r["measurement"]])
    by_id = defaultdict(set)
    for record in measured:
        by_id[record["sample_id"]].add((record["status"], record["completion"], record["score"]))
    return {"quality": {"unique_requests": count, "correct": correct,
                         "accuracy": correct/count if count else None, "wilson95": interval},
            "warmup_requests": len(records)-len(measured),
            "warmup_failures": sum(r["phase"] == "warmup" and r["status"] != "success" for r in records),
            "measured_requests": len(measured),
            "requests_without_service_timing": sum("service_seconds" not in r["measurement"] for r in measured),
            "failures": sum(r["status"] != "success" for r in measured),
            "repeat_output_mismatches": sum(len(v) > 1 for v in by_id.values()),
            "latency_seconds_all_outcomes": timings(measured),
            "latency_seconds_successes": timings([r for r in measured if r["status"] == "success"]),
            "per_repeat": {str(i): timings([r for r in measured if r["repeat"] == i])
                           for i in sorted({r["repeat"] for r in measured})},
            "max_sampled_request_rss_bytes": max((r["measurement"]["sampled_request_peak_rss_bytes"]
                for r in measured if r["measurement"].get("sampled_request_peak_rss_bytes") is not None), default=None),
            "energy_joules": None, "energy_unavailable_reason": "No calibrated CPU energy reader configured",
            "instrumentation": next(iter(modes), None)}
