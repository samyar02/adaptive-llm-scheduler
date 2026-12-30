import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from adaptive_llm_scheduler.backend import ExecutionOptions, GenerationResult
from adaptive_llm_scheduler.evaluation import prepare_example
from adaptive_llm_scheduler.experiments import execute
from adaptive_llm_scheduler.profiling import (
    RequestMeasurement, ResourceLimitExceeded, StageTimer, aggregate, distribution,
    process_memory, schedule,
)


class MeasurementTests(unittest.TestCase):
    def test_failure_still_has_elapsed_time_and_memory_missing_is_explicit(self):
        ticks = iter([100, 1000000100])
        def missing(): raise OSError("no reader")
        meter = RequestMeasurement(memory=missing, clock=lambda: next(ticks))
        with self.assertRaises(RuntimeError):
            with meter: raise RuntimeError("failed inference")
        self.assertEqual(meter.metrics["service_seconds"], 1)
        self.assertIsNone(meter.metrics["sampled_request_peak_rss_bytes"])
        self.assertTrue(meter.metrics["memory_errors"])
        self.assertIsNone(meter.metrics["energy_joules"])
        self.assertFalse(meter.thread.is_alive())

    def test_current_os_memory_reader(self):
        memory = process_memory()
        if memory["rss_bytes"] is not None:
            self.assertGreater(memory["rss_bytes"], 0)
            self.assertGreaterEqual(memory["process_peak_rss_bytes"], memory["rss_bytes"])

    def test_quantiles_variability_and_empty_results(self):
        d = distribution([4, 1, 3, 2])
        self.assertEqual(d["p50"], 2.5)
        self.assertAlmostEqual(d["p90"], 3.7)
        self.assertEqual(d["ecdf_samples"], [1, 2, 3, 4])
        self.assertGreater(d["stddev"], 0)
        self.assertIsNone(distribution([])["p99"])
        self.assertEqual(distribution([1])["stddev"], 0)
        with self.assertRaises(ValueError): distribution([float("nan")])

    def test_schedule_is_matched_and_quality_not_tripled(self):
        examples = [prepare_example(f"Synthetic {i} word") for i in range(4)]
        plan = list(schedule(examples, examples[:1], 3, 42))
        self.assertEqual(plan, list(schedule(examples, examples[:1], 3, 42)))
        self.assertEqual(len(plan), 13)
        records = []
        for phase, repeat, e in plan:
            records.append({"phase": phase, "repeat": repeat, "sample_id": e.sample_id,
                            "score": 0 if e == examples[0] else 1,
                            "completion": None if e == examples[0] else "word",
                            "status": "failed" if e == examples[0] else "success",
                            "measurement": {"service_seconds": 1, "instrumentation": "sampled_rss",
                                            "sampled_request_peak_rss_bytes": None}})
        summary = aggregate(records)
        self.assertEqual(summary["quality"]["unique_requests"], 4)
        self.assertEqual(summary["quality"]["accuracy"], 0.75)
        self.assertEqual(summary["failures"], 3)
        self.assertEqual(summary["latency_seconds_successes"]["count"], 9)
        self.assertEqual(summary["latency_seconds_all_outcomes"]["count"], 12)
        self.assertEqual(summary["warmup_requests"], 1)
        old = records[-1]["measurement"]
        records[-1]["measurement"] = {}
        self.assertEqual(aggregate(records)["requests_without_service_timing"], 1)
        records[-1]["measurement"] = old
        records[-1]["measurement"]["instrumentation"] = "stages_and_sampled_rss"
        with self.assertRaises(ValueError): aggregate(records)

    def test_execute_profile_and_rss_abort_keep_records(self):
        class Backend:
            def describe(self): return {"device": "cpu", "implementation": "synthetic_test_double"}
            def generate(self, request, options):
                return GenerationResult("word", 2, (1,), "length", request.seed, {})
        protocol = json.loads(Path("configs/evaluation-protocol.json").read_text())
        examples = [prepare_example("Synthetic context word")]
        for rss in [1024, 5*1024**3]:
            with self.subTest(rss=rss), tempfile.TemporaryDirectory() as directory:
                config = json.loads(Path("configs/experiment.smoke.json").read_text())
                config["output_dir"] = str(Path(directory)/"profile")
                memory = {"rss_bytes": rss, "process_peak_rss_bytes": rss, "method": "synthetic_fixture"}
                # The large-RSS fixture passes the load check, then breaches during a request.
                reader = lambda **kwargs: RequestMeasurement(memory=lambda: memory, **kwargs)
                with patch("adaptive_llm_scheduler.experiments.environment", return_value={}), \
                     patch("adaptive_llm_scheduler.experiments.process_memory", return_value={"rss_bytes": 1024}), \
                     patch("adaptive_llm_scheduler.experiments.RequestMeasurement", side_effect=reader):
                    if rss > 4*1024**3:
                        with self.assertRaises(ResourceLimitExceeded):
                            execute(config, protocol, ExecutionOptions(), {"counts": {}}, examples,
                                    Backend, profile=True, warmups=examples)
                    else:
                        run = execute(config, protocol, ExecutionOptions(), {"counts": {}}, examples,
                                      Backend, profile=True, warmups=examples)
                        self.assertEqual(run["correct"], 1)
                        self.assertEqual(run["attempted"], 4)
                path = Path(config["output_dir"])
                summary = json.loads((path/"profile-summary.json").read_text())
                records = [json.loads(line) for line in (path/"requests.jsonl").read_text().splitlines()]
                self.assertTrue(records[0]["measurement"]["service_seconds"] >= 0)
                self.assertEqual(summary["run_status"], "failed" if rss > 4*1024**3 else "completed")
                self.assertEqual(summary["timing_complete"], rss < 4*1024**3)
                self.assertEqual(summary["warmup_failures"], 1 if rss > 4*1024**3 else 0)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional Torch dependency")
class HookTests(unittest.TestCase):
    def test_phase_classification_and_cleanup_after_exception(self):
        import torch
        model = torch.nn.Sequential(torch.nn.Linear(2, 2))
        timer = StageTimer({"model_forward": model, "decoder.1": model[0]})
        with self.assertRaises(RuntimeError):
            with timer:
                for _ in range(3): model(torch.ones(1, 2))
                raise RuntimeError("synthetic failure")
        root = [s for s in timer.samples if s["stage"] == "model_forward"]
        self.assertEqual([s["phase"] for s in root], ["prefill", "decode", "decode"])
        self.assertFalse(model._forward_hooks or model._forward_pre_hooks)
        self.assertFalse(model[0]._forward_hooks or model[0]._forward_pre_hooks)


if __name__ == "__main__": unittest.main()
