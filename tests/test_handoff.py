import copy
import json
from pathlib import Path
import tempfile
import unittest

from adaptive_llm_scheduler.backend import MODEL_ID, MODEL_REVISION, ExecutionOptions
from adaptive_llm_scheduler.experiments import DATASET_SHA256, PROTOCOL_SHA256, digest
from adaptive_llm_scheduler.handoff import curate, histogram, report


class HandoffTests(unittest.TestCase):
    def fixture(self, directory):
        # Synthetic artifact-validation fixture only, never a benchmark result.
        protocol = json.loads(Path("configs/evaluation-protocol.json").read_text())
        ids = [f"synthetic-{i}" for i in range(256)]
        manifest = {"dataset_sha256": DATASET_SHA256, "splits": {"calibration": ids},
                    "protocol_sha256": PROTOCOL_SHA256, "tokenizer": {"revision": MODEL_REVISION}}
        run = {"run_id": "synthetic-fixture", "status": "completed", "attempted": 776,
               "failures": 0, "profiling": True, "stage_timings": False,
               "protocol": protocol, "manifest_sha256": digest(manifest),
               "requested_ids": ids,
               "config": {"subset": "calibration", "execution_options": vars(ExecutionOptions())},
               "backend": {"model_id": MODEL_ID, "revision": MODEL_REVISION, "device": "cpu",
                           "dtype": "float32", "attention": "eager", "pinned_checkpoint_loaded": True,
                           "decoder_layers": 30},
               "environment": {"git_commit": "synthetic-fixture", "source_sha256": {}}}
        d = {"count": 768, "mean": 1, "p50": 1, "p90": 1, "p95": 1, "p99": 1,
             "stddev": 0, "min": 1, "max": 1, "ecdf_samples": [1]*768}
        repeat = dict(d, count=256, ecdf_samples=[1]*256)
        summary = {"run_status": "completed", "timing_complete": True,
                   "quality": {"complete": True, "unique_requests": 256, "correct": 128, "accuracy": 0.5},
                   "measured_requests": 768, "warmup_requests": 8, "failures": 0,
                   "repeat_output_mismatches": 0, "instrumentation": "sampled_rss",
                   "per_repeat": {str(i): copy.deepcopy(repeat) for i in range(3)},
                   "latency_seconds_all_outcomes": d, "max_sampled_request_rss_bytes": 1024,
                   "energy_joules": None, "energy_unavailable_reason": "synthetic fixture unavailable"}
        for name, data in [("run", run), ("profile-summary", summary), ("manifest", manifest)]:
            (directory/(name+".json")).write_text(json.dumps(data), encoding="utf-8")
        return run, summary

    def test_deferred_and_missing_never_claim_metrics_or_review(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            self.assertFalse(curate(path)["baseline_validated"])
            (path/"run.json").write_text(json.dumps({"run_id": "fixture", "status": "deferred",
                "attempted": 0, "error_message": "Memory admission failed"}))
            evidence = curate(path)
            self.assertIsNone(evidence["metrics"])
            self.assertFalse(evidence["handoff_accepted"])
            self.assertIn("No completed baseline metrics", report(evidence))

    def test_aggregate_export_excludes_raw_samples_and_keeps_review_pending(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            self.fixture(path)
            evidence = curate(path)
            self.assertTrue(evidence["baseline_validated"])
            self.assertFalse(evidence["handoff_accepted"])
            self.assertEqual(evidence["teammate_review"], "pending")
            self.assertNotIn("ecdf_samples", json.dumps(evidence))
            self.assertEqual(sum(b["count"] for b in evidence["metrics"]["latency_histogram"]), 768)

    def test_smoke_changed_model_and_incomplete_repeat_cannot_release_handoff(self):
        for change in ["smoke", "model", "repeat"]:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temp:
                path = Path(temp)
                run, summary = self.fixture(path)
                if change == "smoke": run["config"]["subset"] = "smoke"
                if change == "model": run["backend"]["revision"] = "main"
                if change == "repeat": summary["per_repeat"]["2"]["count"] = 8
                (path/"run.json").write_text(json.dumps(run))
                (path/"profile-summary.json").write_text(json.dumps(summary))
                evidence = curate(path)
                self.assertEqual(evidence["baseline_status"], "invalid")
                self.assertFalse(evidence["baseline_validated"])
                self.assertIsNone(evidence["metrics"])

    def test_distribution_bins_preserve_total(self):
        self.assertEqual(histogram([]), [])
        self.assertEqual(sum(b["count"] for b in histogram([1, 2, 3, 4])), 4)

    def test_legacy_baseline_config_can_omit_new_optional_exit_threshold(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            run, _ = self.fixture(path)
            run["config"]["execution_options"].pop("exit_threshold")
            (path/"run.json").write_text(json.dumps(run))
            self.assertTrue(curate(path)["baseline_validated"])


if __name__ == "__main__": unittest.main()
