import json
import importlib.util
from pathlib import Path
import tempfile
import unittest

from adaptive_llm_scheduler.reporting import load_profiles, render_report


class ReportingTests(unittest.TestCase):
    def test_rejects_incomplete_or_unmatched_profiles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = ["fp32", "int4-reference"]
            (root / "suite.json").write_text(json.dumps({"status": "completed",
                "expected_names": names, "outcomes": [
                {"name": name, "returncode": 0} for name in names]}))
            ids = [f"sample-{index}" for index in range(256)]
            for name in names:
                folder = root / name
                folder.mkdir()
                profile = {"status": "completed", "failures": 0,
                           "config": {"subset": "evaluation", "configuration_name": name},
                           "protocol_sha256": "protocol", "manifest_sha256": "manifest",
                           "requested_ids": ids, "timing_repetitions": 3,
                           "successful_timing_samples": 768, "quality_denominator": 256,
                           "quality_correct": 256, "quality_accuracy": 1.0,
                           "peak_rss_bytes": 1048576,
                           "latency_seconds": {key: 1.0 for key in
                                               ("mean", "p50", "p90", "p95", "p99")},
                           "requested_options": {"precision": "float32", "attention_window": None,
                                                 "token_keep_ratio": 1.0, "exit_depth": None,
                                                 "exit_threshold": None}}
                (folder / "profile.json").write_text(json.dumps(profile))
                rows = [json.dumps({"repetition": repetition, "sample_id": sample_id,
                                    "status": "success", "latency_seconds": 1.0,
                                    **({"score": 1} if repetition == 0 else {})})
                        for repetition in range(3) for sample_id in ids]
                (folder / "samples.jsonl").write_text("\n".join(rows) + "\n")
            self.assertEqual(len(load_profiles(root)), 2)
            if importlib.util.find_spec("matplotlib") is not None:
                self.assertTrue(render_report(root).exists())
                self.assertEqual(len(list(root.glob("*.png"))), 3)
            suite_path = root / "suite.json"
            suite = json.loads(suite_path.read_text())
            suite["status"] = "running"
            suite_path.write_text(json.dumps(suite))
            with self.assertRaisesRegex(ValueError, "missing or failed"):
                load_profiles(root)
            suite["status"] = "completed"
            suite_path.write_text(json.dumps(suite))
            profile_path = root / names[1] / "profile.json"
            altered = json.loads(profile_path.read_text())
            altered["manifest_sha256"] = "different"
            profile_path.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, "same protocol"):
                load_profiles(root)


if __name__ == "__main__":
    unittest.main()
