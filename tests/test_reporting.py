import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from adaptive_llm_scheduler.profiling import aggregate
from adaptive_llm_scheduler.reporting import load_profiles, render_report


class ReportingTests(unittest.TestCase):
    def test_rejects_incomplete_or_unmatched_profiles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = ["fp32", "int4-reference"]
            suite_path = root / "suite.json"
            suite = {"status": "completed", "expected_names": names,
                     "outcomes": [{"name": name, "returncode": 0, "complete": True}
                                  for name in names]}
            suite_path.write_text(json.dumps(suite))
            configurations = root / "configurations"
            configurations.mkdir()
            ids = [f"sample-{index}" for index in range(256)]
            protocol = json.loads(Path("configs/evaluation-protocol.json").read_text())
            default = {"precision": "float32", "attention_window": None,
                       "token_keep_ratio": 1.0, "exit_depth": None, "exit_threshold": None}
            source = Path("src/adaptive_llm_scheduler")
            source_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in source.glob("*.py")}
            for name in names:
                folder = root / name
                folder.mkdir()
                run = {"status": "completed", "profiling": True, "stage_timings": False,
                       "backend": {"pinned_checkpoint_loaded": True,
                                   "model_id": "HuggingFaceTB/SmolLM2-135M",
                                   "revision": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
                                   "device": "cpu", "python": "3.11.9", "torch": "2.9.1",
                                   "transformers": "4.57.3"},
                       "config": {"subset": "evaluation", "configuration_name": name,
                                  "execution_options": default},
                       "protocol": protocol, "manifest_sha256": "manifest",
                       "environment": {"source_sha256": source_hashes,
                                       "platform": "Windows-11"},
                       "requested_ids": ids}
                (configurations / f"{name}.json").write_text(json.dumps(run["config"]))
                (folder / "run.json").write_text(json.dumps(run))
                rows = []
                for repetition in range(3):
                    for sample_id in ids:
                        rows.append({"phase": "measurement", "repeat": repetition,
                                     "sample_id": sample_id, "status": "success",
                                     "completion": "answer", "score": 1,
                                     "requested_options": default,
                                     "effective_settings": default,
                                     "measurement": {"service_seconds": 1.0,
                                                     "instrumentation": "sampled_rss",
                                                     "sampled_request_peak_rss_bytes": 1024}})
                warmups = [{**rows[0], "phase": "warmup", "repeat": -1} for _ in range(8)]
                all_rows = warmups + rows
                (folder / "requests.jsonl").write_text(
                    "\n".join(json.dumps(row) for row in all_rows) + "\n")
                summary = aggregate(all_rows)
                summary.update(run_status="completed", timing_complete=True)
                summary["quality"]["complete"] = True
                (folder / "profile-summary.json").write_text(json.dumps(summary))
            self.assertEqual(len(load_profiles(root)), 2)
            if importlib.util.find_spec("matplotlib") is not None:
                self.assertTrue(render_report(root).exists())
                self.assertEqual(len(list(root.glob("*.png"))), 3)
                with ZipFile(root / "phase1-reproducibility.zip") as archive:
                    saved = archive.read("fp32/requests.jsonl").decode()
                    self.assertNotIn('"prompt"', saved)
                    self.assertNotIn('"reference"', saved)
                    extracted = root / "extracted"
                    archive.extractall(extracted)
                self.assertEqual(len(load_profiles(extracted)), 2)
            suite["status"] = "running"
            suite_path.write_text(json.dumps(suite))
            with self.assertRaisesRegex(ValueError, "missing or failed"):
                load_profiles(root)
            suite["status"] = "completed"
            suite_path.write_text(json.dumps(suite))
            run_path = root / names[1] / "run.json"
            altered = json.loads(run_path.read_text())
            altered["manifest_sha256"] = "different"
            run_path.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, "same protocol"):
                load_profiles(root)


if __name__ == "__main__":
    unittest.main()
