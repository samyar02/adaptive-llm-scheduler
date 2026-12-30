import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import subprocess

from adaptive_llm_scheduler.suite import run_suite
from adaptive_llm_scheduler.experiments import digest


class SuiteTests(unittest.TestCase):
    def test_runs_every_option_through_shared_profile_action(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            output = Path(directory) / "results"
            config = json.loads(Path("configs/phase1-evaluation.json").read_text())
            config["output_dir"] = str(output)
            config["manifest_path"] = str(Path(directory) / "manifest.json")
            Path(config["manifest_path"]).write_text(json.dumps({"splits": {"evaluation": []}}))
            path.write_text(json.dumps(config))
            commands = []
            def completed(command, **kwargs):
                commands.append(command)
                selected = json.loads(Path(command[command.index("--config") + 1]).read_text())
                folder = Path(selected["output_dir"])
                folder.mkdir()
                (folder / "run.json").write_text(json.dumps({
                    "status": "completed", "backend": {"pinned_checkpoint_loaded": True},
                    "environment": {"platform": "Windows-11"}}))
                (folder / "profile-summary.json").write_text(json.dumps({
                    "run_status": "completed", "quality": {"complete": True},
                    "timing_complete": True, "failures": 0, "warmup_failures": 0,
                    "requests_without_service_timing": 0,
                    "repeat_output_mismatches": 0, "instrumentation": "sampled_rss"}))
                return subprocess.CompletedProcess(command, 0, "", "")
            with patch("adaptive_llm_scheduler.suite.subprocess.run", side_effect=completed):
                outcomes = run_suite(path, allow_evaluation=True)
            self.assertEqual(len(outcomes), 9)
            self.assertTrue(all(item["complete"] for item in outcomes))
            self.assertTrue(all("profile" in command for command in commands))
            self.assertEqual(json.loads((output / "suite.json").read_text())["status"],
                             "completed")
            self.assertTrue((output / "manifest.json").exists())

    def test_evaluation_requires_explicit_release_before_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            output = Path(directory) / "results"
            config = json.loads(Path("configs/phase1-evaluation.json").read_text())
            config["output_dir"] = str(output)
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "Held-out evaluation"):
                run_suite(path)
            self.assertFalse(output.exists())

    def test_unqualified_calibration_is_rejected_before_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = json.loads(Path("configs/phase1-evaluation.json").read_text())
            config["output_dir"] = str(root / "results")
            config["manifest_path"] = str(root / "manifest.json")
            manifest = {"splits": {"calibration": [f"id-{i}" for i in range(256)]}}
            Path(config["manifest_path"]).write_text(json.dumps(manifest))
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))
            protocol = json.loads(Path(config["protocol"]).read_text())
            calibration = {"protocol_sha256": digest(protocol),
                           "manifest_sha256": digest(manifest),
                           "sample_count": 256,
                           "calibration_ids": manifest["splits"]["calibration"],
                           "selected": {"exit_depth": 10, "exit_threshold": 0.8},
                           "candidates": []}
            calibration_path = root / "calibration.json"
            calibration_path.write_text(json.dumps(calibration))
            with patch("adaptive_llm_scheduler.suite.subprocess.run") as run:
                with self.assertRaisesRegex(ValueError, "Incomplete early-exit calibration"):
                    run_suite(config_path, allow_evaluation=True,
                              calibration_path=calibration_path)
                run.assert_not_called()
            self.assertFalse(Path(config["output_dir"]).exists())


if __name__ == "__main__":
    unittest.main()
