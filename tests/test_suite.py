import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import subprocess

from adaptive_llm_scheduler.suite import run_suite


class SuiteTests(unittest.TestCase):
    def test_runs_every_option_through_shared_profile_action(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            output = Path(directory) / "results"
            config = json.loads(Path("configs/phase1-evaluation.json").read_text())
            config["output_dir"] = str(output)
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


if __name__ == "__main__":
    unittest.main()
