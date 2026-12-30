from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from adaptive_llm_scheduler.backend import ExecutionOptions, GenerationResult
from adaptive_llm_scheduler.evaluation import prepare_example
from adaptive_llm_scheduler.profiling import percentile, profile, run_suite


class ProfilingTests(unittest.TestCase):
    def test_suite_refuses_evaluation_before_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            output = Path(directory) / "results"
            config = json.loads(Path("configs/experiment.example.json").read_text())
            config.update(subset="evaluation", output_dir=str(output))
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "Held-out evaluation"):
                run_suite(path)
            self.assertFalse(output.exists())

    def test_percentiles_and_matched_repetitions(self):
        self.assertIsNone(percentile([], 0.5))
        self.assertEqual(percentile([1, 2, 3], 0.5), 2)
        examples = [prepare_example(f"Synthetic {i} answer") for i in range(3)]
        protocol = json.loads(Path("configs/evaluation-protocol.json").read_text())
        options = ExecutionOptions()
        class Backend:
            def describe(self):
                return {"precision": "float32"}
            def generate(self, request, requested):
                return GenerationResult(" answer", 2, (1,), "length", request.seed,
                                        asdict(requested))
        with tempfile.TemporaryDirectory() as directory:
            config = {"output_dir": str(Path(directory) / "profile")}
            with patch("adaptive_llm_scheduler.profiling.environment", return_value={"fixture": True}), \
                 patch("adaptive_llm_scheduler.profiling.peak_rss_bytes", return_value=1024):
                result = profile(config, protocol, options, {"fixture": True}, examples,
                                 examples[:1] * 8, Backend)
            records = [json.loads(line) for line in
                       (Path(config["output_dir"]) / "samples.jsonl").read_text().splitlines()]
            self.assertEqual(result["quality_accuracy"], 1.0)
            self.assertEqual(result["successful_timing_samples"], 9)
            self.assertEqual(result["peak_rss_bytes"], 1024)
            self.assertEqual(len(records), 9)
            self.assertEqual(sum("score" in record for record in records), 3)
            self.assertEqual({record["sample_id"] for record in records},
                             {example.sample_id for example in examples})


if __name__ == "__main__":
    unittest.main()
