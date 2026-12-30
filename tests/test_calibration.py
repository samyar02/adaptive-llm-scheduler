import json
from pathlib import Path
import unittest

from adaptive_llm_scheduler.backend import GenerationResult
from adaptive_llm_scheduler.calibration import calibrate_early_exit, validate_calibration_record
from adaptive_llm_scheduler.evaluation import prepare_example


class CalibrationTests(unittest.TestCase):
    def test_failed_candidate_is_not_selected(self):
        examples = [prepare_example(f"Synthetic {i} answer") for i in range(20)]
        protocol = json.loads(Path("configs/evaluation-protocol.json").read_text())
        protocol["early_exit_calibration"]["candidate_depths"] = [10]
        protocol["early_exit_calibration"]["confidence_thresholds"] = [0.8]
        class Backend:
            def generate(self, request, options=None):
                if options is not None and request.prompt == examples[0].prompt:
                    raise RuntimeError("candidate failed")
                settings = {"early_exit_metrics": {"early_steps": 1, "fallbacks": 0}}
                if options is not None:
                    settings.update(exit_depth=options.exit_depth,
                                    exit_threshold=options.exit_threshold)
                return GenerationResult(" wrong", 2, (1,), "length", request.seed,
                                        settings)

        result = calibrate_early_exit(examples, Backend(), protocol)
        self.assertIsNone(result["selected"])
        self.assertEqual(result["candidates"][0]["failures"], 1)

    def test_selects_first_qualifying_pair_without_evaluation_labels(self):
        examples = [prepare_example(f"Synthetic {i} answer") for i in range(4)]
        protocol = json.loads(Path("configs/evaluation-protocol.json").read_text())
        protocol["early_exit_calibration"]["candidate_depths"] = [10, 15]
        protocol["early_exit_calibration"]["confidence_thresholds"] = [0.8, 0.9]
        class Backend:
            def generate(self, request, options=None):
                early = options is not None and options.exit_depth is not None
                metrics = {"early_steps": int(early and options.exit_depth == 15),
                           "fallbacks": int(early and options.exit_depth == 10)}
                settings = {"early_exit_metrics": metrics}
                if options is not None:
                    settings.update(exit_depth=options.exit_depth,
                                    exit_threshold=options.exit_threshold)
                return GenerationResult(" answer", 2, (1,), "length", request.seed,
                                        settings)

        result = calibrate_early_exit(examples, Backend(), protocol)
        self.assertEqual(result["selected"], {"exit_depth": 15, "exit_threshold": 0.8})
        self.assertEqual(len(result["candidates"]), 4)
        self.assertEqual(result["baseline_accuracy"], 1.0)
        self.assertFalse(result["candidates"][0]["eligible"])
        self.assertGreaterEqual(result["candidates"][0]["mean_attempt_seconds_unwarmed"], 0)
        protocol["selection"]["calibration_size"] = len(examples)
        validate_calibration_record(result, protocol)
        result["selected"] = {"exit_depth": 10, "exit_threshold": 0.8}
        with self.assertRaisesRegex(ValueError, "first qualifying"):
            validate_calibration_record(result, protocol)


if __name__ == "__main__":
    unittest.main()
