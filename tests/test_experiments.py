import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from adaptive_llm_scheduler.backend import ExecutionOptions, GenerationResult
from adaptive_llm_scheduler.evaluation import prepare_example
from adaptive_llm_scheduler.experiments import (
    RunDeferred, execute, load_config, main, prepare, prepare_records, verify_manifest,
)


class PreparationTests(unittest.TestCase):
    def test_reordered_rows_duplicates_exclusions_and_split_isolation(self):
        rows = [{"text": f"Synthetic {i} answer"} for i in range(8)]
        rows += [{"text": "Synthetic  0 answer"}, {}, {"text": "single"},
                 {"text": "long prompt answer"}, {"text": "empty prompt answer"}]
        def count(prompt):
            return 513 if prompt.startswith("long") else 0 if prompt.startswith("empty") else 3
        first, groups = prepare_records(rows, count, calibration_size=2, evaluation_size=2)
        second, _ = prepare_records(list(reversed(rows)), count, calibration_size=2, evaluation_size=2)
        self.assertEqual(first, second)
        self.assertEqual(first["counts"]["duplicates"], 1)
        self.assertEqual(first["counts"]["overlong"], 1)
        self.assertEqual(first["counts"]["empty_tokens"], 1)
        self.assertEqual(first["counts"]["malformed"], 2)
        self.assertFalse(set(first["splits"]["calibration"]) & set(first["splits"]["evaluation"]))
        self.assertNotIn("prompt", json.dumps(first))

    def test_bad_config_and_manifest_tampering_are_rejected(self):
        config = json.loads(Path("configs/experiment.smoke.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config))
            self.assertEqual(load_config(path)[0], config)
            config["unexpected"] = True
            path.write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                load_config(path)
            path.write_text(json.dumps({"splits": {"calibration": ["same"], "evaluation": ["same"]}}))
            with self.assertRaises(ValueError):
                verify_manifest(path, {"splits": {"calibration": ["a"], "evaluation": ["b"]}})

    def test_modified_protocol_and_dataset_fail_before_inference(self):
        config = json.loads(Path("configs/experiment.smoke.json").read_text())
        protocol = json.loads(Path(config["protocol"]).read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            path.write_text('{"text":"wrong source"}\n')
            config["dataset_path"] = str(path)
            with self.assertRaisesRegex(ValueError, "checksum"):
                prepare(config, protocol, lambda _: 1)
            protocol["generation"]["do_sample"] = True
            path.write_text(json.dumps(protocol))
            config["protocol"] = str(path)
            cfg = Path(directory) / "experiment.json"
            cfg.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "protocol"):
                load_config(cfg)


class ExecutionTests(unittest.TestCase):
    def test_heldout_requires_explicit_opt_in_before_loading_tokenizer(self):
        config = json.loads(Path("configs/experiment.smoke.json").read_text())
        config["subset"] = "evaluation"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config))
            with patch("sys.argv", ["experiments", "run", "--config", str(path)]):
                with self.assertRaises(SystemExit) as error:
                    main()
            self.assertEqual(error.exception.code, 2)

    def fixture(self, directory):
        config = json.loads(Path("configs/experiment.smoke.json").read_text())
        config["output_dir"] = str(Path(directory) / "run")
        protocol = json.loads(Path(config["protocol"]).read_text())
        examples = [prepare_example(f"Synthetic {i} answer") for i in range(3)]
        return config, protocol, examples

    def test_failures_are_journaled_and_references_never_enter_backend(self):
        requests = []
        class Backend:
            def describe(self): return {"implementation": "synthetic_test_double"}
            def generate(self, request, options):
                requests.append(request)
                if len(requests) == 2: raise RuntimeError("injected failure")
                return GenerationResult(" answer", 2, (1,), "length", request.seed, {})
        with tempfile.TemporaryDirectory() as directory:
            config, protocol, examples = self.fixture(directory)
            with patch("adaptive_llm_scheduler.experiments.environment", return_value={"fixture": True}):
                run = execute(config, protocol, ExecutionOptions(), {"counts": {}}, examples, Backend)
            records = [json.loads(x) for x in (Path(config["output_dir"])/"requests.jsonl").read_text().splitlines()]
            self.assertEqual([r["score"] for r in records], [1, 0, 1])
            self.assertEqual(run["accuracy"], 2/3)
            self.assertEqual(run["status"], "completed_with_failures")
            self.assertEqual(run["failures"], 1)
            self.assertEqual(records[1]["error_type"], "RuntimeError")
            self.assertTrue(all(not hasattr(r, "reference") for r in requests))
            self.assertEqual([r.prompt for r in requests], [e.prompt for e in examples])
            with self.assertRaises(FileExistsError):
                execute(config, protocol, ExecutionOptions(), {"counts": {}}, examples, Backend)

    def test_initialization_failure_and_interrupt_remain_visible(self):
        for failure in [RuntimeError, KeyboardInterrupt, RunDeferred]:
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                config, protocol, examples = self.fixture(directory)
                def factory(): raise failure()
                with patch("adaptive_llm_scheduler.experiments.environment", return_value={}):
                    with self.assertRaises(failure):
                        execute(config, protocol, ExecutionOptions(), {"counts": {}}, examples, factory)
                run = json.loads((Path(config["output_dir"])/"run.json").read_text())
                expected = {KeyboardInterrupt: "interrupted", RunDeferred: "deferred"}.get(failure, "failed")
                self.assertEqual(run["status"], expected)
                self.assertEqual(run["attempted"], 0)
                self.assertEqual(len(run["requested_ids"]), 3)


if __name__ == "__main__":
    unittest.main()
