import importlib.util
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from zipfile import ZipFile

from adaptive_llm_scheduler.profiling import aggregate
from adaptive_llm_scheduler.reporting import load_profiles, render_report, verify_profiled_source
from adaptive_llm_scheduler.experiments import DATASET_SHA256, digest


class ReportingTests(unittest.TestCase):
    def test_rejects_incomplete_or_unmatched_profiles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = ["fp32", "int4-reference", "early-exit"]
            suite_path = root / "suite.json"
            suite = {"status": "completed", "expected_names": names,
                     "outcomes": [{"name": name, "returncode": 0, "complete": True}
                                  for name in names]}
            suite_path.write_text(json.dumps(suite))
            configurations = root / "configurations"
            configurations.mkdir()
            ids = [f"sample-{index}" for index in range(256)]
            protocol = json.loads(Path("configs/evaluation-protocol.json").read_text())
            manifest = {"splits": {"evaluation": ids},
                        "protocol_sha256": digest(protocol),
                        "dataset_sha256": DATASET_SHA256}
            (root / "manifest.json").write_text(json.dumps(manifest))
            default = {"precision": "float32", "attention_window": None,
                       "token_keep_ratio": 1.0, "exit_depth": None, "exit_threshold": None}
            source = Path("src/adaptive_llm_scheduler")
            source_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in source.glob("*.py")}
            early_options = dict(default, exit_depth=10, exit_threshold=0.8)
            for name in names:
                options = early_options if name == "early-exit" else default
                folder = root / name
                folder.mkdir()
                run = {"status": "completed", "profiling": True, "stage_timings": False,
                       "backend": {"pinned_checkpoint_loaded": True,
                                   "model_id": "HuggingFaceTB/SmolLM2-135M",
                                   "revision": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
                                   "device": "cpu", "python": "3.11.9", "torch": "2.9.1",
                                   "transformers": "4.57.3"},
                       "config": {"subset": "evaluation", "configuration_name": name,
                                  "execution_options": options},
                       "protocol": protocol, "manifest_sha256": digest(manifest),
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
                                     "requested_options": options,
                                     "effective_settings": options,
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
            candidates = []
            for depth in protocol["early_exit_calibration"]["candidate_depths"]:
                for threshold in protocol["early_exit_calibration"]["confidence_thresholds"]:
                    first = depth == 10 and threshold == 0.8
                    candidates.append({"depth": depth, "threshold": threshold,
                                       "correct": 256, "accuracy": 1.0,
                                       "agreement": 1.0, "requests_with_exit": int(first),
                                       "fallbacks": 0, "failures": 0,
                                       "eligible": first,
                                       "mean_attempt_seconds_unwarmed": 0.01})
            calibration = {"sample_count": 256, "baseline_correct": 256,
                           "baseline_accuracy": 1.0,
                           "baseline_mean_attempt_seconds_unwarmed": 0.01,
                           "calibration_timing_scope":
                           "unwarmed_wall_time_diagnostic_not_B5_profile",
                           "candidates": candidates,
                           "selected": {"exit_depth": 10, "exit_threshold": 0.8},
                           "no_qualifying_exit": False,
                           "protocol_sha256": digest(protocol),
                           "manifest_sha256": digest(manifest)}
            (root / "early-exit-calibration.json").write_text(json.dumps(calibration))
            self.assertEqual(len(load_profiles(root)), 3)
            if importlib.util.find_spec("matplotlib") is not None:
                self.assertTrue(render_report(root).exists())
                self.assertEqual(len(list(root.glob("*.png"))), 3)
                with ZipFile(root / "phase1-reproducibility.zip") as archive:
                    self.assertIn("early-exit-calibration.json", archive.namelist())
                    self.assertIn("manifest.json", archive.namelist())
                    saved = archive.read("fp32/requests.jsonl").decode()
                    self.assertNotIn('"prompt"', saved)
                    self.assertNotIn('"reference"', saved)
                    extracted = root / "extracted"
                    archive.extractall(extracted)
                self.assertEqual(len(load_profiles(extracted)), 3)
            # A blocked adapter must remain visible, without incomplete metrics.
            failed_name = "int8"
            blocked = root / failed_name
            blocked.mkdir()
            blocked_run = json.loads((root / "fp32" / "run.json").read_text())
            blocked_run.update(status="failed", attempted=0, error_type="ValueError",
                               error_message="No supported x86 dynamic INT8 engine: ['onednn']")
            blocked_run["config"] = dict(blocked_run["config"], configuration_name=failed_name,
                                         execution_options=dict(default, precision="int8"))
            (blocked / "run.json").write_text(json.dumps(blocked_run))
            failed_summary = aggregate([])
            failed_summary.update(run_status="failed", timing_complete=False)
            failed_summary["quality"]["complete"] = False
            (blocked / "profile-summary.json").write_text(json.dumps(failed_summary))
            (configurations / f"{failed_name}.json").write_text(json.dumps(blocked_run["config"]))
            suite["expected_names"] = names + [failed_name]
            suite["outcomes"].append(dict(name=failed_name, returncode=1, complete=False,
                                          status="failed", error=blocked_run["error_message"]))
            suite["status"] = "completed_with_failures"
            suite_path.write_text(json.dumps(suite))
            # This fixture has a valid historical calibration record above;
            # remove it to exercise explicit deferral without claiming gate failure.
            (root / "early-exit-calibration.json").unlink()
            # Remove the early-exit measured profile from this fixed-only fixture.
            suite["expected_names"] = ["fp32", "int4-reference", failed_name]
            suite["outcomes"] = [x for x in suite["outcomes"] if x["name"] != "early-exit"]
            suite_path.write_text(json.dumps(suite))
            (root / "early-exit-scope-change.json").write_text(json.dumps({
                "status": "not_completed_user_requested_omission", "selected": None,
                "early_exit_evaluation": "not_run"}))
            (root / "submission-snapshot.json").write_text(json.dumps({
                "created_utc": "test-fixture", "pending_options": ["tokens-50pct"],
                "standby_affected_profiles": [{"option": "int4-reference", "max_seconds": 100.0}]}))
            with self.assertRaisesRegex(ValueError, "missing or failed"):
                load_profiles(root)
            self.assertEqual(len(load_profiles(root, allow_failed=True)), 2)
            if importlib.util.find_spec("matplotlib") is not None:
                report = render_report(root, allow_failed=True).read_text()
                self.assertIn("int8 (FAILED)", report)
                self.assertIn("attempted requests: `0`", report)
                self.assertIn("['onednn']", report)
                self.assertIn("qualification remains open", report)
                self.assertNotIn("No candidate met", report)
                self.assertIn("Interim Phase 1 submission", report)
                self.assertIn("tokens-50pct (PENDING)", report)
                self.assertIn("not full Phase 1 completion", report)
                with ZipFile(root / "phase1-reproducibility.zip") as archive:
                    self.assertIn("int8/run.json", archive.namelist())
                    self.assertIn("int8/profile-summary.json", archive.namelist())
                    self.assertIn("reporting-provenance.json", archive.namelist())
                    self.assertIn("early-exit-scope-change.json", archive.namelist())
            # Preserve a complete interrupted-by-standby attempt alongside a full retry.
            selected_path = root / "int4-reference" / "run.json"
            selected_run = json.loads(selected_path.read_text())
            selected_run["run_id"] = "fresh-test-run"
            selected_path.write_text(json.dumps(selected_run))
            prior_root = root / "prior-attempts"
            prior_root.mkdir()
            suite_copy = prior_root / "suite.json"
            suite_copy.write_text(json.dumps(suite))
            prior = prior_root / "int4-reference"
            shutil.copytree(root / "int4-reference", prior)
            old_run = dict(selected_run, run_id="original-test-run")
            (prior / "run.json").write_text(json.dumps(old_run))
            old_rows = [json.loads(line) for line in (prior / "requests.jsonl").read_text().splitlines()]
            old_rows[8]["measurement"]["service_seconds"] = 100.0
            (prior / "requests.jsonl").write_text("\n".join(json.dumps(row) for row in old_rows)+"\n")
            old_summary = aggregate(old_rows)
            old_summary.update(run_status="completed", timing_complete=True)
            old_summary["quality"]["complete"] = True
            (prior / "profile-summary.json").write_text(json.dumps(old_summary))
            fresh_summary = json.loads((root / "int4-reference" / "profile-summary.json").read_text())
            comparison = {"kind": "comparison_from_recorded_profiles", "replacements": [{
                "option": "int4-reference", "original_run_id": "original-test-run",
                "selected_run_id": "fresh-test-run",
                "original_latency_seconds": old_summary["latency_seconds_all_outcomes"],
                "selected_latency_seconds": fresh_summary["latency_seconds_all_outcomes"]}]}
            deferred_path=root / "deferred-attempts" / "int4-reference"
            deferred_path.mkdir(parents=True)
            deferred_run=dict(selected_run,status="deferred",attempted=0,
                              error_message="Available memory 3488296960 bytes below required 6442450944 bytes")
            (deferred_path / "run.json").write_text(json.dumps(deferred_run))
            empty_summary=aggregate([])
            empty_summary.update(run_status="deferred",timing_complete=False)
            (deferred_path / "profile-summary.json").write_text(json.dumps(empty_summary))
            (deferred_path / "config.json").write_text(json.dumps(deferred_run["config"]))
            comparison["tainted_profiles"]=[{"option":"fp32","max_seconds":1.0}]
            comparison["deferred_attempts"]=[{"option":"int4-reference","reason":deferred_run["error_message"]}]
            comparison_path = root / "comparison-provenance.json"
            comparison_path.write_text(json.dumps(comparison))
            if importlib.util.find_spec("matplotlib") is not None:
                text = render_report(root, allow_failed=True).read_text()
                self.assertIn("Standby-contaminated attempts", text)
                self.assertIn("100.0000", text)
                self.assertIn("Incomplete clean timing",text)
                self.assertIn("fp32*",text)
                self.assertIn("3488296960",text)
                with ZipFile(root / "phase1-reproducibility.zip") as archive:
                    self.assertIn("prior-attempts/int4-reference/run.json", archive.namelist())
                    self.assertIn("comparison-provenance.json", archive.namelist())
                    self.assertIn("deferred-attempts/int4-reference/run.json", archive.namelist())
                    self.assertNotIn('"completion"', archive.read(
                        "prior-attempts/int4-reference/requests.jsonl").decode())
            comparison["replacements"][0]["selected_run_id"] = "wrong-run"
            comparison_path.write_text(json.dumps(comparison))
            with self.assertRaisesRegex(ValueError, "Retry provenance"):
                render_report(root, allow_failed=True)
            blocked_run["manifest_sha256"] = "different"
            (blocked / "run.json").write_text(json.dumps(blocked_run))
            with self.assertRaisesRegex(ValueError, "Invalid failed configuration"):
                load_profiles(root, allow_failed=True)
            suite["expected_names"] = ["fp32", "int4-reference"]
            suite["outcomes"].pop()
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
            with self.assertRaisesRegex(ValueError, "Incomplete evaluation profile"):
                load_profiles(root)

    def test_original_snapshot_allows_only_reporting_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, snapshot = root / "current", root / "original"
            source.mkdir()
            snapshot.mkdir()
            for name in ("backend.py", "reporting.py"):
                (source / name).write_text("original\n")
                (snapshot / name).write_text("original\n")
            expected = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in snapshot.glob("*.py")}
            self.assertEqual(verify_profiled_source(source, expected), expected)
            (source / "reporting.py").write_text("postprocessing change\n")
            with self.assertRaisesRegex(ValueError, "differs"):
                verify_profiled_source(source, expected)
            self.assertNotEqual(verify_profiled_source(source, expected, snapshot), expected)
            (source / "backend.py").write_text("inference change\n")
            with self.assertRaisesRegex(ValueError, "Only reporting.py"):
                verify_profiled_source(source, expected, snapshot)
            (snapshot / "backend.py").write_text("invalid snapshot\n")
            with self.assertRaisesRegex(ValueError, "snapshot does not match"):
                verify_profiled_source(source, expected, snapshot)


if __name__ == "__main__":
    unittest.main()
