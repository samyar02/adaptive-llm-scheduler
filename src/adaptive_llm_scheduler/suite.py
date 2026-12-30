"""Run all fixed Phase 1 options through the shared A5 CPU profiler."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

from .backend import ExecutionOptions
from .experiments import digest, load_config, write_json


def run_suite(config_path, *, allow_evaluation=False, calibration_path=None):
    config, protocol, _, _ = load_config(config_path)
    if config["subset"] == "evaluation" and not allow_evaluation:
        raise ValueError("Held-out evaluation requires explicit --allow-evaluation")
    calibration = None
    if calibration_path is not None:
        calibration = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
        manifest = json.loads(Path(config["manifest_path"]).read_text(encoding="utf-8"))
        if (calibration.get("protocol_sha256") != digest(protocol)
                or calibration.get("manifest_sha256") != digest(manifest)
                or calibration.get("sample_count") != protocol["selection"]["calibration_size"]
                or calibration.get("calibration_ids") != manifest["splits"]["calibration"]):
            raise ValueError("Early-exit calibration does not match this protocol and manifest")
    variants = json.loads((Path(__file__).resolve().parents[2] /
                           "configs/phase1-options.json").read_text(encoding="utf-8"))
    if calibration is not None and calibration["selected"] is not None:
        variants.append({"name": "early-exit", **calibration["selected"]})
    names = [variant["name"] for variant in variants]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate phase-one option names")
    base = Path(config["output_dir"])
    base.mkdir(parents=True, exist_ok=False)
    configurations = base / "configurations"
    configurations.mkdir()
    outcomes = []
    write_json(base / "suite.json", {"status": "running", "expected_names": names,
                                     "outcomes": outcomes})
    for variant in variants:
        name = variant["name"]
        options = ExecutionOptions(**{key: value for key, value in variant.items()
                                      if key != "name"})
        options.validate()
        selected = dict(config, configuration_name=name,
                        output_dir=str(base / name), execution_options=asdict(options))
        path = configurations / f"{name}.json"
        write_json(path, selected)
        command = [sys.executable, "-m", "adaptive_llm_scheduler.experiments", "profile",
                   "--config", str(path)]
        if allow_evaluation:
            command.append("--allow-evaluation")
        child = subprocess.run(command, capture_output=True, text=True)
        run_path = base / name / "run.json"
        summary_path = base / name / "profile-summary.json"
        status = None
        if run_path.exists() and summary_path.exists():
            run = json.loads(run_path.read_text(encoding="utf-8"))
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            status = run["status"]
            complete = (status == "completed" and summary["run_status"] == "completed"
                        and run["backend"]["pinned_checkpoint_loaded"] is True
                        and run["environment"]["platform"].startswith("Windows")
                        and summary["quality"]["complete"] and summary["timing_complete"]
                        and summary["failures"] == 0 and summary["warmup_failures"] == 0
                        and summary["requests_without_service_timing"] == 0
                        and summary["repeat_output_mismatches"] == 0
                        and summary["instrumentation"] == "sampled_rss")
        else:
            complete = False
        outcomes.append({"name": name, "returncode": child.returncode,
                         "complete": complete, "status": status,
                         "error": child.stderr[-2000:] if child.returncode else None})
        write_json(base / "suite.json", {"status": "running", "expected_names": names,
                                         "outcomes": outcomes})
    status = "completed" if all(item["returncode"] == 0 and item["complete"]
                                for item in outcomes) else "completed_with_failures"
    write_json(base / "suite.json", {"status": status, "expected_names": names,
                                     "outcomes": outcomes})
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--allow-evaluation", action="store_true")
    parser.add_argument("--calibration")
    args = parser.parse_args()
    outcomes = run_suite(args.config, allow_evaluation=args.allow_evaluation,
                         calibration_path=args.calibration)
    completed = sum(item["returncode"] == 0 and item["complete"] for item in outcomes)
    print(json.dumps({"completed": completed, "total": len(outcomes)}))
    if completed != len(outcomes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
