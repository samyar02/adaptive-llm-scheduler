"""Curate baseline aggregates without committing raw experiment records."""

import argparse
import json
from pathlib import Path

from .backend import MODEL_ID, MODEL_REVISION, ExecutionOptions
from .experiments import DATASET_SHA256, PROTOCOL_SHA256, digest, write_json
from .profiling import distribution


def histogram(values, bins=10):
    if not values:
        return []
    low, high = min(values), max(values)
    if low == high:
        return [{"lower_seconds": low, "upper_seconds": high, "count": len(values)}]
    width = (high - low) / bins
    counts = [0] * bins
    for value in values:
        counts[min(int((value-low)/width), bins-1)] += 1
    return [{"lower_seconds": low+i*width, "upper_seconds": low+(i+1)*width,
             "count": count} for i, count in enumerate(counts)]


def curate(directory):
    directory = Path(directory)
    evidence = {"task": "A6", "baseline_status": "missing", "baseline_validated": False,
                "handoff_accepted": False, "teammate_review": "pending",
                "run_directory": directory.as_posix(), "metrics": None,
                "scope": "FP32 default, calibration only; no approximation or held-out result",
                "raw_artifacts_committed": False}
    if not (directory/"run.json").exists():
        evidence["blockers"] = ["Baseline run has not been recorded"]
        return evidence
    run = json.loads((directory/"run.json").read_text(encoding="utf-8"))
    evidence.update(run_id=run["run_id"], baseline_status=run["status"],
                    attempted=run["attempted"])
    if run["status"] != "completed":
        evidence["blockers"] = [run.get("error_message", "Baseline run is not complete"),
                                "Teammate review remains pending"]
        return evidence
    summary = json.loads((directory/"profile-summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
    backend = run["backend"]
    ids = manifest.get("splits", {}).get("calibration", [])
    required_backend = {"model_id": MODEL_ID, "revision": MODEL_REVISION,
                        "device": "cpu", "dtype": "float32", "attention": "eager",
                        "pinned_checkpoint_loaded": True, "decoder_layers": 30}
    checks = [
        (all(backend.get(k) == v for k, v in required_backend.items()), "Unverified/different baseline backend"),
        (digest(run["protocol"]) == PROTOCOL_SHA256, "Protocol differs from A2"),
        (manifest.get("dataset_sha256") == DATASET_SHA256, "Dataset digest differs from A2"),
        (digest(manifest) == run["manifest_sha256"], "Manifest snapshot does not match run"),
        (len(ids) == 256 and len(set(ids)) == 256 and run.get("requested_ids") == ids,
         "Requested IDs do not match the 256 unique calibration examples"),
        (manifest.get("protocol_sha256") == PROTOCOL_SHA256 and
         manifest.get("tokenizer", {}).get("revision") == MODEL_REVISION,
         "Manifest protocol/tokenizer differs from baseline"),
        (run["config"]["subset"] == "calibration", "Expected calibration baseline, not held-out or smoke"),
        (ExecutionOptions(**run["config"]["execution_options"]) == ExecutionOptions(), "Baseline approximation enabled"),
        (run.get("profiling") is True and not run.get("stage_timings"), "Expected service profile without diagnostic hooks"),
        (run["attempted"] == 776 and run["failures"] == 0, "Expected 8 warmups and 768 measured requests without failures"),
        (summary.get("run_status") == "completed" and summary.get("timing_complete") is True, "Incomplete profile"),
        (summary["quality"].get("complete") is True and summary["quality"]["unique_requests"] == 256, "Incomplete unique quality coverage"),
        (summary["measured_requests"] == 768 and summary["warmup_requests"] == 8, "Wrong profile sample counts"),
        (summary["failures"] == 0 and summary["repeat_output_mismatches"] == 0, "Failures or unstable repeated outputs"),
        (summary["instrumentation"] == "sampled_rss", "Wrong instrumentation mode"),
        (set(summary["per_repeat"]) == {"0", "1", "2"} and all(
            r["count"] == 256 for r in summary["per_repeat"].values()), "Incomplete repeats"),
    ]
    blockers = [message for valid, message in checks if not valid]
    if blockers:
        evidence.update(baseline_status="invalid", blockers=blockers)
        return evidence
    latency = dict(summary["latency_seconds_all_outcomes"])
    samples = latency.pop("ecdf_samples")
    if len(samples) != 768 or latency["count"] != 768:
        raise ValueError("Raw distribution count does not match baseline")
    calculated = distribution(samples)
    if any(latency[k] != calculated[k] for k in latency):
        raise ValueError("Latency statistics do not match recorded samples")
    quality = summary["quality"]
    if not 0 <= quality["correct"] <= 256 or quality["accuracy"] != quality["correct"]/256:
        raise ValueError("Quality numerator/denominator mismatch")
    evidence.update(baseline_validated=True, baseline_status="validated", blockers=["Teammate review remains pending"],
                    model=required_backend, manifest_sha256=run["manifest_sha256"],
                    source_git_commit=run["environment"]["git_commit"],
                    source_sha256=run["environment"]["source_sha256"],
                    environment={k: run["environment"].get(k) for k in
                                 ["python", "platform", "machine", "cpu", "logical_cpus", "packages"]},
                    metrics={"quality": summary["quality"], "latency_seconds": latency,
                             "latency_histogram": histogram(samples),
                             "per_repeat": {k: {a: b for a, b in v.items() if a != "ecdf_samples"}
                                            for k, v in summary["per_repeat"].items()},
                             "max_sampled_request_rss_bytes": summary["max_sampled_request_rss_bytes"],
                             "energy_joules": summary["energy_joules"],
                             "energy_unavailable_reason": summary["energy_unavailable_reason"]})
    return evidence


def report(evidence):
    lines = ["# A6 default-baseline validation report", "",
             f"Baseline status: **{evidence['baseline_status']}**.", "",
             "Teammate review: **pending**. A6 is not accepted and B work remains reserved.", "",
             "Scope: pinned CPU FP32 default on the 256-example calibration subset; eight warmups and three timing repeats. No held-out evaluation, approximation comparison or Phase 2 result.", "",
             "## Blockers", ""]
    lines += ["- " + reason for reason in evidence["blockers"]]
    lines += ["", "## Measured results", ""]
    if evidence["metrics"] is None:
        lines += ["No completed baseline metrics are available. Quality, latency percentiles, latency distribution and memory results are not populated from incomplete or deferred runs."]
    else:
        metrics = evidence["metrics"]
        lines += ["Aggregates only; raw prompts, generated text and request timings remain ignored.", "", "```json",
                  json.dumps(metrics, indent=2), "```"]
    lines += ["", "See [handoff instructions](handoff-phase1.md) for environment, reproduction commands, capability limitations and review checklist."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="results/a6-baseline")
    parser.add_argument("--evidence", default="docs/evidence/a6-validation.json")
    parser.add_argument("--report", default="docs/baseline-report.md")
    args = parser.parse_args()
    evidence = curate(args.run_dir)
    write_json(args.evidence, evidence)
    Path(args.report).write_text(report(evidence), encoding="utf-8")
    print(json.dumps({k: evidence[k] for k in ["baseline_status", "baseline_validated", "teammate_review"]}))


if __name__ == "__main__": main()
