"""Build Phase 1 figures and report from complete shared-profiler output."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile, ZIP_DEFLATED

from .calibration import validate_calibration_record
from .experiments import DATASET_SHA256, digest
from .profiling import distribution


def load_profiles(suite_dir, *, allow_failed=False):
    suite_dir = Path(suite_dir)
    suite = json.loads((suite_dir / "suite.json").read_text(encoding="utf-8"))
    outcomes = suite["outcomes"]
    accepted_statuses = {"completed", "completed_with_failures"} if allow_failed else {"completed"}
    if (suite.get("status") not in accepted_statuses or not outcomes
            or [item["name"] for item in outcomes] != suite.get("expected_names")
            or (not allow_failed and any(item["returncode"] != 0 or not item["complete"]
                                         for item in outcomes))):
        raise ValueError("Suite has missing or failed configurations")
    if len({item["name"] for item in outcomes}) != len(outcomes):
        raise ValueError("Suite has duplicate configuration names")
    all_complete = all(item["returncode"] == 0 and item["complete"] for item in outcomes)
    if (suite["status"] == "completed") != all_complete:
        raise ValueError("Suite status contradicts configuration outcomes")
    manifest = json.loads((suite_dir / "manifest.json").read_text(encoding="utf-8"))
    profiles = []
    reference = None
    failed_runs = []
    for item in outcomes:
        directory = suite_dir / item["name"]
        run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        summary = json.loads((directory / "profile-summary.json").read_text(encoding="utf-8"))
        if item["returncode"] != 0 or not item["complete"]:
            # Explicit opt-in exports failure evidence, never an incomplete metric.
            if (not allow_failed or item["returncode"] == 0 or item["complete"]
                    or run["status"] not in {"failed", "deferred", "interrupted",
                                             "completed_with_failures"}
                    or summary["run_status"] != run["status"]
                    or not run.get("error_message", item.get("error"))
                    or run["config"]["configuration_name"] != item["name"]
                    or run["config"]["subset"] != "evaluation"
                    or run["manifest_sha256"] != digest(manifest)
                    or manifest["protocol_sha256"] != digest(run["protocol"])
                    or manifest["dataset_sha256"] != DATASET_SHA256
                    or run["requested_ids"] != manifest["splits"]["evaluation"]
                    or len(set(run["requested_ids"])) != 256
                    or not run["environment"]["platform"].startswith("Windows")):
                raise ValueError(f"Invalid failed configuration evidence: {item['name']}")
            failed_runs.append(run)
            continue
        records = [json.loads(line) for line in
                   (directory / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
        ids = run["requested_ids"]
        if (run["status"] != "completed" or not run["profiling"] or run["stage_timings"]
                or run["backend"]["pinned_checkpoint_loaded"] is not True
                or run["backend"]["model_id"] != "HuggingFaceTB/SmolLM2-135M"
                or run["backend"]["revision"] !=
                "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
                or run["backend"]["device"] != "cpu"
                or run["backend"]["python"] != "3.11.9"
                or run["backend"]["torch"].split("+")[0] != "2.9.1"
                or run["backend"]["transformers"] != "4.57.3"
                or not run["environment"]["platform"].startswith("Windows")
                or run["config"]["subset"] != "evaluation"
                or run["config"]["configuration_name"] != item["name"]
                or len(ids) != 256 or len(set(ids)) != 256
                or run["manifest_sha256"] != digest(manifest)
                or manifest["splits"]["evaluation"] != ids
                or manifest["protocol_sha256"] != digest(run["protocol"])
                or manifest["dataset_sha256"] != DATASET_SHA256
                or summary["run_status"] != "completed" or not summary["timing_complete"]
                or not summary["quality"]["complete"] or summary["failures"] != 0
                or summary["warmup_failures"] != 0
                or summary["warmup_requests"] != 8
                or summary["requests_without_service_timing"] != 0
                or summary["repeat_output_mismatches"] != 0
                or summary["instrumentation"] != "sampled_rss"):
            raise ValueError(f"Incomplete evaluation profile: {item['name']}")
        identity = (digest(run["protocol"]), run["manifest_sha256"], tuple(ids),
                    digest(run["environment"]["source_sha256"]))
        if reference is None:
            reference = identity
        elif identity != reference:
            raise ValueError("Profiles do not use the same protocol, manifest, and requests")
        measured = [row for row in records if row["phase"] == "measurement"]
        warmups = [row for row in records if row["phase"] == "warmup"]
        expected = Counter((repetition, sample_id)
                           for repetition in range(3) for sample_id in ids)
        actual = Counter((row["repeat"], row["sample_id"]) for row in measured)
        if (actual != expected or len(warmups) != 8
                or len(measured) != summary["measured_requests"]
                or any(row["status"] != "success" for row in records)):
            raise ValueError(f"Missing or duplicate request samples: {item['name']}")
        requested = run["config"]["execution_options"]
        latencies = []
        for row in measured:
            effective = row["effective_settings"]
            if (row["requested_options"] != requested
                    or any(effective.get(key) != value for key, value in requested.items())):
                raise ValueError(f"Requested and effective settings differ: {item['name']}")
            elapsed = row["measurement"]["service_seconds"]
            if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError(f"Invalid request latency: {item['name']}")
            latencies.append(elapsed)
        scores = [row["score"] for row in measured if row["repeat"] == 0]
        if (any(type(score) is not int or score not in (0, 1) for score in scores)
                or sum(scores) != summary["quality"]["correct"]
                or not math.isclose(mean(scores), summary["quality"]["accuracy"],
                                    abs_tol=1e-12)):
            raise ValueError(f"Quality summary differs from raw samples: {item['name']}")
        calculated = distribution(latencies)
        recorded = summary["latency_seconds_all_outcomes"]
        if (recorded["count"] != calculated["count"]
                or any(not math.isclose(recorded[key], calculated[key],
                                        rel_tol=1e-9, abs_tol=1e-12)
                       for key in ("mean", "p50", "p90", "p95", "p99"))):
            raise ValueError(f"Latency summary differs from raw samples: {item['name']}")
        if item["name"] == "fp32" and requested != {
                "precision": "float32", "attention_window": None,
                "token_keep_ratio": 1.0, "exit_depth": None, "exit_threshold": None}:
            raise ValueError("FP32 baseline has nondefault options")
        profiles.append((item["name"], run, summary, measured))
    if not profiles or profiles[0][0] != "fp32":
        raise ValueError("The FP32 default baseline must be first")
    for run in failed_runs:
        identity = (digest(run["protocol"]), run["manifest_sha256"],
                    tuple(run["requested_ids"]), digest(run["environment"]["source_sha256"]))
        if identity != reference:
            raise ValueError("Failed profiles do not match the successful profile identities")
    calibration_path = suite_dir / "early-exit-calibration.json"
    if "early-exit" in suite["expected_names"]:
        if not calibration_path.exists():
            raise ValueError("Selected early-exit calibration evidence is missing")
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        protocol = profiles[0][1]["protocol"]
        validate_calibration_record(calibration, protocol)
        early = next((run for name, run, _, _ in profiles if name == "early-exit"), None)
        if early is None:
            early = json.loads((suite_dir / "early-exit" / "run.json").read_text(encoding="utf-8"))
        requested = early["config"]["execution_options"]
        if (calibration["protocol_sha256"] != digest(protocol)
                or calibration["manifest_sha256"] != profiles[0][1]["manifest_sha256"]
                or calibration["selected"] != {"exit_depth": requested["exit_depth"],
                                                "exit_threshold": requested["exit_threshold"]}):
            raise ValueError("Early-exit profile does not match calibration evidence")
    return profiles


def verify_profiled_source(source, expected_hashes, snapshot=None):
    """Allow reporting-only postprocessing edits with an exact original snapshot."""
    source = Path(source)
    current_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in source.glob("*.py")}
    if current_hashes == expected_hashes and snapshot is None:
        return current_hashes
    if snapshot is None:
        raise ValueError("Current source differs from the profiled source")
    snapshot_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in Path(snapshot).glob("*.py")}
    if snapshot_hashes != expected_hashes:
        raise ValueError("Profiled source snapshot does not match recorded hashes")
    changed = {name for name in set(current_hashes) | set(expected_hashes)
               if current_hashes.get(name) != expected_hashes.get(name)}
    if changed and changed != {"reporting.py"}:
        raise ValueError("Only reporting.py may differ from the profiled source")
    return current_hashes


def sanitized_requests(path):
    records = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    safe = []
    for row in records:
        record = {key: row[key] for key in ("phase", "repeat", "sample_id", "status")}
        if row["phase"] == "measurement":
            record.update(score=row["score"], requested_options=row["requested_options"],
                          effective_settings=row["effective_settings"],
                          measurement={"service_seconds": row["measurement"]["service_seconds"]})
        safe.append(json.dumps(record, ensure_ascii=True))
    return "\n".join(safe) + "\n"


def render_report(suite_dir, *, allow_failed=False, profiled_source=None):
    profiles = load_profiles(suite_dir, allow_failed=allow_failed)
    suite_dir = Path(suite_dir)
    suite = json.loads((suite_dir / "suite.json").read_text(encoding="utf-8"))
    failed = [item for item in suite["outcomes"]
              if item["returncode"] != 0 or not item["complete"]]
    snapshot_path = suite_dir / "submission-snapshot.json"
    snapshot = (json.loads(snapshot_path.read_text(encoding="utf-8"))
                if snapshot_path.exists() else None)
    root = Path(__file__).resolve().parents[2]
    source = root / "src/adaptive_llm_scheduler"
    expected_hashes = profiles[0][1]["environment"]["source_sha256"]
    current_hashes = verify_profiled_source(source, expected_hashes, profiled_source)
    comparison_path = suite_dir / "comparison-provenance.json"
    comparison = None
    tainted_names = set()
    if comparison_path.exists():
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        lookup = {name: (run, summary) for name, run, summary, _ in profiles}
        if comparison.get("kind") != "comparison_from_recorded_profiles":
            raise ValueError("Invalid comparison provenance")
        for replacement in comparison["replacements"]:
            name = replacement["option"]
            previous = suite_dir / "prior-attempts" / name
            old_run = json.loads((previous / "run.json").read_text(encoding="utf-8"))
            old_summary = json.loads((previous / "profile-summary.json").read_text(encoding="utf-8"))
            run, summary = lookup[name]
            if (run["run_id"] != replacement["selected_run_id"]
                    or old_run["run_id"] != replacement["original_run_id"]
                    or old_run["status"] != "completed"
                    or old_run["manifest_sha256"] != run["manifest_sha256"]
                    or old_run["environment"]["source_sha256"] != expected_hashes
                    or old_summary["quality"] != summary["quality"]
                    or old_summary["latency_seconds_all_outcomes"]["mean"] !=
                    replacement["original_latency_seconds"]["mean"]
                    or summary["latency_seconds_all_outcomes"]["mean"] !=
                    replacement["selected_latency_seconds"]["mean"]):
                raise ValueError("Retry provenance does not match recorded profiles")
        for item in comparison.get("tainted_profiles", []):
            if item["max_seconds"] != lookup[item["option"]][1]["latency_seconds_all_outcomes"]["max"]:
                raise ValueError("Timing limitation does not match recorded profile")
            tainted_names.add(item["option"])
        for item in comparison.get("deferred_attempts", []):
            directory = suite_dir / "deferred-attempts" / item["option"]
            blocked = json.loads((directory / "run.json").read_text(encoding="utf-8"))
            if (blocked["status"] != "deferred" or blocked["attempted"] != 0
                    or blocked["error_message"] != item["reason"]
                    or blocked["config"]["configuration_name"] != item["option"]
                    or blocked["environment"]["source_sha256"] != expected_hashes
                    or blocked["manifest_sha256"] != profiles[0][1]["manifest_sha256"]):
                raise ValueError("Deferred retry does not match recorded evidence")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    names = [name + ("*" if name in tainted_names else "") for name, _, _, _ in profiles]
    accuracy = [summary["quality"]["accuracy"] for _, _, summary, _ in profiles]
    means = [summary["latency_seconds_all_outcomes"]["mean"]
             for _, _, summary, _ in profiles]
    rss = [summary["max_sampled_request_rss_bytes"] for _, _, summary, _ in profiles]
    fig, axis = plt.subplots(figsize=(9, 5))
    axis.scatter(means, accuracy, color="black")
    # Keep labels readable even when several options have identical accuracy.
    ordered = sorted(zip(names, means, accuracy), key=lambda row: (-row[2], row[1]))
    for index, (name, x, y) in enumerate(ordered):
        axis.annotate(name, (x, y), xytext=(1.04, 0.95-index*0.9/max(1, len(names)-1)),
                      textcoords="axes fraction", fontsize=8, va="center",
                      annotation_clip=False,
                      arrowprops={"arrowstyle": "-", "color": "0.6", "lw": 0.6})
    axis.set(xlabel="Mean request latency (s)", ylabel="First-word exact-match accuracy",
             title="Phase 1: quality versus latency")
    fig.subplots_adjust(left=0.12, bottom=0.13, top=0.9, right=0.72)
    fig.savefig(suite_dir / "quality-latency.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(max(8, len(names)), 5))
    axis.boxplot([[row["measurement"]["service_seconds"] for row in rows]
                  for _, _, _, rows in profiles], tick_labels=names, showfliers=False)
    axis.set(ylabel="Request latency (s)", title="Phase 1: matched request latency")
    axis.tick_params(axis="x", labelrotation=35)
    fig.tight_layout()
    fig.savefig(suite_dir / "latency-distribution.png", dpi=180)
    plt.close(fig)

    if any(value is not None for value in rss):
        fig, axis = plt.subplots(figsize=(max(8, len(names)), 5))
        axis.bar([name for name, value in zip(names, rss) if value is not None],
                 [value / 2**20 for value in rss if value is not None], color="0.45")
        axis.set(ylabel="Max sampled request RSS (MiB)", title="Phase 1: memory by option")
        axis.tick_params(axis="x", labelrotation=35)
        fig.tight_layout()
        fig.savefig(suite_dir / "request-memory.png", dpi=180)
        plt.close(fig)

    baseline = accuracy[0]
    lines = ["# Phase 1 — static approximation profiles", "",
             f"Protocol SHA-256: `{digest(profiles[0][1]['protocol'])}`.  "
             f"Manifest SHA-256: `{profiles[0][1]['manifest_sha256']}`.", "",
             "Quality is exact match on the first generated word over 256 held-out requests. "
             "Each option uses identical requests and seeds, eight calibration warmups, and "
             "three timing repetitions. Model preparation is outside request latency.", "",
             "| Option | Accuracy | Drop vs FP32 | Mean (s) | p50 (s) | p90 (s) | "
             "p95 (s) | p99 (s) | Repeat-mean SD (s) | Max sampled RSS (MiB) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    if snapshot:
        lines[0] = "# Interim Phase 1 submission — incomplete empirical work"
        lines[2:2] = [
            f"Snapshot UTC: `{snapshot['created_utc']}`. "
            f"{len(profiles)} full profiles are included; "
            f"{len(snapshot['pending_options'])} requested options are still pending. "
            "INT8 is preparation-blocked, early exit remains unqualified, and A6 "
            "teammate acceptance remains pending. This is not full Phase 1 completion.", "",
            "The original FP6/INT4 timings include confirmed standby interruptions. "
            "They are retained without trimming, but their means must not be interpreted "
            "as intrinsic compute costs. Fresh full retries are pending.", ""]
    if tainted_names:
        lines[2:2] = ["**Open empirical limitation:** starred profiles contain a "
                      "corroborated standby interruption. Their recorded observations "
                      "are retained, but clean compute-latency results remain unavailable. "
                      "The fresh retry was deferred by the unchanged 6 GiB memory gate.", ""]
    for name, run, summary, rows in profiles:
        repeat_means = [mean(row["measurement"]["service_seconds"] for row in rows
                             if row["repeat"] == repetition) for repetition in range(3)]
        latency = summary["latency_seconds_all_outcomes"]
        memory = summary["max_sampled_request_rss_bytes"]
        memory_text = f"{memory / 2**20:.1f}" if memory is not None else "unavailable"
        label = name + ("*" if name in tainted_names else "")
        lines.append(f"| {label} | {summary['quality']['accuracy']:.4f} | "
                     f"{baseline - summary['quality']['accuracy']:+.4f} | "
                     f"{latency['mean']:.4f} | {latency['p50']:.4f} | "
                     f"{latency['p90']:.4f} | {latency['p95']:.4f} | "
                     f"{latency['p99']:.4f} | {stdev(repeat_means):.4f} | "
                     f"{memory_text} |")
    for item in failed:
        lines.append(f"| {item['name']} (FAILED) | unavailable | unavailable | "
                     "unavailable | unavailable | unavailable | unavailable | unavailable | "
                     "unavailable | unavailable |")
    if snapshot:
        for name in snapshot["pending_options"]:
            lines.append(f"| {name} (PENDING) | unavailable | unavailable | "
                         "unavailable | unavailable | unavailable | unavailable | unavailable | "
                         "unavailable | unavailable |")
        lines.extend(["", "## Standby-affected observations", "",
                      "| Option | Recorded max (s) | Disposition |",
                      "| --- | ---: | --- |"])
        for item in snapshot["standby_affected_profiles"]:
            lines.append(f"| {item['option']} | {item['max_seconds']:.4f} | "
                         "Retained; fresh full retry pending |")
        lines.append("")
    if failed:
        lines.extend(["", "## Failed configurations — empirical results remain open", "",
                      f"{len(profiles)} configurations have complete measurements; "
                      f"{len(failed)} failed. No failed configuration is replaced or "
                      "assigned fabricated quality or latency.", ""])
        for item in failed:
            run = json.loads((suite_dir / item["name"] / "run.json").read_text(encoding="utf-8"))
            reason = run.get("error_message") or item.get("error")
            lines.extend([f"### {item['name']}", "",
                          f"Status: `{run['status']}`; return code: `{item['returncode']}`; "
                          f"attempted requests: `{run.get('attempted', 0)}`.", "",
                          "```text", reason, "```", ""])
    if comparison:
        lines.extend(["", "## Standby-contaminated attempts and fresh retries", "",
                      "Windows power events corroborated Modern Standby during original "
                      "profiles. Successful full retries below used fresh "
                      "directories with a temporary system-sleep guard. No timing samples "
                      "were subtracted, trimmed or overwritten. Selection was based on the "
                      "recorded standby interruption, not held-out quality. The table and "
                      "plots use the successful full fresh profiles; replaced originals remain in "
                      "`prior-attempts/` with their recorded outcomes.", "",
                      "| Option | Original mean (s) | Original max (s) | Fresh mean (s) |",
                      "| --- | ---: | ---: | ---: |"])
        for replacement in comparison["replacements"]:
            old = replacement["original_latency_seconds"]
            fresh = replacement["selected_latency_seconds"]
            lines.append(f"| {replacement['option']} | {old['mean']:.4f} | "
                         f"{old['max']:.4f} | {fresh['mean']:.4f} |")
        lines.extend(["", "This is an explicitly assembled comparison of recorded profiles, "
                      "not a claim that every selected run came from one uninterrupted suite. "
                      "Each fresh profile again has eight warmups and 256 examples × three "
                      "repeats. Outputs were checked across attempts; repeated held-out examples "
                      "are not new independent quality observations. See "
                      "`comparison-provenance.json` for original/selected run IDs and power events.", ""])
        if comparison.get("deferred_attempts"):
            lines.extend(["## Incomplete clean timing — deferred retries remain open", ""])
            for item in comparison["deferred_attempts"]:
                lines.extend([f"- {item['option']}: zero attempted requests; `{item['reason']}`."])
            lines.extend(["", "The original starred profile is retained with its full recorded "
                          "statistics. Its standby-affected mean is not a valid isolated compute-cost "
                          "claim. No memory threshold was lowered, and no result was fabricated.", ""])
    lines.extend(["", "![Quality and latency](quality-latency.png)", "",
                  "![Latency distribution](latency-distribution.png)", ""])
    calibration_path = suite_dir / "early-exit-calibration.json"
    if calibration_path.exists():
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        selection = calibration["selected"]
        lines.extend(["## Early-exit calibration", "",
                      (f"Selected depth {selection['exit_depth']} and confidence threshold "
                       f"{selection['exit_threshold']} on the calibration split."
                       if selection is not None else
                       "No candidate met the prespecified calibration gates; early exit was omitted."),
                      "The full candidate record is in `early-exit-calibration.json`.", ""])
    elif (suite_dir / "early-exit-scope-change.json").exists():
        scope = json.loads((suite_dir / "early-exit-scope-change.json").read_text(encoding="utf-8"))
        if (scope.get("status") != "not_completed_user_requested_omission"
                or scope.get("selected") is not None
                or scope.get("early_exit_evaluation") != "not_run"):
            raise ValueError("Invalid early-exit deferral evidence")
        lines.extend(["## Early-exit qualification remains open", "",
                      "The user explicitly requested stopping the unfinished calibration "
                      "and evaluating only the fixed options. No depth/threshold was selected "
                      "or evaluated. No conclusion that all 16 candidates failed is claimed.", "",
                      "See `early-exit-scope-change.json` for the recorded scope decision.", ""])
    if any(value is not None for value in rss):
        lines.extend(["![Memory](request-memory.png)", ""])
    lines.extend(["## Measurement limits", "",
                  "FP6 and INT4 use FP32 arithmetic after decoder-weight rounding; "
                  "they are reference emulations, not native accelerated formats. "
                  "RSS is sampled during each request, so a brief peak may be missed. "
                  "CPU energy is unavailable without a validated joule meter. "
                  "No arrival-rate or deadline results are claimed in Phase 1.", "",
                  "Raw measurements, process-lifetime peak RSS and environment snapshots "
                  "are in each option directory. Recreate this report with "
                  "`python -m adaptive_llm_scheduler.reporting <suite-directory>`"
                  + (" with `--allow-failed-options`" if failed else "")
                  + (" and `--profiled-source <snapshot-directory>`" if profiled_source else "")
                  + ".", ""])
    if profiled_source:
        lines.extend(["The exact profiled source is preserved in `profiled-source/`. "
                      "Only the reporting module changed after measurement, to render "
                      "explicit failure evidence; all inference source hashes are unchanged.", ""])
    target = suite_dir / "phase1-report.md"
    target.write_text("\n".join(lines), encoding="utf-8")
    bundle = suite_dir / "phase1-reproducibility.zip"
    with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as archive:
        for name in ("suite.json", "manifest.json", "phase1-report.md", "quality-latency.png",
                     "latency-distribution.png"):
            archive.write(suite_dir / name, name)
        if (suite_dir / "request-memory.png").exists():
            archive.write(suite_dir / "request-memory.png", "request-memory.png")
        if calibration_path.exists():
            archive.write(calibration_path, "early-exit-calibration.json")
        for filename in ("early-exit-scope-change.json", "int8-engine-audit.json"):
            if (suite_dir / filename).exists():
                archive.write(suite_dir / filename, filename)
        if snapshot:
            archive.write(snapshot_path, "submission-snapshot.json")
        if comparison:
            archive.write(comparison_path, "comparison-provenance.json")
            archive.write(suite_dir / "prior-attempts" / "suite.json", "prior-attempts/suite.json")
            for replacement in comparison["replacements"]:
                name = replacement["option"]
                previous = suite_dir / "prior-attempts" / name
                for filename in ("run.json", "profile-summary.json"):
                    archive.write(previous / filename, f"prior-attempts/{name}/{filename}")
                archive.writestr(f"prior-attempts/{name}/requests.jsonl",
                                 sanitized_requests(previous / "requests.jsonl"))
            for item in comparison.get("deferred_attempts", []):
                name = item["option"]
                for filename in ("run.json", "profile-summary.json", "config.json"):
                    archive.write(suite_dir / "deferred-attempts" / name / filename,
                                  f"deferred-attempts/{name}/{filename}")
        for name in ("backend-selection.json", "evaluation-protocol.json",
                     "phase1-options.json"):
            archive.write(root / "configs" / name, "configs/" + name)
        for name in ("backend-cpu-windows.lock.txt", "report.txt"):
            archive.write(root / "requirements" / name, "requirements/" + name)
        archive.write(root / "pyproject.toml", "pyproject.toml")
        archive.write(root / "docs/phase1-b.md", "docs/phase1-b.md")
        for path in sorted(source.glob("*.py")):
            archive.write(path, f"src/adaptive_llm_scheduler/{path.name}")
        if profiled_source:
            for path in sorted(Path(profiled_source).glob("*.py")):
                archive.write(path, f"profiled-source/{path.name}")
        archive.writestr("reporting-provenance.json", json.dumps({
            "profiled_source_sha256": expected_hashes,
            "report_source_sha256": current_hashes,
            "allow_failed_options": allow_failed,
            "reproduce": "python -m adaptive_llm_scheduler.reporting ."
                         + (" --allow-failed-options" if failed else "")
                         + (" --profiled-source profiled-source" if profiled_source else ""),
        }, indent=2) + "\n")
        for name, _, _, _ in profiles:
            directory = suite_dir / name
            for filename in ("run.json", "profile-summary.json"):
                archive.write(directory / filename, f"{name}/{filename}")
            archive.writestr(f"{name}/requests.jsonl", sanitized_requests(directory / "requests.jsonl"))
            archive.write(suite_dir / "configurations" / f"{name}.json",
                          f"configurations/{name}.json")
        for item in failed:
            name = item["name"]
            for filename in ("run.json", "profile-summary.json"):
                archive.write(suite_dir / name / filename, f"{name}/{filename}")
            archive.write(suite_dir / "configurations" / f"{name}.json",
                          f"configurations/{name}.json")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite_directory")
    parser.add_argument("--allow-failed-options", action="store_true",
                        help="Publish explicit failed-option evidence; never substitute metrics")
    parser.add_argument("--profiled-source",
                        help="Verified original source snapshot for reporting-only changes")
    args = parser.parse_args()
    print(render_report(args.suite_directory, allow_failed=args.allow_failed_options,
                        profiled_source=args.profiled_source))


if __name__ == "__main__":
    main()
