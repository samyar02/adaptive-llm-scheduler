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


def load_profiles(suite_dir):
    suite_dir = Path(suite_dir)
    suite = json.loads((suite_dir / "suite.json").read_text(encoding="utf-8"))
    outcomes = suite["outcomes"]
    if (suite.get("status") != "completed" or not outcomes
            or [item["name"] for item in outcomes] != suite.get("expected_names")
            or any(item["returncode"] != 0 or not item["complete"] for item in outcomes)):
        raise ValueError("Suite has missing or failed configurations")
    if len({item["name"] for item in outcomes}) != len(outcomes):
        raise ValueError("Suite has duplicate configuration names")
    manifest = json.loads((suite_dir / "manifest.json").read_text(encoding="utf-8"))
    profiles = []
    reference = None
    for item in outcomes:
        directory = suite_dir / item["name"]
        run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        summary = json.loads((directory / "profile-summary.json").read_text(encoding="utf-8"))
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
    if profiles[0][0] != "fp32":
        raise ValueError("The FP32 default baseline must be first")
    calibration_path = suite_dir / "early-exit-calibration.json"
    if "early-exit" in suite["expected_names"]:
        if not calibration_path.exists():
            raise ValueError("Selected early-exit calibration evidence is missing")
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        protocol = profiles[0][1]["protocol"]
        validate_calibration_record(calibration, protocol)
        early = next(run for name, run, _, _ in profiles if name == "early-exit")
        requested = early["config"]["execution_options"]
        if (calibration["protocol_sha256"] != digest(protocol)
                or calibration["manifest_sha256"] != profiles[0][1]["manifest_sha256"]
                or calibration["selected"] != {"exit_depth": requested["exit_depth"],
                                                "exit_threshold": requested["exit_threshold"]}):
            raise ValueError("Early-exit profile does not match calibration evidence")
    return profiles


def render_report(suite_dir):
    profiles = load_profiles(suite_dir)
    suite_dir = Path(suite_dir)
    root = Path(__file__).resolve().parents[2]
    source = root / "src/adaptive_llm_scheduler"
    current_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in source.glob("*.py")}
    if current_hashes != profiles[0][1]["environment"]["source_sha256"]:
        raise ValueError("Current source differs from the profiled source")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    names = [name for name, _, _, _ in profiles]
    accuracy = [summary["quality"]["accuracy"] for _, _, summary, _ in profiles]
    means = [summary["latency_seconds_all_outcomes"]["mean"]
             for _, _, summary, _ in profiles]
    rss = [summary["max_sampled_request_rss_bytes"] for _, _, summary, _ in profiles]
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.scatter(means, accuracy, color="black")
    for name, x, y in zip(names, means, accuracy):
        axis.annotate(name, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
    axis.set(xlabel="Mean request latency (s)", ylabel="First-word exact-match accuracy",
             title="Phase 1: quality versus latency")
    fig.tight_layout()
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
    for name, run, summary, rows in profiles:
        repeat_means = [mean(row["measurement"]["service_seconds"] for row in rows
                             if row["repeat"] == repetition) for repetition in range(3)]
        latency = summary["latency_seconds_all_outcomes"]
        memory = summary["max_sampled_request_rss_bytes"]
        memory_text = f"{memory / 2**20:.1f}" if memory is not None else "unavailable"
        lines.append(f"| {name} | {summary['quality']['accuracy']:.4f} | "
                     f"{baseline - summary['quality']['accuracy']:+.4f} | "
                     f"{latency['mean']:.4f} | {latency['p50']:.4f} | "
                     f"{latency['p90']:.4f} | {latency['p95']:.4f} | "
                     f"{latency['p99']:.4f} | {stdev(repeat_means):.4f} | "
                     f"{memory_text} |")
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
                  "`python -m adaptive_llm_scheduler.reporting <suite-directory>`.", ""])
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
        for name in ("backend-selection.json", "evaluation-protocol.json",
                     "phase1-options.json"):
            archive.write(root / "configs" / name, "configs/" + name)
        for name in ("backend-cpu-windows.lock.txt", "report.txt"):
            archive.write(root / "requirements" / name, "requirements/" + name)
        archive.write(root / "pyproject.toml", "pyproject.toml")
        archive.write(root / "docs/phase1-b.md", "docs/phase1-b.md")
        for path in sorted(source.glob("*.py")):
            archive.write(path, f"src/adaptive_llm_scheduler/{path.name}")
        for name, _, _, _ in profiles:
            directory = suite_dir / name
            for filename in ("run.json", "profile-summary.json"):
                archive.write(directory / filename, f"{name}/{filename}")
            records = [json.loads(line) for line in
                       (directory / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
            safe = []
            for row in records:
                record = {key: row[key] for key in ("phase", "repeat", "sample_id", "status")}
                if row["phase"] == "measurement":
                    record.update(score=row["score"],
                                  requested_options=row["requested_options"],
                                  effective_settings=row["effective_settings"],
                                  measurement={"service_seconds":
                                               row["measurement"]["service_seconds"]})
                safe.append(json.dumps(record, ensure_ascii=True))
            archive.writestr(f"{name}/requests.jsonl", "\n".join(safe) + "\n")
            archive.write(suite_dir / "configurations" / f"{name}.json",
                          f"configurations/{name}.json")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite_directory")
    args = parser.parse_args()
    print(render_report(args.suite_directory))


if __name__ == "__main__":
    main()
