"""Build the Phase 1 report from complete, matched evaluation profiles."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean, stdev

from .profiling import percentile


def load_profiles(suite_dir):
    suite_dir = Path(suite_dir)
    suite = json.loads((suite_dir / "suite.json").read_text(encoding="utf-8"))
    outcomes = suite["outcomes"]
    if (suite.get("status") != "completed" or not outcomes
            or [item["name"] for item in outcomes] != suite.get("expected_names")
            or any(item["returncode"] != 0 for item in outcomes)):
        raise ValueError("Suite has missing or failed configurations")
    if len({item["name"] for item in outcomes}) != len(outcomes):
        raise ValueError("Suite has duplicate configuration names")
    profiles = []
    reference = None
    for item in outcomes:
        directory = suite_dir / item["name"]
        profile = json.loads((directory / "profile.json").read_text(encoding="utf-8"))
        records = [json.loads(line) for line in
                   (directory / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
        if (profile["status"] != "completed" or profile["failures"] != 0
                or profile["config"]["subset"] != "evaluation"
                or profile["config"]["configuration_name"] != item["name"]
                or len(profile["requested_ids"]) != 256
                or len(set(profile["requested_ids"])) != 256
                or profile["timing_repetitions"] != 3):
            raise ValueError(f"Incomplete evaluation profile: {item['name']}")
        identity = (profile["protocol_sha256"], profile["manifest_sha256"],
                    tuple(profile["requested_ids"]), profile["timing_repetitions"])
        if reference is None:
            reference = identity
        elif identity != reference:
            raise ValueError("Profiles do not use the same protocol, manifest, and requests")
        expected = Counter((repetition, sample_id)
                           for repetition in range(3)
                           for sample_id in profile["requested_ids"])
        actual = Counter((row["repetition"], row["sample_id"]) for row in records)
        if (actual != expected or any(row["status"] != "success" for row in records)
                or any(("score" in row) != (row["repetition"] == 0) for row in records)
                or profile["successful_timing_samples"] != len(records)
                or profile["quality_denominator"] != 256):
            raise ValueError(f"Missing or duplicate request samples: {item['name']}")
        scores = [row["score"] for row in records if row["repetition"] == 0]
        latencies = [row["latency_seconds"] for row in records]
        if (any(type(score) is not int or score not in (0, 1) for score in scores)
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       or value < 0 for value in latencies)
                or profile["quality_correct"] != sum(scores)
                or not math.isclose(profile["quality_accuracy"], mean(scores), abs_tol=1e-12)
                or any(not math.isclose(profile["latency_seconds"][key], expected_value,
                                        rel_tol=1e-9, abs_tol=1e-12)
                       for key, expected_value in {
                           "mean": mean(latencies), "p50": percentile(latencies, 0.5),
                           "p90": percentile(latencies, 0.9),
                           "p95": percentile(latencies, 0.95),
                           "p99": percentile(latencies, 0.99),
                       }.items())):
            raise ValueError(f"Profile summary differs from raw samples: {item['name']}")
        if item["name"] == "fp32" and profile["requested_options"] != {
                "precision": "float32", "attention_window": None,
                "token_keep_ratio": 1.0, "exit_depth": None, "exit_threshold": None}:
            raise ValueError("FP32 default baseline has nondefault options")
        profiles.append((item["name"], profile, records))
    if profiles[0][0] != "fp32":
        raise ValueError("The FP32 default baseline must be first")
    return profiles


def render_report(suite_dir):
    profiles = load_profiles(suite_dir)
    suite_dir = Path(suite_dir)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    names = [name for name, _, _ in profiles]
    accuracy = [profile["quality_accuracy"] for _, profile, _ in profiles]
    means = [profile["latency_seconds"]["mean"] for _, profile, _ in profiles]
    rss = [profile["peak_rss_bytes"] / 2**20 for _, profile, _ in profiles]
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
    axis.boxplot([[row["latency_seconds"] for row in rows]
                  for _, _, rows in profiles], tick_labels=names, showfliers=False)
    axis.set(ylabel="Request latency (s)", title="Phase 1: matched request latency")
    axis.tick_params(axis="x", labelrotation=35)
    fig.tight_layout()
    fig.savefig(suite_dir / "latency-distribution.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(max(8, len(names)), 5))
    axis.bar(names, rss, color="0.45")
    axis.set(ylabel="Peak process RSS (MiB)", title="Phase 1: peak memory by option")
    axis.tick_params(axis="x", labelrotation=35)
    fig.tight_layout()
    fig.savefig(suite_dir / "peak-memory.png", dpi=180)
    plt.close(fig)

    baseline = accuracy[0]
    lines = ["# Phase 1 — static approximation profiles", "",
             f"Protocol SHA-256: `{profiles[0][1]['protocol_sha256']}`.  "
             f"Manifest SHA-256: `{profiles[0][1]['manifest_sha256']}`.",
             "", "Quality is exact match on the first generated word over 256 held-out requests. "
             "Each configuration uses the same requests, seeds, eight calibration warmups, "
             "and three timing repetitions. Model preparation is excluded from request latency.",
             "", "| Option | Accuracy | Drop vs FP32 | Mean (s) | p50 (s) | p90 (s) | p95 (s) | p99 (s) | "
             "Repeat-mean SD (s) | Peak RSS (MiB) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, profile, records in profiles:
        repeat_means = [mean(row["latency_seconds"] for row in records
                             if row["repetition"] == repetition) for repetition in range(3)]
        latency = profile["latency_seconds"]
        lines.append(f"| {name} | {profile['quality_accuracy']:.4f} | "
                     f"{baseline - profile['quality_accuracy']:+.4f} | "
                     f"{latency['mean']:.4f} | {latency['p50']:.4f} | "
                     f"{latency['p90']:.4f} | {latency['p95']:.4f} | "
                     f"{latency['p99']:.4f} | {stdev(repeat_means):.4f} | "
                     f"{profile['peak_rss_bytes'] / 2**20:.1f} |")
    lines.extend(["", "![Quality and latency](quality-latency.png)", "",
                  "![Latency distribution](latency-distribution.png)", "",
                  "![Peak memory](peak-memory.png)", "",
                  "## Measurement limits", "",
                  "FP6 and INT4 are FP32 arithmetic with rounded decoder weights; "
                  "they are reference emulations, not native accelerated formats. "
                  "Peak RSS is a process-wide high-water mark and includes preparation. "
                  "CPU energy is unavailable without a validated joule meter. "
                  "No arrival-rate or deadline results are claimed in Phase 1.", "",
                  "Raw request measurements and complete environment snapshots are in each "
                  "configuration directory. Recreate this report with "
                  "`python -m adaptive_llm_scheduler.reporting <suite-directory>`.", ""])
    target = suite_dir / "phase1-report.md"
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite_directory")
    args = parser.parse_args()
    print(render_report(args.suite_directory))


if __name__ == "__main__":
    main()
