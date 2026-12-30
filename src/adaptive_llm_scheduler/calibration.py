"""Choose an early-exit setting using calibration examples only."""

from collections import Counter
import math
from statistics import mean
from time import perf_counter_ns

from .backend import ExecutionOptions, InferenceRequest
from .evaluation import exact_match, predicted_word


def calibrate_early_exit(examples, backend, protocol):
    if not examples:
        raise ValueError("Calibration examples are required")
    generation = protocol["generation"]
    quality = protocol["quality"]
    settings = protocol["early_exit_calibration"]
    requests = [InferenceRequest(example.prompt, generation["max_new_tokens"],
                                 generation["seed"]) for example in examples]
    baseline = []
    baseline_seconds = []
    for request in requests:
        start = perf_counter_ns()
        baseline.append(backend.generate(request))
        baseline_seconds.append((perf_counter_ns() - start) / 1e9)
    baseline_score = sum(exact_match(result.completion, example.reference)
                         for result, example in zip(baseline, examples))
    baseline_words = [predicted_word(result.completion) for result in baseline]
    candidates = []
    chosen = None
    for depth in sorted(settings["candidate_depths"]):
        for threshold in sorted(settings["confidence_thresholds"]):
            options = ExecutionOptions(exit_depth=depth, exit_threshold=threshold)
            correct = agreement = exits = fallbacks = failures = 0
            failure_types = Counter()
            elapsed_seconds = []
            for request, example, baseline_word in zip(requests, examples, baseline_words):
                start = perf_counter_ns()
                try:
                    result = backend.generate(request, options)
                    if (result.effective_settings.get("exit_depth") != depth
                            or result.effective_settings.get("exit_threshold") != threshold):
                        raise RuntimeError("Early-exit settings were not applied")
                except Exception as error:
                    failures += 1
                    failure_types[type(error).__name__] += 1
                    continue
                finally:
                    elapsed_seconds.append((perf_counter_ns() - start) / 1e9)
                correct += exact_match(result.completion, example.reference)
                agreement += predicted_word(result.completion) == baseline_word
                metrics = result.effective_settings["early_exit_metrics"]
                exits += metrics["early_steps"] > 0
                fallbacks += metrics["fallbacks"]
            count = len(examples)
            record = {"depth": depth, "threshold": threshold, "correct": correct,
                      "accuracy": correct / count, "agreement": agreement / count,
                      "requests_with_exit": exits, "fallbacks": fallbacks,
                      "failures": failures, "failure_types": dict(failure_types),
                      "mean_attempt_seconds_unwarmed": mean(elapsed_seconds)}
            record["eligible"] = (
                failures == 0
                and
                (baseline_score - correct) / count <= quality["max_absolute_accuracy_drop"]
                and record["agreement"] >= quality["minimum_baseline_word_agreement"]
                and exits >= settings["minimum_calibration_requests_with_actual_exit"]
            )
            candidates.append(record)
            if chosen is None and record["eligible"]:
                chosen = {"exit_depth": depth, "exit_threshold": threshold}
    return {"sample_count": len(examples), "baseline_correct": baseline_score,
            "baseline_accuracy": baseline_score / len(examples),
            "baseline_mean_attempt_seconds_unwarmed": mean(baseline_seconds),
            "calibration_timing_scope": "unwarmed_wall_time_diagnostic_not_B5_profile",
            "candidates": candidates, "selected": chosen,
            "no_qualifying_exit": chosen is None}


def validate_calibration_record(record, protocol):
    """Reject a selected exit unless the stored calibration proves every gate."""
    count = protocol["selection"]["calibration_size"]
    quality = protocol["quality"]
    settings = protocol["early_exit_calibration"]
    pairs = [(depth, threshold)
             for depth in sorted(settings["candidate_depths"])
             for threshold in sorted(settings["confidence_thresholds"])]
    baseline = record.get("baseline_correct")
    baseline_accuracy = record.get("baseline_accuracy")
    baseline_seconds = record.get("baseline_mean_attempt_seconds_unwarmed")
    candidates = record.get("candidates")
    if (type(record.get("sample_count")) is not int or record["sample_count"] != count
            or type(baseline) is not int
            or not 0 <= baseline <= count
            or type(baseline_accuracy) not in (int, float)
            or not math.isfinite(baseline_accuracy)
            or not math.isclose(baseline_accuracy, baseline / count, abs_tol=1e-12)
            or type(baseline_seconds) not in (int, float)
            or not math.isfinite(baseline_seconds) or baseline_seconds < 0
            or record.get("calibration_timing_scope") !=
            "unwarmed_wall_time_diagnostic_not_B5_profile"
            or not isinstance(candidates, list) or len(candidates) != len(pairs)):
        raise ValueError("Incomplete early-exit calibration")
    first_eligible = None
    for candidate, (depth, threshold) in zip(candidates, pairs):
        if not isinstance(candidate, dict):
            raise ValueError("Malformed early-exit candidate")
        correct = candidate.get("correct")
        failures = candidate.get("failures")
        agreement = candidate.get("agreement")
        exits = candidate.get("requests_with_exit")
        accuracy = candidate.get("accuracy")
        fallbacks = candidate.get("fallbacks")
        seconds = candidate.get("mean_attempt_seconds_unwarmed")
        if (candidate.get("depth") != depth or candidate.get("threshold") != threshold
                or any(type(value) is not int or not 0 <= value <= count
                       for value in (correct, failures, exits))
                or type(agreement) not in (int, float) or not math.isfinite(agreement)
                or not 0 <= agreement <= 1 or exits > count - failures
                or type(accuracy) not in (int, float) or not math.isfinite(accuracy)
                or not math.isclose(accuracy, correct / count, abs_tol=1e-12)
                or type(fallbacks) is not int or fallbacks < 0
                or type(seconds) not in (int, float) or not math.isfinite(seconds)
                or seconds < 0):
            raise ValueError("Malformed early-exit candidate")
        eligible = (failures == 0
                    and (baseline - correct) / count <= quality["max_absolute_accuracy_drop"]
                    and agreement >= quality["minimum_baseline_word_agreement"]
                    and exits >= settings["minimum_calibration_requests_with_actual_exit"])
        if candidate.get("eligible") is not eligible:
            raise ValueError("Early-exit candidate eligibility differs from quality gates")
        if eligible and first_eligible is None:
            first_eligible = {"exit_depth": depth, "exit_threshold": threshold}
    if (record.get("selected") != first_eligible
            or record.get("no_qualifying_exit") is not (first_eligible is None)):
        raise ValueError("Selected early exit is not the first qualifying candidate")
