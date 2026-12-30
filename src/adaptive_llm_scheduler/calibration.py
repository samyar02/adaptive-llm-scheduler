"""Choose an early-exit setting using calibration examples only."""

from collections import Counter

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
    baseline = [backend.generate(request) for request in requests]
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
            for request, example, baseline_word in zip(requests, examples, baseline_words):
                try:
                    result = backend.generate(request, options)
                    if (result.effective_settings.get("exit_depth") != depth
                            or result.effective_settings.get("exit_threshold") != threshold):
                        raise RuntimeError("Early-exit settings were not applied")
                except Exception as error:
                    failures += 1
                    failure_types[type(error).__name__] += 1
                    continue
                correct += exact_match(result.completion, example.reference)
                agreement += predicted_word(result.completion) == baseline_word
                metrics = result.effective_settings["early_exit_metrics"]
                exits += metrics["early_steps"] > 0
                fallbacks += metrics["fallbacks"]
            count = len(examples)
            record = {"depth": depth, "threshold": threshold, "correct": correct,
                      "accuracy": correct / count, "agreement": agreement / count,
                      "requests_with_exit": exits, "fallbacks": fallbacks,
                      "failures": failures, "failure_types": dict(failure_types)}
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
            "candidates": candidates, "selected": chosen,
            "no_qualifying_exit": chosen is None}
