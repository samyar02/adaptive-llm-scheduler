# A6 default-baseline validation report

Baseline status: **validated**.

Teammate review: **pending**. A6 is not accepted and B work remains reserved.

Scope: pinned CPU FP32 default on the 256-example calibration subset; eight warmups and three timing repeats. No held-out evaluation, approximation comparison or Phase 2 result.

## Blockers

- Teammate review remains pending

## Measured results

Aggregates only; raw prompts, generated text and request timings remain ignored.

```json
{
  "quality": {
    "unique_requests": 256,
    "correct": 6,
    "accuracy": 0.0234375,
    "wilson95": [
      0.010784867555857603,
      0.0501809956000511
    ],
    "complete": true
  },
  "latency_seconds": {
    "count": 768,
    "mean": 0.6964425626302083,
    "stddev": 0.16074266714698549,
    "min": 0.5401313,
    "max": 2.471872,
    "p50": 0.67458565,
    "p90": 0.8511250700000003,
    "p95": 0.9043583350000001,
    "p99": 1.1389573400000017
  },
  "latency_histogram": [
    {
      "lower_seconds": 0.5401313,
      "upper_seconds": 0.73330537,
      "count": 509
    },
    {
      "lower_seconds": 0.73330537,
      "upper_seconds": 0.9264794399999999,
      "count": 228
    },
    {
      "lower_seconds": 0.9264794399999999,
      "upper_seconds": 1.11965351,
      "count": 22
    },
    {
      "lower_seconds": 1.11965351,
      "upper_seconds": 1.31282758,
      "count": 4
    },
    {
      "lower_seconds": 1.31282758,
      "upper_seconds": 1.50600165,
      "count": 0
    },
    {
      "lower_seconds": 1.50600165,
      "upper_seconds": 1.69917572,
      "count": 2
    },
    {
      "lower_seconds": 1.69917572,
      "upper_seconds": 1.89234979,
      "count": 0
    },
    {
      "lower_seconds": 1.89234979,
      "upper_seconds": 2.08552386,
      "count": 1
    },
    {
      "lower_seconds": 2.08552386,
      "upper_seconds": 2.27869793,
      "count": 0
    },
    {
      "lower_seconds": 2.27869793,
      "upper_seconds": 2.471872,
      "count": 2
    }
  ],
  "per_repeat": {
    "0": {
      "count": 256,
      "mean": 0.591116125390625,
      "stddev": 0.03598145897799037,
      "min": 0.5406577,
      "max": 0.755701,
      "p50": 0.58259895,
      "p90": 0.6388228499999999,
      "p95": 0.658352375,
      "p99": 0.7148535949999998
    },
    "1": {
      "count": 256,
      "mean": 0.714087504296875,
      "stddev": 0.12860410726379187,
      "min": 0.5401313,
      "max": 1.1904168,
      "p50": 0.6963953,
      "p90": 0.89037755,
      "p95": 0.9292266,
      "p99": 1.0887545599999995
    },
    "2": {
      "count": 256,
      "mean": 0.784124058203125,
      "stddev": 0.20178122858620784,
      "min": 0.6527828,
      "max": 2.471872,
      "p50": 0.74135595,
      "p90": 0.86943385,
      "p95": 0.956827825,
      "p99": 1.8041828999999945
    }
  },
  "max_sampled_request_rss_bytes": 1153257472,
  "energy_joules": null,
  "energy_unavailable_reason": "No calibrated CPU energy reader configured"
}
```

See [handoff instructions](handoff-phase1.md) for environment, reproduction commands, capability limitations and review checklist.
