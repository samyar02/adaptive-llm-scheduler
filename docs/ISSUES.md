# Phase 1 issue index

Board: https://github.com/users/samyar02/projects/3

| Code | Issue | Owner | Points | Depends on |
| --- | --- | --- | --- | --- |
| A1 | [#1: Select model, hardware and backend; audit every approximation](https://github.com/samyar02/adaptive-llm-scheduler/issues/1) | samyar02 | 5 | None |
| A2 | [#2: Define dataset, quality metric and early-exit criterion](https://github.com/samyar02/adaptive-llm-scheduler/issues/2) | samyar02 | 5 | A1 |
| A3 | [#3: Implement backend interface and default inference](https://github.com/samyar02/adaptive-llm-scheduler/issues/3) | samyar02 | 8 | A1, A2 |
| A4 | [#4: Build reproducible offline experiment runner](https://github.com/samyar02/adaptive-llm-scheduler/issues/4) | samyar02 | 5 | A2, A3 |
| A5 | [#5: Implement per-option latency, quality and resource profiling](https://github.com/samyar02/adaptive-llm-scheduler/issues/5) | samyar02 | 5 | A3, A4 |
| A6 | [#6: Validate default baseline and publish first-half handoff](https://github.com/samyar02/adaptive-llm-scheduler/issues/6) | samyar02 | 2 | A1, A2, A3, A4, A5 |
| B1 | [#7: Implement available FP16, FP6, INT8 and INT4 modes](https://github.com/samyar02/adaptive-llm-scheduler/issues/7) | Arian-Akbari | 8 | A6 |
| B2 | [#8: Implement configurable attention-window approximation](https://github.com/samyar02/adaptive-llm-scheduler/issues/8) | Arian-Akbari | 5 | A6 |
| B3 | [#9: Implement token reduction and record processed token counts](https://github.com/samyar02/adaptive-llm-scheduler/issues/9) | Arian-Akbari | 5 | A6 |
| B4 | [#10: Implement early exit controlled by the quality criterion](https://github.com/samyar02/adaptive-llm-scheduler/issues/10) | Arian-Akbari | 5 | A6 |
| B5 | [#11: Profile all available options against matched static baselines](https://github.com/samyar02/adaptive-llm-scheduler/issues/11) | Arian-Akbari | 5 | B1, B2, B3, B4 |
| B6 | [#12: Publish Phase 1 report, figures and reproducibility bundle](https://github.com/samyar02/adaptive-llm-scheduler/issues/12) | Arian-Akbari | 2 | B5 |

Total: 60 relative effort points. Samyar02: 30. Arian-Akbari: 30, reserved; GitHub assignee fields remain empty pending account eligibility.
