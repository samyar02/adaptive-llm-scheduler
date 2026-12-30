# Adaptive LLM Scheduler

Research project on selecting language model execution settings for each layer or stage according to a request's remaining latency budget.

The scheduler aims to preserve output quality while improving on-time completion under varying request loads. See the [translated project description](project_description_en.md) for the full requirements.

## Status

The CPU FP32 baseline, quality scorer, offline runner and CPU profiling instrumentation are implemented and tested. The pinned dataset manifest has been prepared. Phase 1 approximation controls, matched profiling and report generation have automated tests; a one-request integration profile completed on macOS. Selected-hardware option runs and the final report remain pending. No Windows dataset benchmark results are claimed.

## Development

Python 3.11 or newer is required. From the repository root:

```sh
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

The base package has no runtime dependencies. For real inference, use the [backend setup and smoke command](docs/backend.md) and [validated Windows CPU package pins](requirements/backend-cpu-windows.lock.txt). A3 validated the pinned SmolLM2-135M baseline locally, including repeated outputs. The [feasibility audit](docs/feasibility.md) retains approximation limitations; FP6 and INT4 currently have reference emulations rather than native kernels.

The [A2 evaluation protocol](docs/evaluation-protocol.md) selects pinned English LAMBADA, disjoint calibration/evaluation subsets and a tested exact-match scorer. Use the [A4 runner guide](docs/experiments.md) for preparation and the [Phase 1 approximation run guide](docs/phase1-b.md) for calibration, matched profiles, and report generation. Real early-exit calibration remains pending.

The [Persian technical report](report/main.pdf) records the current Phase 1 method and evidence. Its empirical results section remains open until selected-hardware profiles complete.
Its [XeLaTeX source](report/main.tex), Vazirmatn font files, and explanatory figures are included under `report/`; run `xelatex main.tex` twice from that directory to rebuild the PDF.

## Repository map

See the [A5 profiling guide](docs/profiling.md) for repeat/warmup handling, service/stage timing, peak-memory semantics, explicit energy unavailability and commands.

- `AGENTS.md`: instructions for coding agents.
- `docs/PLAN.md`: milestones and acceptance criteria.
- `docs/ARCHITECTURE.md`: component boundaries and evaluation rules.
- `configs/experiment.example.json`: starting experiment configuration.
- `src/adaptive_llm_scheduler/`: Python package.
- `tests/`: automated tests as behavior is implemented.
- `results/`: local experiment output; ignored except for its README.

## Current scope and team board

Only **Phase 1** is active: model/dataset selection, quality definition, available approximation implementations, and per-option latency/quality measurements.

Use the [Phase 1 GitHub board](https://github.com/users/samyar02/projects/3), [requirements coverage](docs/REQUIREMENTS.md), [ownership/workflow guide](docs/BOARD.md), and [Arian's handoff checklist](docs/TEAMMATE_HANDOFF.md). Samyar02 owns A1–A6 (30 points); Arian-Akbari owns B1–B6 (30 points). A1–A5 implementation and the [A6 handoff package](docs/handoff-phase1.md) are published, but full baseline execution and teammate review remain pending. B1–B6 code and the technical report are prepared; selected-hardware profiling and empirical results remain pending. Adaptive scheduling and workload-level evaluation belong to Phase 2.
