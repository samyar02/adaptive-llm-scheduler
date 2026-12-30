# Adaptive LLM Scheduler

Research project on selecting language model execution settings for each layer or stage according to a request's remaining latency budget.

The scheduler aims to preserve output quality while improving on-time completion under varying request loads. See the [translated project description](project_description_en.md) for the full requirements.

## Status

Initial development scaffold. Model integration, approximation methods, scheduling, and evaluation are not implemented yet. No benchmark results are claimed.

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

The scaffold has no runtime dependencies. A1 selected a CPU backend with [optional direct pins](requirements/backend-cpu.txt); these have not been installed or runtime-validated. See the [feasibility audit](docs/feasibility.md) for model revision, observed hardware, complete capability matrix and limitations. A3 implements and validates that backend.

The [A2 evaluation protocol](docs/evaluation-protocol.md) selects pinned English LAMBADA, disjoint calibration/evaluation subsets and a tested exact-match scorer. Dataset preparation, model runs and early-exit calibration remain pending.

## Repository map

- `AGENTS.md`: instructions for coding agents.
- `docs/PLAN.md`: milestones and acceptance criteria.
- `docs/ARCHITECTURE.md`: component boundaries and evaluation rules.
- `configs/experiment.example.json`: starting experiment configuration.
- `src/adaptive_llm_scheduler/`: Python package.
- `tests/`: automated tests as behavior is implemented.
- `results/`: local experiment output; ignored except for its README.

## Current scope and team board

Only **Phase 1** is active: model/dataset selection, quality definition, available approximation implementations, and per-option latency/quality measurements.

Use the [Phase 1 GitHub board](https://github.com/users/samyar02/projects/3), [requirements coverage](docs/REQUIREMENTS.md), and [ownership/workflow guide](docs/BOARD.md). Samyar02 owns the first half (30 estimated points); the second half (30 estimated points) is owned by Arian-Akbari. A1 and A2 deliverables are complete pending teammate review; A3 is next. Adaptive scheduling and workload-level evaluation belong to Phase 2.
