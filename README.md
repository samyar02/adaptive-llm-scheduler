# Adaptive LLM Scheduler

Research project on selecting language model execution settings for each layer or stage according to a request's remaining latency budget.

The scheduler aims to preserve output quality while improving on-time completion under varying request loads. See the [translated project description](project_description_en.md) for the full requirements.

## Status

The full A6 FP32 calibration baseline and eight complete fixed-option records are available on the selected Windows i7-13620H CPU. Each completed profile has 256 unique examples, eight warmups and three timing repeats, with zero request failures or repeat-output mismatches. The ninth option, INT8, failed during preparation because the pinned Torch build exposes only onednn, while the adapter requires x86/fbgemm; its empirical result remains open. See the [measured report](docs/phase1-report.md), [Windows provenance](docs/windows-empirical-run.md) and [aggregate evidence](docs/evidence/windows-empirical-validation.json). The user explicitly deferred unfinished early-exit calibration; its qualification and evaluation remain open. A6 teammate acceptance remains pending.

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

The [Persian technical report](report/main.pdf) records the current Phase 1 method and evidence. It includes measured A6 and per-option quality, latency percentiles and RSS, three measured plots, and explicitly labelled conceptual figures. Early-exit qualification remains open; no Phase 2 result is claimed.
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

Use the [Phase 1 GitHub board](https://github.com/users/samyar02/projects/3), [requirements coverage](docs/REQUIREMENTS.md), [ownership/workflow guide](docs/BOARD.md), and [Arian's handoff checklist](docs/TEAMMATE_HANDOFF.md). Samyar02 owns A1–A6 (30 points); Arian-Akbari owns B1–B6 (30 points). A1–A5 implementation and the [A6 handoff package](docs/handoff-phase1.md) are published; the full hardware baseline is validated, but Arian's A6 acceptance is pending. All nine fixed options in Arian's merged B code were attempted: eight completed and INT8 remains blocked by engine support. The scoped report and reproducibility bundle are validated; early-exit calibration/evaluation remain open at the user's request. Raw artifacts and the bundle stay local under ignored results/. Adaptive scheduling and workload-level evaluation belong to Phase 2.

## Open FP6 timing result

Clean FP6 timing remains open: the original full profile includes a 128.499590 s standby interval. A fresh full retry was deferred before model loading with 3,488,296,960 bytes available versus 6,442,450,944 required. The original observations remain starred in the report; no samples or memory thresholds were altered. INT4 has a successful full fresh profile, with its original standby-affected attempt retained. Eight complete records therefore do not mean eight uncontaminated latency profiles or full Phase 1 completion.
