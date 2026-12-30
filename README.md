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

The scaffold has no runtime dependencies. Add model and experiment dependencies when the initial backend is selected; keep GPU dependencies optional.

## Repository map

- `AGENTS.md`: instructions for coding agents.
- `docs/PLAN.md`: milestones and acceptance criteria.
- `docs/ARCHITECTURE.md`: component boundaries and evaluation rules.
- `configs/experiment.example.json`: starting experiment configuration.
- `src/adaptive_llm_scheduler/`: Python package.
- `tests/`: automated tests as behavior is implemented.
- `results/`: local experiment output; ignored except for its README.

Start with the model/backend feasibility work in the plan before implementing adaptive policies.
