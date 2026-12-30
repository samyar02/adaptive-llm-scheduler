# Phase 1 issue board

Board: https://github.com/users/samyar02/projects/3

Milestone: **Phase 1 — approximation implementation and profiling**. Twelve issues, 60 estimated points, split 30/30. See [issue index](ISSUES.md) and [requirements coverage](REQUIREMENTS.md).

## Ownership

`owner:samyar02` covers A1–A6, assigned to samyar02. `owner:Arian-Akbari` reserves B1–B6 for [Arian-Akbari](https://github.com/Arian-Akbari). A write-access collaborator invitation was sent at the user's request; its acceptance has not been rechecked. Named ownership is recorded in labels and issue bodies; assignee fields were empty at the last ownership update. Do not automatically claim this work as samyar02 or a coding agent.

The first half delivers the backend and measurement pipeline; the second half implements approximation controls and produces Phase 1 evidence. Review each other's pull requests. A6 must be accepted before B implementation; feasibility research and interface discussion can happen earlier.

## Workflow

Todo → In Progress → Done. `state:blocked` indicates unmet issue dependencies; remove it only when their acceptance criteria are met. Use `state:review` while a PR awaits the other teammate. Move to Done after review, relevant checks, and acceptance evidence. Limit active implementation to one issue per person.

Filter by `owner:samyar02` or `owner:Arian-Akbari`. Each issue has `phase:1`, its milestone, point estimate label, dependency references, deliverables, and acceptance checkboxes. Issue order is A1–A6 then B1–B6. No dates are invented.

A6 packages environment setup, pinned model/dataset revisions, quality definition, backend API, profiling schema, baseline commands, support findings, and open risks. B6 packages implemented controls, matched option profiles, quality/latency analysis, and limitations.

Use [TEAMMATE_HANDOFF.md](TEAMMATE_HANDOFF.md) as the shared entry point for Arian's requested model/hardware, baseline command, dataset/metric, early-exit criterion and measurement-method details. It distinguishes ready material from pending A4–A6 work.

The [A6 handoff package](handoff-phase1.md) now consolidates the reproducible baseline configuration, requirement audit, limitations and Arian's review checklist. Package publication does not mean acceptance: the full baseline is memory-blocked and A6 remains open until the run and teammate review succeed. B ownership and its handoff gate remain unchanged.

Phase 2 remains a documented backlog with no active scheduler or load-evaluation issues. Estimates are relative effort and should be revisited after feasibility findings while keeping the split balanced.
