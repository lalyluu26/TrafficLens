# Integration checklist

## A. Mapping before implementation

| ID | Source capability | Source code / model / dependency | Target integration point | Keep / replace / adapt / omit | Behavioral difference | Acceptance case |
|---|---|---|---|---|---|---|
| F01 | ... | path:symbol | path:symbol | ... | ... | T01 |

Cover actual entrypoints, preprocessing, models and weights, postprocessing, persistence/index and migration, retrieval/ranking, query modes, API/UI, failures and lifecycle. Mark features outside scope explicitly with reason. Do not invent unsupported capabilities.

## B. Architecture decision

- Source and target paths/revisions; git status; protected changes and recovery point.
- User constraints vs design choices.
- Replacement vs augmentation; reuse vs clean migration and why.
- Data flow, service boundaries, input/output contracts, dependencies and resource requirements.
- License, weights availability and verification, security, index rebuild/migration plan.
- Test data, ground truth, metrics, maximum live runs and stop conditions.

## C. Live run ledger

| Run | Build/revision | Dataset / cases | Real components | Result | Evidence | Root causes / next action |
|---|---|---|---|---|---|---|
| 1 | ... | ... | ... | PASS/FAIL/BLOCKED | logs, commands, artifacts | ... |

A run is a planned real execution campaign on one version. Register it before execution. An aborted run counts once real execution starts. Do not silently repeat failed cases, change ground truth after seeing outputs, or discard failed runs. Use a fixed dataset and protocol across runs where feasible. If scope is capped, do not hide further live execution as smoke checks or diagnostics. Stop when the authorized budget is exhausted or required acceptance passes.

## D. Final capability audit

| ID | Source capability | Target code | Runtime evidence | Status | Remaining difference / blocker |
|---|---|---|---|---|---|
| F01 | ... | ... | ... | VERIFIED / IMPLEMENTED / FAILED / BLOCKED / NOT IN SCOPE | ... |

Report observed metrics with denominators, units, dataset and environment. For retrieval, choose applicable metrics such as Recall@k, MRR, nDCG, plus indexing/query latency; do not require every metric for unrelated tasks. A measured result is not automatically a pass if quality acceptance criteria are unmet. If no reference labels or baseline are available, say so. Record rollback instructions and remaining work without launching more runs after the limit.
