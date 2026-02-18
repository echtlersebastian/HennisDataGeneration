# Coding Agent Handoff

## Project objective

Create a synthetic dataset for a bladder dysfunction data science project.
The dataset should support:

- patient-level modeling
- event/time-series modeling
- recommendation logic and short-term outcomes

## Current repository state

Core files:

- `Features_synthetic_dataset.xlsx`: original feature dictionary from stakeholder.
- `schema_v2.yaml`: normalized machine-readable v2 schema.
- `README.md`: schema documentation and explicit simulation assumptions.
- `generate.py`: synthetic data generator that outputs CSVs for all schema tables.
- `generated_data_1000_180/`: full generated dataset (1000 patients x 180 days).

Additional benchmark folders:

- `bench_100_30/`
- `bench_200_30/`
- `generated_data_smoke/`

There are also temporary files in repo root (`tmp_test.py`, `tmp_lines.py`, `6).sum()))`) from interactive shell work.
They are not part of the project logic.

## Data model (v2)

7 output tables are generated:

1. `patient_profile`
2. `clinical_assessment`
3. `bladder_event`
4. `sensor_snapshot`
5. `daily_summary`
6. `recommendation_log`
7. `dataset_manifest`

Schema details, column definitions, constraints, and validation rules are in `schema_v2.yaml`.

## What has been implemented

`generate.py` currently does end-to-end generation:

- reads schema from `schema_v2.yaml`
- creates patient cohort with comorbidities and baseline characteristics
- creates recurring assessment records
- generates event stream (`void`, `leak`, `urgency_press`, `recommendation`)
- generates sensor snapshots (`volume_sensor`, `frequency_sensor`, `urgency_button`)
- creates daily aggregates
- creates recommendation logs with synthetic acceptance and outcome labels
- writes all table CSVs aligned to schema column order

## Important simulation note

Current generator is **physiology-informed**, not a full biomechanical organ model.

It uses:

- clinically plausible priors
- severity-linked probabilistic event generation
- bounded/noisy sensor trajectories

It does **not** yet solve a full bladder mechanics model (pressure-volume tissue dynamics / urodynamic equations).

All current assumptions are explicitly documented in `README.md` under:

- `## Current simulation assumptions (implemented in generate.py)`

## Full dataset generated (already done)

Command used:

```bash
python generate.py --num-patients 1000 --days 180 --start-date 2026-01-01 --seed 42 --output-dir generated_data_1000_180
```

Observed runtime:

- ~371.5 seconds (~6m 12s)

Observed row counts:

- `patient_profile`: 1,000
- `clinical_assessment`: 7,000
- `bladder_event`: 2,178,736
- `sensor_snapshot`: 11,058,044
- `daily_summary`: 180,000
- `recommendation_log`: 104,359
- `dataset_manifest`: 1

Observed file sizes:

- `sensor_snapshot.csv`: 1,636,758,733 bytes
- `bladder_event.csv`: 402,703,609 bytes
- `daily_summary.csv`: 25,056,800 bytes
- `recommendation_log.csv`: 24,160,258 bytes
- `clinical_assessment.csv`: 1,453,050 bytes
- `patient_profile.csv`: 177,487 bytes
- `dataset_manifest.csv`: 433 bytes
- total: 2,090,310,370 bytes

## How to run

Default:

```bash
python generate.py
```

Custom:

```bash
python generate.py --num-patients 500 --days 180 --start-date 2026-01-01 --seed 42 --output-dir generated_data
```

Smoke test:

```bash
python generate.py --num-patients 5 --days 7 --output-dir generated_data_smoke --seed 7
```

## Known limitations / technical debt

- No dedicated validation module yet (`validate.py` not implemented).
- Generator holds large row lists in memory before write; for very large datasets streaming/chunked writing is recommended.
- Recommendation policy is rule-based placeholder (`rule_policy_v1`), not learned model.
- Event/snapshot coupling is plausible but not fully mechanistic state evolution.

## Recommended next tasks (priority order)

1. Implement `validate.py` to enforce schema rules and export QA report.
2. Refactor generator to chunked CSV writes for scalability.
3. Upgrade temporal model to stateful dynamics (`V(t+dt)=V(t)+inflow-outflow`) shared by events and snapshots.
4. Calibrate parameters against real-world priors or pilot data.
5. Add scenario configuration files (mild/moderate/severe cohorts, treatment regimes).
6. Add tests for deterministic seed behavior and core invariants.

## Suggested acceptance criteria for next milestone

- `validate.py` returns passed status on generated dataset.
- Core invariants hold:
  - `night_urin_cnt <= daily_urin_cnt`
  - `0 <= percentage_bladder_volume <= 100`
  - BMI consistency in `patient_profile`
  - FK/PK integrity across tables
- Generation of `1000 x 180` runs reproducibly from seed with documented runtime and memory envelope.

## Quick onboarding for new engineer

1. Read `README.md` and `schema_v2.yaml`.
2. Run smoke generation command.
3. Inspect one patient trajectory across `bladder_event` and `sensor_snapshot`.
4. Implement/extend validation.
5. Decide whether to keep heuristic model or move immediately to mechanistic bladder state simulator.
