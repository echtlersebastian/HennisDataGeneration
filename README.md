# Bladder Dysfunction Synthetic Dataset - Schema v2

This repository contains a v2 schema for generating synthetic bladder dysfunction data.
The schema is designed for data science workflows, including time-series modeling, event prediction, recommendation logic, and outcome tracking.

## Why v2

The original Excel (`Features_synthetic_dataset.xlsx`) is a data dictionary with strong feature coverage, but it is not yet structured for robust generation and model training.
Schema v2 adds:

- event-level timestamps (full datetime)
- explicit primary/foreign keys
- sensor metadata and quality signals
- recommendation and outcome tracking
- dataset provenance and reproducibility metadata

## Files

- `schema_v2.yaml`: machine-readable schema definition.
- `README.md`: explanation of entities, datapoints, and validation logic.
- `generate.py`: synthetic data generator that writes CSV outputs for all schema tables.

## Run the generator

Default run:

```bash
python generate.py
```

Example custom run:

```bash
python generate.py --num-patients 500 --days 180 --start-date 2026-01-01 --seed 42 --output-dir generated_data
```

Quick smoke test:

```bash
python generate.py --num-patients 5 --days 7 --output-dir generated_data_smoke --seed 7
```

## Current simulation assumptions (implemented in `generate.py`)

The current generator is physiology-informed and event-based.
It is not a full biomechanical bladder model yet.

### Scope limitation (important)

- The current simulator does not solve bladder mechanics from first principles (no pressure-volume tissue model, no detrusor biomechanics, no urodynamic differential equations).
- Instead, it uses clinically plausible priors, probabilistic event generation, and bounded sensor trajectories.

### Cohort and baseline assumptions

- Age is sampled uniformly in `18..90`.
- Sex is sampled with probabilities: `male=0.46`, `female=0.52`, `other=0.02`.
- Menopausal status for females is sampled from an age-linked logistic curve; non-female is `n_a`.
- Height is sampled from sex-specific normal distributions and clipped to `1.35..2.20 m`.
- Diabetes, sleep apnea, and neurological disorder probabilities increase with age.
- OAB diagnosis probability increases with age and additional risk from diabetes and neurological disorder.
- OAB subtype is sampled from fixed probabilities:
  - `oab_dry=0.34`
  - `oab_wet=0.33`
  - `mixed=0.20`
  - `nocturia_dominant=0.08`
  - `unclear=0.05`
- Incontinence probability is higher for `oab_wet` and `mixed`.
- BMI is derived from sampled height and weight; values are clipped to plausible ranges.
- Baseline intake assumptions:
  - liters/day is sampled around `2.0 L`
  - caffeine is sampled around `180 mg/day`
- Max bladder capacity assumption:
  - base formula: `460 - 1.2*age - 75*(OAB) - 25*(diabetes) + noise`
  - then clipped to `150..900 ml`.
- Latent severity assumption:
  - base formula: `0.8 + 2.6*(OAB) + 1.4*(incontinence) + 0.8*(sleep_apnea) + noise`
  - clipped to `0..10`.

### Assessment-level assumptions

- Assessments are generated roughly every 30 days plus the final simulation day.
- Assessment severity is latent severity plus noise.
- Trigger flags are Bernoulli draws, several with probability increasing with severity.
- Impact scores are linear functions of severity plus noise, clipped to score bounds.
- Intervention usage flags (scheduled voiding, medication use, pelvic floor training, etc.) are Bernoulli draws with severity-dependent probabilities.
- Mental burden scores (`perceived_stress_level`, `anxiety_level`, `depression_score`, `embarrassment_score`) are severity-linked noisy draws.
- Medication metadata is filled only when `medication_use=1`.

### Daily event-generation assumptions

- Daily total urination count is Poisson-like with rate:
  - `lambda_void = 4.0 + 2.0*liters + 0.45*severity + 1.2*(OAB)`
  - clipped to `0..22` before drawing.
- Night urination count is binomial from daily void count with:
  - `p_night = 0.12 + 0.02*severity + 0.10*(sleep_apnea)`
  - clipped to `0.05..0.65`.
- Leak event count is Poisson-like with:
  - `lambda_leak = 0.15 + 0.20*severity + 1.2*(incontinence)`
  - clipped to `0..8`.
- Urgency button press count is Poisson-like with:
  - `lambda_urgency = 0.4 + 0.5*severity`
  - clipped to `0..10`.
- Void event timestamps are sampled from daytime (`06:00-21:59`) and nighttime buckets (`22:00-05:59`).
- Context and restroom access are sampled from hour-of-day dependent categorical distributions.

### Event volume assumptions

- Void events:
  - pre-void volume sampled around `0.75 * capacity`
  - post-void volume sampled around `0.18 * capacity`
  - voided volume = `pre - post`.
- Leak events:
  - pre-leak volume sampled around `0.68 * capacity`
  - leak volume sampled around `45 + 5*severity ml`, clipped to `1..500 ml`.
- Urgency press events:
  - urgency levels sampled from ordinal categories (`1` or `2` in most cases).

### Sensor snapshot assumptions

- Volume snapshots are generated at `sample_interval_min` (default 30 minutes).
- Frequency snapshots are generated approximately every 120 minutes.
- Fullness trajectory is modeled as:
  - sinusoidal day pattern + severity offset + Gaussian noise
  - clipped to `0..1`.
- Bladder volume is computed as `fullness * capacity`.
- Percentage fullness is noisy fullness percentage clipped to `0..100`.
- Missingness:
  - `2%` imputed/missing snapshots on average with categorical missing reasons.
- Signal quality:
  - sampled around `0.88` with noise and mapped to calibration status.
- Battery:
  - drains incrementally per snapshot and resets to near full after depletion (simulated recharge cycle).

### Recommendation and outcome assumptions

- Recommendations are rule-based (not ML-trained yet).
- Decision logic priority:
  - low completeness `<80%` -> `no_action`
  - recurrent leak (`>=2`) -> `pelvic_floor_exercise`
  - repeated urgency (`>=4`) -> `schedule_voiding`
  - high fullness and high frequency -> `void_now`
  - nocturia pattern (`night>=2`) -> `seek_clinical_followup`
- Recommendation acceptance is sampled with probability around `0.65`.
- Short-term and 7-day improvement labels are sampled from acceptance- and recommendation-dependent probabilities.

### Data quality and bounds assumptions

- Numeric fields are clipped to schema ranges to avoid impossible values.
- `night_urin_cnt <= daily_urin_cnt` is enforced.
- `data_completeness_pct` is computed from expected vs missing volume snapshots.
- PK/FK and schema column alignment are enforced at write time.

### What to calibrate with real data next

- Capacity equation coefficients and severity weighting.
- Poisson/binomial rates for void, leak, urgency, and nocturia.
- Event volume distributions (`pre/post/leak`) by phenotype.
- Diurnal fullness waveform and sensor noise model.
- Recommendation acceptance and outcome probabilities.

## Design overview

Schema v2 uses an event-first relational model:

- `patient_profile`: static baseline attributes per patient.
- `clinical_assessment`: periodic questionnaire and clinical state.
- `bladder_event`: simulated physiological and behavioral events.
- `sensor_snapshot`: sampled sensor stream data.
- `daily_summary`: day-level aggregates for modeling.
- `recommendation_log`: generated recommendation records and short outcomes.
- `dataset_manifest`: dataset versioning and generation metadata.

## Table details

### 1) `patient_profile` (one row per patient)

Core identifiers and demographics:

- `patient_id`
- `cohort_split` (`train`, `val`, `test`)
- `profile_created_ts`
- `timezone`
- `baseline_age_years`
- `sex`
- `menopausal_state`

Anthropometrics and physiology:

- `height_m`
- `weight_kg`
- `bmi` (derived)
- `max_bladder_capacity_ml`

Diagnosis and etiology:

- `diagnosed_oab`
- `oab_type_diagnosis`
- `cause_of_oab`
- `symptom_onset_date`
- `diagnosis_date`

Comorbidities and risk factors:

- `pelvic_surgery`
- `postpartum`
- `genital_prolapse`
- `diabetes`
- `sleep_apnea`
- `gastrointestinal_disorder`
- `neuro_disorder`
- `incontinence_diagnosed`
- `mobility_limit`
- `autonomic_dysfunction`

Lifestyle and baseline behavior:

- `cbt_experience`
- `smoking_status`
- `artificial_sweetener_use`
- `baseline_liters_per_day`
- `baseline_daily_caffeine_mg`
- `baseline_alcohol_frequency`
- `baseline_physical_activity_level`

### 2) `clinical_assessment` (one row per patient assessment)

Assessment identifiers:

- `assessment_id`
- `patient_id`
- `assessment_ts`
- `timezone`

Severity and burden:

- `symptom_duration_mth`
- `oab_severity_score`
- `impact_work_school`
- `impact_social_life`
- `impact_sleep`
- `impact_exercise`
- `impact_travel`
- `impact_emotional_wellbeing`
- `perceived_effectiveness`

Triggers:

- `trigger_stress`
- `trigger_cold_weather`
- `trigger_physical_exertion`
- `trigger_running_water`
- `trigger_laughing`
- `trigger_long_no_break`
- `trigger_limit_restroom_access`
- `trigger_high_water_intake`
- `trigger_caffeine`
- `trigger_alcohol`
- `trigger_spicy_food`
- `trigger_dehydration`
- `trigger_supplements`
- `trigger_acidic_food`

Interventions and therapy:

- `scheduled_voiding`
- `fluid_restriction`
- `medication_use`
- `incontinence_products`
- `pelvic_floor_training`
- `bladder_diary_use`
- `caregiver_support`

Context and mental state:

- `daily_caffeine_intake_mg`
- `alcohol_frequency`
- `liters_per_day`
- `physical_activity_level`
- `perceived_stress_level`
- `anxiety_level`
- `depression_score`
- `embarrassment_score`

Medication metadata:

- `medication_name`
- `medication_dose`
- `medication_start_date`
- `medication_stop_date`
- `medication_adherence_pct`

### 3) `bladder_event` (one row per event)

Event identity:

- `event_id`
- `patient_id`
- `assessment_id` (optional)
- `event_ts`
- `timezone`
- `event_type` (`void`, `leak`, `urgency_press`, `recommendation`)

Physiology and behavior:

- `urgency_level`
- `pre_event_bladder_volume_ml`
- `post_event_bladder_volume_ml`
- `voided_volume_ml`
- `leak_estimated_volume_ml`
- `time_without_toilet_min`

Context:

- `context_location`
- `toilet_access_level`
- `trigger_source`

Data quality:

- `source`
- `confidence_score`
- `is_imputed`
- `missing_reason`

### 4) `sensor_snapshot` (one row per sensor sample)

Identifiers:

- `snapshot_id`
- `patient_id`
- `event_id` (optional)
- `snapshot_ts`
- `timezone`
- `sensor_type`

Sensor payload:

- `current_bladder_volume_ml`
- `percentage_bladder_volume`
- `counter_urination`
- `urgency_button_level`

Device and quality metadata:

- `sample_interval_sec`
- `signal_quality_score`
- `calibration_status`
- `battery_level_pct`
- `device_id`
- `firmware_version`
- `is_imputed`
- `missing_reason`

### 5) `daily_summary` (one row per patient per day)

Keys and timing:

- `patient_id`
- `date`
- `timezone`

Diary-level outcomes:

- `daily_urin_cnt`
- `night_urin_cnt`
- `urin_leakage_freq`
- `urgency_freq`
- `freq_daytime`
- `liters_per_day`

Aggregated event metrics:

- `voided_volume_total_ml`
- `leak_events_cnt`
- `avg_urgency_level`
- `max_urgency_level`
- `sleep_start_ts`
- `sleep_end_ts`
- `longest_time_without_toilet_min`
- `snapshot_count`
- `event_count`
- `data_completeness_pct`

### 6) `recommendation_log` (one row per recommendation)

Recommendation record:

- `recommendation_id`
- `patient_id`
- `rec_ts`
- `timezone`
- `event_id` (optional)
- `assessment_id` (optional)

Recommendation content:

- `generated_recommendation`
- `reason_code`
- `model_name`
- `model_version`
- `policy_version`
- `confidence_score`

Adoption and outcomes:

- `accepted_flag`
- `action_taken`
- `action_ts`
- `outcome_improved_24h`
- `outcome_improved_7d`

### 7) `dataset_manifest` (one row per dataset version)

Versioning and reproducibility:

- `dataset_version`
- `schema_version`
- `generator_version`
- `generation_ts`
- `random_seed`
- `scenario_id`
- `scenario_description`

Scope and split metadata:

- `patient_count`
- `start_date`
- `end_date`
- `train_ratio`
- `val_ratio`
- `test_ratio`

Quality and provenance:

- `qa_status`
- `qa_report_path`
- `generated_by`

## Metadata this schema explicitly tracks

Data science projects like this usually need metadata that standard clinical dictionaries miss.
Schema v2 includes:

- provenance metadata (`dataset_manifest`)
- reproducibility metadata (`random_seed`, versions)
- split metadata (`cohort_split`, split ratios)
- device metadata (`device_id`, `firmware_version`, `battery_level_pct`)
- quality metadata (`signal_quality_score`, `is_imputed`, `missing_reason`)
- label metadata (`outcome_improved_24h`, `outcome_improved_7d`)

## Key quality constraints

The schema defines validation rules in `schema_v2.yaml`, including:

- BMI consistency with height/weight
- sex-dependent logic for menopausal/postpartum fields
- physiological bounds (`percentage_bladder_volume` in 0..100)
- day-level consistency (`night_urin_cnt <= daily_urin_cnt`)
- time ordering per patient stream
- primary/foreign key integrity

## Compatibility with your Excel v1

v2 preserves your existing feature intent and normalizes problematic entries from v1:

- `deperession_score -> depression_score`
- `embarassement_score -> embarrassment_score`
- `trigger_spricy_food -> trigger_spicy_food`
- `daily_caffeine_intake (floar) -> daily_caffeine_intake_mg (float)`
- `timestamp_sensors -> snapshot_ts` (full datetime)
- `time_without_toilet` completed as `time_without_toilet_min`

## Next step

Next, we can implement `generate.py` using this schema:

- generate patient profiles
- simulate bladder state trajectories
- emit events and sensor snapshots
- aggregate daily summaries
- create recommendations and outcomes
- run schema validation before export
