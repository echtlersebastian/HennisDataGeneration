from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


@dataclass
class LatentPatient:
    patient_id: int
    timezone_name: str
    severity: float
    capacity_ml: int
    liters_per_day: float
    caffeine_mg: float
    diagnosed_oab: int | None
    incontinence: int | None
    sleep_apnea: int | None
    split: str
    device_id: str
    firmware: str
    battery: float
    counter_urination: int
    onset_date: date | None


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def to_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def make_id(prefix: str, patient_id: int, ts: datetime, seq: int) -> str:
    return f"{prefix}-{patient_id}-{ts.strftime('%Y%m%d%H%M%S')}-{seq:03d}"


def load_schema(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError("Invalid schema file")
    return data


def table_columns(schema: dict[str, Any]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for t in schema["tables"]:
        out[t["table_name"]] = [c["name"] for c in t["columns"]]
    return out


def align(rows: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for c in columns:
        if c not in df.columns:
            df[c] = pd.NA
    return df[columns]


def maybe_bool(rng: np.random.Generator, p_true: float, p_null: float = 0.02) -> int | None:
    if rng.random() < p_null:
        return None
    return int(rng.random() < p_true)


def random_time_on_day(rng: np.random.Generator, d: date) -> datetime:
    return datetime.combine(
        d,
        time(int(rng.integers(0, 24)), int(rng.integers(0, 60)), int(rng.integers(0, 60)), tzinfo=timezone.utc),
    )


def generate_patient_profile(
    rng: np.random.Generator,
    start_date: date,
    n: int,
    train_ratio: float,
    val_ratio: float,
) -> tuple[list[dict[str, Any]], dict[int, LatentPatient]]:
    rows: list[dict[str, Any]] = []
    latent: dict[int, LatentPatient] = {}
    tzs = ["UTC", "America/New_York", "America/Chicago", "America/Los_Angeles"]
    for pid in range(1, n + 1):
        split = str(rng.choice(["train", "val", "test"], p=[train_ratio, val_ratio, 1.0 - train_ratio - val_ratio]))
        age = int(rng.integers(18, 91))
        sex = str(rng.choice(["male", "female", "other"], p=[0.46, 0.52, 0.02]))
        menopausal_state = "n_a"
        if sex == "female":
            menopausal_state = "post" if rng.random() < (1.0 / (1.0 + np.exp(-(age - 50.0) / 4.0))) else "pre"

        h_mu = 1.76 if sex == "male" else 1.64 if sex == "female" else 1.70
        h_sd = 0.08 if sex == "male" else 0.07 if sex == "female" else 0.09
        height = clamp(float(rng.normal(h_mu, h_sd)), 1.35, 2.20)

        diabetes = maybe_bool(rng, clamp(0.05 + age * 0.002, 0.05, 0.32))
        sleep_apnea = maybe_bool(rng, clamp(0.04 + age * 0.0023, 0.04, 0.34))
        neuro_disorder = maybe_bool(rng, clamp(0.03 + age * 0.0012, 0.03, 0.20))

        p_oab = clamp(0.20 + (age - 40) * 0.004 + (0.08 if diabetes == 1 else 0.0) + (0.10 if neuro_disorder == 1 else 0.0), 0.05, 0.92)
        diagnosed_oab = maybe_bool(rng, p_oab)
        oab_type = None
        if diagnosed_oab == 1:
            oab_type = str(rng.choice(["oab_dry", "oab_wet", "mixed", "nocturia_dominant", "unclear"], p=[0.34, 0.33, 0.20, 0.08, 0.05]))
        incontinence = maybe_bool(rng, 0.48 if oab_type in {"oab_wet", "mixed"} else 0.16)

        bmi_target = clamp(float(rng.normal(24.5 + (2.4 if diabetes == 1 else 0.0), 4.6)), 15.0, 50.0)
        weight = clamp(bmi_target * height * height, 35.0, 220.0)
        bmi = round(weight / (height * height), 2)

        liters = round(float(clamp(rng.normal(2.0, 0.55), 0.0, 6.0)), 2)
        caffeine = round(float(clamp(rng.normal(180.0, 95.0), 0.0, 800.0)), 1)

        onset = None
        diagnosis_date = None
        if diagnosed_oab == 1:
            onset = start_date - timedelta(days=int(rng.integers(45, 3650)))
            diagnosis_date = min(start_date, onset + timedelta(days=int(rng.integers(0, 720))))

        raw_capacity = 460.0 - age * 1.2 - (75.0 if diagnosed_oab == 1 else 0.0) - (25.0 if diabetes == 1 else 0.0)
        capacity = int(round(clamp(float(rng.normal(raw_capacity, 45.0)), 150.0, 900.0)))

        severity = 0.8 + (2.6 if diagnosed_oab == 1 else 0.0) + (1.4 if incontinence == 1 else 0.0) + (0.8 if sleep_apnea == 1 else 0.0)
        severity = float(clamp(severity + rng.normal(0.0, 0.7), 0.0, 10.0))

        timezone_name = str(rng.choice(tzs, p=[0.20, 0.35, 0.25, 0.20]))
        row = {
            "patient_id": pid,
            "cohort_split": split,
            "profile_created_ts": to_iso(datetime.now(tz=timezone.utc)),
            "timezone": timezone_name,
            "baseline_age_years": age,
            "sex": sex,
            "menopausal_state": menopausal_state,
            "height_m": round(height, 3),
            "weight_kg": round(weight, 2),
            "bmi": bmi,
            "diagnosed_oab": diagnosed_oab,
            "oab_type_diagnosis": oab_type,
            "cause_of_oab": str(rng.choice(["idiopathic", "neurogenic", "metabolic", "medication_related", "pelvic_floor_related", "mixed", "unknown"])) if diagnosed_oab == 1 else None,
            "symptom_onset_date": onset.isoformat() if onset else None,
            "diagnosis_date": diagnosis_date.isoformat() if diagnosis_date else None,
            "max_bladder_capacity_ml": capacity,
            "pelvic_surgery": maybe_bool(rng, 0.11 if sex == "female" else 0.04),
            "postpartum": maybe_bool(rng, 0.16, 0.12) if sex == "female" and 18 <= age <= 55 else None,
            "genital_prolapse": maybe_bool(rng, 0.19 if menopausal_state == "post" else 0.08) if sex == "female" else None,
            "diabetes": diabetes,
            "sleep_apnea": sleep_apnea,
            "gastrointestinal_disorder": maybe_bool(rng, 0.12),
            "neuro_disorder": neuro_disorder,
            "incontinence_diagnosed": incontinence,
            "mobility_limit": maybe_bool(rng, clamp(0.04 + age * 0.0021, 0.04, 0.30)),
            "autonomic_dysfunction": maybe_bool(rng, 0.09),
            "cbt_experience": maybe_bool(rng, 0.32 if diagnosed_oab == 1 else 0.08),
            "smoking_status": str(rng.choice(["never", "former", "current"], p=[0.55, 0.23, 0.22])),
            "artificial_sweetener_use": maybe_bool(rng, 0.27),
            "baseline_liters_per_day": liters,
            "baseline_daily_caffeine_mg": caffeine,
            "baseline_alcohol_frequency": int(rng.choice([0, 1, 2, 3, 4], p=[0.32, 0.30, 0.16, 0.16, 0.06])),
            "baseline_physical_activity_level": int(rng.choice([0, 1, 2], p=[0.28, 0.50, 0.22])),
        }
        rows.append(row)
        latent[pid] = LatentPatient(
            patient_id=pid,
            timezone_name=timezone_name,
            severity=severity,
            capacity_ml=capacity,
            liters_per_day=liters,
            caffeine_mg=caffeine,
            diagnosed_oab=diagnosed_oab,
            incontinence=incontinence,
            sleep_apnea=sleep_apnea,
            split=split,
            device_id=f"DV-{pid:06d}",
            firmware=f"1.0.{int(rng.integers(0, 10))}",
            battery=float(clamp(float(rng.normal(86.0, 8.0)), 20.0, 100.0)),
            counter_urination=0,
            onset_date=onset,
        )
    return rows, latent


def generate_assessments(
    rng: np.random.Generator,
    latent: dict[int, LatentPatient],
    start_date: date,
    days: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offsets = list(range(0, days, 30))
    if not offsets or offsets[-1] != days - 1:
        offsets.append(days - 1)
    seq = {pid: 0 for pid in latent}
    for pid, lp in latent.items():
        for off in offsets:
            d = start_date + timedelta(days=int(off))
            ts = datetime.combine(d, time(int(rng.integers(8, 18)), int(rng.integers(0, 60)), tzinfo=timezone.utc))
            seq[pid] += 1
            aid = make_id("A", pid, ts, seq[pid])
            sev = float(clamp(lp.severity + rng.normal(0.0, 1.0), 0.0, 10.0))
            dur = int(clamp((d - lp.onset_date).days // 30, 0, 240)) if lp.onset_date else None
            row = {
                "assessment_id": aid,
                "patient_id": pid,
                "assessment_ts": to_iso(ts),
                "timezone": lp.timezone_name,
                "symptom_duration_mth": dur,
                "oab_severity_score": int(round(sev)),
                "trigger_stress": maybe_bool(rng, clamp(0.25 + sev * 0.05, 0.10, 0.92)),
                "trigger_cold_weather": maybe_bool(rng, 0.20),
                "trigger_physical_exertion": maybe_bool(rng, 0.24),
                "trigger_running_water": maybe_bool(rng, clamp(0.16 + sev * 0.03, 0.05, 0.80)),
                "trigger_laughing": maybe_bool(rng, 0.18),
                "trigger_long_no_break": maybe_bool(rng, clamp(0.18 + sev * 0.04, 0.06, 0.85)),
                "trigger_limit_restroom_access": maybe_bool(rng, clamp(0.17 + sev * 0.05, 0.06, 0.90)),
                "trigger_high_water_intake": maybe_bool(rng, 0.24),
                "trigger_caffeine": maybe_bool(rng, clamp(0.28 + sev * 0.03, 0.10, 0.88)),
                "trigger_alcohol": maybe_bool(rng, 0.15),
                "trigger_spicy_food": maybe_bool(rng, 0.13),
                "trigger_dehydration": maybe_bool(rng, 0.19),
                "trigger_supplements": maybe_bool(rng, 0.07),
                "trigger_acidic_food": maybe_bool(rng, 0.17),
                "impact_work_school": int(clamp(round(sev * 0.50 + rng.normal(0.4, 0.9)), 0, 5)),
                "impact_social_life": int(clamp(round(sev * 0.46 + rng.normal(0.7, 0.9)), 0, 5)),
                "impact_sleep": int(clamp(round(sev * 0.57 + rng.normal(0.5, 0.9)), 0, 5)),
                "impact_exercise": int(clamp(round(sev * 0.44 + rng.normal(0.7, 0.9)), 0, 5)),
                "impact_travel": int(clamp(round(sev * 0.45 + rng.normal(0.7, 0.9)), 0, 5)),
                "impact_emotional_wellbeing": int(clamp(round(sev * 0.52 + rng.normal(0.6, 0.8)), 0, 5)),
                "perceived_effectiveness": int(clamp(round((3.5 - sev * 0.2) + rng.normal(0.0, 0.7)), 0, 3)),
                "scheduled_voiding": maybe_bool(rng, clamp(0.20 + sev * 0.04, 0.08, 0.85)),
                "fluid_restriction": maybe_bool(rng, clamp(0.12 + sev * 0.03, 0.05, 0.70)),
                "medication_use": maybe_bool(rng, clamp(0.15 + sev * 0.05, 0.05, 0.90)),
                "incontinence_products": maybe_bool(rng, 0.09 + (0.30 if lp.incontinence == 1 else 0.0)),
                "pelvic_floor_training": maybe_bool(rng, clamp(0.15 + sev * 0.04, 0.05, 0.88)),
                "bladder_diary_use": maybe_bool(rng, clamp(0.28 + sev * 0.03, 0.10, 0.95)),
                "caregiver_support": maybe_bool(rng, 0.08),
                "daily_caffeine_intake_mg": round(float(clamp(lp.caffeine_mg + rng.normal(0.0, 35.0), 0.0, 800.0)), 1),
                "alcohol_frequency": int(clamp(round(rng.normal(1.6, 1.2)), 0, 4)),
                "liters_per_day": round(float(clamp(lp.liters_per_day + rng.normal(0.0, 0.35), 0.0, 6.0)), 2),
                "physical_activity_level": int(rng.choice([0, 1, 2], p=[0.30, 0.50, 0.20])),
                "perceived_stress_level": int(clamp(round(sev * 0.40 + rng.normal(1.0, 1.0)), 0, 5)),
                "anxiety_level": int(clamp(round(sev * 0.36 + rng.normal(1.0, 1.0)), 0, 5)),
                "depression_score": int(clamp(round(sev * 0.33 + rng.normal(0.9, 0.9)), 0, 5)),
                "embarrassment_score": int(clamp(round(sev * 0.90 + rng.normal(0.8, 1.0)), 0, 10)),
                "medication_name": None,
                "medication_dose": None,
                "medication_start_date": None,
                "medication_stop_date": None,
                "medication_adherence_pct": None,
            }
            if row["medication_use"] == 1:
                row["medication_name"] = str(rng.choice(["mirabegron", "oxybutynin", "tolterodine", "solifenacin"]))
                row["medication_dose"] = str(rng.choice(["5mg qd", "10mg qd", "25mg qd", "50mg qd"]))
                row["medication_start_date"] = (d - timedelta(days=int(rng.integers(0, 180)))).isoformat()
                row["medication_adherence_pct"] = round(float(clamp(rng.normal(78.0, 14.0), 0.0, 100.0)), 1)
            rows.append(row)
    return rows


def nearest_assessment_by_day(assessments: list[dict[str, Any]], pid: int, d: date) -> str | None:
    items = [a for a in assessments if a["patient_id"] == pid]
    if not items:
        return None
    items.sort(key=lambda x: x["assessment_ts"])
    out = items[0]["assessment_id"]
    for a in items:
        if datetime.fromisoformat(a["assessment_ts"]).date() <= d:
            out = a["assessment_id"]
        else:
            break
    return out


def context_from_hour(rng: np.random.Generator, hour: int) -> tuple[str, int]:
    if 0 <= hour < 6:
        return "sleeping", int(rng.choice([0, 1], p=[0.85, 0.15]))
    if 6 <= hour < 9:
        return str(rng.choice(["home", "commute", "work_school"], p=[0.30, 0.35, 0.35])), int(rng.choice([0, 1, 2], p=[0.60, 0.30, 0.10]))
    if 9 <= hour < 17:
        return str(rng.choice(["work_school", "public_space"], p=[0.80, 0.20])), int(rng.choice([0, 1, 2], p=[0.45, 0.42, 0.13]))
    if 17 <= hour < 22:
        return str(rng.choice(["home", "public_space", "commute"], p=[0.65, 0.20, 0.15])), int(rng.choice([0, 1, 2], p=[0.74, 0.22, 0.04]))
    return "home", int(rng.choice([0, 1], p=[0.88, 0.12]))


def generate_temporal_data(
    rng: np.random.Generator,
    latent: dict[int, LatentPatient],
    assessments: list[dict[str, Any]],
    start_date: date,
    days: int,
    sample_interval_min: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    event_rows: list[dict[str, Any]] = []
    snapshot_rows: list[dict[str, Any]] = []
    daily_rows: list[dict[str, Any]] = []
    rec_rows: list[dict[str, Any]] = []

    event_seq = {pid: 0 for pid in latent}
    snap_seq = {pid: 0 for pid in latent}
    rec_seq = {pid: 0 for pid in latent}

    steps_per_day = int((24 * 60) // sample_interval_min)
    freq_sensor_every = max(1, int(120 // sample_interval_min))
    triggers = [
        "none",
        "stress",
        "cold_weather",
        "exertion",
        "running_water",
        "laughing",
        "no_break",
        "limited_access",
        "high_water_intake",
        "caffeine",
        "alcohol",
        "spicy_food",
        "dehydration",
        "supplements",
        "acidic_food",
    ]

    for pid, lp in latent.items():
        for day_i in range(days):
            d = start_date + timedelta(days=day_i)
            day_start = datetime.combine(d, time(0, 0, tzinfo=timezone.utc))
            aid = nearest_assessment_by_day(assessments, pid, d)

            sev = float(clamp(lp.severity + rng.normal(0.0, 0.8), 0.0, 10.0))
            liters = float(clamp(lp.liters_per_day + rng.normal(0.0, 0.35), 0.0, 6.0))
            lam_void = clamp(4.0 + liters * 2.0 + sev * 0.45 + (1.2 if lp.diagnosed_oab == 1 else 0.0), 0.0, 22.0)
            daily_void_cnt = int(clamp(float(rng.poisson(lam_void)), 0.0, 20.0))
            p_night = clamp(0.12 + 0.02 * sev + (0.10 if lp.sleep_apnea == 1 else 0.0), 0.05, 0.65)
            night_cnt = int(clamp(float(rng.binomial(daily_void_cnt, p_night)), 0.0, min(10.0, float(daily_void_cnt))))

            lam_leak = clamp(0.15 + sev * 0.20 + (1.2 if lp.incontinence == 1 else 0.0), 0.0, 8.0)
            leak_cnt = int(clamp(float(rng.poisson(lam_leak)), 0.0, 25.0))

            urg_press_cnt = int(clamp(float(rng.poisson(clamp(0.4 + sev * 0.5, 0.0, 10.0))), 0.0, 20.0))
            event_urgency_levels: list[int] = []
            voided_total = 0.0
            longest_without_toilet = 0
            max_fullness_pct = 0.0
            day_event_count = 0
            missing_volume_snaps = 0
            day_snapshot_count = 0

            day_void_cnt = max(daily_void_cnt - night_cnt, 0)
            void_times: list[datetime] = []
            for _ in range(day_void_cnt):
                h = int(rng.integers(6, 22))
                void_times.append(datetime.combine(d, time(h, int(rng.integers(0, 60)), int(rng.integers(0, 60)), tzinfo=timezone.utc)))
            for _ in range(night_cnt):
                h = int(rng.choice([22, 23, 0, 1, 2, 3, 4, 5]))
                ref_day = d if h >= 22 else d
                void_times.append(datetime.combine(ref_day, time(h, int(rng.integers(0, 60)), int(rng.integers(0, 60)), tzinfo=timezone.utc)))
            void_times.sort()

            for ts in void_times:
                event_seq[pid] += 1
                eid = make_id("E", pid, ts, event_seq[pid])
                pre = float(clamp(rng.normal(lp.capacity_ml * 0.75, lp.capacity_ml * 0.08), 0.0, 2000.0))
                post = float(clamp(rng.normal(lp.capacity_ml * 0.18, lp.capacity_ml * 0.08), 0.0, pre))
                voided = float(clamp(pre - post, 0.0, 1200.0))
                urgency = int(rng.choice([0, 1, 2], p=[0.2, 0.55, 0.25]))
                event_urgency_levels.append(urgency)
                voided_total += voided
                day_event_count += 1

                ctx, access = context_from_hour(rng, ts.hour)
                twt = int(rng.integers(0, 241))
                longest_without_toilet = max(longest_without_toilet, twt)
                event_rows.append(
                    {
                        "event_id": eid,
                        "patient_id": pid,
                        "assessment_id": aid,
                        "event_ts": to_iso(ts),
                        "timezone": lp.timezone_name,
                        "event_type": "void",
                        "urgency_level": urgency,
                        "pre_event_bladder_volume_ml": round(pre, 2),
                        "post_event_bladder_volume_ml": round(post, 2),
                        "voided_volume_ml": round(voided, 2),
                        "leak_estimated_volume_ml": None,
                        "time_without_toilet_min": twt,
                        "context_location": ctx,
                        "toilet_access_level": access,
                        "trigger_source": str(rng.choice(triggers)),
                        "source": "sensor_generated",
                        "confidence_score": round(float(clamp(rng.normal(0.88, 0.08), 0.0, 1.0)), 3),
                        "is_imputed": 0,
                        "missing_reason": "none",
                    }
                )

            for _ in range(leak_cnt):
                ts = random_time_on_day(rng, d)
                event_seq[pid] += 1
                eid = make_id("E", pid, ts, event_seq[pid])
                pre = float(clamp(rng.normal(lp.capacity_ml * 0.68, lp.capacity_ml * 0.14), 0.0, 2000.0))
                leak = float(clamp(rng.normal(45.0 + sev * 5.0, 20.0), 1.0, 500.0))
                post = float(clamp(pre - leak, 0.0, pre))
                urgency = int(rng.choice([1, 2], p=[0.55, 0.45]))
                event_urgency_levels.append(urgency)
                day_event_count += 1
                ctx, access = context_from_hour(rng, ts.hour)
                twt = int(rng.integers(10, 481))
                longest_without_toilet = max(longest_without_toilet, twt)

                event_rows.append(
                    {
                        "event_id": eid,
                        "patient_id": pid,
                        "assessment_id": aid,
                        "event_ts": to_iso(ts),
                        "timezone": lp.timezone_name,
                        "event_type": "leak",
                        "urgency_level": urgency,
                        "pre_event_bladder_volume_ml": round(pre, 2),
                        "post_event_bladder_volume_ml": round(post, 2),
                        "voided_volume_ml": None,
                        "leak_estimated_volume_ml": round(leak, 2),
                        "time_without_toilet_min": twt,
                        "context_location": ctx,
                        "toilet_access_level": access,
                        "trigger_source": str(rng.choice(triggers)),
                        "source": str(rng.choice(["sensor_generated", "diary_reported"], p=[0.65, 0.35])),
                        "confidence_score": round(float(clamp(rng.normal(0.76, 0.12), 0.0, 1.0)), 3),
                        "is_imputed": 0,
                        "missing_reason": "none",
                    }
                )

            for _ in range(urg_press_cnt):
                ts = random_time_on_day(rng, d)
                event_seq[pid] += 1
                eid = make_id("E", pid, ts, event_seq[pid])
                urgency = int(rng.choice([1, 2], p=[0.62, 0.38]))
                day_event_count += 1
                event_urgency_levels.append(urgency)
                ctx, access = context_from_hour(rng, ts.hour)
                twt = int(rng.integers(0, 481))
                longest_without_toilet = max(longest_without_toilet, twt)

                event_rows.append(
                    {
                        "event_id": eid,
                        "patient_id": pid,
                        "assessment_id": aid,
                        "event_ts": to_iso(ts),
                        "timezone": lp.timezone_name,
                        "event_type": "urgency_press",
                        "urgency_level": urgency,
                        "pre_event_bladder_volume_ml": round(float(clamp(rng.normal(lp.capacity_ml * 0.72, lp.capacity_ml * 0.10), 0.0, 2000.0)), 2),
                        "post_event_bladder_volume_ml": round(float(clamp(rng.normal(lp.capacity_ml * 0.72, lp.capacity_ml * 0.10), 0.0, 2000.0)), 2),
                        "voided_volume_ml": None,
                        "leak_estimated_volume_ml": None,
                        "time_without_toilet_min": twt,
                        "context_location": ctx,
                        "toilet_access_level": access,
                        "trigger_source": str(rng.choice(triggers)),
                        "source": "sensor_generated",
                        "confidence_score": round(float(clamp(rng.normal(0.86, 0.09), 0.0, 1.0)), 3),
                        "is_imputed": 0,
                        "missing_reason": "none",
                    }
                )

                snap_seq[pid] += 1
                snapshot_rows.append(
                    {
                        "snapshot_id": make_id("S", pid, ts, snap_seq[pid]),
                        "patient_id": pid,
                        "event_id": eid,
                        "snapshot_ts": to_iso(ts),
                        "timezone": lp.timezone_name,
                        "sensor_type": "urgency_button",
                        "current_bladder_volume_ml": None,
                        "percentage_bladder_volume": None,
                        "counter_urination": lp.counter_urination,
                        "urgency_button_level": urgency,
                        "sample_interval_sec": sample_interval_min * 60,
                        "signal_quality_score": round(float(clamp(rng.normal(0.90, 0.07), 0.0, 1.0)), 3),
                        "calibration_status": "valid",
                        "battery_level_pct": round(lp.battery, 2),
                        "device_id": lp.device_id,
                        "firmware_version": lp.firmware,
                        "is_imputed": 0,
                        "missing_reason": "none",
                    }
                )
                day_snapshot_count += 1

            for step in range(steps_per_day):
                ts = day_start + timedelta(minutes=step * sample_interval_min)
                phase = (step / steps_per_day) * 2.0 * np.pi
                fullness = clamp(float(0.38 + 0.24 * np.sin(phase - (np.pi / 2.0)) + 0.03 * sev + rng.normal(0.0, 0.06)), 0.0, 1.0)
                volume = float(clamp(fullness * lp.capacity_ml, 0.0, 2000.0))
                percent = float(clamp(fullness * 100.0 + rng.normal(0.0, 1.5), 0.0, 100.0))
                max_fullness_pct = max(max_fullness_pct, percent)

                lp.counter_urination = max(lp.counter_urination, int((step / max(1, steps_per_day - 1)) * daily_void_cnt))
                lp.battery = float(clamp(lp.battery - rng.uniform(0.01, 0.08), 0.0, 100.0))
                if lp.battery <= 1.0:
                    lp.battery = float(clamp(float(rng.normal(95.0, 3.0)), 80.0, 100.0))

                is_imputed = int(rng.random() < 0.02)
                missing_reason = str(rng.choice(["device_off", "packet_loss", "sync_failed", "out_of_range"])) if is_imputed else "none"
                if is_imputed:
                    missing_volume_snaps += 1

                quality = float(clamp(rng.normal(0.88, 0.10), 0.0, 1.0))
                calibr = "valid" if quality >= 0.6 else str(rng.choice(["stale", "failed"], p=[0.7, 0.3]))

                snap_seq[pid] += 1
                snapshot_rows.append(
                    {
                        "snapshot_id": make_id("S", pid, ts, snap_seq[pid]),
                        "patient_id": pid,
                        "event_id": None,
                        "snapshot_ts": to_iso(ts),
                        "timezone": lp.timezone_name,
                        "sensor_type": "volume_sensor",
                        "current_bladder_volume_ml": round(volume, 2),
                        "percentage_bladder_volume": round(percent, 2),
                        "counter_urination": lp.counter_urination,
                        "urgency_button_level": None,
                        "sample_interval_sec": sample_interval_min * 60,
                        "signal_quality_score": round(quality, 3),
                        "calibration_status": calibr,
                        "battery_level_pct": round(lp.battery, 2),
                        "device_id": lp.device_id,
                        "firmware_version": lp.firmware,
                        "is_imputed": is_imputed,
                        "missing_reason": missing_reason,
                    }
                )
                day_snapshot_count += 1

                if step % freq_sensor_every == 0:
                    snap_seq[pid] += 1
                    snapshot_rows.append(
                        {
                            "snapshot_id": make_id("S", pid, ts + timedelta(seconds=1), snap_seq[pid]),
                            "patient_id": pid,
                            "event_id": None,
                            "snapshot_ts": to_iso(ts + timedelta(seconds=1)),
                            "timezone": lp.timezone_name,
                            "sensor_type": "frequency_sensor",
                            "current_bladder_volume_ml": None,
                            "percentage_bladder_volume": None,
                            "counter_urination": lp.counter_urination,
                            "urgency_button_level": None,
                            "sample_interval_sec": sample_interval_min * 60,
                            "signal_quality_score": round(float(clamp(rng.normal(0.91, 0.07), 0.0, 1.0)), 3),
                            "calibration_status": "valid",
                            "battery_level_pct": round(lp.battery, 2),
                            "device_id": lp.device_id,
                            "firmware_version": lp.firmware,
                            "is_imputed": 0,
                            "missing_reason": "none",
                        }
                    )
                    day_snapshot_count += 1

            if leak_cnt == 0:
                leak_freq = 0
            elif leak_cnt == 1:
                leak_freq = 1
            elif leak_cnt <= 3:
                leak_freq = 2
            else:
                leak_freq = 3

            if urg_press_cnt == 0:
                urgency_freq = 0
            elif urg_press_cnt <= 2:
                urgency_freq = 1
            elif urg_press_cnt <= 5:
                urgency_freq = 2
            elif urg_press_cnt <= 8:
                urgency_freq = 3
            else:
                urgency_freq = 4

            avg_u = round(float(np.mean(event_urgency_levels)), 3) if event_urgency_levels else None
            max_u = int(max(event_urgency_levels)) if event_urgency_levels else None
            completeness = round(float(clamp(100.0 * (1.0 - missing_volume_snaps / max(1, steps_per_day)), 0.0, 100.0)), 2)
            sleep_start = datetime.combine(d, time(22, int(rng.integers(0, 46)), tzinfo=timezone.utc))
            sleep_end = datetime.combine(d + timedelta(days=1), time(6, int(rng.integers(0, 46)), tzinfo=timezone.utc))

            daily_rows.append(
                {
                    "patient_id": pid,
                    "date": d.isoformat(),
                    "timezone": lp.timezone_name,
                    "daily_urin_cnt": daily_void_cnt,
                    "night_urin_cnt": min(night_cnt, daily_void_cnt),
                    "urin_leakage_freq": leak_freq,
                    "urgency_freq": urgency_freq,
                    "freq_daytime": str(rng.choice(["morning", "afternoon", "evening", "night"])),
                    "liters_per_day": round(liters, 2),
                    "voided_volume_total_ml": round(voided_total, 2),
                    "leak_events_cnt": leak_cnt,
                    "avg_urgency_level": avg_u,
                    "max_urgency_level": max_u,
                    "sleep_start_ts": to_iso(sleep_start),
                    "sleep_end_ts": to_iso(sleep_end),
                    "longest_time_without_toilet_min": int(clamp(float(longest_without_toilet), 0.0, 1440.0)),
                    "snapshot_count": day_snapshot_count,
                    "event_count": day_event_count,
                    "data_completeness_pct": completeness,
                }
            )

            reason = None
            rec = None
            if completeness < 80.0:
                reason, rec = "low_data_quality", "no_action"
            elif leak_cnt >= 2:
                reason, rec = "recurrent_leak", "pelvic_floor_exercise"
            elif urg_press_cnt >= 4:
                reason, rec = "repeated_urgency", "schedule_voiding"
            elif max_fullness_pct >= 88.0 and daily_void_cnt >= 8:
                reason, rec = "high_fullness", "void_now"
            elif night_cnt >= 2:
                reason, rec = "nocturia_pattern", "seek_clinical_followup"

            if reason and rec:
                ts = datetime.combine(d, time(int(rng.integers(7, 22)), int(rng.integers(0, 60)), tzinfo=timezone.utc))
                event_seq[pid] += 1
                rec_event_id = make_id("E", pid, ts, event_seq[pid])
                day_event_count += 1
                event_rows.append(
                    {
                        "event_id": rec_event_id,
                        "patient_id": pid,
                        "assessment_id": aid,
                        "event_ts": to_iso(ts),
                        "timezone": lp.timezone_name,
                        "event_type": "recommendation",
                        "urgency_level": None,
                        "pre_event_bladder_volume_ml": None,
                        "post_event_bladder_volume_ml": None,
                        "voided_volume_ml": None,
                        "leak_estimated_volume_ml": None,
                        "time_without_toilet_min": None,
                        "context_location": None,
                        "toilet_access_level": None,
                        "trigger_source": str(rng.choice(triggers)),
                        "source": "ml_generated",
                        "confidence_score": round(float(clamp(rng.normal(0.81, 0.09), 0.0, 1.0)), 3),
                        "is_imputed": 0,
                        "missing_reason": "none",
                    }
                )

                rec_seq[pid] += 1
                rid = make_id("R", pid, ts, rec_seq[pid])
                accepted = int(rng.random() < 0.65)
                action = str(rng.choice(["voided", "partial", "delayed"], p=[0.64, 0.18, 0.18])) if accepted == 1 else str(rng.choice(["ignored", "none"], p=[0.8, 0.2]))
                action_ts = ts + timedelta(minutes=int(rng.integers(5, 180)))
                p24 = clamp(0.33 + (0.12 if accepted == 1 else -0.06) + (0.08 if rec == "void_now" else 0.0), 0.05, 0.95)
                p7 = clamp(0.45 + (0.12 if accepted == 1 else -0.06) + (0.06 if rec in {"schedule_voiding", "pelvic_floor_exercise"} else 0.0), 0.05, 0.95)
                rec_rows.append(
                    {
                        "recommendation_id": rid,
                        "patient_id": pid,
                        "rec_ts": to_iso(ts),
                        "timezone": lp.timezone_name,
                        "event_id": rec_event_id,
                        "assessment_id": aid,
                        "generated_recommendation": rec,
                        "reason_code": reason,
                        "model_name": "rule_policy_v1",
                        "model_version": "0.1.0",
                        "policy_version": "0.1.0",
                        "confidence_score": round(float(clamp(rng.normal(0.81, 0.08), 0.0, 1.0)), 3),
                        "accepted_flag": accepted,
                        "action_taken": action,
                        "action_ts": to_iso(action_ts),
                        "outcome_improved_24h": int(rng.random() < p24),
                        "outcome_improved_7d": int(rng.random() < p7),
                    }
                )

            daily_rows[-1]["event_count"] = day_event_count

    return event_rows, snapshot_rows, daily_rows, rec_rows


def build_manifest(
    schema_version: str,
    seed: int,
    n_patients: int,
    start: date,
    end: date,
    train_ratio: float,
    val_ratio: float,
) -> list[dict[str, Any]]:
    test_ratio = round(1.0 - train_ratio - val_ratio, 10)
    qa = "passed" if abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-9 else "warning"
    return [
        {
            "dataset_version": f"synthetic-{datetime.now(tz=timezone.utc).strftime('%Y%m%d-%H%M%S')}",
            "schema_version": schema_version,
            "generator_version": "0.1.0",
            "generation_ts": to_iso(datetime.now(tz=timezone.utc)),
            "random_seed": seed,
            "scenario_id": "default_oab_simulation",
            "scenario_description": "Hybrid profile + event/sensor simulation baseline scenario.",
            "patient_count": n_patients,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "qa_status": qa,
            "qa_report_path": None,
            "generated_by": "generate.py",
        }
    ]


def write_tables(out_dir: Path, tables: dict[str, pd.DataFrame]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate synthetic bladder dataset from schema_v2.yaml")
    p.add_argument("--schema", type=Path, default=Path("schema_v2.yaml"))
    p.add_argument("--output-dir", type=Path, default=Path("generated_data"))
    p.add_argument("--num-patients", type=int, default=250)
    p.add_argument("--days", type=int, default=90)
    p.add_argument("--start-date", type=str, default="2026-01-01")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-ratio", type=float, default=0.70)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--sample-interval-min", type=int, default=30)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_patients < 1 or args.days < 1 or args.sample_interval_min < 1:
        raise ValueError("num-patients, days, and sample-interval-min must be >= 1")
    if args.train_ratio <= 0 or args.val_ratio <= 0 or (args.train_ratio + args.val_ratio) >= 1:
        raise ValueError("train-ratio and val-ratio must be >0 and sum to <1")

    schema = load_schema(args.schema)
    cols = table_columns(schema)
    start = datetime.strptime(args.start_date, "%Y-%m-%d").date()
    end = start + timedelta(days=args.days - 1)
    rng = np.random.default_rng(args.seed)

    patient_rows, latent = generate_patient_profile(rng, start, args.num_patients, args.train_ratio, args.val_ratio)
    assessment_rows = generate_assessments(rng, latent, start, args.days)
    event_rows, snapshot_rows, daily_rows, rec_rows = generate_temporal_data(
        rng, latent, assessment_rows, start, args.days, args.sample_interval_min
    )
    manifest_rows = build_manifest(str(schema.get("schema_version", "2.0.0")), args.seed, args.num_patients, start, end, args.train_ratio, args.val_ratio)

    tables = {
        "patient_profile": align(patient_rows, cols["patient_profile"]),
        "clinical_assessment": align(assessment_rows, cols["clinical_assessment"]),
        "bladder_event": align(event_rows, cols["bladder_event"]),
        "sensor_snapshot": align(snapshot_rows, cols["sensor_snapshot"]),
        "daily_summary": align(daily_rows, cols["daily_summary"]),
        "recommendation_log": align(rec_rows, cols["recommendation_log"]),
        "dataset_manifest": align(manifest_rows, cols["dataset_manifest"]),
    }
    write_tables(args.output_dir, tables)
    print(f"Generated dataset in: {args.output_dir}")
    for name, df in tables.items():
        print(f"{name}: {len(df)} rows")


if __name__ == "__main__":
    main()
