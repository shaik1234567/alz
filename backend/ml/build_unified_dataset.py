"""
Build a unified, schema-consistent training set for the tabular ensemble.

The problem this solves
-----------------------
No single public dataset has every field our inference encoder
(`feature_engineering.encode_patient`) expects. The real clinic dataset
(rabieelkharoua, 2,149 patients) has demographics / lifestyle / medical
history / MMSE / symptoms, but NO CDR, brain volumes (nWBV/eTIV/ASF),
SES, APOE4, or longitudinal visits. OASIS has exactly those, but for
different people.

The strategy (as designed with the user)
-----------------------------------------
1. Use the REAL clinic rows as the backbone — every lifestyle / medical /
   cognitive field comes straight from real data.
2. Learn the real statistical relationships from OASIS:
      CDR   | MMSE            (empirical conditional distribution)
      nWBV ~ Age + CDR        (linear fit + real residual noise)
      eTIV | sex              (real mean/std by sex)
      ASF  ~ 1/eTIV           (near-deterministic physical relationship)
      SES   distribution      (empirical, mildly tied to education)
   Then SIMULATE each clinic patient's missing fields by SAMPLING from
   those real relationships, conditioned on that patient's real values.
   => correlations match reality instead of being random noise.
3. Derive a 4-class severity label from the real MMSE + Diagnosis +
   FunctionalAssessment (standard clinical MMSE bands), so the target
   matches the MRI/fusion 4-class space (NonDemented..Moderate).
4. Construct a real `PatientData` object per row and run the ACTUAL
   `encode_patient()` on it, so the training feature vector is identical
   to what inference produces. No schema drift possible.

Outputs
-------
  data/unified_training.csv    (34 features + severity label + severity_name)
  backend/ml/saved_models/sim_params.json   (learned sim params, for audit)

Run from project root:
    python -m backend.ml.build_unified_dataset
"""

from __future__ import annotations
import json
import numpy as np
import pandas as pd
from pathlib import Path

from backend.ml.schemas import PatientData, VisitRecord
from backend.ml.feature_engineering import encode_patient, TABULAR_FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[2]
CLINIC_CSV = ROOT / "data" / "alzheimers_disease_data.csv"
OASIS_LONG = ROOT / "data" / "oasis" / "oasis_longitudinal.csv"
OASIS_CROSS = ROOT / "data" / "oasis" / "oasis_cross-sectional.csv"
OUT_CSV = ROOT / "data" / "unified_training.csv"
SAVE_DIR = ROOT / "backend" / "ml" / "saved_models"
SIM_PARAMS = SAVE_DIR / "sim_params.json"

SEVERITY_NAMES = ["NonDemented", "VeryMild", "Mild", "Moderate"]
RNG = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# 1. Learn real relationships from OASIS
# ---------------------------------------------------------------------------

def load_oasis() -> pd.DataFrame:
    """Merge OASIS longitudinal + cross-sectional into one tidy frame."""
    lo = pd.read_csv(OASIS_LONG).rename(columns={"M/F": "sex", "EDUC": "educ"})
    cx = pd.read_csv(OASIS_CROSS).rename(columns={"M/F": "sex", "Educ": "educ"})
    cols = ["sex", "Age", "educ", "SES", "MMSE", "CDR", "eTIV", "nWBV", "ASF"]
    both = pd.concat([lo[cols], cx[cols]], ignore_index=True)
    both = both.dropna(subset=["MMSE", "CDR", "eTIV", "nWBV", "ASF"])
    return both


def learn_sim_params(oa: pd.DataFrame) -> dict:
    """Fit the conditional relationships we will sample from."""
    params: dict = {}

    # --- CDR | MMSE band : empirical conditional distribution ---
    # MMSE bands chosen on standard clinical cut-offs.
    bands = [(-1, 13), (13, 20), (20, 24), (24, 31)]  # [lo, hi)
    cdr_levels = [0.0, 0.5, 1.0, 2.0]
    cdr_given_mmse = {}
    for i, (lo, hi) in enumerate(bands):
        sub = oa[(oa.MMSE >= lo) & (oa.MMSE < hi)]
        if len(sub) < 5:
            # fall back to a sensible prior for sparse bands
            probs = {0.0: .05, 0.5: .15, 1.0: .5, 2.0: .3}[0.0] if False else None
        counts = sub.CDR.value_counts(normalize=True).to_dict()
        dist = [counts.get(c, 0.0) for c in cdr_levels]
        if sum(dist) == 0:
            dist = [0.05, 0.15, 0.5, 0.3]
        dist = [d / sum(dist) for d in dist]
        cdr_given_mmse[i] = dist
    params["cdr_bands"] = bands
    params["cdr_levels"] = cdr_levels
    params["cdr_given_mmse"] = cdr_given_mmse

    # --- nWBV ~ Age + CDR (linear) with real residual std ---
    X = np.column_stack([oa.Age.values, oa.CDR.values, np.ones(len(oa))])
    coef, *_ = np.linalg.lstsq(X, oa.nWBV.values, rcond=None)
    resid = oa.nWBV.values - X @ coef
    params["nwbv_coef"] = coef.tolist()           # [age, cdr, intercept]
    params["nwbv_resid_std"] = float(resid.std())

    # --- eTIV | sex : mean/std ---
    params["etiv_by_sex"] = {
        s: [float(oa[oa.sex == s].eTIV.mean()), float(oa[oa.sex == s].eTIV.std())]
        for s in ["M", "F"]
    }

    # --- ASF ~ k / eTIV  (ASF * eTIV is near-constant in OASIS) ---
    params["asf_k"] = float((oa.ASF * oa.eTIV).mean())
    params["asf_resid_std"] = float((oa.ASF - params["asf_k"] / oa.eTIV).std())

    # --- SES distribution (1-5) tied loosely to education tertile ---
    ses = oa.SES.dropna()
    params["ses_probs"] = [float((ses == k).mean()) for k in [1, 2, 3, 4, 5]]

    # --- MMSE decline rate (points/yr) by CDR, from longitudinal subjects ---
    lo = pd.read_csv(OASIS_LONG).rename(columns={"Subject ID": "sid"})
    slopes_by_cdr: dict = {0.0: [], 0.5: [], 1.0: [], 2.0: []}
    for sid, g in lo.dropna(subset=["MMSE"]).groupby("sid"):
        if len(g) < 2:
            continue
        g = g.sort_values("MR Delay")
        yrs = g["MR Delay"].values / 365.25
        if yrs.max() - yrs.min() < 0.3:
            continue
        slope = np.polyfit(yrs, g["MMSE"].values, 1)[0]  # MMSE points / year
        base_cdr = float(g["CDR"].iloc[0]) if not np.isnan(g["CDR"].iloc[0]) else 0.5
        base_cdr = min(cdr_levels, key=lambda c: abs(c - base_cdr))
        slopes_by_cdr.setdefault(base_cdr, []).append(slope)
    params["mmse_slope_by_cdr"] = {
        str(c): [float(np.mean(v)) if v else -0.5, float(np.std(v)) if len(v) > 1 else 1.0]
        for c, v in slopes_by_cdr.items()
    }
    return params


# ---------------------------------------------------------------------------
# 2. Samplers (all conditioned on real per-patient values)
# ---------------------------------------------------------------------------

def sample_cdr(mmse: float, p: dict) -> float:
    for i, (lo, hi) in enumerate(p["cdr_bands"]):
        if lo <= mmse < hi:
            return float(RNG.choice(p["cdr_levels"], p=p["cdr_given_mmse"][str(i)]
                                    if str(i) in p["cdr_given_mmse"] else p["cdr_given_mmse"][i]))
    return 0.0


def sample_brain(age: float, cdr: float, sex: str, p: dict) -> tuple[float, float, float]:
    a, c, b = p["nwbv_coef"]
    nwbv = a * age + c * cdr + b + RNG.normal(0, p["nwbv_resid_std"])
    nwbv = float(np.clip(nwbv, 0.60, 0.90))
    mu, sd = p["etiv_by_sex"].get(sex, p["etiv_by_sex"]["F"])
    etiv = float(np.clip(RNG.normal(mu, sd), 1100, 2100))
    asf = float(p["asf_k"] / etiv + RNG.normal(0, p["asf_resid_std"]))
    return nwbv, etiv, asf


def sample_ses(educ_level: int, p: dict) -> int:
    # Higher education nudges SES toward 1-2 (OASIS: lower SES number = higher status)
    probs = np.array(p["ses_probs"], dtype=float)
    shift = np.array([1.15, 1.05, 1.0, 0.95, 0.85]) ** (educ_level - 1.5)
    probs = probs * shift
    probs /= probs.sum()
    return int(RNG.choice([1, 2, 3, 4, 5], p=probs))


def sample_apoe4(family_history: int, diagnosis: int) -> int:
    # General population ~ 0:0.75 / 1:0.21 / 2:0.04; carriers enriched in AD.
    if diagnosis or family_history:
        probs = [0.50, 0.38, 0.12]
    else:
        probs = [0.78, 0.19, 0.03]
    return int(RNG.choice([0, 1, 2], p=probs))


def simulate_visits(mmse_now: float, cdr: float, p: dict) -> list[VisitRecord]:
    """Back-project 2-3 prior visits using OASIS-derived decline rate."""
    slope_mu, slope_sd = p["mmse_slope_by_cdr"].get(
        str(min([0.0, 0.5, 1.0, 2.0], key=lambda c: abs(c - cdr))), [-0.5, 1.0]
    )
    n_prior = int(RNG.integers(2, 4))            # 2 or 3 prior visits
    gaps_days = sorted(RNG.integers(150, 400, size=n_prior))  # spacing back in time
    visits: list[VisitRecord] = []
    total_back = 0
    slope_per_day = (slope_mu / 365.25)          # points/day (usually negative)
    for gap in gaps_days:
        total_back += int(gap)
        # older visit had HIGHER mmse if declining (slope negative)
        mmse_then = mmse_now - slope_per_day * (-total_back)
        mmse_then = float(np.clip(mmse_then + RNG.normal(0, 0.8), 0, 30))
        visits.append(VisitRecord(mmse=round(mmse_then, 1), cdr=cdr,
                                  date_offset_days=0))
    # assign increasing offsets from oldest -> newest (baseline = 0)
    max_back = total_back
    for v, gap_from_oldest in zip(visits, np.cumsum([0] + list(gaps_days[:-1]))):
        v.date_offset_days = int(gap_from_oldest)
    return visits


# ---------------------------------------------------------------------------
# 3. Severity label from real clinical values
# ---------------------------------------------------------------------------

def derive_severity(mmse: float, diagnosis: int, functional: float, adl: float) -> int:
    """4-class severity grounded in standard MMSE bands, gated by diagnosis."""
    if mmse >= 24:
        sev = 0 if diagnosis == 0 else 1        # diagnosed but high MMSE => VeryMild
    elif mmse >= 20:
        sev = 1
    elif mmse >= 13:
        sev = 2
    else:
        sev = 3
    # Strong functional impairment can push one band worse.
    if functional <= 3 and adl <= 3 and sev < 3:
        sev += 1
    return sev


# ---------------------------------------------------------------------------
# 4. Field mappers (clinic -> PatientData)
# ---------------------------------------------------------------------------

def educ_years(level: int) -> int:
    return {0: 8, 1: 12, 2: 16, 3: 20}.get(int(level), 12)


def alcohol_cat(units_per_week: float) -> str:
    if units_per_week < 1:
        return "never"
    if units_per_week <= 7:
        return "occasional"
    return "regular"


def build() -> None:
    print("=" * 60)
    print("BUILDING UNIFIED TRAINING SET")
    print("=" * 60)

    clinic = pd.read_csv(CLINIC_CSV)
    oa = load_oasis()
    print(f"Clinic rows: {len(clinic)}   OASIS rows: {len(oa)}")

    p = learn_sim_params(oa)
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    SIM_PARAMS.write_text(json.dumps(p, indent=2))
    print(f"Learned sim params -> {SIM_PARAMS.name}")

    # DRAWS_PER_PATIENT: each real patient yields several full-modality samples
    # that differ only in the SIMULATED fields (CDR, brain volumes, visits, …).
    # This is data augmentation over the simulation uncertainty — grounded in
    # one real patient — and train_tabular_unified splits BY PatientID so these
    # draws never leak across train/test.
    DRAWS_PER_PATIENT = 4

    rows = []
    labels = []
    pids = []
    for _, r in clinic.iterrows():
      for _draw in range(DRAWS_PER_PATIENT):
        sex = "M" if int(r.Gender) == 0 else "F"     # dataset: 0=Male, 1=Female
        mmse = float(r.MMSE)
        cdr = sample_cdr(mmse, p)
        nwbv, etiv, asf = sample_brain(float(r.Age), cdr, sex, p)
        ses = sample_ses(int(r.EducationLevel), p)
        apoe4 = sample_apoe4(int(r.FamilyHistoryAlzheimers), int(r.Diagnosis))
        sleep_q5 = int(np.clip(round((float(r.SleepQuality) - 4) / 6 * 4) + 1, 1, 5))
        sleep_hrs = float(np.clip(5.5 + (float(r.SleepQuality) - 4) * 0.35
                                  + RNG.normal(0, 0.4), 4, 9))
        # social & cognitive engagement conditioned on real depression/education
        social = RNG.choice(
            ["isolated", "moderate", "active"],
            p=[0.5, 0.3, 0.2] if int(r.Depression) else [0.2, 0.4, 0.4],
        )
        cog_engage = bool(RNG.random() < (0.3 + 0.12 * int(r.EducationLevel)))
        sev = derive_severity(mmse, int(r.Diagnosis),
                              float(r.FunctionalAssessment), float(r.ADL))
        living = RNG.choice(
            ["alone", "family", "facility"],
            p=[0.15, 0.35, 0.50] if sev >= 2 else [0.35, 0.55, 0.10],
        )

        pd_obj = PatientData(
            age=int(r.Age), gender=sex, education_years=educ_years(int(r.EducationLevel)),
            ses=ses, mmse=mmse, cdr=cdr, nwbv=nwbv, etiv=etiv, asf=asf,
            family_history=bool(r.FamilyHistoryAlzheimers), apoe4_alleles=apoe4,
            diabetes=bool(r.Diabetes), hypertension=bool(r.Hypertension),
            cardiovascular_disease=bool(r.CardiovascularDisease),
            head_injury=bool(r.HeadInjury), depression=bool(r.Depression),
            physical_activity_days_per_week=int(np.clip(round(float(r.PhysicalActivity)), 0, 7)),
            diet_quality_score=float(r.DietQuality),
            alcohol_use=alcohol_cat(float(r.AlcoholConsumption)),
            smoking_status="current" if int(r.Smoking) else "never",
            sleep_hours=sleep_hrs, sleep_quality=sleep_q5,
            social_activity=str(social), cognitive_engagement=cog_engage,
            living_situation=str(living),
            urban_pollution_level=int(RNG.integers(1, 6)),
            visit_history=simulate_visits(mmse, cdr, p),
        )
        rows.append(encode_patient(pd_obj))
        labels.append(sev)
        pids.append(int(r.PatientID))

    X = np.vstack(rows)
    y = np.array(labels)
    out = pd.DataFrame(X, columns=TABULAR_FEATURE_NAMES)
    out["severity"] = y
    out["severity_name"] = [SEVERITY_NAMES[i] for i in y]
    out["patient_id"] = pids          # for group-aware (leak-free) splitting
    out.to_csv(OUT_CSV, index=False)

    print(f"\nFeature matrix: {X.shape}  ->  {OUT_CSV}")
    print("Severity distribution:")
    for i, name in enumerate(SEVERITY_NAMES):
        n = int((y == i).sum())
        print(f"  {i} {name:<12} {n:5d}  ({n/len(y)*100:4.1f}%)")
    print("\nDone.")


if __name__ == "__main__":
    build()
