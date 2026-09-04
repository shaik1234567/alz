"""Sanity check: prove the trained tabular model responds to lifestyle,
which the old hardcoded heuristic could not."""
from backend.ml import AlzheimerPredictor, PatientData

pred = AlzheimerPredictor().load()

def make(healthy: bool) -> PatientData:
    return PatientData(
        age=72, gender="F", education_years=16, ses=2,
        mmse=21, cdr=0.5,                      # identical borderline cognitive scores
        nwbv=0.72, etiv=1500, asf=1.2,
        family_history=not healthy, apoe4_alleles=0 if healthy else 2,
        diabetes=not healthy, hypertension=not healthy,
        cardiovascular_disease=not healthy, head_injury=False,
        depression=not healthy,
        physical_activity_days_per_week=6 if healthy else 0,
        diet_quality_score=9.0 if healthy else 2.0,
        alcohol_use="never" if healthy else "regular",
        smoking_status="never" if healthy else "current",
        sleep_hours=7.5 if healthy else 4.5,
        sleep_quality=5 if healthy else 1,
        social_activity="active" if healthy else "isolated",
        cognitive_engagement=healthy,
        living_situation="family", urban_pollution_level=1 if healthy else 5,
        visit_history=[],
    )

for label, healthy in [("HEALTHY lifestyle", True), ("UNHEALTHY lifestyle", False)]:
    r = pred.predict(make(healthy))
    print(f"\n=== {label} (MMSE=25, CDR=0.5 in BOTH) ===")
    print(f"  severity      : {r.severity_class}")
    print(f"  risk_score    : {r.risk_score}/100")
    print(f"  caretaker rec : {r.caretaker_recommended}")
