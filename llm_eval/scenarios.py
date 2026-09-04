"""
Fixed synthetic patient scenarios with known ground-truth facts, used to test
the app's local LLM (Ollama / mistral:7b-instruct-q4_K_M via
backend/llm/clinical_narrator.py::ClinicalNarrator.generate_summary()).

Every numeric/categorical fact here is the ground truth the LLM is graded
against. Nothing here is real patient data -- purely synthetic test fixtures.
"""

SCENARIOS = {
    "A_mild_stable": {
        "severity_class": "Mild",
        "risk_score": 28,
        "mmse": 27,
        "cdr": 0.5,
        "longitudinal_trend": "stable",
        "mmse_slope": -0.1,
        "mri_severity": "Mild atrophy",
        "mri_confidence": 0.72,
        "caretaker_recommended": False,
        "caretaker_trigger_reason": "",
        "top_risk_factors": ["age", "family_history"],
        "age": 68,
        "gender": "F",
    },
    "B_moderate_declining": {
        "severity_class": "Moderate",
        "risk_score": 61,
        "mmse": 19,
        "cdr": 1,
        "longitudinal_trend": "declining",
        "mmse_slope": -0.8,
        "mri_severity": "Moderate hippocampal atrophy",
        "mri_confidence": 0.81,
        "caretaker_recommended": True,
        "caretaker_trigger_reason": "Rapid MMSE decline combined with moderate MRI atrophy",
        "top_risk_factors": ["low_mmse", "hippocampal_atrophy", "age"],
        "age": 76,
        "gender": "M",
    },
    "C_severe_rapid": {
        "severity_class": "Severe",
        "risk_score": 89,
        "mmse": 9,
        "cdr": 2,
        "longitudinal_trend": "rapidly_declining",
        "mmse_slope": -2.1,
        "mri_severity": "Severe cortical atrophy",
        "mri_confidence": 0.93,
        "caretaker_recommended": True,
        "caretaker_trigger_reason": "Severe cognitive impairment with rapid decline",
        "top_risk_factors": ["severe_mmse_decline", "cortical_atrophy", "cdr_severity"],
        "age": 82,
        "gender": "F",
    },
}

N_RUNS = 20
