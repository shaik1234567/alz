"""
Caretaker matching algorithm — ranks caretakers for a patient.

Scoring factors (Rapido-style):
  1. Distance (closer = better)
  2. Criteria overlap (patient requirements vs caretaker services)
  3. Experience with dementia
  4. Years of experience
  5. Rating
  6. Price (lower = better, patient controls weight)
  7. Availability
"""

import math
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import select

from ..database import get_db
from ..models import User, CaretakerProfile, PatientProfile, Match, Prediction
from ..auth import require_patient
from ..schemas_api import CaretakerPublicResponse, MatchRequest, MatchResponse

router = APIRouter(prefix="/api/match", tags=["Matching"])


# ------------------------------------------------------------------
# Clinical care plan — derives the level of care a patient needs from
# their latest prediction. This is what makes matching "smart": we rank
# caretakers against the patient's actual clinical picture, not generically.
# ------------------------------------------------------------------

# Services considered essential at each care level.
CARE_LEVELS = {
    "specialized": {
        "label": "Specialised dementia care",
        "need_dementia": True,
        "min_experience": 8,
        "key_services": ["medication_management", "personal_hygiene",
                         "overnight_care", "behavioural_management", "mobility_assistance"],
    },
    "assisted": {
        "label": "Assisted daily care",
        "need_dementia": True,
        "min_experience": 4,
        "key_services": ["medication_management", "meal_preparation",
                         "mobility_assistance", "companionship"],
    },
    "companion": {
        "label": "Companion & monitoring",
        "need_dementia": False,
        "min_experience": 0,
        "key_services": ["companionship", "meal_preparation", "transport"],
    },
}


def derive_care_plan(pred: Optional[Prediction]) -> dict:
    """Map the latest prediction to a required care level + a plain-English note."""
    if pred is None:
        level = "companion"
        note = "No assessment yet — showing general caregivers. Run a prediction for a tailored match."
    else:
        sev = (pred.severity_class or "").lower()
        trend = (pred.longitudinal_trend or "")
        if sev == "moderate" or pred.caretaker_recommended or trend == "rapidly_declining":
            level = "specialized"
        elif sev == "mild" or trend == "declining":
            level = "assisted"
        else:
            level = "companion"
        bits = [f"assessment: {pred.severity_class}"]
        if trend in ("declining", "rapidly_declining"):
            bits.append(trend.replace("_", " "))
        if pred.caretaker_recommended:
            bits.append("caretaker recommended")
        note = ("Based on your " + ", ".join(bits) +
                f", we prioritised {CARE_LEVELS[level]['label'].lower()}.")
    plan = dict(CARE_LEVELS[level])
    plan["level"] = level
    plan["note"] = note
    return plan


# ------------------------------------------------------------------
# Haversine distance
# ------------------------------------------------------------------

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return R * 2 * math.asin(math.sqrt(a))


# ------------------------------------------------------------------
# Match score calculation
# ------------------------------------------------------------------

def compute_match(
    patient: PatientProfile,
    caretaker: CaretakerProfile,
    care_plan: dict,
    patient_lat: Optional[float],
    patient_lon: Optional[float],
):
    """
    Prediction-aware match scoring. Returns (score_0_100, [reasons]).
    The weighting shifts with the patient's required care level — e.g. for a
    'specialized' patient, dementia training and the key clinical services
    matter far more than for a 'companion'-level patient.
    """
    score = 0.0
    reasons: List[str] = []
    offers = set(caretaker.services_offered or [])
    refuses = set(caretaker.services_refused or [])
    key = set(care_plan["key_services"])

    # 1. Clinical-service coverage (max 34) — the services THIS patient needs.
    covered = key & offers
    missing = key & refuses
    coverage = (len(covered) - 1.5 * len(missing)) / max(1, len(key))
    score += max(0, 34 * coverage)
    if covered:
        pretty = ", ".join(sorted(c.replace("_", " ") for c in covered)[:3])
        reasons.append(f"Offers {pretty} you may need")
    if missing:
        reasons.append(f"⚠ Does not offer {', '.join(m.replace('_',' ') for m in missing)}")

    # 2. Dementia specialisation (max 22 when needed, 6 when not).
    if caretaker.specializes_in_dementia:
        score += 22 if care_plan["need_dementia"] else 6
        if care_plan["need_dementia"]:
            reasons.append(f"Dementia specialist — fits your {care_plan['level']} care level")
    elif care_plan["need_dementia"]:
        reasons.append("⚠ Not a dementia specialist")

    # 3. Experience vs the level's minimum (max 14).
    need_exp = care_plan["min_experience"]
    if caretaker.years_experience >= max(1, need_exp):
        score += min(14, 6 + caretaker.years_experience)
        reasons.append(f"{caretaker.years_experience} yrs experience")
    else:
        score += caretaker.years_experience
        if need_exp:
            reasons.append(f"⚠ Below the {need_exp}+ yrs typically needed")

    # 4. Rating (max 12).
    if caretaker.total_reviews > 0:
        score += (caretaker.average_rating / 5.0) * 12
        if caretaker.average_rating >= 4.5:
            reasons.append(f"Highly rated {caretaker.average_rating}★ ({caretaker.total_reviews})")

    # 5. Distance (max 12).
    if patient_lat and patient_lon and caretaker.latitude and caretaker.longitude:
        dist = haversine_km(patient_lat, patient_lon, caretaker.latitude, caretaker.longitude)
        if dist <= caretaker.max_travel_km:
            score += max(0, 12 * (1 - dist / caretaker.max_travel_km))
            reasons.append(f"{round(dist,1)} km away")

    # 6. Availability (max 6).
    if caretaker.available:
        score += 6

    return round(min(score, 100.0), 1), reasons


def criteria_met(patient: PatientProfile, caretaker: CaretakerProfile) -> list:
    patient_needs = set((patient.care_requirements or {}).keys())
    caretaker_offers = set(caretaker.services_offered or [])
    return list(patient_needs & caretaker_offers)


# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------

@router.get("/caretakers", response_model=List[CaretakerPublicResponse])
def find_caretakers(
    current_user: User = Depends(require_patient),
    db: Session = Depends(get_db),
    lat: Optional[float] = None,
    lon: Optional[float] = None,
):
    """
    Return a ranked list of available caretakers for the current patient.
    Pass ?lat=XX&lon=YY for distance-aware ranking.
    """
    patient_profile = db.scalars(
        select(PatientProfile).where(PatientProfile.user_id == current_user.id)
    ).first()

    latest_pred = db.scalars(
        select(Prediction).where(Prediction.patient_id == patient_profile.id)
        .order_by(Prediction.created_at.desc())
    ).first()
    care_plan = derive_care_plan(latest_pred)

    caretakers = db.scalars(
        select(CaretakerProfile).where(CaretakerProfile.available == True)
    ).all()

    results = []
    for ct in caretakers:
        dist = None
        if lat and lon and ct.latitude and ct.longitude:
            dist = haversine_km(lat, lon, ct.latitude, ct.longitude)
            if dist > ct.max_travel_km:
                continue  # outside range

        match_score, reasons = compute_match(patient_profile, ct, care_plan, lat, lon)
        results.append(CaretakerPublicResponse(
            id=ct.id,
            user_id=ct.user_id,
            full_name=ct.user.full_name,
            bio=ct.bio,
            years_experience=ct.years_experience,
            hourly_rate=ct.hourly_rate,
            daily_rate=ct.daily_rate,
            available=ct.available,
            city=ct.city,
            max_travel_km=ct.max_travel_km,
            services_offered=ct.services_offered,
            services_refused=ct.services_refused,
            specializes_in_dementia=ct.specializes_in_dementia,
            certifications=ct.certifications,
            average_rating=ct.average_rating,
            total_reviews=ct.total_reviews,
            distance_km=round(dist, 1) if dist else None,
            match_score=match_score,
            match_reasons=reasons,
        ))

    # Sort by match score descending
    results.sort(key=lambda x: x.match_score or 0, reverse=True)
    return results


@router.get("/care-plan")
def get_care_plan(current_user: User = Depends(require_patient), db: Session = Depends(get_db)):
    """Return the patient's derived care level + note, for the matching banner."""
    patient_profile = db.scalars(
        select(PatientProfile).where(PatientProfile.user_id == current_user.id)
    ).first()
    latest_pred = db.scalars(
        select(Prediction).where(Prediction.patient_id == patient_profile.id)
        .order_by(Prediction.created_at.desc())
    ).first()
    plan = derive_care_plan(latest_pred)
    return {"level": plan["level"], "label": plan["label"], "note": plan["note"],
            "key_services": plan["key_services"]}


@router.post("/request", response_model=MatchResponse, status_code=201)
def request_caretaker(
    body: MatchRequest,
    current_user: User = Depends(require_patient),
    db: Session = Depends(get_db),
):
    """Patient sends a caretaker request."""
    patient_profile = db.scalars(
        select(PatientProfile).where(PatientProfile.user_id == current_user.id)
    ).first()
    caretaker = db.get(CaretakerProfile, body.caretaker_id)
    if not caretaker:
        raise HTTPException(status_code=404, detail="Caretaker not found")

    # Prevent duplicate pending requests
    existing = db.scalars(
        select(Match).where(
            Match.patient_id == patient_profile.id,
            Match.caretaker_id == caretaker.id,
            Match.status == "pending",
        )
    ).first()
    if existing:
        raise HTTPException(status_code=409, detail="Request already pending")

    latest_pred = db.scalars(
        select(Prediction).where(Prediction.patient_id == patient_profile.id)
        .order_by(Prediction.created_at.desc())
    ).first()
    score, _reasons = compute_match(patient_profile, caretaker,
                                    derive_care_plan(latest_pred), None, None)
    met = criteria_met(patient_profile, caretaker)

    match = Match(
        patient_id=patient_profile.id,
        caretaker_id=caretaker.id,
        match_score=score,
        patient_criteria_met=met,
        notes=body.notes,
    )
    db.add(match)
    db.commit()
    db.refresh(match)
    return match


@router.get("/my-requests", response_model=List[MatchResponse])
def my_requests(current_user: User = Depends(require_patient), db: Session = Depends(get_db)):
    patient_profile = db.scalars(
        select(PatientProfile).where(PatientProfile.user_id == current_user.id)
    ).first()
    return db.scalars(
        select(Match).where(Match.patient_id == patient_profile.id).order_by(Match.requested_at.desc())
    ).all()
