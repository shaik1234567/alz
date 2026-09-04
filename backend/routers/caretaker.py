"""Caretaker endpoints — profile management, assigned patients."""

import os
import shutil
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from sqlalchemy.orm import Session
from sqlalchemy import select

from ..database import get_db
from ..models import User, CaretakerProfile, PatientProfile, Match, MatchStatus
from ..auth import require_caretaker, get_current_user
from ..config import get_settings
from ..schemas_api import (
    CaretakerProfileUpdate, CaretakerProfileResponse, MatchResponse
)

settings = get_settings()
router = APIRouter(prefix="/api/caretaker", tags=["Caretaker"])


def _avatar_url(abs_path):
    if not abs_path:
        return None
    try:
        return "/uploads/" + os.path.relpath(abs_path, settings.upload_dir).replace(os.sep, "/")
    except Exception:
        return None


@router.post("/avatar")
async def upload_avatar(
    file: UploadFile = File(...),
    current_user: User = Depends(require_caretaker),
    db: Session = Depends(get_db),
):
    """Upload/replace the caretaker's profile picture. Returns {avatar_url}."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    profile = db.scalars(select(CaretakerProfile).where(CaretakerProfile.user_id == current_user.id)).first()
    avatar_dir = os.path.join(settings.upload_dir, "avatars", str(current_user.id))
    os.makedirs(avatar_dir, exist_ok=True)
    ext = os.path.splitext(file.filename)[1] or ".jpg"
    path = os.path.join(avatar_dir, f"avatar{ext}")
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    profile.avatar_url = _avatar_url(path)
    db.commit()
    return {"avatar_url": profile.avatar_url}


# ------------------------------------------------------------------
# Profile
# ------------------------------------------------------------------

@router.get("/profile", response_model=CaretakerProfileResponse)
def get_profile(current_user: User = Depends(require_caretaker), db: Session = Depends(get_db)):
    profile = db.scalars(select(CaretakerProfile).where(CaretakerProfile.user_id == current_user.id)).first()
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found")
    return profile


@router.put("/profile", response_model=CaretakerProfileResponse)
def update_profile(
    body: CaretakerProfileUpdate,
    current_user: User = Depends(require_caretaker),
    db: Session = Depends(get_db),
):
    profile = db.scalars(select(CaretakerProfile).where(CaretakerProfile.user_id == current_user.id)).first()
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found")

    for key, val in body.model_dump(exclude_unset=True).items():
        setattr(profile, key, val)

    db.commit()
    db.refresh(profile)
    return profile


# ------------------------------------------------------------------
# Match requests (caretaker receives and responds)
# ------------------------------------------------------------------

@router.get("/requests", response_model=List[MatchResponse])
def list_match_requests(current_user: User = Depends(require_caretaker), db: Session = Depends(get_db)):
    profile = db.scalars(select(CaretakerProfile).where(CaretakerProfile.user_id == current_user.id)).first()
    matches = db.scalars(
        select(Match).where(Match.caretaker_id == profile.id).order_by(Match.requested_at.desc())
    ).all()
    return matches


@router.put("/requests/{match_id}/accept")
def accept_match(match_id: int, current_user: User = Depends(require_caretaker), db: Session = Depends(get_db)):
    match = db.get(Match, match_id)
    if not match or match.caretaker.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="Match request not found")
    match.status = MatchStatus.accepted
    from datetime import datetime
    match.responded_at = datetime.utcnow()
    db.commit()
    return {"status": "accepted"}


@router.put("/requests/{match_id}/reject")
def reject_match(match_id: int, current_user: User = Depends(require_caretaker), db: Session = Depends(get_db)):
    match = db.get(Match, match_id)
    if not match or match.caretaker.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="Match request not found")
    match.status = MatchStatus.rejected
    from datetime import datetime
    match.responded_at = datetime.utcnow()
    db.commit()
    return {"status": "rejected"}


# ------------------------------------------------------------------
# Assigned patients
# ------------------------------------------------------------------

@router.get("/patients")
def list_assigned_patients(current_user: User = Depends(require_caretaker), db: Session = Depends(get_db)):
    profile = db.scalars(select(CaretakerProfile).where(CaretakerProfile.user_id == current_user.id)).first()
    matches = db.scalars(
        select(Match).where(
            Match.caretaker_id == profile.id,
            Match.status == MatchStatus.accepted,
        )
    ).all()

    patients = []
    for m in matches:
        p = m.patient
        patients.append({
            "match_id": m.id,
            "patient_name": p.user.full_name,
            "severity": p.current_severity,
            "risk_score": p.current_risk_score,
            "caretaker_recommended": p.caretaker_recommended,
            # Location so the caretaker can navigate to the patient's home.
            "address": p.address,
            "latitude": p.latitude,
            "longitude": p.longitude,
            "avatar_url": p.avatar_url,
            "phone": p.user.phone,
        })
    return patients
