"""Patient endpoints — profile, visits, lifestyle, MRI, prediction."""

import os
import shutil
from datetime import datetime
from typing import List
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from sqlalchemy.orm import Session
from sqlalchemy import select

from ..database import get_db
from ..models import User, PatientProfile, PatientVisit, PatientLifestyle, MRIScan, Prediction
from ..auth import require_patient
from ..schemas_api import (
    PatientProfileUpdate, PatientProfileResponse,
    VisitCreate, VisitResponse,
    LifestyleUpdate, LifestyleResponse,
    MRIScanResponse, MRIMetricsUpdate,
    PredictionResponse,
)
from ..ml import AlzheimerPredictor, PatientData, VisitRecord
from ..config import get_settings

settings = get_settings()
router = APIRouter(prefix="/api/patient", tags=["Patient"])


def _to_upload_url(abs_path):
    """Convert an absolute file path under the upload dir into a /uploads/... URL."""
    if not abs_path:
        return None
    try:
        rel = os.path.relpath(abs_path, settings.upload_dir)
        return "/uploads/" + rel.replace(os.sep, "/")
    except Exception:
        return None


def _scan_response(scan) -> MRIScanResponse:
    """Serialise an MRIScan with web URLs for the image and Grad-CAM overlay."""
    return MRIScanResponse(
        id=scan.id, uploaded_at=scan.uploaded_at,
        nwbv=scan.nwbv, etiv=scan.etiv, asf=scan.asf,
        predicted_severity=scan.predicted_severity, confidence=scan.confidence,
        grad_cam_path=_to_upload_url(getattr(scan, "grad_cam_path", None)),
        image_url=_to_upload_url(scan.file_path),
    )

# Single global predictor instance (loads once at startup)
predictor = AlzheimerPredictor()
try:
    predictor.load()
except Exception as e:
    print(f"Warning: Could not load ML models — {e}")


# ------------------------------------------------------------------
# Profile
# ------------------------------------------------------------------

@router.get("/profile", response_model=PatientProfileResponse)
def get_profile(current_user: User = Depends(require_patient), db: Session = Depends(get_db)):
    profile = db.scalars(select(PatientProfile).where(PatientProfile.user_id == current_user.id)).first()
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found")
    return profile


@router.put("/profile", response_model=PatientProfileResponse)
def update_profile(
    body: PatientProfileUpdate,
    current_user: User = Depends(require_patient),
    db: Session = Depends(get_db),
):
    profile = db.scalars(select(PatientProfile).where(PatientProfile.user_id == current_user.id)).first()
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found")

    for key, val in body.model_dump(exclude_unset=True).items():
        setattr(profile, key, val)

    db.commit()
    db.refresh(profile)
    return profile


# ------------------------------------------------------------------
# Profile picture (avatar)
# ------------------------------------------------------------------

@router.post("/avatar")
async def upload_avatar(
    file: UploadFile = File(...),
    current_user: User = Depends(require_patient),
    db: Session = Depends(get_db),
):
    """Upload/replace the patient's profile picture. Returns {avatar_url}."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    profile = db.scalars(select(PatientProfile).where(PatientProfile.user_id == current_user.id)).first()

    avatar_dir = os.path.join(settings.upload_dir, "avatars", str(current_user.id))
    os.makedirs(avatar_dir, exist_ok=True)
    ext = os.path.splitext(file.filename)[1] or ".jpg"
    filename = f"avatar{ext}"
    path = os.path.join(avatar_dir, filename)
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    profile.avatar_url = _to_upload_url(path)
    db.commit()
    return {"avatar_url": profile.avatar_url}


# ------------------------------------------------------------------
# Visits (MMSE, CDR, ADAS-Cog)
# ------------------------------------------------------------------

@router.get("/visits", response_model=List[VisitResponse])
def list_visits(current_user: User = Depends(require_patient), db: Session = Depends(get_db)):
    profile = db.scalars(select(PatientProfile).where(PatientProfile.user_id == current_user.id)).first()
    return db.scalars(select(PatientVisit).where(PatientVisit.patient_id == profile.id).order_by(PatientVisit.visit_date)).all()


@router.post("/visits", response_model=VisitResponse, status_code=201)
def create_visit(
    body: VisitCreate,
    current_user: User = Depends(require_patient),
    db: Session = Depends(get_db),
):
    profile = db.scalars(select(PatientProfile).where(PatientProfile.user_id == current_user.id)).first()
    visit = PatientVisit(patient_id=profile.id, **body.model_dump())
    db.add(visit)
    db.commit()
    db.refresh(visit)
    return visit


@router.delete("/visits/{visit_id}", status_code=204)
def delete_visit(
    visit_id: int,
    current_user: User = Depends(require_patient),
    db: Session = Depends(get_db),
):
    """Delete one clinical visit."""
    profile = db.scalars(select(PatientProfile).where(PatientProfile.user_id == current_user.id)).first()
    visit = db.get(PatientVisit, visit_id)
    if not visit or visit.patient_id != profile.id:
        raise HTTPException(status_code=404, detail="Visit not found")
    db.delete(visit)
    db.commit()
    return None


# ------------------------------------------------------------------
# Lifestyle
# ------------------------------------------------------------------

@router.get("/lifestyle", response_model=LifestyleResponse)
def get_lifestyle(current_user: User = Depends(require_patient), db: Session = Depends(get_db)):
    profile = db.scalars(select(PatientProfile).where(PatientProfile.user_id == current_user.id)).first()
    lifestyle = db.scalars(select(PatientLifestyle).where(PatientLifestyle.patient_id == profile.id)).first()
    if not lifestyle:
        # Create default
        lifestyle = PatientLifestyle(patient_id=profile.id)
        db.add(lifestyle)
        db.commit()
        db.refresh(lifestyle)
    return lifestyle


@router.put("/lifestyle", response_model=LifestyleResponse)
def update_lifestyle(
    body: LifestyleUpdate,
    current_user: User = Depends(require_patient),
    db: Session = Depends(get_db),
):
    profile = db.scalars(select(PatientProfile).where(PatientProfile.user_id == current_user.id)).first()
    lifestyle = db.scalars(select(PatientLifestyle).where(PatientLifestyle.patient_id == profile.id)).first()
    if not lifestyle:
        lifestyle = PatientLifestyle(patient_id=profile.id)
        db.add(lifestyle)
        db.flush()

    for key, val in body.model_dump(exclude_unset=True).items():
        setattr(lifestyle, key, val)

    db.commit()
    db.refresh(lifestyle)
    return lifestyle


# ------------------------------------------------------------------
# MRI upload
# ------------------------------------------------------------------

@router.post("/mri/upload", response_model=MRIScanResponse, status_code=201)
async def upload_mri(
    file: UploadFile = File(...),
    current_user: User = Depends(require_patient),
    db: Session = Depends(get_db),
):
    profile = db.scalars(select(PatientProfile).where(PatientProfile.user_id == current_user.id)).first()

    # Validate file
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    # Save file
    upload_dir = os.path.join(settings.upload_dir, "mri", str(current_user.id))
    os.makedirs(upload_dir, exist_ok=True)

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    ext = os.path.splitext(file.filename)[1] or ".jpg"
    filename = f"mri_{timestamp}{ext}"
    file_path = os.path.join(upload_dir, filename)

    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Create DB record
    scan = MRIScan(patient_id=profile.id, file_path=file_path)
    db.add(scan)
    db.commit()
    db.refresh(scan)

    return _scan_response(scan)


@router.get("/mri", response_model=List[MRIScanResponse])
def list_mri_scans(current_user: User = Depends(require_patient), db: Session = Depends(get_db)):
    profile = db.scalars(select(PatientProfile).where(PatientProfile.user_id == current_user.id)).first()
    scans = db.scalars(select(MRIScan).where(MRIScan.patient_id == profile.id).order_by(MRIScan.uploaded_at.desc())).all()
    return [_scan_response(s) for s in scans]


@router.delete("/mri/{scan_id}", status_code=204)
def delete_mri(
    scan_id: int,
    current_user: User = Depends(require_patient),
    db: Session = Depends(get_db),
):
    """Delete an uploaded MRI scan (record + files on disk)."""
    profile = db.scalars(select(PatientProfile).where(PatientProfile.user_id == current_user.id)).first()
    scan = db.get(MRIScan, scan_id)
    if not scan or scan.patient_id != profile.id:
        raise HTTPException(status_code=404, detail="MRI scan not found")

    # Remove the image file and any generated Grad-CAM overlay next to it.
    for p in [scan.file_path, getattr(scan, "grad_cam_path", None)]:
        if p and os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass
    if scan.file_path:
        gradcam = os.path.splitext(scan.file_path)[0] + "_gradcam.png"
        if os.path.exists(gradcam):
            try:
                os.remove(gradcam)
            except OSError:
                pass

    db.delete(scan)
    db.commit()
    return None


@router.put("/mri/{scan_id}/metrics", response_model=MRIScanResponse)
def update_mri_metrics(
    scan_id: int,
    body: MRIMetricsUpdate,
    current_user: User = Depends(require_patient),
    db: Session = Depends(get_db),
):
    """Update brain volume metrics from radiology report."""
    scan = db.get(MRIScan, scan_id)
    if not scan or scan.patient.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="MRI scan not found")

    for key, val in body.model_dump(exclude_unset=True).items():
        setattr(scan, key, val)

    db.commit()
    db.refresh(scan)
    return _scan_response(scan)


# ------------------------------------------------------------------
# Prediction
# ------------------------------------------------------------------

@router.post("/predict", response_model=PredictionResponse)
def run_prediction(current_user: User = Depends(require_patient), db: Session = Depends(get_db)):
    """Generate a new prediction from current patient data."""
    profile = db.scalars(select(PatientProfile).where(PatientProfile.user_id == current_user.id)).first()
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found")

    lifestyle = db.scalars(select(PatientLifestyle).where(PatientLifestyle.patient_id == profile.id)).first()
    visits = db.scalars(select(PatientVisit).where(PatientVisit.patient_id == profile.id).order_by(PatientVisit.visit_date)).all()
    most_recent_visit = visits[-1] if visits else None
    mri_scans = db.scalars(select(MRIScan).where(MRIScan.patient_id == profile.id).order_by(MRIScan.uploaded_at.desc())).all()
    latest_mri = mri_scans[0] if mri_scans else None

    # Build PatientData — validate presence with `is None` so that legitimate
    # zero values (e.g. CDR = 0 "normal", or a low MMSE) are NOT treated as missing.
    missing = []
    if profile.age is None:
        missing.append("age (in Demographics)")
    if most_recent_visit is None:
        missing.append("a clinical visit")
    else:
        if most_recent_visit.mmse is None:
            missing.append("MMSE score in your latest visit")
        if most_recent_visit.cdr is None:
            missing.append("CDR score in your latest visit")
    if missing:
        raise HTTPException(
            status_code=400,
            detail="Please add: " + ", ".join(missing) + ".",
        )

    visit_history = [
        VisitRecord(
            mmse=v.mmse or 26.0,
            cdr=v.cdr or 0.0,
            date_offset_days=(v.visit_date - visits[0].visit_date).days if visits else 0,
        )
        for v in visits[:-1]  # exclude current visit
    ]

    patient_data = PatientData(
        age=profile.age,
        gender=profile.gender or "M",
        education_years=profile.education_years or 12,
        ses=profile.ses or 3,
        mmse=most_recent_visit.mmse,
        cdr=most_recent_visit.cdr,
        nwbv=latest_mri.nwbv if latest_mri and latest_mri.nwbv else 0.72,
        etiv=latest_mri.etiv if latest_mri and latest_mri.etiv else 1500.0,
        asf=latest_mri.asf if latest_mri and latest_mri.asf else 1.0,
        family_history=profile.family_history,
        apoe4_alleles=profile.apoe4_alleles,
        diabetes=profile.diabetes,
        hypertension=profile.hypertension,
        cardiovascular_disease=profile.cardiovascular_disease,
        head_injury=profile.head_injury,
        depression=profile.depression,
        physical_activity_days_per_week=lifestyle.physical_activity_days_per_week if lifestyle else 3,
        diet_quality_score=lifestyle.diet_quality_score if lifestyle else 5.0,
        alcohol_use=lifestyle.alcohol_use if lifestyle else "never",
        smoking_status=lifestyle.smoking_status if lifestyle else "never",
        sleep_hours=lifestyle.sleep_hours if lifestyle else 7.0,
        sleep_quality=lifestyle.sleep_quality if lifestyle else 3,
        social_activity=lifestyle.social_activity if lifestyle else "moderate",
        cognitive_engagement=lifestyle.cognitive_engagement if lifestyle else True,
        living_situation=profile.living_situation or "family",
        urban_pollution_level=lifestyle.urban_pollution_level if lifestyle else 3,
        visit_history=visit_history,
        mri_image_path=latest_mri.file_path if latest_mri else None,
    )

    # Run prediction
    try:
        result = predictor.predict(patient_data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    # Save prediction
    pred = Prediction(
        patient_id=profile.id,
        severity_class=result.severity_class,
        severity_index=result.severity_index,
        risk_score=result.risk_score,
        tabular_risk=result.tabular_risk,
        mri_severity=result.mri_severity,
        mri_confidence=result.mri_confidence,
        longitudinal_trend=result.longitudinal_trend,
        mmse_slope=result.mmse_slope,
        caretaker_recommended=result.caretaker_recommended,
        caretaker_trigger_reason=result.caretaker_trigger_reason,
        top_risk_factors=result.top_risk_factors,
        shap_values=result.shap_values,
        clinical_summary=result.clinical_summary,
        grad_cam_path=_to_upload_url(result.grad_cam_path),
    )
    db.add(pred)

    # Update profile cache
    profile.current_severity = result.severity_class
    profile.current_risk_score = result.risk_score
    profile.caretaker_recommended = result.caretaker_recommended

    # Update MRI scan prediction result
    if latest_mri and result.mri_severity:
        latest_mri.predicted_severity = result.mri_severity
        latest_mri.confidence = result.mri_confidence
        if result.grad_cam_path:
            latest_mri.grad_cam_path = result.grad_cam_path

    db.commit()
    db.refresh(pred)

    return pred


@router.get("/predictions", response_model=List[PredictionResponse])
def list_predictions(current_user: User = Depends(require_patient), db: Session = Depends(get_db)):
    profile = db.scalars(select(PatientProfile).where(PatientProfile.user_id == current_user.id)).first()
    return db.scalars(
        select(Prediction).where(Prediction.patient_id == profile.id).order_by(Prediction.created_at.desc())
    ).all()
