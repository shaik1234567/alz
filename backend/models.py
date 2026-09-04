"""SQLAlchemy ORM models — all database tables."""

from __future__ import annotations
from datetime import datetime, date
from typing import Optional, List
from sqlalchemy import (
    String, Integer, Float, Boolean, Text, DateTime, Date,
    ForeignKey, Enum as SAEnum, JSON
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
import enum

from .database import Base


# ------------------------------------------------------------------
# Enums
# ------------------------------------------------------------------

class UserRole(str, enum.Enum):
    patient = "patient"
    caretaker = "caretaker"
    admin = "admin"


class SeverityClass(str, enum.Enum):
    non_demented = "NonDemented"
    very_mild = "VeryMild"
    mild = "Mild"
    moderate = "Moderate"


class TrajectoryStatus(str, enum.Enum):
    stable = "stable"
    declining = "declining"
    rapidly_declining = "rapidly_declining"
    insufficient_data = "insufficient_data"


class MatchStatus(str, enum.Enum):
    pending = "pending"
    accepted = "accepted"
    rejected = "rejected"
    completed = "completed"


# ------------------------------------------------------------------
# Users
# ------------------------------------------------------------------

class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[UserRole] = mapped_column(SAEnum(UserRole), nullable=False)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    phone: Mapped[Optional[str]] = mapped_column(String(20))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    patient_profile: Mapped[Optional["PatientProfile"]] = relationship(
        back_populates="user", uselist=False, cascade="all, delete-orphan"
    )
    caretaker_profile: Mapped[Optional["CaretakerProfile"]] = relationship(
        back_populates="user", uselist=False, cascade="all, delete-orphan"
    )


# ------------------------------------------------------------------
# Patient
# ------------------------------------------------------------------

class PatientProfile(Base):
    __tablename__ = "patient_profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), unique=True)

    # Demographics
    age: Mapped[Optional[int]] = mapped_column(Integer)
    gender: Mapped[Optional[str]] = mapped_column(String(1))
    education_years: Mapped[Optional[int]] = mapped_column(Integer)
    ses: Mapped[Optional[int]] = mapped_column(Integer)
    date_of_birth: Mapped[Optional[date]] = mapped_column(Date)

    # Medical history flags
    family_history: Mapped[bool] = mapped_column(Boolean, default=False)
    apoe4_alleles: Mapped[int] = mapped_column(Integer, default=0)
    diabetes: Mapped[bool] = mapped_column(Boolean, default=False)
    hypertension: Mapped[bool] = mapped_column(Boolean, default=False)
    cardiovascular_disease: Mapped[bool] = mapped_column(Boolean, default=False)
    head_injury: Mapped[bool] = mapped_column(Boolean, default=False)
    depression: Mapped[bool] = mapped_column(Boolean, default=False)

    # Living
    living_situation: Mapped[Optional[str]] = mapped_column(String(20))

    # Location & profile picture
    address: Mapped[Optional[str]] = mapped_column(String(400))
    latitude: Mapped[Optional[float]] = mapped_column(Float)
    longitude: Mapped[Optional[float]] = mapped_column(Float)
    avatar_url: Mapped[Optional[str]] = mapped_column(String(500))

    # Care criteria (what the patient needs from a caretaker)
    care_requirements: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)

    # Current severity (cached from last prediction)
    current_severity: Mapped[Optional[str]] = mapped_column(String(20))
    current_risk_score: Mapped[Optional[float]] = mapped_column(Float)
    caretaker_recommended: Mapped[bool] = mapped_column(Boolean, default=False)

    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    user: Mapped["User"] = relationship(back_populates="patient_profile")
    visits: Mapped[List["PatientVisit"]] = relationship(back_populates="patient", cascade="all, delete-orphan")
    lifestyle: Mapped[Optional["PatientLifestyle"]] = relationship(
        back_populates="patient", uselist=False, cascade="all, delete-orphan"
    )
    mri_scans: Mapped[List["MRIScan"]] = relationship(back_populates="patient", cascade="all, delete-orphan")
    predictions: Mapped[List["Prediction"]] = relationship(back_populates="patient", cascade="all, delete-orphan")
    matches: Mapped[List["Match"]] = relationship(back_populates="patient", cascade="all, delete-orphan")


class PatientVisit(Base):
    """One row per clinical visit — backbone of longitudinal tracking."""
    __tablename__ = "patient_visits"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patient_profiles.id"))
    visit_date: Mapped[date] = mapped_column(Date, nullable=False)

    mmse: Mapped[Optional[float]] = mapped_column(Float)
    cdr: Mapped[Optional[float]] = mapped_column(Float)
    adas_cog: Mapped[Optional[float]] = mapped_column(Float)
    notes: Mapped[Optional[str]] = mapped_column(Text)

    patient: Mapped["PatientProfile"] = relationship(back_populates="visits")


class PatientLifestyle(Base):
    __tablename__ = "patient_lifestyle"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patient_profiles.id"), unique=True)

    physical_activity_days_per_week: Mapped[int] = mapped_column(Integer, default=3)
    diet_quality_score: Mapped[float] = mapped_column(Float, default=5.0)
    alcohol_use: Mapped[str] = mapped_column(String(20), default="never")
    smoking_status: Mapped[str] = mapped_column(String(20), default="never")
    sleep_hours: Mapped[float] = mapped_column(Float, default=7.0)
    sleep_quality: Mapped[int] = mapped_column(Integer, default=3)
    social_activity: Mapped[str] = mapped_column(String(20), default="moderate")
    cognitive_engagement: Mapped[bool] = mapped_column(Boolean, default=True)
    urban_pollution_level: Mapped[int] = mapped_column(Integer, default=3)

    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    patient: Mapped["PatientProfile"] = relationship(back_populates="lifestyle")


class MRIScan(Base):
    __tablename__ = "mri_scans"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patient_profiles.id"))
    visit_id: Mapped[Optional[int]] = mapped_column(ForeignKey("patient_visits.id"))

    file_path: Mapped[str] = mapped_column(String(500))
    grad_cam_path: Mapped[Optional[str]] = mapped_column(String(500))
    uploaded_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    # MRI volume metrics (from radiology report)
    nwbv: Mapped[Optional[float]] = mapped_column(Float)
    etiv: Mapped[Optional[float]] = mapped_column(Float)
    asf: Mapped[Optional[float]] = mapped_column(Float)

    # CNN prediction result
    predicted_severity: Mapped[Optional[str]] = mapped_column(String(20))
    confidence: Mapped[Optional[float]] = mapped_column(Float)

    patient: Mapped["PatientProfile"] = relationship(back_populates="mri_scans")


# ------------------------------------------------------------------
# Predictions
# ------------------------------------------------------------------

class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patient_profiles.id"))

    severity_class: Mapped[str] = mapped_column(String(20))
    severity_index: Mapped[int] = mapped_column(Integer)
    risk_score: Mapped[float] = mapped_column(Float)
    tabular_risk: Mapped[Optional[float]] = mapped_column(Float)
    mri_severity: Mapped[Optional[str]] = mapped_column(String(20))
    mri_confidence: Mapped[Optional[float]] = mapped_column(Float)
    longitudinal_trend: Mapped[Optional[str]] = mapped_column(String(30))
    mmse_slope: Mapped[Optional[float]] = mapped_column(Float)
    caretaker_recommended: Mapped[bool] = mapped_column(Boolean, default=False)
    caretaker_trigger_reason: Mapped[Optional[str]] = mapped_column(Text)
    top_risk_factors: Mapped[Optional[list]] = mapped_column(JSON)
    shap_values: Mapped[Optional[dict]] = mapped_column(JSON)
    clinical_summary: Mapped[Optional[str]] = mapped_column(Text)
    grad_cam_path: Mapped[Optional[str]] = mapped_column(String(500))   # web URL under /uploads

    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    patient: Mapped["PatientProfile"] = relationship(back_populates="predictions")


# ------------------------------------------------------------------
# Caretaker
# ------------------------------------------------------------------

class CaretakerProfile(Base):
    __tablename__ = "caretaker_profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), unique=True)

    bio: Mapped[Optional[str]] = mapped_column(Text)
    years_experience: Mapped[int] = mapped_column(Integer, default=0)
    hourly_rate: Mapped[Optional[float]] = mapped_column(Float)
    daily_rate: Mapped[Optional[float]] = mapped_column(Float)
    available: Mapped[bool] = mapped_column(Boolean, default=True)

    # Location
    city: Mapped[Optional[str]] = mapped_column(String(100))
    address: Mapped[Optional[str]] = mapped_column(String(255))
    latitude: Mapped[Optional[float]] = mapped_column(Float)
    longitude: Mapped[Optional[float]] = mapped_column(Float)
    max_travel_km: Mapped[int] = mapped_column(Integer, default=20)

    # Services the caretaker offers
    services_offered: Mapped[Optional[list]] = mapped_column(JSON, default=list)
    # Services the caretaker will NOT do
    services_refused: Mapped[Optional[list]] = mapped_column(JSON, default=list)

    # Specializations
    specializes_in_dementia: Mapped[bool] = mapped_column(Boolean, default=False)
    certifications: Mapped[Optional[list]] = mapped_column(JSON, default=list)

    # Profile picture
    avatar_url: Mapped[Optional[str]] = mapped_column(String(500))

    # Ratings
    average_rating: Mapped[float] = mapped_column(Float, default=0.0)
    total_reviews: Mapped[int] = mapped_column(Integer, default=0)

    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    user: Mapped["User"] = relationship(back_populates="caretaker_profile")
    matches: Mapped[List["Match"]] = relationship(back_populates="caretaker", cascade="all, delete-orphan")


# ------------------------------------------------------------------
# Matching
# ------------------------------------------------------------------

class Match(Base):
    __tablename__ = "matches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patient_profiles.id"))
    caretaker_id: Mapped[int] = mapped_column(ForeignKey("caretaker_profiles.id"))

    status: Mapped[MatchStatus] = mapped_column(SAEnum(MatchStatus), default=MatchStatus.pending)
    match_score: Mapped[Optional[float]] = mapped_column(Float)  # algorithm score 0-100
    patient_criteria_met: Mapped[Optional[list]] = mapped_column(JSON)
    requested_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    responded_at: Mapped[Optional[datetime]] = mapped_column(DateTime)
    notes: Mapped[Optional[str]] = mapped_column(Text)

    patient: Mapped["PatientProfile"] = relationship(back_populates="matches")
    caretaker: Mapped["CaretakerProfile"] = relationship(back_populates="matches")
