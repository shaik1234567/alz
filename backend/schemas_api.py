"""Pydantic schemas for API request/response validation."""

from __future__ import annotations
from datetime import date, datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, EmailStr, field_validator
import re


# ------------------------------------------------------------------
# Auth
# ------------------------------------------------------------------

class RegisterRequest(BaseModel):
    email: EmailStr
    password: str
    full_name: str
    phone: Optional[str] = None
    role: str  # 'patient' or 'caretaker'

    @field_validator("password")
    @classmethod
    def password_strength(cls, v: str) -> str:
        if len(v) < 8:
            raise ValueError("Password must be at least 8 characters")
        return v

    @field_validator("role")
    @classmethod
    def valid_role(cls, v: str) -> str:
        if v not in ("patient", "caretaker"):
            raise ValueError("Role must be 'patient' or 'caretaker'")
        return v


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    user_id: int
    full_name: str


# ------------------------------------------------------------------
# Patient profile
# ------------------------------------------------------------------

class PatientProfileUpdate(BaseModel):
    age: Optional[int] = None
    gender: Optional[str] = None
    education_years: Optional[int] = None
    ses: Optional[int] = None
    date_of_birth: Optional[date] = None
    family_history: Optional[bool] = None
    apoe4_alleles: Optional[int] = None
    diabetes: Optional[bool] = None
    hypertension: Optional[bool] = None
    cardiovascular_disease: Optional[bool] = None
    head_injury: Optional[bool] = None
    depression: Optional[bool] = None
    living_situation: Optional[str] = None
    address: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    care_requirements: Optional[Dict[str, Any]] = None


class PatientProfileResponse(BaseModel):
    id: int
    user_id: int
    age: Optional[int]
    gender: Optional[str]
    education_years: Optional[int]
    ses: Optional[int]
    family_history: bool
    apoe4_alleles: int
    diabetes: bool
    hypertension: bool
    cardiovascular_disease: bool
    head_injury: bool
    depression: bool
    living_situation: Optional[str]
    address: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    avatar_url: Optional[str] = None
    care_requirements: Optional[Dict[str, Any]]
    current_severity: Optional[str]
    current_risk_score: Optional[float]
    caretaker_recommended: bool

    model_config = {"from_attributes": True}


# ------------------------------------------------------------------
# Clinical visit
# ------------------------------------------------------------------

class VisitCreate(BaseModel):
    visit_date: date
    mmse: Optional[float] = None
    cdr: Optional[float] = None
    adas_cog: Optional[float] = None
    notes: Optional[str] = None


class VisitResponse(BaseModel):
    id: int
    visit_date: date
    mmse: Optional[float]
    cdr: Optional[float]
    adas_cog: Optional[float]
    notes: Optional[str]

    model_config = {"from_attributes": True}


# ------------------------------------------------------------------
# Lifestyle
# ------------------------------------------------------------------

class LifestyleUpdate(BaseModel):
    physical_activity_days_per_week: Optional[int] = None
    diet_quality_score: Optional[float] = None
    alcohol_use: Optional[str] = None
    smoking_status: Optional[str] = None
    sleep_hours: Optional[float] = None
    sleep_quality: Optional[int] = None
    social_activity: Optional[str] = None
    cognitive_engagement: Optional[bool] = None
    urban_pollution_level: Optional[int] = None


class LifestyleResponse(BaseModel):
    physical_activity_days_per_week: int
    diet_quality_score: float
    alcohol_use: str
    smoking_status: str
    sleep_hours: float
    sleep_quality: int
    social_activity: str
    cognitive_engagement: bool
    urban_pollution_level: int
    updated_at: datetime

    model_config = {"from_attributes": True}


# ------------------------------------------------------------------
# MRI Scan
# ------------------------------------------------------------------

class MRIScanResponse(BaseModel):
    id: int
    uploaded_at: datetime
    nwbv: Optional[float]
    etiv: Optional[float]
    asf: Optional[float]
    predicted_severity: Optional[str]
    confidence: Optional[float]
    grad_cam_path: Optional[str]
    image_url: Optional[str] = None      # web URL to view the uploaded scan

    model_config = {"from_attributes": True}


class MRIMetricsUpdate(BaseModel):
    nwbv: Optional[float] = None
    etiv: Optional[float] = None
    asf: Optional[float] = None


# ------------------------------------------------------------------
# Prediction
# ------------------------------------------------------------------

class PredictionResponse(BaseModel):
    id: int
    severity_class: str
    severity_index: int
    risk_score: float
    tabular_risk: Optional[float]
    mri_severity: Optional[str]
    mri_confidence: Optional[float]
    longitudinal_trend: Optional[str]
    mmse_slope: Optional[float]
    caretaker_recommended: bool
    caretaker_trigger_reason: Optional[str]
    top_risk_factors: Optional[List[str]]
    shap_values: Optional[Dict[str, float]]
    clinical_summary: Optional[str]
    grad_cam_path: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}


# ------------------------------------------------------------------
# Caretaker profile
# ------------------------------------------------------------------

class CaretakerProfileUpdate(BaseModel):
    bio: Optional[str] = None
    years_experience: Optional[int] = None
    hourly_rate: Optional[float] = None
    daily_rate: Optional[float] = None
    available: Optional[bool] = None
    city: Optional[str] = None
    address: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    max_travel_km: Optional[int] = None
    services_offered: Optional[List[str]] = None
    services_refused: Optional[List[str]] = None
    specializes_in_dementia: Optional[bool] = None
    certifications: Optional[List[str]] = None


class CaretakerProfileResponse(BaseModel):
    id: int
    user_id: int
    bio: Optional[str]
    years_experience: int
    hourly_rate: Optional[float]
    daily_rate: Optional[float]
    available: bool
    city: Optional[str]
    address: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    avatar_url: Optional[str] = None
    max_travel_km: int
    services_offered: Optional[List[str]]
    services_refused: Optional[List[str]]
    specializes_in_dementia: bool
    certifications: Optional[List[str]]
    average_rating: float
    total_reviews: int

    model_config = {"from_attributes": True}


class CaretakerPublicResponse(CaretakerProfileResponse):
    """Extended caretaker info shown to patients when browsing matches."""
    full_name: str
    distance_km: Optional[float] = None
    match_score: Optional[float] = None
    match_reasons: Optional[List[str]] = None   # Ola-style "why this match" chips


# ------------------------------------------------------------------
# Matching
# ------------------------------------------------------------------

class MatchRequest(BaseModel):
    caretaker_id: int
    notes: Optional[str] = None


class MatchResponse(BaseModel):
    id: int
    caretaker_id: int
    status: str
    match_score: Optional[float]
    requested_at: datetime

    model_config = {"from_attributes": True}
