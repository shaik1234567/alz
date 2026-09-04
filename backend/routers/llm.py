"""
LLM router — patient Q&A and clinical assistant endpoints.

Endpoints:
  GET  /api/llm/status               — check if Ollama is running and model is pulled
  POST /api/llm/chat                 — send a question, get a full answer (non-streaming)
  POST /api/llm/chat/stream          — send a question, stream tokens via SSE
  POST /api/llm/summarise            — re-generate the LLM summary for a prediction
"""

import json
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from sqlalchemy import select
from pydantic import BaseModel

from ..database import get_db
from ..models import User, PatientProfile, Prediction
from ..auth import require_patient
from ..llm.client import OllamaClient
from ..llm.clinical_narrator import ClinicalNarrator, build_patient_context

router = APIRouter(prefix="/api/llm", tags=["LLM Assistant"])

# Single shared instances (created once per server process)
_client   = OllamaClient()
_narrator = ClinicalNarrator(client=_client)


# ── Pydantic request schemas ──────────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str     # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    question: str
    history: Optional[List[ChatMessage]] = None
    prediction_id: Optional[int] = None   # use a specific past prediction; default = latest


class SummariseRequest(BaseModel):
    prediction_id: Optional[int] = None


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_prediction_context(
    current_user: User,
    db: Session,
    prediction_id: Optional[int] = None,
) -> dict:
    """
    Load the patient's most recent (or specified) prediction and build
    the context dict that the narrator needs.
    """
    profile = db.scalars(
        select(PatientProfile).where(PatientProfile.user_id == current_user.id)
    ).first()
    if not profile:
        raise HTTPException(status_code=404, detail="Patient profile not found")

    if prediction_id:
        pred = db.get(Prediction, prediction_id)
        if not pred or pred.patient_id != profile.id:
            raise HTTPException(status_code=404, detail="Prediction not found")
    else:
        pred = db.scalars(
            select(Prediction)
            .where(Prediction.patient_id == profile.id)
            .order_by(Prediction.created_at.desc())
        ).first()

    if not pred:
        raise HTTPException(
            status_code=400,
            detail="No prediction found. Run a prediction first from the Prediction page."
        )

    return {
        "severity_class":          pred.severity_class,
        "risk_score":              pred.risk_score,
        "mmse":                    None,   # not stored on Prediction; use profile visit
        "cdr":                     None,
        "longitudinal_trend":      pred.longitudinal_trend,
        "mmse_slope":              pred.mmse_slope,
        "mri_severity":            pred.mri_severity,
        "mri_confidence":          pred.mri_confidence,
        "caretaker_recommended":   pred.caretaker_recommended,
        "caretaker_trigger_reason": pred.caretaker_trigger_reason,
        "top_risk_factors":        pred.top_risk_factors or [],
        "age":                     profile.age,
        "gender":                  profile.gender,
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("/status")
def llm_status():
    """
    Check if the local Ollama server is running and whether the model is pulled.
    The frontend uses this to show/hide the AI assistant chat panel.
    """
    available    = _client.is_available()
    model_pulled = _client.model_is_pulled() if available else False

    return {
        "ollama_running":  available,
        "model":           _client.model,
        "model_pulled":    model_pulled,
        "ready":           available and model_pulled,
        "setup_command":   f"ollama run {_client.model}"
            if not model_pulled else None,
    }


@router.post("/chat")
def chat(
    body: ChatRequest,
    current_user: User = Depends(require_patient),
    db: Session = Depends(get_db),
):
    """
    Non-streaming Q&A endpoint.
    Patient asks a question; gets back the full answer once complete.
    """
    context  = _get_prediction_context(current_user, db, body.prediction_id)
    history  = [m.model_dump() for m in body.history] if body.history else []

    _narrator.invalidate_cache()
    answer = _narrator.answer_question(
        question=body.question,
        prediction_data=context,
        chat_history=history,
    )
    return {"answer": answer, "model": _client.model}


@router.post("/chat/stream")
def chat_stream(
    body: ChatRequest,
    current_user: User = Depends(require_patient),
    db: Session = Depends(get_db),
):
    """
    Streaming Q&A endpoint using Server-Sent Events (SSE).
    The frontend connects and receives tokens as they're generated.
    """
    context = _get_prediction_context(current_user, db, body.prediction_id)
    history = [m.model_dump() for m in body.history] if body.history else []

    _narrator.invalidate_cache()

    def event_generator():
        try:
            for token in _narrator.answer_question_stream(
                question=body.question,
                prediction_data=context,
                chat_history=history,
            ):
                # SSE format: data: <token>\n\n
                yield f"data: {json.dumps({'token': token})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/summarise")
def regenerate_summary(
    body: SummariseRequest,
    current_user: User = Depends(require_patient),
    db: Session = Depends(get_db),
):
    """
    Re-generate the LLM clinical summary for an existing prediction.
    Useful if Ollama was offline when the prediction was first run.
    """
    context = _get_prediction_context(current_user, db, body.prediction_id)

    _narrator.invalidate_cache()
    summary = _narrator.generate_summary(context)

    # Optionally update the stored summary in DB
    profile = db.scalars(
        select(PatientProfile).where(PatientProfile.user_id == current_user.id)
    ).first()
    pred = db.get(Prediction, body.prediction_id) if body.prediction_id else (
        db.scalars(
            select(Prediction)
            .where(Prediction.patient_id == profile.id)
            .order_by(Prediction.created_at.desc())
        ).first()
    )
    if pred:
        pred.clinical_summary = summary
        db.commit()

    return {"summary": summary, "model": _client.model}
