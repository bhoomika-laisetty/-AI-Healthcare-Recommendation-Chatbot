from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .entity_models import extract_entities
from .intent_models import classify_intent
from .kb import load_kb
from .model_registry import ENTITY_MODELS, INTENT_MODELS, find_option


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Self-Reliant Medical Chatbot")

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    intent_model: str = Field(default="bart_mnli")
    entity_model: str = Field(default="kb_matcher")


def _disclaimer() -> str:
    return (
        "This chatbot provides informational guidance only and is not a medical diagnosis. "
        "For emergencies or serious symptoms, seek professional medical help immediately."
    )


def _is_emergency_text(text: str) -> bool:
    kb = load_kb()
    lowered = text.lower()
    for kw in kb.emergency_keywords:
        if kw and kw.lower() in lowered:
            return True
    return False


def _best_non_emergency_intent(intent_scores: Dict[str, float]) -> str:
    best_name = "General_Health"
    best_score = float("-inf")
    for name, score in intent_scores.items():
        if name == "Emergency":
            continue
        if float(score) > best_score:
            best_score = float(score)
            best_name = name
    return best_name


def _kb_response_fallback(intent_name: str, entities: Dict[str, Any]) -> str:
    """Fallback KB-only response if Groq API fails."""
    kb = load_kb()

    diseases = entities.get("diseases") or []
    symptoms = entities.get("symptoms") or []
    medicines = entities.get("medicines") or []

    if intent_name == "Emergency":
        from .groq_client import generate_emergency_response
        return generate_emergency_response()

    if intent_name == "Disease_Info":
        if diseases:
            d0 = diseases[0]
            entry = kb.diseases.get(d0)
            if entry:
                parts = [f"About {entry.disease}: {entry.about}"]
                if entry.symptoms:
                    parts.append("Common symptoms: " + ", ".join(entry.symptoms))
                if entry.precautions:
                    parts.append("Precautions: " + ", ".join(entry.precautions))
                if entry.warning:
                    parts.append(entry.warning)
                return "\n".join(parts)
        return "Which disease would you like to know about? Please specify the condition name."

    if intent_name == "Medicine_Info":
        if medicines:
            m0 = medicines[0]
            entry = kb.medicines.get(m0)
            if entry:
                parts = [f"{entry.medicine}: {entry.use}"]
                if entry.warnings:
                    parts.append("Warnings: " + ", ".join(entry.warnings))
                if entry.when_to_see_doctor:
                    parts.append("See a doctor if: " + ", ".join(entry.when_to_see_doctor))
                parts.append("Do not take or change medicines without a qualified clinician's advice.")
                return "\n".join(parts)
        return "Which medicine are you asking about? Please share the medicine name."

    if intent_name == "Symptom_Check":
        if symptoms:
            tips = [
                "I noted these symptoms: " + ", ".join(symptoms) + ".",
                "If symptoms are severe, persistent, or worsening, consult a doctor.",
                "If you have chest pain, breathing difficulty, confusion, or fainting, seek emergency care.",
            ]
            return "\n".join(tips)
        return "Please share the main symptoms you are experiencing (and duration)."

    if intent_name == "General_Health":
        if kb.wellness_tips:
            return "\n".join(kb.wellness_tips)
        return "Try balanced diet, hydration, sleep, and regular activity. Consult a doctor for personalized advice."

    return "Please rephrase your question with a bit more detail."



@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/models")
def list_models():
    return {
        "intent_models": [m.__dict__ for m in INTENT_MODELS],
        "entity_models": [m.__dict__ for m in ENTITY_MODELS],
    }


@app.post("/api/chat")
def chat(req: ChatRequest):
    if find_option(INTENT_MODELS, req.intent_model) is None:
        return JSONResponse(status_code=400, content={"error": "Unknown intent_model"})
    if find_option(ENTITY_MODELS, req.entity_model) is None:
        return JSONResponse(status_code=400, content={"error": "Unknown entity_model"})

    entities = extract_entities(req.message, req.entity_model)

    is_emergency = _is_emergency_text(req.message)

    intent = classify_intent(req.message, req.intent_model)

    effective_intent = intent.intent_name
    if is_emergency:
        effective_intent = "Emergency"
    else:
        if intent.intent_name == "Emergency":
            effective_intent = _best_non_emergency_intent(intent.scores)

        if entities.medicines:
            effective_intent = "Medicine_Info"
        elif entities.symptoms:
            effective_intent = "Symptom_Check"

    # Try Groq API first, fallback to KB-only if it fails
    response_source = "ai_generated"
    try:
        from .groq_client import generate_medical_response, generate_emergency_response
        
        if effective_intent == "Emergency":
            response_text = generate_emergency_response()
        else:
            response_text = generate_medical_response(
                message=req.message,
                intent_name=effective_intent,
                entities={
                    "diseases": entities.diseases,
                    "symptoms": entities.symptoms,
                    "medicines": entities.medicines,
                },
            )
    except Exception as e:
        # Fallback to KB-only response
        response_source = "kb_fallback"
        response_text = _kb_response_fallback(
            effective_intent,
            {
                "diseases": entities.diseases,
                "symptoms": entities.symptoms,
                "medicines": entities.medicines,
            },
        )
        # Log the error (in production, use proper logging)
        print(f"Groq API error, using fallback: {e}")

    return {
        "input": req.message,
        "intent": {
            "id": intent.intent_id,
            "name": effective_intent,
            "score": intent.score,
            "model": req.intent_model,
            "scores": intent.scores,
        },
        "entities": {
            "diseases": entities.diseases,
            "symptoms": entities.symptoms,
            "medicines": entities.medicines,
            "model": req.entity_model,
        },
        "response": response_text,
        "response_source": response_source,
        "disclaimer": _disclaimer(),
    }

