from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from groq import Groq

from .kb import KnowledgeBase, load_kb

# Load environment variables
load_dotenv()

# Initialize Groq client
_groq_client: Optional[Groq] = None


def _get_groq_client() -> Groq:
    """Get or create Groq client instance."""
    global _groq_client
    if _groq_client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in environment variables")
        _groq_client = Groq(api_key=api_key)
    return _groq_client


def _build_kb_context(
    intent_name: str,
    entities: Dict[str, List[str]],
    kb: KnowledgeBase,
) -> str:
    """Build knowledge base context for the prompt."""
    context_parts = []

    diseases = entities.get("diseases") or []
    symptoms = entities.get("symptoms") or []
    medicines = entities.get("medicines") or []

    # Add disease information
    if diseases:
        context_parts.append("=== Disease Information ===")
        for disease_name in diseases:
            entry = kb.diseases.get(disease_name)
            if entry:
                context_parts.append(f"\n{entry.disease}:")
                context_parts.append(f"About: {entry.about}")
                context_parts.append(f"Symptoms: {', '.join(entry.symptoms)}")
                context_parts.append(f"Precautions: {', '.join(entry.precautions)}")
                if hasattr(entry, "home_remedies") and entry.home_remedies:
                    context_parts.append(f"Home remedies: {', '.join(entry.home_remedies)}")
                if hasattr(entry, "suggested_medicines") and entry.suggested_medicines:
                    context_parts.append(f"Suggested medicines: {', '.join(entry.suggested_medicines)}")

    # Add medicine information
    if medicines:
        context_parts.append("\n=== Medicine Information ===")
        for med_name in medicines:
            entry = kb.medicines.get(med_name)
            if entry:
                context_parts.append(f"\n{entry.medicine}:")
                context_parts.append(f"Use: {entry.use}")
                context_parts.append(f"Warnings: {', '.join(entry.warnings)}")
                context_parts.append(f"When to see doctor: {', '.join(entry.when_to_see_doctor)}")

    # Add symptom-related diseases
    if symptoms and intent_name == "Symptom_Check":
        context_parts.append("\n=== Related Conditions ===")
        matching_diseases = []
        for disease_name, disease_entry in kb.diseases.items():
            # Check if any reported symptom matches disease symptoms
            if any(s.lower() in [ds.lower() for ds in disease_entry.symptoms] for s in symptoms):
                matching_diseases.append(disease_entry)

        for disease_entry in matching_diseases[:3]:  # Limit to top 3 matches
            context_parts.append(f"\n{disease_entry.disease}:")
            context_parts.append(f"About: {disease_entry.about}")
            context_parts.append(f"Symptoms: {', '.join(disease_entry.symptoms)}")
            context_parts.append(f"Precautions: {', '.join(disease_entry.precautions)}")
            if hasattr(disease_entry, "suggested_medicines") and disease_entry.suggested_medicines:
                context_parts.append(f"Suggested medicines: {', '.join(disease_entry.suggested_medicines)}")

    # Add wellness tips for general health
    if intent_name == "General_Health" and kb.wellness_tips:
        context_parts.append("\n=== Wellness Tips ===")
        context_parts.extend(kb.wellness_tips)

    return "\n".join(context_parts) if context_parts else "No specific knowledge base context available."


def _build_system_prompt() -> str:
    """Build the system prompt for medical guidance."""
    return """You are a medical guidance assistant providing informational support only. You are NOT a doctor and do NOT provide diagnoses or prescriptions.

Your role is to:
1. Provide general health information based on symptoms or questions
2. Suggest over-the-counter (OTC) medications that may help (with warnings)
3. Recommend precautions and home remedies
4. Advise when to seek professional medical help
5. Always include safety disclaimers

Guidelines:
- Be compassionate and helpful
- Use clear, simple language
- Provide structured, comprehensive responses
- Include medication warnings and dosage guidance
- Emphasize when professional medical help is needed
- Never diagnose conditions - only mention "possible conditions" or "may be related to"
- Always end with a disclaimer about seeking professional medical advice

Response structure (adapt based on intent):
- Brief acknowledgment of the query
- Possible conditions (if symptoms provided)
- Suggested OTC medications with warnings and dosage
- Precautions to take
- Home remedies and practical tips
- When to see a doctor immediately (red flags)
- Safety disclaimer"""


def _build_user_prompt(
    message: str,
    intent_name: str,
    entities: Dict[str, List[str]],
    kb_context: str,
) -> str:
    """Build the user prompt with context."""
    diseases = entities.get("diseases") or []
    symptoms = entities.get("symptoms") or []
    medicines = entities.get("medicines") or []

    prompt_parts = [
        f"User query: {message}",
        f"\nDetected intent: {intent_name}",
    ]

    if symptoms:
        prompt_parts.append(f"Detected symptoms: {', '.join(symptoms)}")
    if diseases:
        prompt_parts.append(f"Detected diseases: {', '.join(diseases)}")
    if medicines:
        prompt_parts.append(f"Detected medicines: {', '.join(medicines)}")

    prompt_parts.append(f"\nKnowledge base context:\n{kb_context}")
    prompt_parts.append("\nProvide a comprehensive, doctor-like response following the guidelines.")

    return "\n".join(prompt_parts)


def generate_medical_response(
    message: str,
    intent_name: str,
    entities: Dict[str, List[str]],
    model: str = "llama-3.3-70b-versatile",
) -> str:
    """
    Generate AI-powered medical response using Groq API.

    Args:
        message: User's input message
        intent_name: Classified intent (Symptom_Check, Disease_Info, etc.)
        entities: Extracted entities (diseases, symptoms, medicines)
        model: Groq model to use

    Returns:
        AI-generated medical guidance response
    """
    try:
        client = _get_groq_client()
        kb = load_kb()

        # Build context and prompts
        kb_context = _build_kb_context(intent_name, entities, kb)
        system_prompt = _build_system_prompt()
        user_prompt = _build_user_prompt(message, intent_name, entities, kb_context)

        # Call Groq API
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.7,
            max_tokens=1024,
            top_p=0.9,
        )

        # Extract response text
        if response.choices and len(response.choices) > 0:
            return response.choices[0].message.content.strip()
        else:
            raise ValueError("No response from Groq API")

    except Exception as e:
        # Return error message for fallback handling
        raise RuntimeError(f"Groq API error: {str(e)}")


def generate_emergency_response() -> str:
    """Generate emergency response (no API call needed)."""
    return (
        "⚠️ EMERGENCY ALERT ⚠️\n\n"
        "Your message indicates a potential medical emergency. Please take immediate action:\n\n"
        "1. Call emergency services (911 or your local emergency number) immediately\n"
        "2. Do NOT drive yourself - call an ambulance or have someone drive you\n"
        "3. If possible, stay calm and follow emergency dispatcher instructions\n"
        "4. If you're with someone, alert them to your condition\n\n"
        "Common emergency symptoms include:\n"
        "- Chest pain or pressure\n"
        "- Difficulty breathing or shortness of breath\n"
        "- Severe bleeding\n"
        "- Loss of consciousness\n"
        "- Stroke symptoms (face drooping, arm weakness, speech difficulty)\n"
        "- Severe allergic reactions\n\n"
        "DO NOT wait for this chatbot's advice. Seek immediate professional medical help."
    )
