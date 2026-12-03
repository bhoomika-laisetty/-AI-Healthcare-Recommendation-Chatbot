from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass(frozen=True)
class DiseaseEntry:
    disease: str
    symptoms: List[str]
    precautions: List[str]
    warning: str
    about: str
    home_remedies: List[str] = None
    suggested_medicines: List[str] = None

    def __post_init__(self):
        # Handle None values for optional fields
        if self.home_remedies is None:
            object.__setattr__(self, 'home_remedies', [])
        if self.suggested_medicines is None:
            object.__setattr__(self, 'suggested_medicines', [])



@dataclass(frozen=True)
class MedicineEntry:
    medicine: str
    use: str
    warnings: List[str]
    when_to_see_doctor: List[str]


@dataclass(frozen=True)
class KnowledgeBase:
    diseases: Dict[str, DiseaseEntry]
    medicines: Dict[str, MedicineEntry]
    symptoms: List[str]
    emergency_keywords: List[str]
    wellness_tips: List[str]


def _kb_path() -> Path:
    return Path(__file__).resolve().parent / "knowledge_base" / "kb.json"


def load_kb() -> KnowledgeBase:
    data = json.loads(_kb_path().read_text(encoding="utf-8"))

    diseases: Dict[str, DiseaseEntry] = {}
    for d in data.get("diseases", []):
        entry = DiseaseEntry(
            disease=str(d.get("disease", "")).strip(),
            symptoms=[str(x).strip() for x in d.get("symptoms", [])],
            precautions=[str(x).strip() for x in d.get("precautions", [])],
            warning=str(d.get("warning", "")).strip(),
            about=str(d.get("about", "")).strip(),
            home_remedies=[str(x).strip() for x in d.get("home_remedies", [])] if d.get("home_remedies") else [],
            suggested_medicines=[str(x).strip() for x in d.get("suggested_medicines", [])] if d.get("suggested_medicines") else [],
        )
        if entry.disease:
            diseases[entry.disease] = entry


    medicines: Dict[str, MedicineEntry] = {}
    for m in data.get("medicines", []):
        entry = MedicineEntry(
            medicine=str(m.get("medicine", "")).strip(),
            use=str(m.get("use", "")).strip(),
            warnings=[str(x).strip() for x in m.get("warnings", [])],
            when_to_see_doctor=[str(x).strip() for x in m.get("when_to_see_doctor", [])],
        )
        if entry.medicine:
            medicines[entry.medicine] = entry

    symptoms = [str(x).strip() for x in data.get("symptoms", [])]
    emergency_keywords = [str(x).strip() for x in data.get("emergency_keywords", [])]
    wellness_tips = [str(x).strip() for x in data.get("wellness_tips", [])]

    return KnowledgeBase(
        diseases=diseases,
        medicines=medicines,
        symptoms=symptoms,
        emergency_keywords=emergency_keywords,
        wellness_tips=wellness_tips,
    )
