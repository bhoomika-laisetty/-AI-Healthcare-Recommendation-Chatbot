from __future__ import annotations
from transformers import pipeline
import re
from dataclasses import dataclass
from typing import Any, Dict, List

from transformers import pipeline

from .kb import KnowledgeBase, load_kb


@dataclass(frozen=True)
class EntityExtractionResult:
    diseases: List[str]
    symptoms: List[str]
    medicines: List[str]
    raw: Any


_ner_pipe = None
_kb_cache: KnowledgeBase | None = None


def _get_kb() -> KnowledgeBase:
    global _kb_cache
    if _kb_cache is None:
        _kb_cache = load_kb()
    return _kb_cache


def _get_ner_pipe():
    global _ner_pipe
    if _ner_pipe is None:
        _ner_pipe = pipeline(
            task="token-classification",
            model="d4data/biomedical-ner-all",
            aggregation_strategy="simple",
        )
    return _ner_pipe


def _uniq(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        k = x.strip().lower()
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(x.strip())
    return out


def _norm_alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def extract_entities_kb_matcher(text: str) -> EntityExtractionResult:
    kb = _get_kb()

    diseases = []
    symptoms = []
    medicines = []

    lowered = text.lower()
    norm_text = _norm_alnum(text)

    def contains_phrase(phrase: str) -> bool:
        p = phrase.lower().strip()
        if not p:
            return False
        pattern = r"\\b" + re.escape(p) + r"\\b"
        return re.search(pattern, lowered) is not None

    def contains_phrase_loose(phrase: str) -> bool:
        p = phrase.strip()
        if not p:
            return False
        return _norm_alnum(p) in norm_text

    for d in kb.diseases.keys():
        if contains_phrase(d):
            diseases.append(d)

    for s in kb.symptoms:
        if contains_phrase(s):
            symptoms.append(s)

    for m in kb.medicines.keys():
        if contains_phrase(m) or contains_phrase_loose(m):
            medicines.append(m)

    return EntityExtractionResult(
        diseases=_uniq(diseases),
        symptoms=_uniq(symptoms),
        medicines=_uniq(medicines),
        raw=None,
    )


def extract_entities_biomedical_ner(text: str) -> EntityExtractionResult:
    pipe = _get_ner_pipe()
    ents = pipe(text)

    diseases = []
    symptoms = []
    medicines = []

    for e in ents:
        label = str(e.get("entity_group") or e.get("entity") or "").upper()
        word = str(e.get("word") or "").strip()
        if not word:
            continue

        if "DISEASE" in label or "DISORDER" in label:
            diseases.append(word)
        elif "CHEMICAL" in label or "DRUG" in label or "MED" in label:
            medicines.append(word)
        elif "SYMPTOM" in label or "SIGN" in label:
            symptoms.append(word)

    return EntityExtractionResult(
        diseases=_uniq(diseases),
        symptoms=_uniq(symptoms),
        medicines=_uniq(medicines),
        raw=ents,
    )


def extract_entities(text: str, model_id: str) -> EntityExtractionResult:
    if model_id == "kb_matcher":
        return extract_entities_kb_matcher(text)
    if model_id == "biomedical_ner":
        return extract_entities_biomedical_ner(text)
    raise ValueError(f"Unknown entity model: {model_id}")
