from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List


@dataclass(frozen=True)
class ModelOption:
    id: str
    name: str
    description: str


INTENT_MODELS: List[ModelOption] = [
    ModelOption(
        id="bart_mnli",
        name="BART MNLI Zero-Shot",
        description="facebook/bart-large-mnli (zero-shot classification)",
    ),
    ModelOption(
        id="clinicalbert_similarity",
        name="ClinicalBERT Similarity",
        description="emilyalsentzer/Bio_ClinicalBERT (embedding similarity, no training)",
    ),
]

ENTITY_MODELS: List[ModelOption] = [
    ModelOption(
        id="kb_matcher",
        name="Knowledge Base Matcher",
        description="Dictionary/phrase matching using local KB",
    ),
    ModelOption(
        id="biomedical_ner",
        name="Biomedical NER",
        description="d4data/biomedical-ner-all (token classification)",
    ),
]


def get_intent_model_ids() -> List[str]:
    return [m.id for m in INTENT_MODELS]


def get_entity_model_ids() -> List[str]:
    return [m.id for m in ENTITY_MODELS]


def find_option(options: List[ModelOption], option_id: str) -> ModelOption | None:
    for opt in options:
        if opt.id == option_id:
            return opt
    return None
