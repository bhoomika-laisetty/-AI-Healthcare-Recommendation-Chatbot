from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, pipeline


INTENT_LABELS: List[Tuple[str, str]] = [
    ("I1", "Symptom_Check"),
    ("I2", "Disease_Info"),
    ("I3", "Medicine_Info"),
    ("I4", "Emergency"),
    ("I5", "General_Health"),
]

INTENT_DESCRIPTIONS: Dict[str, str] = {
    "Symptom_Check": "User reports symptoms and wants guidance or precautions.",
    "Disease_Info": "User asks about a disease, condition, causes, symptoms, or prevention.",
    "Medicine_Info": "User asks about a medicine, drug usage, side effects, interactions, or warnings.",
    "Emergency": "User describes critical symptoms needing urgent care.",
    "General_Health": "User asks about lifestyle, diet, exercise, wellness and general health tips.",
}


@dataclass(frozen=True)
class IntentResult:
    intent_id: str
    intent_name: str
    score: float
    scores: Dict[str, float]


_bart_pipe = None
_clinical_tokenizer = None
_clinical_model = None
_intent_texts = None
_intent_embeddings = None


def _get_bart_pipe():
    global _bart_pipe
    if _bart_pipe is None:
        _bart_pipe = pipeline(
            task="zero-shot-classification",
            model="facebook/bart-large-mnli",
        )
    return _bart_pipe


def _mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / denom


def _get_clinicalbert():
    global _clinical_tokenizer, _clinical_model
    if _clinical_tokenizer is None or _clinical_model is None:
        _clinical_tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
        _clinical_model = AutoModel.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
        _clinical_model.eval()
    return _clinical_tokenizer, _clinical_model


def _ensure_intent_embeddings():
    global _intent_texts, _intent_embeddings
    if _intent_embeddings is not None:
        return

    tokenizer, model = _get_clinicalbert()

    _intent_texts = [
        f"{name}: {INTENT_DESCRIPTIONS.get(name, name)}" for _, name in INTENT_LABELS
    ]

    inputs = tokenizer(
        _intent_texts,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )

    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        pooled = _mean_pool(outputs.last_hidden_state, inputs["attention_mask"]).cpu().numpy()

    _intent_embeddings = _l2_normalize(pooled.astype(np.float32))


def classify_intent_bart_mnli(text: str) -> IntentResult:
    pipe = _get_bart_pipe()

    labels = [name for _, name in INTENT_LABELS]
    result = pipe(
        sequences=text,
        candidate_labels=labels,
        hypothesis_template="This text is about {}.",
        multi_label=False,
    )

    scores = {label: float(score) for label, score in zip(result["labels"], result["scores"])}

    best_label = result["labels"][0]
    best_score = float(result["scores"][0])

    intent_id = next(iid for iid, name in INTENT_LABELS if name == best_label)
    return IntentResult(intent_id=intent_id, intent_name=best_label, score=best_score, scores=scores)


def classify_intent_clinicalbert_similarity(text: str) -> IntentResult:
    _ensure_intent_embeddings()
    tokenizer, model = _get_clinicalbert()

    inputs = tokenizer(
        [text],
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    )

    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        pooled = _mean_pool(outputs.last_hidden_state, inputs["attention_mask"]).cpu().numpy()

    query = _l2_normalize(pooled.astype(np.float32))

    sims = (_intent_embeddings @ query.T).reshape(-1)

    names = [name for _, name in INTENT_LABELS]
    scores = {name: float(sims[i]) for i, name in enumerate(names)}

    best_idx = int(np.argmax(sims))
    best_name = names[best_idx]
    intent_id = INTENT_LABELS[best_idx][0]

    best_score = float(sims[best_idx])
    return IntentResult(intent_id=intent_id, intent_name=best_name, score=best_score, scores=scores)


def classify_intent(text: str, model_id: str) -> IntentResult:
    if model_id == "bart_mnli":
        return classify_intent_bart_mnli(text)
    if model_id == "clinicalbert_similarity":
        return classify_intent_clinicalbert_similarity(text)
    raise ValueError(f"Unknown intent model: {model_id}")
