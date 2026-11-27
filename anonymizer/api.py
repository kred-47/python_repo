"""HTTP-обёртка анонимайзера: FastAPI, порт по умолчанию 8002.

Запуск:
    .venv/bin/python -m uvicorn anonymizer.api:app --port 8002
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from anonymizer.operators import OPERATORS
from anonymizer.predict import Detector, anonymize_document
from anonymizer.profiles import PROFILES, apply_profile

app = FastAPI(title="PII Anonymizer", version="0.1.0")

# модель грузится один раз при старте, а не на каждый запрос
detector = Detector()


class TextRequest(BaseModel):
    text: str = Field(min_length=1, description="текст для обработки")


class AnonymizeRequest(TextRequest):
    mode: str = Field(default="mask", pattern="^(mask|tokenize)$")
    profile: str | None = Field(
        default=None,
        description=f"профиль замены: {', '.join(sorted(PROFILES))}",
    )
    operators: dict[str, dict] | None = Field(
        default=None,
        description=(
            "карта «тип сущности → оператор», плюс ключ DEFAULT; "
            "пример: {\"CARD\": {\"type\": \"mask\", \"keep_tail\": 4}, "
            "\"DEFAULT\": {\"type\": \"hash\", \"salt\": \"...\"}}"
        ),
    )


@app.get("/")
def root() -> dict:
    return {
        "message": "PII Anonymizer is running",
        "device": str(detector.device),
        "labels": sorted(set(detector.id2label.values()) - {"O"}),
        "operators": sorted(OPERATORS),
        "profiles": sorted(PROFILES),
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "device": str(detector.device)}


@app.post("/detect")
def detect(request: TextRequest) -> dict:
    entities = detector.detect(request.text)
    return {"text": request.text, "entities": entities}


@app.post("/anonymize")
def anonymize_text(request: AnonymizeRequest) -> dict:
    entities = detector.detect(request.text)
    if request.profile:
        result = apply_profile(request.text, entities, request.profile)
        return {
            "original": request.text,
            "anonymized": result["text"],
            "mode": request.mode,
            "profile": request.profile,
            "entities": entities,
            "items": result["items"],
        }
    result = anonymize_document(request.text, entities, request.operators)
    return {
        "original": request.text,
        "anonymized": result["text"],
        "mode": request.mode,
        "entities": entities,
        "items": result["items"],
    }
