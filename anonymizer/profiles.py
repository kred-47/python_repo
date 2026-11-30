"""Профили-режимы: один и тот же документ под разные задачи.

Смысл в том, что «анонимизировать» — не одно действие. Вендору или облаку
отдаём закрытое почти полностью; внутри фирмы нужен читаемый документ, где
видны структура и суммы; для аналитики нужны псевдонимы и годы вместо дат.
Профиль — это карта операторов плюс порог балла, ниже которого спан не трогаем.

Бизнес-классов (организации, номера договоров, объекты интеллектуальной
собственности) здесь нет: они требуют новой схемы и нового чекпоинта.
"""

from __future__ import annotations

from anonymizer.operators import apply_all

PROFILES: dict[str, dict] = {
    "external": {
        "description": "Наружу: вендор, облако, нейросеть. Закрыто всё найденное.",
        "min_score": 0.5,
        "operators": {
            "DEFAULT": {"type": "hash"},
            "PER": {"type": "hash"},
            "EMAIL": {"type": "hash"},
            "CARD": {"type": "mask", "keep_tail": 4},
            "PHONE": {"type": "mask", "keep_tail": 2},
            "DOC": {"type": "mask", "keep_tail": 4},
            "GOV_ID": {"type": "mask", "keep_tail": 4},
            "BANK_ACC": {"type": "mask", "keep_tail": 4},
            "LOC": {"type": "redact"},
            "DATE": {"type": "mask", "keep_tail": 4},
            "SECRET": {"type": "hash"},
            "ORG": {"type": "hash"},
            "ORG_ID": {"type": "mask", "keep_tail": 4},
            "BANK_REQ": {"type": "mask", "keep_tail": 4},
            "CONTRACT_NO": {"type": "hash"},
            "CASE_NO": {"type": "hash"},
            "IP_OBJ": {"type": "hash"},
            "MONEY": {"type": "replace", "new_value": "[сумма]"},
        },
    },
    "internal": {
        "description": "Внутри фирмы: люди закрыты, структура документа читается.",
        "min_score": 0.6,
        "operators": {
            "DEFAULT": {"type": "replace"},
            "PER": {"type": "replace"},
            "CARD": {"type": "mask", "keep_tail": 4},
            "PHONE": {"type": "mask", "keep_tail": 2},
            "DOC": {"type": "mask", "keep_tail": 4},
            "GOV_ID": {"type": "mask", "keep_tail": 4},
            "BANK_ACC": {"type": "mask", "keep_tail": 4},
            "DATE": {"type": "keep"},
            "LOC": {"type": "keep"},
            "SECRET": {"type": "hash"},
            "ORG": {"type": "keep"},
            "ORG_ID": {"type": "keep"},
            "BANK_REQ": {"type": "keep"},
            "CONTRACT_NO": {"type": "keep"},
            "CASE_NO": {"type": "keep"},
            "IP_OBJ": {"type": "keep"},
            "MONEY": {"type": "keep"},
        },
    },
    "analytics": {
        "description": "Аналитика: люди — псевдонимы, даты огрублены до года, адреса остаются.",
        "min_score": 0.6,
        "operators": {
            "DEFAULT": {"type": "replace", "new_value": "[скрыто]"},
            "PER": {"type": "hash", "truncate": 8},
            "DATE": {"type": "date_year"},
            "CARD": {"type": "mask", "keep_tail": 4},
            "PHONE": {"type": "mask", "keep_tail": 2},
            "DOC": {"type": "mask", "keep_tail": 4},
            "GOV_ID": {"type": "mask", "keep_tail": 4},
            "LOC": {"type": "keep"},
            "EMAIL": {"type": "keep"},
            "SECRET": {"type": "redact"},
            "ORG": {"type": "keep"},
            "MONEY": {"type": "keep"},
            "CONTRACT_NO": {"type": "keep"},
            "CASE_NO": {"type": "keep"},
            "IP_OBJ": {"type": "keep"},
            "ORG_ID": {"type": "keep"},
            "BANK_REQ": {"type": "keep"},
        },
    },
}


def apply_profile(text: str, entities: list[dict], profile: str) -> dict:
    """Применяет профиль: фильтр по баллу, затем замена с журналом."""
    if profile not in PROFILES:
        raise ValueError(
            f"неизвестный профиль {profile!r}; доступны: {', '.join(sorted(PROFILES))}"
        )
    config = PROFILES[profile]
    min_score = float(config.get("min_score", 0.0))

    kept = [entity for entity in entities if float(entity.get("score", 1.0)) >= min_score]
    result = apply_all(text, kept, config["operators"])
    result["profile"] = profile
    result["dropped_by_score"] = len(entities) - len(kept)
    return result
