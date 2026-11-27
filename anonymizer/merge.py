"""Объединение результатов NER и regex-слоя перед заменой.

Три правила:

1. regex важнее NER: структурные типы («паспорт 45 12 345678», телефон,
   карта) надёжнее ловятся формулой, чем моделью.
2. Спаны упорядочены по силе (источник, балл, длина), и при пересечении
   сильный выигрывает. Слабый не выбрасывается целиком, как раньше, а
   обрезается до непересекающегося остатка — но остаток принимается,
   только если проходит `is_valid_span` и не короче двух символов.
   Иначе из «80403118947» получился бы огрызок «8», который портит текст,
   ничего не защищая.
3. Соседние спаны одного типа склеиваются, если между ними только пробелы
   и запятые — так ФИО и составной адрес не рвутся на куски.

Склейка при частичном пересечении, как в Presidio (`<PHONE_NUMBER><SSN>`),
не делается: для юридического документа это мусор в тексте.
"""

from __future__ import annotations

from anonymizer.regex_layer import is_valid_span

SEPARATORS = " ,"
MIN_SPAN_LEN = 2

# Обрезать до остатка имеет смысл только для структурных типов: «220» от карты
# или «8» от телефона не нужны, но и не вредят, а вот обрывок адреса или
# фамилии («д. 55» → «55») в тексте бесполезен. Для остальных типов работает
# прежнее правило: пересеклись с более сильным — уступили целиком.
TRIMMABLE = {"EMAIL", "BANK_ACC", "PHONE", "CARD", "DOC", "GOV_ID", "PWD"}

# Источник важнее балла: правило точнее модели на структурных типах.
SOURCE_RANK = {"regex": 1, "ner": 0}


def _order(span: dict) -> tuple[int, float, int]:
    """Ключ сортировки: сначала источник, потом балл, потом длина."""
    return (
        SOURCE_RANK.get(span.get("source", "regex"), 1),
        float(span.get("score", 0.5)),
        span["end"] - span["start"],
    )


def _overlaps(first: dict, second: dict) -> bool:
    return first["start"] < second["end"] and second["start"] < first["end"]


def _subtract(start: int, end: int, taken: dict) -> list[tuple[int, int]]:
    """Оставляет от интервала куски, не занятые уже принятым спаном."""
    if end <= taken["start"] or start >= taken["end"]:
        return [(start, end)]
    pieces = []
    if start < taken["start"]:
        pieces.append((start, taken["start"]))
    if end > taken["end"]:
        pieces.append((taken["end"], end))
    return pieces


def _note(trace: list[dict] | None, decision: dict) -> None:
    if trace is not None:
        trace.append(decision)


def merge_entities(text: str, ner: list[dict], regex: list[dict],
                   trace: list[dict] | None = None) -> list[dict]:
    """Возвращает итоговые спаны: непересекающиеся, склеенные, со score."""
    candidates: list[dict] = []
    for entity in regex:
        candidates.append({**entity, "source": entity.get("source", "regex")})
    for entity in ner:
        if not is_valid_span(entity["type"], entity["text"]):
            _note(trace, {
                "type": entity["type"], "text": entity["text"],
                "source": entity.get("source", "ner"), "decision": "dropped",
                "reason": "не прошёл проверку is_valid_span",
            })
            continue
        candidates.append({**entity, "source": entity.get("source", "ner")})

    candidates.sort(key=_order, reverse=True)

    accepted: list[dict] = []
    for candidate in candidates:
        pieces = [(candidate["start"], candidate["end"])]
        for taken in accepted:
            if not _overlaps({"start": pieces[0][0], "end": pieces[-1][1]}, taken) and len(pieces) == 1:
                continue
            pieces = [
                part for start, end in pieces for part in _subtract(start, end, taken)
            ]
            if not pieces:
                break

        for start, end in pieces:
            if end - start < MIN_SPAN_LEN:
                _note(trace, {
                    "type": candidate["type"], "source": candidate.get("source", "ner"),
                    "decision": "dropped", "reason": "остаток короче двух символов",
                })
                continue

            trimmed = (start, end) != (candidate["start"], candidate["end"])
            if trimmed and candidate["type"] not in TRIMMABLE:
                _note(trace, {
                    "type": candidate["type"], "source": candidate.get("source", "ner"),
                    "decision": "dropped",
                    "reason": "пересёкся с более сильным спаном, обрывок этого типа не нужен",
                })
                continue

            value = text[start:end]
            if trimmed and not is_valid_span(candidate["type"], value):
                    _note(trace, {
                        "type": candidate["type"], "text": value,
                        "source": candidate.get("source", "ner"), "decision": "dropped",
                        "reason": "обрезанный остаток не прошёл формулу типа",
                    })
                    continue

            accepted.append({
                **candidate,
                "start": start,
                "end": end,
                "text": value,
            })
            _note(trace, {
                "type": candidate["type"], "text": value,
                "source": candidate.get("source", "ner"),
                "score": candidate.get("score"),
                "rule": candidate.get("rule"),
                "decision": "kept",
                "trimmed": (start, end) != (candidate["start"], candidate["end"]),
            })

    accepted.sort(key=lambda entity: (entity["start"], entity["end"]))

    merged: list[dict] = []
    for entity in accepted:
        if merged and merged[-1]["type"] == entity["type"]:
            # Склеиваем только то, что разбил один и тот же распознаватель:
            # иначе «д. 55» и кусок модели «83-89» слипаются в один адрес.
            same_origin = (
                merged[-1].get("source") == entity.get("source")
                and merged[-1].get("rule") == entity.get("rule")
            )
            gap = text[merged[-1]["end"]: entity["start"]]
            if same_origin and gap.strip(SEPARATORS) == "":
                merged[-1]["end"] = entity["end"]
                merged[-1]["text"] = text[merged[-1]["start"]: entity["end"]]
                if entity.get("score", 0) > merged[-1].get("score", 0):
                    merged[-1]["score"] = entity["score"]
                continue
        merged.append(entity)

    return merged
