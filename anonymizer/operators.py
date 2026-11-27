"""Операторы замены найденных сущностей.

Идея взята у Presidio: замена — не одна функция, а набор операторов с
параметрами; для каждого типа сущности можно задать свой оператор, а ключ
`DEFAULT` задаёт поведение по умолчанию.

Отличия от Presidio, сделанные осознанно:

* маска не портит разделители: в «2202 2024 1234 5674» пробелы остаются,
  звёздочками закрываются только значимые символы;
* `hash` без соли падает с ошибкой, а не подставляет случайную соль:
  иначе одинаковое значение в двух документах даёт разные хеши и
  воспроизводимость теряется;
* оператор `replace` без параметра подставляет `<ТИП>`, как и раньше,
  чтобы не ломать текущий вывод `mode="mask"`.

Замена идёт справа налево, чтобы не сбить смещения; журнал замен
(`items`) возвращается рядом с текстом — он нужен API и карте соответствия.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Callable

DEFAULT_MASK_CHAR = "•"
SALT_ENV = "ANONYMIZER_SALT"

# Сколько значимых символов оставить открытыми для «читаемой» маски.
# Карта: видно последние четыре цифры, остальное закрыто.
MASK_PRESETS: dict[str, dict] = {
    "CARD": {"keep_tail": 4},
    "PHONE": {"keep_tail": 2},
    "DOC": {"keep_tail": 4},
    "GOV_ID": {"keep_tail": 4},
    "BANK_ACC": {"keep_tail": 4},
}


class OperatorError(ValueError):
    """Ошибка параметров оператора: текст сообщения показывается пользователю."""


def _significant(value: str) -> list[int]:
    """Позиции символов, которые имеет смысл закрывать (буквы и цифры)."""
    return [index for index, char in enumerate(value) if char.isalnum()]


def mask(value: str, entity_type: str, params: dict) -> str:
    """Закрывает символы маскирующим символом, разделители оставляет.

    Параметры (как у Presidio, плюс удобный `keep_tail`):
        masking_char  — чем закрывать, ровно один символ;
        chars_to_mask — сколько значимых символов закрыть;
        from_end      — считать закрываемые символы с конца (по умолчанию да);
        keep_tail     — сколько последних значимых символов оставить открытыми.
    """
    char = params.get("masking_char", DEFAULT_MASK_CHAR)
    if not isinstance(char, str) or len(char) != 1:
        raise OperatorError(
            f"masking_char должен быть одним символом, получено {char!r}"
        )

    positions = _significant(value)
    keep_tail = params.get("keep_tail")
    chars_to_mask = params.get("chars_to_mask")

    if keep_tail is not None:
        try:
            keep_tail = int(keep_tail)
        except (TypeError, ValueError) as exc:
            raise OperatorError(f"keep_tail должен быть числом, получено {keep_tail!r}") from exc
        if keep_tail < 0:
            raise OperatorError(f"keep_tail не может быть отрицательным: {keep_tail}")
        chars_to_mask = max(0, len(positions) - keep_tail)
        from_end = False
    else:
        if chars_to_mask is None:
            raise OperatorError(
                "mask требует chars_to_mask или keep_tail — иначе непонятно, что закрывать"
            )
        try:
            chars_to_mask = int(chars_to_mask)
        except (TypeError, ValueError) as exc:
            raise OperatorError(
                f"chars_to_mask должен быть числом, получено {chars_to_mask!r}"
            ) from exc
        if chars_to_mask < 0:
            raise OperatorError(f"chars_to_mask не может быть отрицательным: {chars_to_mask}")
        from_end = bool(params.get("from_end", True))

    if chars_to_mask == 0 or not positions:
        return value

    targets = set(
        positions[-chars_to_mask:] if from_end else positions[:chars_to_mask]
    )
    return "".join(char if index in targets else original for index, original in enumerate(value))


def replace(value: str, entity_type: str, params: dict) -> str:
    """Подставляет заданное значение, по умолчанию — `<ТИП>`."""
    new_value = params.get("new_value")
    if new_value is None or new_value == "":
        return f"<{entity_type}>"
    if not isinstance(new_value, str):
        raise OperatorError(f"new_value должен быть строкой, получено {new_value!r}")
    return new_value


def redact(value: str, entity_type: str, params: dict) -> str:
    """Удаляет сущность из текста целиком."""
    return ""


def keep(value: str, entity_type: str, params: dict) -> str:
    """Оставляет сущность как есть — тип найден, но не скрывается."""
    return value


def date_year(value: str, entity_type: str, params: dict) -> str:
    """Оставляет от даты только год: для аналитики дата рождения не нужна."""
    match = re.search(r"\b(1[89]\d{2}|20\d{2})\b", value)
    return match.group(1) if match else "<ГОД>"


def hash_value(value: str, entity_type: str, params: dict) -> str:
    """Необратимый хеш с солью: одинаковое значение — одинаковый хеш.

    Соль обязательна: без неё результат нельзя воспроизвести между вызовами,
    а значит нельзя склеить одно и то же лицо в разных документах.
    """
    salt = params.get("salt") or os.environ.get(SALT_ENV, "")
    if not salt:
        raise OperatorError(
            "hash требует параметр salt или переменную окружения "
            f"{SALT_ENV}: без соли одинаковые значения получат разные хеши"
        )
    algorithm = str(params.get("hash_type", "sha256")).lower()
    if algorithm not in ("sha256", "sha512"):
        raise OperatorError(f"hash_type поддерживает sha256 и sha512, получено {algorithm!r}")

    normalized = " ".join(str(value).split())
    payload = f"{salt}|{entity_type}|{normalized}".encode("utf-8")
    digest = hashlib.new(algorithm, payload).hexdigest()
    truncate = params.get("truncate")
    if truncate:
        digest = digest[: int(truncate)]
    return digest


OPERATORS: dict[str, Callable[[str, str, dict], str]] = {
    "replace": replace,
    "redact": redact,
    "mask": mask,
    "hash": hash_value,
    "keep": keep,
    "date_year": date_year,
}


def apply_operator(value: str, entity_type: str, operator: str, params: dict | None = None) -> str:
    """Применяет оператор по имени; неизвестное имя — ошибка, а не тихий replace."""
    if operator not in OPERATORS:
        raise OperatorError(
            f"неизвестный оператор {operator!r}; доступны: {', '.join(sorted(OPERATORS))}"
        )
    params = dict(params or {})
    if operator == "mask" and not params:
        params = dict(MASK_PRESETS.get(entity_type, {}))
    return OPERATORS[operator](value, entity_type, params)


def resolve_operator(entity_type: str, operators: dict[str, dict] | None) -> tuple[str, dict]:
    """Тип → его оператор, иначе DEFAULT, иначе replace."""
    operators = operators or {}
    config = operators.get(entity_type)
    if config is None:
        config = operators.get("DEFAULT")
    if config is None:
        return "replace", {}

    if isinstance(config, str):
        return config, {}
    if not isinstance(config, dict):
        raise OperatorError(
            f"оператор для {entity_type} должен быть строкой или объектом, получено {type(config).__name__}"
        )

    config = dict(config)
    operator = config.pop("type", None) or config.pop("operator", None)
    if not operator:
        raise OperatorError(
            f"в конфигурации оператора для {entity_type} нет поля type"
        )
    return str(operator), config


def apply_all(text: str, entities: list[dict], operators: dict[str, dict] | None = None) -> dict:
    """Заменяет все сущности и возвращает текст вместе с журналом замен.

    Журнал (`items`) содержит тип, границы, имя оператора и то, что подставлено
    вместо исходного значения. Само исходное значение в журнал не попадает:
    он уходит в API, а исходные данные должны остаться в документе.
    """
    ordered = sorted(entities, key=lambda item: (item["start"], item["end"]), reverse=True)

    result = text
    items: list[dict] = []
    applied_start = len(text) + 1

    for entity in ordered:
        start, end = int(entity["start"]), int(entity["end"])
        entity_type = str(entity.get("type", ""))
        value = text[start:end]

        if end > applied_start:
            # спан перекрывает уже заменённый участок — в detect такого быть не должно
            continue

        operator, params = resolve_operator(entity_type, operators)
        replacement = apply_operator(value, entity_type, operator, params)

        result = result[:start] + replacement + result[end:]
        applied_start = start
        items.append({
            "type": entity_type,
            "start": start,
            "end": end,
            "operator": operator,
            "after": replacement,
        })

    items.reverse()
    return {"text": result, "items": items}
