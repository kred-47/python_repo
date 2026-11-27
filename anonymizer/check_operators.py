"""Самопроверка операторов замены: маска, хеш, redact, replace, keep.

Устроено как `check.py`: без pytest, печатает по строке на пробу и падает
с кодом 1, если хоть одна проба не прошла.

Запуск:
    python -m anonymizer.check_operators
"""

from __future__ import annotations

import os
import sys

from anonymizer.operators import (
    MASK_PRESETS,
    OperatorError,
    apply_all,
    apply_operator,
    resolve_operator,
)

CARD = "2202 2024 1234 5674"
PHONE = "+7 (916) 123-45-67"


def _expect(label: str, actual, expected) -> bool:
    ok = actual == expected
    mark = "ok  " if ok else "ПРОВАЛ"
    print(f"  {mark} {label}")
    if not ok:
        print(f"        получено: {actual!r}")
        print(f"        ожидалось: {expected!r}")
    return ok


def _expect_raises(label: str, func, error=Exception) -> bool:
    try:
        func()
    except error as exc:
        print(f"  ok   {label} → {type(exc).__name__}: {exc}")
        return True
    except Exception as exc:  # noqa: BLE001 — нужен именно факт «не то исключение»
        print(f"  ПРОВАЛ {label}: ожидалось {error.__name__}, получено {type(exc).__name__}: {exc}")
        return False
    print(f"  ПРОВАЛ {label}: ошибки не было")
    return False


def main() -> int:
    results: list[bool] = []

    print("маска")
    results.append(_expect(
        "карта: последние четыре цифры открыты",
        apply_operator(CARD, "CARD", "mask", MASK_PRESETS["CARD"]),
        "•••• •••• •••• 5674",
    ))
    results.append(_expect(
        "телефон: последние две цифры открыты",
        apply_operator(PHONE, "PHONE", "mask", MASK_PRESETS["PHONE"]),
        "+• (•••) •••-••-67",
    ))
    results.append(_expect(
        "пресет подставляется по типу, если параметров нет",
        apply_operator(CARD, "CARD", "mask"),
        "•••• •••• •••• 5674",
    ))
    results.append(_expect(
        "стиль Presidio: chars_to_mask + from_end",
        apply_operator("12345678", "CARD", "mask", {"chars_to_mask": 4, "from_end": True}),
        "1234••••",
    ))
    results.append(_expect(
        "стиль Presidio: from_end=False закрывает начало",
        apply_operator("12345678", "CARD", "mask", {"chars_to_mask": 4, "from_end": False}),
        "••••5678",
    ))
    results.append(_expect(
        "значение короче keep_tail не маскируется",
        apply_operator("67", "PHONE", "mask", {"keep_tail": 2}),
        "67",
    ))
    results.append(_expect_raises(
        "mask без chars_to_mask и keep_tail",
        lambda: apply_operator("1234", "CARD", "mask", {"masking_char": "*"}),
        OperatorError,
    ))
    results.append(_expect_raises(
        "masking_char длиной больше одного символа",
        lambda: apply_operator("1234", "CARD", "mask", {"chars_to_mask": 2, "masking_char": "**"}),
        OperatorError,
    ))

    print("замена и удаление")
    results.append(_expect(
        "replace по умолчанию даёт <ТИП>",
        apply_operator("Петров", "PER", "replace"),
        "<PER>",
    ))
    results.append(_expect(
        "replace с new_value",
        apply_operator("Петров", "PER", "replace", {"new_value": "Клиент"}),
        "Клиент",
    ))
    results.append(_expect(
        "redact удаляет значение",
        apply_operator("Петров", "PER", "redact"),
        "",
    ))
    results.append(_expect(
        "keep оставляет как есть",
        apply_operator("Петров", "PER", "keep"),
        "Петров",
    ))
    results.append(_expect_raises(
        "неизвестный оператор",
        lambda: apply_operator("Петров", "PER", "encrypt"),
        OperatorError,
    ))

    print("хеш")
    first = apply_operator("Иванов Иван", "PER", "hash", {"salt": "s1"})
    other = apply_operator("Иванов Иван", "PER", "hash", {"salt": "s2"})
    results.append(_expect("одинаковая соль и то же значение → одинаковый хеш", first,
                           apply_operator("Иванов  Иван", "PER", "hash", {"salt": "s1"})))
    results.append(_expect("другая соль → другой хеш", first != other, True))
    results.append(_expect("длина sha256 — 64 символа", len(first), 64))
    saved_salt = os.environ.pop("ANONYMIZER_SALT", None)
    try:
        results.append(_expect_raises(
            "хеш без соли — ошибка, а не случайный результат",
            lambda: apply_operator("Иванов Иван", "PER", "hash"),
            OperatorError,
        ))
    finally:
        if saved_salt is not None:
            os.environ["ANONYMIZER_SALT"] = saved_salt

    print("дата в аналитике")
    results.append(_expect(
        "остаётся только год",
        apply_operator("22.11.1990", "DATE", "date_year"),
        "1990",
    ))
    results.append(_expect(
        "год из даты словами",
        apply_operator("2 апреля 2024 года", "DATE", "date_year"),
        "2024",
    ))

    print("выбор оператора")
    results.append(_expect(
        "тип важнее DEFAULT",
        resolve_operator("CARD", {"CARD": {"type": "mask", "keep_tail": 4}, "DEFAULT": {"type": "redact"}}),
        ("mask", {"keep_tail": 4}),
    ))
    results.append(_expect(
        "нет типа → DEFAULT",
        resolve_operator("PER", {"DEFAULT": {"type": "redact"}}),
        ("redact", {}),
    ))
    results.append(_expect("пустая карта → replace", resolve_operator("PER", None), ("replace", {})))
    results.append(_expect(
        "строка вместо объекта тоже допустима",
        resolve_operator("PER", {"PER": "keep"}),
        ("keep", {}),
    ))
    results.append(_expect_raises(
        "конфигурация без type",
        lambda: resolve_operator("PER", {"PER": {"salt": "x"}}),
        OperatorError,
    ))

    print("журнал замен")
    text = "Клиент Петров, карта 2202 2024 1234 5674."
    person_start = text.find("Петров")
    card_start = text.find(CARD)
    entities = [
        {"type": "PER", "start": person_start, "end": person_start + len("Петров"), "text": "Петров"},
        {"type": "CARD", "start": card_start, "end": card_start + len(CARD), "text": CARD},
    ]
    result = apply_all(text, entities, {
        "PER": {"type": "replace", "new_value": "Клиент-1"},
        "CARD": {"type": "mask", "keep_tail": 4},
    })
    results.append(_expect(
        "текст после замены",
        result["text"],
        "Клиент Клиент-1, карта •••• •••• •••• 5674.",
    ))
    results.append(_expect("в журнале две записи", len(result["items"]), 2))
    results.append(_expect(
        "журнал отсортирован по позиции",
        [item["type"] for item in result["items"]],
        ["PER", "CARD"],
    ))
    results.append(_expect(
        "исходное значение в журнал не попадает",
        any("Петров" in str(item) for item in result["items"]),
        False,
    ))
    results.append(_expect(
        "без операторов работает прежний <ТИП>",
        apply_all(text, entities)["text"],
        "Клиент <PER>, карта <CARD>.",
    ))
    results.append(_expect(
        "перекрывающийся спан не ломает замену",
        apply_all(text, [
            {"type": "PER", "start": person_start, "end": person_start + 6},
            {"type": "PER", "start": person_start, "end": person_start + 3},
        ])["text"],
        "Клиент <PER>, карта 2202 2024 1234 5674.",
    ))

    failed = results.count(False)
    print()
    if failed:
        print(f"ИТОГ: провалов {failed} из {len(results)}")
        return 1
    print(f"ИТОГ: все {len(results)} проб прошли")
    return 0


if __name__ == "__main__":
    sys.exit(main())
