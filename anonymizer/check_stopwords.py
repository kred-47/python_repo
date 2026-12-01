"""Проверка стоп-слов для правил ФИО: ловушки не должны становиться именами.

Правило «гражданин + слово» ловит любое слово с заглавной буквы. Стоп-слова
отсекают города, организации, месяцы и юридические термины.

Проверяются три вещи:
1. Ловушки («гражданин России», «меня зовут Понедельник») не дают PER.
2. Настоящие имена по-прежнему находятся — иначе мы просто выключили правило.
3. Размер словаря и его категории видны в отчёте.
"""

from __future__ import annotations

import sys

from anonymizer import stopwords
from anonymizer.recognizers import registry

# Фразы-ловушки: до расширения словаря правило ФИО находило здесь PER.
TRAPS: tuple[str, ...] = (
    "Гражданин Российской Федерации подал иск.",
    "Гражданин Москвы подал иск.",
    "Гражданин Татарстана подал иск.",
    "Гражданин Судья отказал.",  # «Судья» намеренно нет в списке — это проверка ниже
    "Меня зовут Понедельник.",
    "Гражданин Газпром подал иск.",
    "На имя Январь оформлен заказ.",
)

# Контроль: настоящие имена должны находиться.
CONTROLS: tuple[str, ...] = (
    "Гражданин Иванов Иван Иванович подал иск.",
    "Меня зовут Александр Петров.",
)


def _per_spans(text: str) -> list[dict]:
    return [span for span in registry.analyze(text) if span.entity_type == "PER"]


def main() -> int:
    failures: list[str] = []

    def expect(label: str, actual, expected=True) -> None:
        ok = actual == expected
        print(f"  {'ok  ' if ok else 'ПРОВАЛ'} {label}")
        if not ok:
            print(f"        получено: {actual!r}")
            print(f"        ожидалось: {expected!r}")
            failures.append(label)

    print(f"словарь: {len(stopwords.NAME_STOPWORDS)} слов")
    print("  категории: " + ", ".join(
        f"{name.lower()}={len(getattr(stopwords, name))}"
        for name in ("CITIES", "REGIONS", "COUNTRIES", "ORGS", "MONTHS", "WEEKDAYS", "LEGAL_TERMS")
    ))
    print()

    print("ловушки не становятся людьми")
    for text in TRAPS:
        found = [span.as_span(text)["text"] for span in _per_spans(text)]
        expect(f"{text!r} → {found}", found, [])

    print()
    print("настоящие имена находятся")
    for text in CONTROLS:
        found = [span.as_span(text)["text"] for span in _per_spans(text)]
        expect(f"{text!r} → {found}", bool(found), True)

    print()
    passed = len(TRAPS) + len(CONTROLS) - len(failures)
    print(f"ИТОГ: {passed} из {len(TRAPS) + len(CONTROLS)} проверок прошли")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
