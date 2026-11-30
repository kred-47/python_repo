"""Перф-гейт: поиск не должен «думать» на больших и неудобных входах.

История. На 20 000 символов из одних цифр обработка уходила в таймаут:
правило `MONEY` перебирало все смеси цифр и пробелов, а `EMAIL` — все
варианты перед отсутствующим «@». На обычном тексте это не видно, но
выписка банка или таблица реквизитов в договоре — это ровно длинный ряд
цифр.

Порог сознательно щедрый: мы ловим не «стало на 5 мс медленнее», а
возврат квадратичного поведения, когда 20 тысяч символов дают сотни
миллисекунд вместо единиц.

Запуск:
    python -m anonymizer.check_perf
"""

from __future__ import annotations

import sys
import time

from anonymizer.recognizers import registry

THRESHOLD_MS = 200.0
SIZE = 20_000


def cases() -> list[tuple[str, str]]:
    return [
        ("цифры подряд", "1" * SIZE),
        ("цифры с пробелами", "9 " * (SIZE // 2)),
        ("почти карта", "2202 " * (SIZE // 5)),
        ("цифры с дефисами", "1-2-" * (SIZE // 4)),
        ("кириллица", "а" * SIZE),
        ("договор", (
            "Договор № 12/2024 от 01.02.2024. ООО «Ромашка» (ОГРН 1157746123402), "
            "р/с 40702810400000012345, БИК 044525225. Сумма 150 000 рублей. "
        ) * 110),
    ]


def main() -> int:
    print(f"перф-гейт: порог {THRESHOLD_MS:.0f} мс на ~{SIZE} символов")
    print(f"{'вход':<24}{'длина':>8}{'время, мс':>12}")
    print("-" * 44)

    failures: list[tuple[str, float]] = []
    for name, text in cases():
        # прогрев: первый прогон включает разбор регулярки в кеш интерпретатора
        registry.analyze(text[:1_000])

        start = time.perf_counter()
        registry.analyze(text)
        elapsed = (time.perf_counter() - start) * 1000

        mark = "" if elapsed <= THRESHOLD_MS else "  ← медленно"
        print(f"{name:<24}{len(text):>8}{elapsed:>12.1f}{mark}")
        if elapsed > THRESHOLD_MS:
            failures.append((name, elapsed))

    print()
    if failures:
        print(f"ИТОГ: медленных входов {len(failures)} из {len(cases())}")
        for name, elapsed in failures:
            print(f"  {name}: {elapsed:.0f} мс при пороге {THRESHOLD_MS:.0f}")
        return 1

    print(f"ИТОГ: все {len(cases())} входов уложились в {THRESHOLD_MS:.0f} мс")
    return 0


if __name__ == "__main__":
    sys.exit(main())
