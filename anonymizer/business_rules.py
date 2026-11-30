"""Правила для бизнес-классов: организации, реквизиты, договоры, ИС, секреты.

Зачем отдельный модуль. Персональные классы — про человека, и там работает
модель плюс формулы. Бизнес-классы (ОГРН, расчётный счёт, номер договора,
патент) — это почти всегда формат с контрольной суммой или обязательным
словом рядом. Учить их моделью дорого и бессмысленно: формула точнее.

Поэтому пока модель их не знает вообще — всё держится на правилах. Когда
появится размеченный набор, эти же правила останутся как второй источник,
а модель добавит то, что формой не описать (названия организаций в косвенных
падежах, суммы словами).

Каждое правило несёт:
    entity_type — класс;
    name        — имя для журнала решений;
    pattern     — регулярка, при group>0 спаном становится только группа;
    validator   — проверка контрольной суммы или формы;
    context     — слова, которые обязаны быть рядом (любое из списка);
    window      — на сколько символов вокруг смотреть контекст;
    score       — базовый балл.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

WINDOW = 60


@dataclass(frozen=True)
class BusinessRule:
    entity_type: str
    name: str
    pattern: re.Pattern[str]
    group: int = 0
    validator: Callable[[str], bool] | None = None
    context: tuple[str, ...] = field(default_factory=tuple)
    window: int = WINDOW
    score: float = 0.8


def ogrn_checksum(value: str) -> bool:
    """ОГРН: 13 цифр, последняя — остаток от деления первых 12 на 11."""
    digits = re.sub(r"\D", "", value)
    if len(digits) != 13:
        return False
    control = int(digits[:12]) % 11 % 10
    return control == int(digits[12])


def ogrnip_checksum(value: str) -> bool:
    """ОГРНИП: 15 цифр, последняя — остаток от деления первых 14 на 13."""
    digits = re.sub(r"\D", "", value)
    if len(digits) != 15:
        return False
    control = int(digits[:14]) % 13 % 10
    return control == int(digits[14])


def bik_shape(value: str) -> bool:
    """БИК: 9 цифр, код начинается с 04."""
    digits = re.sub(r"\D", "", value)
    return len(digits) == 9 and digits.startswith("04")


def account_shape(value: str) -> bool:
    """Расчётный или корреспондентский счёт: ровно 20 цифр."""
    return len(re.sub(r"\D", "", value)) == 20


def kpp_shape(value: str) -> bool:
    """КПП: 4 цифры, 2 знака, 3 цифры."""
    return bool(re.fullmatch(r"\d{4}[0-9A-ZА-Я]{2}\d{3}", value.strip()))


def secret_shape(value: str) -> bool:
    """Отсекаем слишком короткие обрывки: 8 символов — ещё не ключ."""
    return len(value.strip()) >= 8


BUSINESS_RULES: tuple[BusinessRule, ...] = (
    # --- реквизиты организации ---
    BusinessRule(
        "ORG_ID", "ogrn",
        re.compile(r"(?<!\d)\d{13}(?!\d)"),
        validator=ogrn_checksum, score=0.95,
    ),
    BusinessRule(
        "ORG_ID", "ogrnip",
        re.compile(r"(?<!\d)\d{15}(?!\d)"),
        validator=ogrnip_checksum, score=0.95,
    ),
    BusinessRule(
        "ORG_ID", "kpp",
        re.compile(r"(?<![\w-])\d{4}[0-9A-ZА-Я]{2}\d{3}(?![\w-])"),
        validator=kpp_shape,
        context=("кпп",), window=15, score=0.9,
    ),
    # --- банковские реквизиты ---
    BusinessRule(
        "BANK_REQ", "bik",
        re.compile(r"(?<!\d)\d{9}(?!\d)"),
        validator=bik_shape,
        context=("бик",), window=15, score=0.9,
    ),
    BusinessRule(
        "BANK_REQ", "account",
        re.compile(r"(?<!\d)\d{20}(?!\d)"),
        validator=account_shape,
        context=("р/с", "расчетн", "расчётн", "корр", "корсчет", "корсчёт", "счет", "счёт"),
        score=0.95,
    ),
    # --- суммы ---
    # Структура «группы по три цифры» вместо «любая смесь цифр и пробелов»:
    # прежний `\d[\d\s]{2,}` на длинном ряду цифр уходил в квадратичное время
    # и вешал обработку на таблицах реквизитов.
    BusinessRule(
        "MONEY", "money_rub",
        re.compile(
            r"(?<!\d)(?:\d{1,3}(?:[ \u00a0]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)\s*"
            r"(?:рублей|рубля|рубль|руб\.|руб|₽|RUB)",
            re.IGNORECASE,
        ),
        score=0.85,
    ),
    # --- номера договоров и дел ---
    BusinessRule(
        "CONTRACT_NO", "contract_number",
        re.compile(r"(?:№|N)\s*([0-9A-Za-zА-Яа-яЁё][0-9A-Za-zА-Яа-яЁё\-/]{2,})"),
        group=1,
        context=("договор", "контракт", "соглашени", "счёт", "счет", "акт",
                 "спецификац", "дополнительн"),
        score=0.85,
    ),
    BusinessRule(
        "CASE_NO", "case_number",
        re.compile(r"(?:№|N)\s*([0-9А-ЯЁ]{1,4}-[0-9А-ЯЁ/\-]{3,})"),
        group=1,
        context=("дело", "производств", "материал"), score=0.85,
    ),
    BusinessRule(
        "CASE_NO", "uid",
        re.compile(r"(?<!\d)\d{2}[А-ЯЁ]{2}\d{7}-\d{2}-\d{6}-\d{2}(?!\d)"),
        score=0.9,
    ),
    # --- интеллектуальная собственность ---
    BusinessRule(
        "IP_OBJ", "patent_ru",
        re.compile(r"(?<![A-ZА-ЯЁ])RU\s?\d{6,9}(?!\d)"),
        score=0.9,
    ),
    BusinessRule(
        "IP_OBJ", "ip_number",
        re.compile(r"(?:№|N)\s*(\d{6,12})"),
        group=1,
        context=("патент", "заявк", "свидетельств", "товарн", "знак", "мкту", "приоритет"),
        score=0.85,
    ),
    BusinessRule(
        "IP_OBJ", "mktu",
        re.compile(r"(?:МКТУ|класс[аов]?)\s*[:\-]?\s*(\d{1,2}(?:\s*[,;]\s*\d{1,2})*)"),
        group=1,
        context=("мкту", "класс"), score=0.8,
    ),
    # --- названия организаций ---
    BusinessRule(
        "ORG", "org_quoted",
        re.compile(
            r"(?:ООО|АО|ПАО|ЗАО|ОАО|ГУП|МУП|ФГУП|НКО|АНО)\s*[«\"]"
            r"([^»\"]{2,80})[»\"]"
        ),
        score=0.85,
    ),
    BusinessRule(
        "ORG", "org_plain",
        re.compile(
            r"(?:ООО|АО|ПАО|ЗАО|ОАО|ГУП|МУП|ФГУП)\s+"
            r"([А-ЯЁ][А-Яа-яЁё0-9\-]+(?:\s+[А-ЯЁ][А-Яа-яЁё0-9\-]+){0,3})"
        ),
        score=0.75,
    ),
    # --- секреты и доступы ---
    BusinessRule(
        "SECRET", "connection_string",
        re.compile(
            r"(?i)\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqps?|mssql)://[^\s\"']+"
        ),
        score=0.95,
    ),
    BusinessRule(
        "SECRET", "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]{5,}\b"),
        score=0.95,
    ),
    BusinessRule(
        "SECRET", "provider_token",
        re.compile(
            r"\b(?:gh[pousr]_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16}|"
            r"xox[baprs]-[A-Za-z0-9\-]{12,}|sk_(?:live|test)_[A-Za-z0-9]{12,})\b"
        ),
        validator=secret_shape, score=0.95,
    ),
)
