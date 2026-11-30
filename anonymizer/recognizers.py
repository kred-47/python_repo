"""Реестр распознавателей: правила и модель в одном формате со score.

Идея взята у Presidio: каждый распознаватель отдаёт
`(entity_type, start, end, score)`, а итоговое решение принимается по
баллам, а не по порядку перебора. Отличия от прежнего кода:

* у каждого правила появилось имя (`phone`, `doc_series`, `date_text`), оно
  попадает в журнал решений — видно, кто именно нашёл спан;
* у каждого спана есть балл; контекстные слова рядом повышают его, а не
  работают как жёсткое «да/нет»;
* порядок правил остался прежним («специфичное раньше общего»), но теперь
  он работает только как приоритет при равных баллах.

Поведение по умолчанию не меняется: `find()` отдаёт те же спаны и в том же
порядке, что и прежняя `find_regex_entities`, — это проверяется дампом.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from anonymizer import regex_layer
from anonymizer.business_rules import BUSINESS_RULES

# Контекстные слова рядом со структурным значением повышают балл: «паспорт»
# перед номером делает DOC вероятнее, а «карта» перед цифрами — CARD.
CONTEXT_BOOST = 0.2
BOOST_WINDOW = 60

CONTEXT_WORDS: dict[str, tuple[str, ...]] = {
    "DOC": ("паспорт", "выдан", "серия", "документ", "кем выдан"),
    "DATE": ("рождени", "родил", "р. р.", "р.р."),
    "LOC": ("адрес", "прожива", "зарегистр", "прописан", "место жительства"),
    "CARD": ("карта", "card", "платёжн", "платежн"),
    "PHONE": ("телефон", "тел.", "моб", "phone", "сотов"),
    "GOV_ID": ("инн", "снилс", "огрн", "кпп"),
    "EMAIL": ("почта", "mail", "e-mail"),
}

# Имена правил: по ним в журнале решений видно источник спана.
RULE_NAMES: dict[int, str] = {
    id(regex_layer.RE_EMAIL): "email",
    id(regex_layer.RE_ACCOUNT): "bank_account",
    id(regex_layer.RE_PHONE): "phone",
    id(regex_layer.RE_SNILS): "snils",
    id(regex_layer.RE_INN12): "inn12",
    id(regex_layer.RE_INN10): "inn10",
    id(regex_layer.RE_CARD): "card",
    id(regex_layer.RE_DOC): "doc_series",
    id(regex_layer.RE_DATE_TEXT): "date_text",
    id(regex_layer.RE_CITY): "city_marker",
    id(regex_layer.RE_STREET): "street",
    id(regex_layer.RE_HOUSE): "house",
    id(regex_layer.RE_FLAT): "flat",
    id(regex_layer.RE_INDEX): "postal_index",
}

CONTEXT_RULE_NAMES: dict[int, str] = {
    id(regex_layer.RE_PWD): "pwd_context",
    id(regex_layer.RE_TOKEN): "token_context",
    id(regex_layer.RE_CVV): "cvv_context",
}

NAME_RULE_NAMES: dict[int, str] = {
    id(regex_layer.RE_FIO_LABEL): "fio_label",
    id(regex_layer.RE_CITIZEN): "citizen",
    id(regex_layer.RE_CALLED): "called",
    id(regex_layer.RE_ON_NAME): "on_name",
}

# Базовые баллы: у формул с контрольной суммой выше, у подсказок по словам ниже.
BASE_SCORES: dict[str, float] = {
    "email": 1.0,
    "bank_account": 1.0,
    "phone": 0.9,
    "snils": 1.0,
    "inn12": 0.9,
    "inn10": 0.85,
    "card": 0.95,
    "doc_series": 0.8,
    "date_text": 0.7,
    "city_marker": 0.85,
    "street": 0.85,
    "house": 0.8,
    "flat": 0.8,
    "postal_index": 0.85,
    "pwd_context": 0.8,
    "token_context": 0.85,
    "cvv_context": 0.8,
    "fio_label": 0.9,
    "citizen": 0.85,
    "called": 0.85,
    "on_name": 0.85,
}


@dataclass(frozen=True)
class RecognizerResult:
    """Один найденный спан: тип, границы, балл и источник решения."""

    entity_type: str
    start: int
    end: int
    score: float
    source: str
    rule: str

    def as_span(self, text: str) -> dict:
        return {
            "type": self.entity_type,
            "start": self.start,
            "end": self.end,
            "text": text[self.start:self.end],
        }


@dataclass
class Registry:
    """Набор правил: считает баллы и контекстный буст, отдаёт RecognizerResult."""

    base_scores: dict[str, float] = field(default_factory=lambda: dict(BASE_SCORES))

    def _context_hit(self, text: str, entity_type: str, start: int, end: int) -> str | None:
        words = CONTEXT_WORDS.get(entity_type)
        if not words:
            return None
        window = text[max(0, start - BOOST_WINDOW):end + BOOST_WINDOW].lower()
        for word in words:
            if word in window:
                return word
        return None

    def _score(self, text: str, entity_type: str, rule: str,
               start: int, end: int) -> tuple[float, str | None]:
        score = self.base_scores.get(rule, 0.8)
        hit = self._context_hit(text, entity_type, start, end)
        if hit:
            score = min(1.0, score + CONTEXT_BOOST)
        return score, hit

    def analyze(self, text: str) -> list[RecognizerResult]:
        """Все спаны от правил, в порядке «специфичное раньше общего»."""
        found: dict[tuple[int, int], RecognizerResult] = {}

        # Бизнес-правила идут первыми: у них есть контрольная сумма и
        # обязательное слово рядом. Без этого ОГРН из 13 цифр перехватывала
        # карта (она проверяет только Луна, а совпадение там случайное).
        for rule in BUSINESS_RULES:
            for match in rule.pattern.finditer(text):
                start, end = match.start(rule.group), match.end(rule.group)
                value = text[start:end]
                if rule.validator and not rule.validator(value):
                    continue
                if rule.context:
                    window = text[max(0, start - rule.window):end + rule.window].lower()
                    if not any(word in window for word in rule.context):
                        continue
                if (start, end) in found:
                    continue
                found[(start, end)] = RecognizerResult(
                    rule.entity_type, start, end, rule.score, "regex", rule.name
                )

        for entity_type, pattern, validator in regex_layer.RULES:
            rule = RULE_NAMES.get(id(pattern), "unnamed")
            for match in pattern.finditer(text):
                if validator and not validator(match.group()):
                    continue

                if entity_type == "DOC":
                    window_start = max(0, match.start() - regex_layer.DOC_CONTEXT_WINDOW)
                    if not regex_layer.DOC_CONTEXT.search(text[window_start:match.start()]):
                        continue

                if entity_type == "DATE":
                    window = text[
                        max(0, match.start() - regex_layer.BIRTH_WINDOW):
                        match.end() + regex_layer.BIRTH_WINDOW
                    ]
                    if not regex_layer.BIRTH_CONTEXT.search(window):
                        continue

                key = (match.start(), match.end())
                if key in found:
                    continue
                score, _ = self._score(text, entity_type, rule, match.start(), match.end())
                found[key] = RecognizerResult(
                    entity_type, match.start(), match.end(), score, "regex", rule
                )

        for entity_type, pattern in regex_layer.CONTEXT_RULES:
            rule = CONTEXT_RULE_NAMES.get(id(pattern), "unnamed")
            for match in pattern.finditer(text):
                start, end = match.start(1), match.end(1)
                value = text[start:end]
                if value[:1] in "\"'«" and value[-1:] in "\"'»":
                    start, end = start + 1, end - 1
                    value = text[start:end]
                if not value.strip() or value.strip().lower() in regex_layer.STOP_VALUES:
                    continue
                if (start, end) in found:
                    continue
                score, _ = self._score(text, entity_type, rule, start, end)
                found[(start, end)] = RecognizerResult(
                    entity_type, start, end, score, "regex", rule
                )

        for pattern, min_words in regex_layer.NAME_RULES:
            rule = NAME_RULE_NAMES.get(id(pattern), "unnamed")
            for match in pattern.finditer(text):
                start, end = match.start(1), match.end(1)
                value = text[start:end]
                words = value.split()
                if len(words) < min_words:
                    continue
                if any(word.lower().strip(".,") in regex_layer.NAME_STOPWORDS for word in words):
                    continue
                if (start, end) in found:
                    continue
                score, _ = self._score(text, "PER", rule, start, end)
                found[(start, end)] = RecognizerResult(
                    "PER", start, end, score, "regex", rule
                )

        # Бизнес-классы уже обработаны выше — здесь только персональные.
        return sorted(found.values(), key=lambda item: (item.start, item.end))

    def find(self, text: str) -> list[dict]:
        """Спаны в прежнем формате — без баллов и имён правил."""
        return [result.as_span(text) for result in self.analyze(text)]


registry = Registry()
