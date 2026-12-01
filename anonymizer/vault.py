"""Стабильные псевдонимы: одно и то же значение получает один и тот же номер.

Зачем это нужно. Раньше `mode="tokenize"` нумеровал сущности по позиции в
тексте: одно и то же ФИО в двух местах получало `⟦PER_1⟧` и `⟦PER_2⟧`, и юрист
не мог понять, что это один человек. Для юридических документов связность
важнее, чем последовательность.

Как устроено. В файле vault лежат только хеши значений и номера:

    {"PER": {"<sha256(соль|значение)>": "PER_1"},
     "CARD": {"<...>": "CARD_1"}}

Открытых значений в файле нет — утечка vault не выдаёт данные. Но обратное
восстановление тогда возможно только по карте соответствия, которую владелец
документа сохраняет у себя отдельно: `Vault.token()` возвращает токен, а сам
исходный текст живёт в документе и в этой карте, но не в vault.

Соль берётся из окружения (`ANONYMIZER_SALT`). Без соли — ошибка: иначе
одинаковые значения в двух запусках дадут разные хеши, и связность сломается.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from anonymizer.morphology import normalize_person

SALT_ENV = "ANONYMIZER_SALT"
TOKEN_PATTERN = re.compile(r"⟦([A-Z_]+)_(\d+)⟧")


class VaultError(ValueError):
    """Ошибка конфигурации vault: сообщение показывается пользователю."""


def _digest(salt: str, entity_type: str, value: str) -> str:
    if entity_type == "PER":
        # «Иванов», «Иванова», «Иванову» — один человек, один псевдоним.
        normalized = normalize_person(value)
    else:
        normalized = " ".join(value.split()).lower()
    return hashlib.sha256(f"{salt}|{entity_type}|{normalized}".encode("utf-8")).hexdigest()


@dataclass
class Vault:
    """Хеши значений → стабильные номера, с сохранением на диск."""

    path: Path | None = None
    salt: str = ""
    data: dict[str, dict[str, str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.salt:
            self.salt = os.environ.get(SALT_ENV, "").strip()
        if not self.salt:
            raise VaultError(
                f"не задана соль: экспортируй {SALT_ENV} "
                "(например, ANONYMIZER_SALT=$(openssl rand -hex 16))"
            )

    @classmethod
    def load(cls, path: Path | str | None = None, salt: str | None = None) -> "Vault":
        vault_path = Path(path).expanduser() if path else None
        data: dict[str, dict[str, str]] = {}
        if vault_path and vault_path.is_file():
            data = json.loads(vault_path.read_text(encoding="utf-8"))
        return cls(path=vault_path, salt=salt or "", data=data)

    def _save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=1, sort_keys=True),
            encoding="utf-8",
        )
        # в файле хеши и номера — права только у владельца
        self.path.chmod(0o600)

    def token(self, entity_type: str, value: str) -> str:
        """Возвращает `ТИП_N`; один и тот же объект — всегда один номер."""
        bucket = self.data.setdefault(entity_type, {})
        key = _digest(self.salt, entity_type, value)
        if key not in bucket:
            bucket[key] = f"{entity_type}_{len(bucket) + 1}"
            self._save()
        return bucket[key]


def deanonymize(text: str, mapping: dict[str, str]) -> str:
    """Возвращает исходные значения по токенам и карте соответствия.

    Карту строит вызывающий код из журнала замен: `{"PER_1": "Иванов Иван"}`.
    Хранить её — ответственность владельца документа, в vault её нет.
    """
    result = text
    for token, value in sorted(mapping.items(), key=lambda item: -len(item[0])):
        result = result.replace(f"⟦{token}⟧", value)
    return result
