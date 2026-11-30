"""Схема анонимайзера: coarse-классы и маппинг исходных меток датасета.

Coarse-уровень выбран осознанно: анонимайзеру нужен тип подмены, а не
«улица это или город». Гранулярные метки источника сохраняются рядом
в поле `label`, чтобы можно было вернуться к деталям без переразметки.
"""

from __future__ import annotations

# Порядок важен: он фиксируется в чекпоинте (id2label) и потом не меняется.
# Первые 11 классов — те, на которых обучен models/pii_anonymizer. Бизнес-классы
# добавлены в конец: старый чекпоинт продолжает работать, потому что берёт метки
# из собственного config.json, а новый чекпоинт получит все классы сразу.
SCHEMA_VERSION = "2.0"

ENTITY_TYPES: tuple[str, ...] = (
    "PER",       # ФИО: имя, фамилия
    "LOC",       # адрес: город, улица, дом, индекс
    "PHONE",     # телефон
    "EMAIL",     # email
    "LOGIN",     # логин, username
    "DOC",       # паспорт, водительское удостоверение
    "GOV_ID",    # ИНН, СНИЛС
    "BANK_ACC",  # банковский счёт, IBAN
    "CARD",      # номер банковской карты
    "DATE",      # дата рождения
    "PWD",       # пароль
    # --- бизнес-классы: пока только правилами, модель их ещё не знает ---
    "ORG",          # организация: ООО, АО, банк, госорган
    "ORG_ID",       # ОГРН, ОГРНИП, КПП
    "BANK_REQ",     # расчётный и корреспондентский счёт, БИК
    "MONEY",        # суммы, цены, штрафы
    "CONTRACT_NO",  # номер договора, счёта, акта, спецификации
    "CASE_NO",      # номер дела, УИД, исполнительное производство
    "IP_OBJ",       # патент, заявка, товарный знак, МКТУ
    "SECRET",       # ключи, токены, строки подключения
)

# Исходные метки датасета wolframko/russian-pii-66k -> coarse-класс.
SOURCE_TO_COARSE: dict[str, str] = {
    "GIVENNAME": "PER",
    "SURNAME": "PER",
    "CITY": "LOC",
    "STREET": "LOC",
    "BUILDINGNUM": "LOC",
    "ZIPCODE": "LOC",
    "TELEPHONENUM": "PHONE",
    "EMAIL": "EMAIL",
    "USERNAME": "LOGIN",
    "IDCARDNUM": "DOC",
    "DRIVERLICENSENUM": "DOC",
    "TAXNUM": "GOV_ID",
    "SOCIALNUM": "GOV_ID",
    "ACCOUNTNUM": "BANK_ACC",
    "CREDITCARDNUMBER": "CARD",
    "DATEOFBIRTH": "DATE",
    "PASSWORD": "PWD",
}

LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(ENTITY_TYPES)}


def to_coarse(source_label: str) -> str:
    """Возвращает coarse-класс или падает — молча терять метки нельзя."""
    try:
        return SOURCE_TO_COARSE[source_label]
    except KeyError as exc:
        raise KeyError(
            f"нет маппинга для метки {source_label!r}; "
            f"добавь её в SOURCE_TO_COARSE или опиши причину отказа"
        ) from exc
