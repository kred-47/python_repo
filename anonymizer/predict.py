"""Инференс анонимайзера: загрузка модели, поиск ПДн, замена.

CLI:
    python -m anonymizer.predict "Текст с ПДн"
    python -m anonymizer.predict --mode tokenize "Текст с ПДн"
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from anonymizer.decode import spans_from_labels
from anonymizer.merge import merge_entities
from anonymizer.operators import OPERATORS, apply_all
from anonymizer.profiles import PROFILES, apply_profile
from anonymizer.recognizers import registry
from anonymizer import trace as trace_module
from anonymizer.vault import Vault

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "pii_anonymizer"


class Detector:
    """Обёртка над чекпоинтом: грузим один раз, предсказываем многократно."""

    def __init__(self, model_dir: Path | str = DEFAULT_MODEL, device: str | None = None,
                 max_length: int = 128, overlap: int = 32) -> None:
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        self.max_length = max_length
        self.overlap = overlap
        if not 0 <= overlap < max_length - 2:
            raise ValueError("overlap должен быть меньше окна и не отрицательным")

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForTokenClassification.from_pretrained(model_dir)
        self.model.to(self.device).eval()
        # метки берём из чекпоинта, а не из констант — иначе порядок разъедется
        self.id2label: dict[int, str] = dict(self.model.config.id2label)

    def _ner_spans(self, text: str) -> list[dict]:
        """Скользящее окно по токенам: длинный текст не обрезается, а режется."""
        encoded = self.tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True
        )
        token_ids: list[int] = encoded["input_ids"]
        offsets: list[tuple[int, int]] = encoded["offset_mapping"]

        window = max(8, self.max_length - 2)  # место под [CLS] и [SEP]
        step = max(1, window - self.overlap)
        found: dict[tuple[str, int, int], list[float]] = {}

        for start in range(0, max(1, len(token_ids)), step):
            chunk_ids = token_ids[start:start + window]
            if not chunk_ids:
                break
            chunk_offsets = offsets[start:start + window]

            ids = [self.tokenizer.cls_token_id, *chunk_ids, self.tokenizer.sep_token_id]
            input_ids = torch.tensor([ids], device=self.device)
            attention_mask = torch.ones_like(input_ids)

            with torch.no_grad():
                logits = self.model(
                    input_ids=input_ids, attention_mask=attention_mask
                ).logits

            # отрезаем [CLS] слева, [SEP] не попадает из-за длины chunk_ids
            predicted = logits.argmax(dim=-1)[0][1:1 + len(chunk_ids)].tolist()
            # уверенность токена — вероятность выбранной метки: она нужна
            # правилам пересечений, чтобы решать спор по баллу, а не по порядку
            probs = torch.softmax(logits, dim=-1)[0][1:1 + len(chunk_ids)]
            confidence = probs.max(dim=-1).values.tolist()

            for span in spans_from_labels(predicted, chunk_offsets, text, self.id2label):
                found.setdefault(span, []).append(
                    self._span_confidence(span, chunk_offsets, confidence)
                )

            if start + window >= len(token_ids):
                break

        return [
            {
                "type": entity_type,
                "start": span_start,
                "end": span_end,
                "text": text[span_start:span_end],
                "score": round(sum(scores) / len(scores), 4),
                "source": "ner",
            }
            for (entity_type, span_start, span_end), scores in sorted(
                found.items(), key=lambda item: (item[0][1], item[0][2])
            )
        ]

    @staticmethod
    def _span_confidence(span: tuple[str, int, int],
                         chunk_offsets: list[tuple[int, int]],
                         confidence: list[float]) -> float:
        """Средняя уверенность токенов, из которых собран спан."""
        _, start, end = span
        values = [
            value
            for (token_start, token_end), value in zip(chunk_offsets, confidence)
            if token_end > token_start and token_start < end and token_end > start
        ]
        return sum(values) / len(values) if values else 0.0

    def detect(self, text: str, trace: list[dict] | None = None) -> list[dict]:
        """Спаны модели и правил: оба источника со score и именем правила."""
        ner = self._ner_spans(text)
        regex = [
            {**result.as_span(text), "score": result.score,
             "source": "regex", "rule": result.rule}
            for result in registry.analyze(text)
        ]
        # структурные типы надёжнее ловятся формулой — regex имеет приоритет
        return merge_entities(text, ner, regex, trace=trace)


def anonymize_document(text: str, entities: list[dict],
                       operators: dict[str, dict] | None = None) -> dict:
    """Заменяет сущности операторами и возвращает текст вместе с журналом замен.

    `operators` — карта «тип сущности → оператор с параметрами», плюс ключ
    `DEFAULT`. Без карты работает оператор `replace`, то есть прежний `<ТИП>`.
    """
    return apply_all(text, entities, operators)


def anonymize(text: str, entities: list[dict], mode: str = "mask",
              operators: dict[str, dict] | None = None,
              vault: Vault | None = None,
              mapping: dict[str, str] | None = None) -> str:
    """Заменяет спаны справа налево, чтобы не сбить смещения.

    Обратная совместимость сохранена: `mode="mask"` даёт `<ТИП>`,
    `mode="tokenize"` — `⟦ТИП_номер⟧`. Если передан `operators`, работает
    операторный слой, а `mode` не используется.

    В режиме `tokenize` номер берётся из `vault` и считается по значению, а не
    по позиции: одно ФИО во всех документах получает один и тот же `PER_1`.
    Без `vault` создаётся временный — на один вызов.
    """
    if operators:
        return anonymize_document(text, entities, operators)["text"]

    ordered = sorted(entities, key=lambda item: item["start"], reverse=True)

    if mode == "mask":
        result = text
        for entity in ordered:
            result = result[: entity["start"]] + f"<{entity['type']}>" + result[entity["end"]:]
        return result

    if mode == "tokenize":
        store = vault or Vault(salt="временная-соль")
        result = text
        for entity in ordered:
            value = text[entity["start"]:entity["end"]]
            token = store.token(entity["type"], value)
            if mapping is not None:
                mapping[token] = value
            result = (
                result[: entity["start"]]
                + f"⟦{token}⟧"
                + result[entity["end"]:]
            )
        return result

    raise ValueError(f"неизвестный режим замены: {mode!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Поиск и замена ПДн в тексте")
    parser.add_argument("text", nargs="+", help="текст для обработки")
    parser.add_argument("--mode", default="mask", choices=["mask", "tokenize"])
    parser.add_argument(
        "--operator",
        default=None,
        help=f"оператор замены для всех типов: {', '.join(sorted(OPERATORS))} (по умолчанию mode)",
    )
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    parser.add_argument("--device", default=None, choices=["auto", "mps", "cpu"])
    parser.add_argument(
        "--profile",
        default=None,
        help=f"профиль замены вместо оператора: {', '.join(sorted(PROFILES))}",
    )
    parser.add_argument("--vault", default=None,
                        help="файл стабильных псевдонимов (mode=tokenize)")
    parser.add_argument("--salt-env", default="ANONYMIZER_SALT",
                        help="имя переменной окружения с солью")
    parser.add_argument("--trace", default=None, help="записать журнал решений в JSONL")
    args = parser.parse_args()

    device = None if args.device in (None, "auto") else args.device
    detector = Detector(args.model_dir, device=device)
    text = " ".join(args.text)

    decisions: list[dict] = []
    entities = detector.detect(text, trace=decisions)
    print(f"найдено сущностей: {len(entities)}")
    for entity in entities:
        print(f"  {entity['type']:<10} {entity['text']!r} "
              f"[{entity.get('source', '?')}/{entity.get('rule', '?')} {entity.get('score')}]")
    print()

    if args.trace:
        trace_module.write_jsonl(args.trace, decisions)
        print(f"журнал решений: {trace_module.summarize(decisions)}")
        print()

    if args.profile:
        result = apply_profile(text, entities, args.profile)
        print(result["text"])
        print()
        for item in result["items"]:
            print(f"  {item['type']:<10} {item['operator']:<9} → {item['after']!r}")
        return

    operators = {"DEFAULT": {"type": args.operator}} if args.operator else None
    vault = None
    if args.mode == "tokenize" and args.vault:
        vault = Vault.load(args.vault, salt=os.environ.get(args.salt_env))
    mapping: dict[str, str] = {}
    print(anonymize(text, entities, args.mode, operators, vault=vault, mapping=mapping))
    if mapping:
        print()
        print("карта соответствия (хранить у себя):")
        for token, value in sorted(mapping.items()):
            print(f"  {token} → {value!r}")


if __name__ == "__main__":
    main()
