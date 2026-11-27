"""Журнал решений: кто нашёл спан, с каким баллом и что с ним стало.

Нужен, чтобы отвечать цифрами на вопрос «сколько сделали правила, а сколько
модель» и «почему этот спан пропал». Пишется в JSONL: по строке на решение.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


def write_jsonl(path: str | Path, decisions: list[dict]) -> Path:
    """Сохраняет решения в JSONL и возвращает путь."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as out:
        for decision in decisions:
            out.write(json.dumps(decision, ensure_ascii=False) + "\n")
    return target


def summarize(decisions: list[dict]) -> dict:
    """Сводка: сколько оставлено, сколько отброшено, кем и почему."""
    kept = [item for item in decisions if item.get("decision") == "kept"]
    dropped = [item for item in decisions if item.get("decision") == "dropped"]

    by_source = Counter(item.get("source", "?") for item in kept)
    by_rule = Counter(item.get("rule") for item in kept if item.get("rule"))
    reasons = Counter(item.get("reason", "?") for item in dropped)

    return {
        "kept": len(kept),
        "dropped": len(dropped),
        "by_source": dict(by_source),
        "by_rule": dict(by_rule),
        "drop_reasons": dict(reasons),
    }
