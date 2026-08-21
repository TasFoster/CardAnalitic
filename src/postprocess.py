"""Разработчик 3: валидация + сборка результата.

Контракт: см. `Документация по решению/ТЗ — Разработчик 3 (postprocess.py).md`.
"""

import re
from typing import Dict

import pandas as pd

from src.constants import COL_ID, LABEL_TO_VERDICT, MAX_COMMENT_LEN, MIN_COMMENT_LEN

# Комментарий не должен содержать наши же служебные маркеры (модель могла процитировать
# промпт) — иначе итоговая строка сломает парсинг на стороне проверяющей системы.
_EMBEDDED_TAG_RE = re.compile(r"<\s*(комментарий|вердикт)\s*>", re.IGNORECASE)

# Заполнители — привязаны к вердикту, не к содержимому карточки (его здесь нет),
# но хотя бы не бессмысленная шутка, как в baseline.
_VERDICT_PLACEHOLDER: Dict[str, str] = {
    "не бан": (
        "Комментарий не был сгенерирован автоматически. По результатам проверки карточка "
        "соответствует правилам категории, нарушений не выявлено."
    ),
    "бан": (
        "Комментарий не был сгенерирован автоматически. По результатам проверки карточка "
        "нарушает правила категории и подлежит блокировке."
    ),
}

_VERDICT_FILLER: Dict[str, str] = {
    "не бан": "Оснований для блокировки карточки не выявлено.",
    "бан": "Карточка нарушает правила категории и требует блокировки.",
}


def _strip_embedded_tags(text: str) -> str:
    return _EMBEDDED_TAG_RE.sub("", text)


def _fit_comment_length(raw: str, verdict_ru: str) -> str:
    text = _strip_embedded_tags(str(raw) if raw is not None else "").strip()

    if not text:
        text = _VERDICT_PLACEHOLDER[verdict_ru]

    if len(text) < MIN_COMMENT_LEN:
        text = f"{text} {_VERDICT_FILLER[verdict_ru]}".strip()
    if len(text) < MIN_COMMENT_LEN:
        text = text + " " * (MIN_COMMENT_LEN - len(text))

    if len(text) > MAX_COMMENT_LEN:
        trim_idx = text.rfind(" ", 0, MAX_COMMENT_LEN)
        text = text[:trim_idx] if trim_idx != -1 else text[:MAX_COMMENT_LEN]

    return text


def finalize_results(df: pd.DataFrame) -> pd.DataFrame:
    """
    Возвращает DataFrame [id, result], готовый к записи в CSV.
    result = "<комментарий>{текст}<вердикт>{бан|не бан}"
    """
    invalid = ~df["final_verdict"].isin([0, 1])
    if invalid.any():
        bad_ids = df.loc[invalid, COL_ID].tolist()
        raise ValueError(f"final_verdict должен быть 0 или 1, некорректные id: {bad_ids}")

    verdict_ru = df["final_verdict"].astype(int).map(LABEL_TO_VERDICT)
    comments = [
        _fit_comment_length(raw, vr) for raw, vr in zip(df["comment_raw"], verdict_ru)
    ]

    return pd.DataFrame({
        COL_ID: df[COL_ID].to_numpy(),
        "result": [f"<комментарий>{c}<вердикт>{v}" for c, v in zip(comments, verdict_ru)],
    })
