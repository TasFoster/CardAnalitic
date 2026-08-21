"""Разработчик 3: валидация + сборка результата.

Контракт: см. `Документация по решению/ТЗ — Разработчик 3 (postprocess.py).md`.
"""

import pandas as pd


def finalize_results(df: pd.DataFrame) -> pd.DataFrame:
    """
    Возвращает DataFrame [id, result], готовый к записи в CSV.
    result = "<комментарий>{текст}<вердикт>{бан|не бан}"
    """
    raise NotImplementedError
