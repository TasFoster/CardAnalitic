"""Разработчик 2: VLM + LLM.

Контракт: см. `Документация по решению/ТЗ — Разработчик 2 (explain.py).md`.
"""

import pandas as pd


def explain_products(df: pd.DataFrame, vlm_model_path: str, llm_model_path: str) -> pd.DataFrame:
    """
    Добавляет к df колонки:
      - final_verdict: int {0,1}
      - comment_raw: str
    """
    raise NotImplementedError
