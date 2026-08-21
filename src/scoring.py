"""Разработчик 1: эмбеддинг + бустинг.

Контракт: см. `Документация по решению/ТЗ — Разработчик 1 (scoring.py).md`.
"""

import pandas as pd


def score_products(df: pd.DataFrame, embed_model_path: str) -> pd.DataFrame:
    """
    Добавляет к df колонки:
      - boosting_prob: float [0,1]
      - boosting_verdict: int {0,1}
      - is_uncertain: bool
      - rule_features: dict[str, bool]
    """
    raise NotImplementedError


def train_boosting(df: pd.DataFrame, embed_model_path: str, out_path: str) -> None:
    """Обучает и сохраняет модели+пороги+ширину полосы неуверенности на train-данных с label."""
    raise NotImplementedError
