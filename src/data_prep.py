"""Общая подготовка данных — фундамент для всех трёх модулей.

Контракт и детали: см. `Документация по решению/План решения.md`
и `Документация по решению/Разделение работы между разработчиками.md`.
"""

import pandas as pd


def prepare_dataframe(data_path: str, images_path: str, is_train: bool = False) -> pd.DataFrame:
    """
    Читает CSV и находит картинки по id.

    Возвращает DataFrame с колонками: id, name, description, category, image_paths
    (+ label, если is_train=True).
    """
    raise NotImplementedError
