"""Общая подготовка данных — фундамент для всех трёх модулей.

Контракт и детали: см. `Документация по решению/План решения.md`
и `Документация по решению/Разделение работы между разработчиками.md`.
"""

from pathlib import Path
from typing import List

import pandas as pd

from src.constants import (
    CATEGORY_BAD,
    COL_CATEGORY,
    COL_DESCRIPTION,
    COL_ID,
    COL_IMAGE_PATHS,
    COL_LABEL,
    COL_NAME,
    COL_TEXT,
    DATA_CSV_SEP,
    MAX_IMAGES_FOR_EMBED,
    VALID_CATEGORIES,
)

_VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Известные варианты битой кодировки/написания категории -> канонический вид.
# "Р‘РђР”" — двойная UTF-8 кодировка строки "БАД", встречалась в части строк локального датасета.
_CATEGORY_ALIASES = {
    "Р‘РђР”": CATEGORY_BAD,
}


def _normalize_category(raw: str) -> str:
    value = str(raw).strip()
    value = _CATEGORY_ALIASES.get(value, value)
    if value not in VALID_CATEGORIES:
        raise ValueError(f"Неизвестная категория: {raw!r}")
    return value


def _build_text(df: pd.DataFrame) -> pd.Series:
    return (
        "Название: " + df[COL_NAME].astype(str) + "\n"
        "Категория: " + df[COL_CATEGORY].astype(str) + "\n"
        "Описание: " + df[COL_DESCRIPTION].astype(str)
    )


def _find_images_for_id(id_val, images_path: Path) -> List[str]:
    img_dir = images_path / str(id_val)
    if not img_dir.exists():
        return []
    paths = sorted(
        str(p) for p in img_dir.iterdir()
        if p.suffix.lower() in _VALID_EXTENSIONS
    )
    return paths[:MAX_IMAGES_FOR_EMBED]


def prepare_dataframe(
    data_path: str,
    images_path: str,
    is_train: bool = False,
    sep: str = DATA_CSV_SEP,
) -> pd.DataFrame:
    """
    Читает CSV и находит картинки по id.

    Возвращает DataFrame с колонками: id, name, description, category, text, image_paths
    (+ label, если is_train=True).
    """
    df = pd.read_csv(data_path, sep=sep)

    required_cols = {COL_ID, COL_NAME, COL_DESCRIPTION, COL_CATEGORY}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"В {data_path} отсутствуют колонки: {sorted(missing)}")

    if is_train and COL_LABEL not in df.columns:
        raise ValueError(f"is_train=True, но в {data_path} нет колонки '{COL_LABEL}'")

    if df[COL_ID].isna().any():
        raise ValueError(f"Найдены пропуски в колонке '{COL_ID}'")
    if not (df[COL_ID] == df[COL_ID].astype("int64")).all():
        raise ValueError(f"Колонка '{COL_ID}' должна содержать только целые числа")
    # Примесь NaN в колонке до этой проверки заставляет pandas читать id как float64
    # (0.0 вместо 0) — это ломает поиск папки с картинками по id, приводить к int64 явно.
    df[COL_ID] = df[COL_ID].astype("int64")

    df[COL_CATEGORY] = df[COL_CATEGORY].apply(_normalize_category)
    df[COL_TEXT] = _build_text(df)

    images_dir = Path(images_path)
    df[COL_IMAGE_PATHS] = df[COL_ID].apply(_find_images_for_id, images_path=images_dir)

    keep_cols = [COL_ID, COL_NAME, COL_DESCRIPTION, COL_CATEGORY, COL_TEXT, COL_IMAGE_PATHS]

    if is_train:
        if df[COL_LABEL].isna().any():
            raise ValueError("Найдены пропуски в колонке 'label' при is_train=True")
        invalid_labels = set(df[COL_LABEL].unique()) - {0, 1}
        if invalid_labels:
            raise ValueError(f"label должен быть 0/1, найдено: {sorted(invalid_labels)}")
        keep_cols.append(COL_LABEL)

    return df[keep_cols]
