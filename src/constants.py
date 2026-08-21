"""Общий конфиг пайплайна.

См. `Документация по решению/План решения.md` и
`Документация по решению/Разделение работы между разработчиками.md`.
"""

import os

# --- Пути к моделям (подгружаются через SHARED_MODELS_PATH, не кладутся в архив) ---
SHARED_MODELS_DIR_ENV = "SHARED_MODELS_PATH"
DEFAULT_MODELS_DIR = "/shared_models"

EMBED_MODEL_NAME = "Qwen/Qwen3-VL-Embedding-2B"
VLM_MODEL_NAME = "Qwen/Qwen3-VL-2B-instruct"
LLM_MODEL_NAME = "Qwen/Qwen3.5-4B"


def get_shared_models_dir() -> str:
    return os.environ.get(SHARED_MODELS_DIR_ENV, DEFAULT_MODELS_DIR)


# --- Имена колонок DataFrame (общие для всех модулей) ---
COL_ID = "id"
COL_NAME = "name"
COL_DESCRIPTION = "description"
COL_CATEGORY = "category"
COL_LABEL = "label"
COL_TEXT = "text"
COL_IMAGE_PATHS = "image_paths"

# --- Категории и полярность вердикта ---
CATEGORY_BAD = "БАД"
CATEGORY_FLAMMABLE = "Легковоспламеняющиеся"
VALID_CATEGORIES = {CATEGORY_BAD, CATEGORY_FLAMMABLE}

# label=1 -> качественный товар -> "не бан"; label=0 -> "бан"
LABEL_TO_VERDICT = {1: "не бан", 0: "бан"}

# --- Формат комментария ---
MIN_COMMENT_LEN = 50
MAX_COMMENT_LEN = 300

# --- Батч-сайзы (тюнинг под H100 80GB, стартовые значения — перепроверить на реальном железе) ---
DEFAULT_EMBED_BATCH_SIZE = 128
DEFAULT_VLM_BATCH_SIZE = 32
DEFAULT_LLM_BATCH_SIZE = 64

# --- Лимиты числа картинок на этап ---
MAX_IMAGES_FOR_EMBED = 5  # эмбеддинг можно на все имеющиеся (1-5)
MAX_IMAGES_FOR_VLM = 2    # VLM смотрит только на 1-2 самые информативные

# --- Полоса неуверенности (порог бустинга -> эскалация на VLM) ---
# Стартовое значение — Разработчик 1 подбирает финальное на валидации, раздельно на категорию.
DEFAULT_UNCERTAINTY_MARGIN = 0.15

# --- Формат входного CSV ---
# Данные/data_clean.csv использует ';' — перепроверить на официальном тестовом файле
# перед финальной сборкой (может отличаться).
DATA_CSV_SEP = ";"

# --- Артефакт обученного скоринга (scoring.py) ---
SCORING_ARTIFACT_PATH = "artifacts/scoring_model.joblib"
