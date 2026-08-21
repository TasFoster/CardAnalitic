"""Общий конфиг пайплайна.

Заполняется совместно на День 0 — см.
`Документация по решению/План решения.md` и
`Документация по решению/Разделение работы между разработчиками.md`.
"""

# --- Пути к моделям (подгружаются через SHARED_MODELS_PATH, не кладутся в архив) ---
# TODO: SHARED_MODELS_DIR_ENV, DEFAULT_MODELS_DIR
# TODO: EMBED_MODEL_NAME, VLM_MODEL_NAME, LLM_MODEL_NAME

# --- Имена колонок DataFrame (общие для всех модулей) ---
# TODO: COL_ID, COL_NAME, COL_DESCRIPTION, COL_CATEGORY, COL_LABEL, COL_TEXT, COL_IMAGE_PATHS

# --- Категории и полярность вердикта ---
# TODO: CATEGORY_BAD, CATEGORY_FLAMMABLE
# TODO: LABEL_TO_VERDICT = {1: "не бан", 0: "бан"}

# --- Формат комментария ---
# TODO: MIN_COMMENT_LEN, MAX_COMMENT_LEN

# --- Батч-сайзы (тюнинг под H100 80GB) ---
# TODO: DEFAULT_EMBED_BATCH_SIZE, DEFAULT_VLM_BATCH_SIZE, DEFAULT_LLM_BATCH_SIZE

# --- Лимиты числа картинок на этап ---
# TODO: MAX_IMAGES_FOR_EMBED, MAX_IMAGES_FOR_VLM

# --- Полоса неуверенности (порог бустинга -> эскалация на VLM) ---
# TODO: DEFAULT_UNCERTAINTY_MARGIN
