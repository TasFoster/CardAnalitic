"""Разработчик 1: эмбеддинг + бустинг.

Контракт: см. `Документация по решению/ТЗ — Разработчик 1 (scoring.py).md`.
"""

import gc
import re
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from transformers import AutoModel, AutoProcessor

from src.constants import (
    CATEGORY_BAD,
    CATEGORY_FLAMMABLE,
    COL_CATEGORY,
    COL_DESCRIPTION,
    COL_LABEL,
    COL_NAME,
    COL_TEXT,
    DEFAULT_EMBED_BATCH_SIZE,
    DEFAULT_UNCERTAINTY_MARGIN,
    SCORING_ARTIFACT_PATH,
)

# --- Rule-признаки по правилам ТЗ (первый черновой список ключевых слов, ---
# --- проверенный на локальном Данные/data_clean.csv — см. commit message) ---
_RULE_PATTERNS_BY_CATEGORY: Dict[str, Dict[str, "re.Pattern"]] = {
    CATEGORY_BAD: {
        "has_bad_marker": re.compile(r"\bбад\b|биологически активн"),
        "has_sport_nutrition_marker": re.compile(
            r"протеин|bcaa|л-карнитин|l-carnitine|аминокислот|спортивн\w* питани|креатин|гейнер"
        ),
        "has_explicit_not_bad": re.compile(r"не являетс\w+ бад|не бад\b"),
    },
    CATEGORY_FLAMMABLE: {
        "has_ignition_source_marker": re.compile(r"спичк|зажигалк|кремен[ья]"),
        "has_fire_using_device_marker": re.compile(r"мангал|гриль|плит[а-я]|горелк|печь"),
        "has_component_only_marker": re.compile(r"не входит в комплект|в качестве компонент|фильтр"),
        "has_empty_no_fuel_marker": re.compile(r"без топлив|пуст\w+ баллон|не содержит топлив"),
    },
}


def _compute_rule_features(category: str, name: str, description: str) -> Dict[str, bool]:
    text = f"{name} {description}".lower()
    patterns = _RULE_PATTERNS_BY_CATEGORY.get(category, {})
    return {key: bool(pattern.search(text)) for key, pattern in patterns.items()}


# --- Эмбеддинг текста через Qwen3-VL-Embedding-2B (текст-only, картинки — зона explain.py) ---

def _mean_pool(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> np.ndarray:
    mask = attention_mask.unsqueeze(-1).expand(hidden_state.size()).float()
    summed = torch.sum(hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return (summed / counts).cpu().numpy().astype(np.float32)


def _embed_batch(processor, model, texts: List[str], device: str) -> np.ndarray:
    inputs = processor(text=texts, images=None, padding=True, truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    return _mean_pool(outputs.last_hidden_state, inputs["attention_mask"])


def _embed_texts(texts: List[str], model_path: str, batch_size: int = DEFAULT_EMBED_BATCH_SIZE) -> np.ndarray:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    is_local = Path(model_path).exists()

    processor = AutoProcessor.from_pretrained(model_path, local_files_only=is_local)
    model = AutoModel.from_pretrained(
        model_path, torch_dtype=dtype, local_files_only=is_local, trust_remote_code=True
    ).to(device).eval()

    chunks: List[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        try:
            chunks.append(_embed_batch(processor, model, batch, device))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            for text in batch:
                chunks.append(_embed_batch(processor, model, [text], device))

    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 0), dtype=np.float32)


# --- Классификатор: раздельно на категорию, эмбеддинг + rule-признаки -> бустинг ---

def _feature_vector(embedding: np.ndarray, rule_features: Dict[str, bool], rule_keys: List[str]) -> np.ndarray:
    rule_values = np.array([float(rule_features.get(key, False)) for key in rule_keys], dtype=np.float32)
    return np.concatenate([embedding.astype(np.float32), rule_values])


def _tune_threshold(probs: np.ndarray, y_true: np.ndarray) -> float:
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in np.linspace(0.05, 0.95, 91):
        preds = (probs >= threshold).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1, best_threshold = score, threshold
    return float(best_threshold)


class CategoryScorer:
    """Раздельная модель (HistGradientBoosting + порог + полоса неуверенности) на категорию."""

    def __init__(self) -> None:
        self.category_models: Dict[str, dict] = {}

    def fit(self, df: pd.DataFrame, embeddings: np.ndarray, rule_features: List[Dict[str, bool]]) -> None:
        self.category_models = {}

        for category in df[COL_CATEGORY].unique():
            idx = np.where((df[COL_CATEGORY] == category).to_numpy())[0]
            rule_keys = sorted({key for i in idx for key in rule_features[i]})
            y = df[COL_LABEL].to_numpy()[idx].astype(int)
            X = np.stack([_feature_vector(embeddings[i], rule_features[i], rule_keys) for i in idx])

            try:
                X_train, X_val, y_train, y_val = train_test_split(
                    X, y, test_size=0.2, random_state=42, stratify=y
                )
                clf = HistGradientBoostingClassifier(random_state=42)
                clf.fit(X_train, y_train, sample_weight=compute_sample_weight("balanced", y_train))
                threshold = _tune_threshold(clf.predict_proba(X_val)[:, 1], y_val)
            except ValueError:
                # Минорный класс представлен < 2 примерами — стратифицированный сплит невозможен.
                # Типично для маленьких dev-сэмплов (см. Разделение работы между разработчиками.md);
                # на полном датасете обеих категорий такого не случается. Порог по умолчанию 0.5,
                # без переоценки на тех же данных, чтобы не переобучить порог.
                threshold = 0.5

            clf_final = HistGradientBoostingClassifier(random_state=42)
            clf_final.fit(X, y, sample_weight=compute_sample_weight("balanced", y))

            self.category_models[category] = {
                "model": clf_final,
                "threshold": threshold,
                "margin": DEFAULT_UNCERTAINTY_MARGIN,
                "rule_keys": rule_keys,
            }

    def predict(
        self, df: pd.DataFrame, embeddings: np.ndarray, rule_features: List[Dict[str, bool]]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(df)
        probs = np.zeros(n, dtype=np.float32)
        verdicts = np.zeros(n, dtype=int)
        uncertain = np.zeros(n, dtype=bool)

        categories = df[COL_CATEGORY].to_numpy()
        unknown = set(np.unique(categories)) - set(self.category_models.keys())
        if unknown:
            raise ValueError(f"Нет обученной модели для категорий: {sorted(unknown)}")

        for category, info in self.category_models.items():
            idx = np.where(categories == category)[0]
            if len(idx) == 0:
                continue
            X = np.stack([_feature_vector(embeddings[i], rule_features[i], info["rule_keys"]) for i in idx])
            cat_probs = info["model"].predict_proba(X)[:, 1]
            probs[idx] = cat_probs
            verdicts[idx] = (cat_probs >= info["threshold"]).astype(int)
            uncertain[idx] = np.abs(cat_probs - info["threshold"]) <= info["margin"]

        return probs, verdicts, uncertain

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "CategoryScorer":
        return joblib.load(path)


# --- Публичный контракт ---

def score_products(df: pd.DataFrame, embed_model_path: str) -> pd.DataFrame:
    """
    Добавляет к df колонки:
      - boosting_prob: float [0,1]
      - boosting_verdict: int {0,1}
      - is_uncertain: bool
      - rule_features: dict[str, bool]
    """
    result = df.copy()
    scorer = CategoryScorer.load(SCORING_ARTIFACT_PATH)

    embeddings = _embed_texts(result[COL_TEXT].tolist(), embed_model_path)
    rule_features = [
        _compute_rule_features(row[COL_CATEGORY], row[COL_NAME], row[COL_DESCRIPTION])
        for _, row in result.iterrows()
    ]

    probs, verdicts, uncertain = scorer.predict(result, embeddings, rule_features)

    result["boosting_prob"] = probs
    result["boosting_verdict"] = verdicts
    result["is_uncertain"] = uncertain
    result["rule_features"] = rule_features
    return result


def train_boosting(df: pd.DataFrame, embed_model_path: str, out_path: str = SCORING_ARTIFACT_PATH) -> None:
    """Обучает и сохраняет модели+пороги+ширину полосы неуверенности на train-данных с label."""
    embeddings = _embed_texts(df[COL_TEXT].tolist(), embed_model_path)
    rule_features = [
        _compute_rule_features(row[COL_CATEGORY], row[COL_NAME], row[COL_DESCRIPTION])
        for _, row in df.iterrows()
    ]

    scorer = CategoryScorer()
    scorer.fit(df, embeddings, rule_features)
    scorer.save(out_path)
