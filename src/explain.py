"""Разработчик 2: VLM + LLM.

Контракт: см. `Документация по решению/ТЗ — Разработчик 2 (explain.py).md`.
"""

import gc
import re
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import torch
from PIL import Image
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
)

from src.constants import (
    CATEGORY_BAD,
    CATEGORY_FLAMMABLE,
    DEFAULT_LLM_BATCH_SIZE,
    DEFAULT_VLM_BATCH_SIZE,
    LABEL_TO_VERDICT,
    MAX_IMAGES_FOR_VLM,
)

# --- Тексты правил ТЗ — инжектируются прямо в промпт (в baseline этого не было, ---
# --- LLM там обосновывала уже готовый вердикт вслепую, без знания правил категории) ---
_CATEGORY_RULE_TEXT = {
    CATEGORY_BAD: (
        "Товар считается БАД, если в описании или на фото есть прямое указание на то, что это "
        "биологически активная добавка. Товар НЕ считается БАД, если это спортивное питание "
        "(аминокислоты, BCAA, L-карнитин, протеин и т.п.), если в описании явно указано, что товар "
        "не является БАД, или если маркировка БАД отсутствует."
    ),
    CATEGORY_FLAMMABLE: (
        "Товар считается легковоспламеняющимся, если сам является источником огня (спички, зажигалки). "
        "Товар НЕ считается легковоспламеняющимся, если в нём нет горючего вещества; если это устройство, "
        "которое лишь используется с огнём (мангал, гриль, плита), но не горит само; если огнеопасно "
        "содержимое, а не тара; если источник огня встроен в изделие; если огнеопасный материал — лишь "
        "компонент другого изделия (например, уголь в фильтре); если огнеопасный предмет не входит в комплект."
    ),
}

# Человекочитаемые описания rule_features из scoring.py — держать ключи в синхроне с _RULE_PATTERNS_BY_CATEGORY.
_RULE_KEY_DESCRIPTIONS = {
    "has_bad_marker": "в описании есть прямое указание на БАД",
    "has_sport_nutrition_marker": "товар описан как спортивное питание (BCAA/протеин/L-карнитин и т.п.)",
    "has_explicit_not_bad": "в описании явно указано, что товар не является БАД",
    "has_ignition_source_marker": "в описании упоминается прямой источник огня (спички/зажигалка)",
    "has_fire_using_device_marker": "товар описан как устройство, используемое с огнём, а не сам источник огня",
    "has_component_only_marker": "горючий материал упомянут как компонент/фильтр, а не как сам товар",
    "has_empty_no_fuel_marker": "указано, что товар без топлива/пустая тара",
}


def _format_fired_rules(rule_features: Dict[str, bool]) -> str:
    fired = [_RULE_KEY_DESCRIPTIONS.get(key, key) for key, value in rule_features.items() if value]
    return "; ".join(fired) if fired else "явных признаков не найдено"


_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _clean_generated_text(raw: str) -> str:
    return _THINK_TAG_RE.sub("", raw).strip()


# --- Ветка "уверенные" карточки: только текст, вердикт уже зафиксирован бустингом ---

_LLM_SYSTEM_PROMPT = (
    "Ты — эксперт по модерации карточек товаров маркетплейса. Объясняешь решение о карточке кратко и "
    "по существу, опираясь на конкретные признаки, а не общими словами. Отвечай на русском языке, "
    "без рассуждений вслух, не используй теги <think>."
)

_LLM_USER_TEMPLATE = (
    "Категория проверки: {category}\n"
    "Название товара: {name}\n"
    "Описание: {description}\n"
    "Вердикт модерации: {verdict_ru}\n"
    "Сработавшие признаки: {fired_rules}\n\n"
    "Напиши объяснение этого вердикта, 30-40 слов, на русском, опираясь на сработавшие признаки "
    "и содержание описания. Пиши как обычный комментарий модератора, не упоминай слова "
    "'признак'/'модель'/'вердикт модерации'."
)


def _build_llm_prompt(row: pd.Series, tokenizer) -> str:
    user_text = _LLM_USER_TEMPLATE.format(
        category=row["category"],
        name=row["name"],
        description=row["description"],
        verdict_ru=LABEL_TO_VERDICT[int(row["boosting_verdict"])],
        fired_rules=_format_fired_rules(row["rule_features"]),
    )
    messages = [
        {"role": "system", "content": _LLM_SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _generate_llm_comments(
    rows: pd.DataFrame, llm_model_path: str, batch_size: int = DEFAULT_LLM_BATCH_SIZE
) -> List[str]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    is_local = Path(llm_model_path).exists()

    tokenizer = AutoTokenizer.from_pretrained(llm_model_path, local_files_only=is_local)
    model = AutoModelForCausalLM.from_pretrained(
        llm_model_path, torch_dtype=dtype, local_files_only=is_local, trust_remote_code=True, device_map=device
    ).eval()

    comments: List[str] = []
    for start in range(0, len(rows), batch_size):
        batch = rows.iloc[start:start + batch_size]
        prompts = [_build_llm_prompt(row, tokenizer) for _, row in batch.iterrows()]

        encoded = tokenizer(prompts, padding=True, truncation=True, return_tensors="pt").to(device)
        pad_token_id = tokenizer.pad_token_id or model.config.pad_token_id
        with torch.no_grad():
            outputs = model.generate(
                **encoded, max_new_tokens=150, do_sample=False, pad_token_id=pad_token_id
            )

        input_len = encoded["input_ids"].shape[1]
        for out in outputs:
            raw_text = tokenizer.decode(out[input_len:], skip_special_tokens=True)
            comments.append(_clean_generated_text(raw_text))

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return comments


# --- Ветка "неуверенные" карточки: VLM смотрит на 1-2 картинки, одним вызовом решает вердикт+комментарий ---

_VLM_SYSTEM_PROMPT = (
    "Ты — эксперт по модерации карточек товаров маркетплейса. Смотришь на фото и текст карточки и "
    "определяешь, нарушает ли она правило категории. Отвечай строго в формате:\n"
    "ВЕРДИКТ: бан|не бан\n"
    "КОММЕНТАРИЙ: <объяснение 30-40 слов на русском>\n"
    "Никакого текста до или после этих двух строк, без тегов <think>."
)

_VLM_USER_TEMPLATE = (
    "Категория проверки: {category}\n"
    "Правило категории: {category_rule}\n"
    "Название товара: {name}\n"
    "Описание: {description}\n"
    "Предварительно сработавшие признаки: {fired_rules}\n\n"
    "Посмотри на фото товара и определи финальный вердикт, опираясь и на фото, и на текст."
)

_VLM_VERDICT_RE = re.compile(r"вердикт\s*:\s*(.+)", re.IGNORECASE)
_VLM_COMMENT_RE = re.compile(r"комментарий\s*:\s*(.+)", re.IGNORECASE | re.DOTALL)


def _select_images(image_paths: List[str], max_images: int = MAX_IMAGES_FOR_VLM) -> List[str]:
    # Первый проход — просто первые max_images по порядку (обычно главное фото товара идёт первым).
    # TODO (открытый вопрос из Плана решения): заменить на выбор по информативности,
    # например через эмбеддинги картинок из scoring.py, если останется время.
    return image_paths[:max_images]


def _load_images(paths: List[str]) -> List[Image.Image]:
    return [Image.open(p).convert("RGB") for p in paths]


def _build_vlm_messages(row: pd.Series, has_images: bool) -> Tuple[list, List[Image.Image]]:
    user_text = _VLM_USER_TEMPLATE.format(
        category=row["category"],
        category_rule=_CATEGORY_RULE_TEXT.get(row["category"], ""),
        name=row["name"],
        description=row["description"],
        fired_rules=_format_fired_rules(row["rule_features"]),
    )

    images: List[Image.Image] = []
    content = []
    if has_images:
        images = _load_images(_select_images(row["image_paths"]))
        content.extend({"type": "image", "image": img} for img in images)
    content.append({"type": "text", "text": user_text})

    messages = [
        {"role": "system", "content": _VLM_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
    return messages, images


def _parse_verdict_text(text: str, fallback_verdict: int) -> int:
    normalized = text.strip().lower()
    if "не бан" in normalized or "небан" in normalized:
        return 1
    if "бан" in normalized:
        return 0
    return fallback_verdict


def _parse_vlm_output(raw: str, fallback_verdict: int) -> Tuple[int, str]:
    cleaned = _clean_generated_text(raw)
    verdict_match = _VLM_VERDICT_RE.search(cleaned)
    comment_match = _VLM_COMMENT_RE.search(cleaned)

    if verdict_match:
        verdict_line = verdict_match.group(1).splitlines()[0]
        verdict = _parse_verdict_text(verdict_line, fallback_verdict)
    else:
        verdict = fallback_verdict

    if comment_match:
        comment = comment_match.group(1).strip()
    else:
        comment = "" if verdict_match else cleaned

    return verdict, comment


def _run_vlm_group(
    group: pd.DataFrame,
    processor,
    model,
    device: str,
    has_images: bool,
    verdicts_by_index: Dict[int, int],
    comments_by_index: Dict[int, str],
) -> None:
    batch_messages = []
    batch_images: List[List[Image.Image]] = []
    for _, row in group.iterrows():
        messages, images = _build_vlm_messages(row, has_images=has_images)
        batch_messages.append(messages)
        batch_images.append(images)

    prompts = [
        processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch_messages
    ]
    processor_kwargs = dict(text=prompts, padding=True, truncation=True, return_tensors="pt")
    if has_images:
        processor_kwargs["images"] = batch_images
    inputs = processor(**processor_kwargs).to(device)

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=200, do_sample=False)

    input_len = inputs["input_ids"].shape[1]
    for out, (idx, row) in zip(outputs, group.iterrows()):
        raw_text = processor.decode(out[input_len:], skip_special_tokens=True)
        verdict, comment = _parse_vlm_output(raw_text, fallback_verdict=int(row["boosting_verdict"]))
        verdicts_by_index[idx] = verdict
        comments_by_index[idx] = comment

    if has_images:
        for imgs in batch_images:
            for img in imgs:
                img.close()


def _generate_vlm_outputs(
    rows: pd.DataFrame, vlm_model_path: str, batch_size: int = DEFAULT_VLM_BATCH_SIZE
) -> Tuple[List[int], List[str]]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    is_local = Path(vlm_model_path).exists()

    processor = AutoProcessor.from_pretrained(vlm_model_path, local_files_only=is_local)
    model = AutoModelForImageTextToText.from_pretrained(
        vlm_model_path, torch_dtype=dtype, local_files_only=is_local, trust_remote_code=True
    ).to(device).eval()

    verdicts_by_index: Dict[int, int] = {}
    comments_by_index: Dict[int, str] = {}

    for start in range(0, len(rows), batch_size):
        batch = rows.iloc[start:start + batch_size]
        has_images_mask = batch["image_paths"].apply(len) > 0
        with_images = batch[has_images_mask]
        without_images = batch[~has_images_mask]

        if len(with_images) > 0:
            _run_vlm_group(with_images, processor, model, device, True, verdicts_by_index, comments_by_index)
        if len(without_images) > 0:
            _run_vlm_group(without_images, processor, model, device, False, verdicts_by_index, comments_by_index)

    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    verdicts = [verdicts_by_index[i] for i in rows.index]
    comments = [comments_by_index[i] for i in rows.index]
    return verdicts, comments


# --- Публичный контракт ---

def explain_products(df: pd.DataFrame, vlm_model_path: str, llm_model_path: str) -> pd.DataFrame:
    """
    Добавляет к df колонки:
      - final_verdict: int {0,1}
      - comment_raw: str
    """
    result = df.copy()
    result["final_verdict"] = result["boosting_verdict"].astype(int)
    result["comment_raw"] = ""

    certain = result[~result["is_uncertain"]]
    uncertain = result[result["is_uncertain"]]

    if len(certain) > 0:
        comments = _generate_llm_comments(certain, llm_model_path)
        result.loc[certain.index, "comment_raw"] = comments

    if len(uncertain) > 0:
        verdicts, comments = _generate_vlm_outputs(uncertain, vlm_model_path)
        result.loc[uncertain.index, "final_verdict"] = verdicts
        result.loc[uncertain.index, "comment_raw"] = comments

    return result
