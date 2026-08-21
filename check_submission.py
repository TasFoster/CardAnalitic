"""Независимый чекер формата submit.csv — не импортирует остальной пайплайн
(scoring/explain/data_prep), только pandas + константы формата.

Контракт: см. `Документация по решению/ТЗ — Разработчик 3 (postprocess.py).md`.

Использование:
    python check_submission.py --submit_path submit.csv --test_ids_path test.csv
"""

import argparse
import re
import sys
from typing import List

import pandas as pd

from src.constants import COL_ID, DATA_CSV_SEP, MAX_COMMENT_LEN, MIN_COMMENT_LEN

_RESULT_RE = re.compile(r"^<комментарий>(.*)<вердикт>(бан|не бан)$", re.DOTALL)


def _normalize_ids(series: pd.Series) -> pd.Series:
    # Приводит id к сравнимому виду независимо от того, прочитал ли pandas колонку
    # как int64/float64/object (float64 из-за примеси NaN даёт "0.0" вместо "0" —
    # тот же класс бага, что был найден и исправлен в data_prep.py).
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def check_submission(submit_path: str, test_ids_path: str, sep: str = DATA_CSV_SEP) -> List[str]:
    problems: List[str] = []

    submit_df = pd.read_csv(submit_path)
    test_df = pd.read_csv(test_ids_path, sep=sep)

    if COL_ID not in submit_df.columns or "result" not in submit_df.columns:
        problems.append(f"В {submit_path} должны быть колонки '{COL_ID}' и 'result'")
        return problems
    if COL_ID not in test_df.columns:
        problems.append(f"В {test_ids_path} нет колонки '{COL_ID}'")
        return problems

    submit_ids = _normalize_ids(submit_df[COL_ID])
    test_ids = _normalize_ids(test_df[COL_ID])

    dupes = submit_ids[submit_ids.duplicated()].unique().tolist()
    if dupes:
        problems.append(f"Дублирующиеся id в submit: {dupes}")

    extra = sorted(set(submit_ids) - set(test_ids))
    if extra:
        problems.append(f"id в submit, которых нет в тесте: {extra}")

    missing = sorted(set(test_ids) - set(submit_ids))
    if missing:
        problems.append(f"id из теста отсутствуют в submit: {missing}")

    for row_id, result in zip(submit_ids, submit_df["result"]):
        if not isinstance(result, str):
            problems.append(f"id {row_id}: result не строка ({result!r})")
            continue

        match = _RESULT_RE.match(result)
        if not match:
            problems.append(f"id {row_id}: result не соответствует формату '<комментарий>...<вердикт>...'")
            continue

        comment = match.group(1)
        if not (MIN_COMMENT_LEN <= len(comment) <= MAX_COMMENT_LEN):
            problems.append(
                f"id {row_id}: длина комментария {len(comment)} вне диапазона "
                f"[{MIN_COMMENT_LEN}, {MAX_COMMENT_LEN}]"
            )

    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description="Проверка формата submit.csv")
    parser.add_argument("--submit_path", type=str, required=True)
    parser.add_argument("--test_ids_path", type=str, required=True)
    parser.add_argument("--sep", type=str, default=DATA_CSV_SEP, help="разделитель test_ids_path")
    args = parser.parse_args()

    problems = check_submission(args.submit_path, args.test_ids_path, args.sep)

    if problems:
        print(f"НАЙДЕНО ПРОБЛЕМ: {len(problems)}")
        for problem in problems:
            print(f" - {problem}")
        sys.exit(1)

    print("OK")


if __name__ == "__main__":
    main()
