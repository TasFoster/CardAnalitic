"""Независимый чекер формата submit.csv — не импортирует остальной пайплайн.

Контракт: см. `Документация по решению/ТЗ — Разработчик 3 (postprocess.py).md`.

Использование:
    python check_submission.py --submit_path submit.csv --test_ids_path test.csv
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Проверка формата submit.csv")
    parser.add_argument("--submit_path", type=str, required=True)
    parser.add_argument("--test_ids_path", type=str, required=True)
    args = parser.parse_args()
    raise NotImplementedError


if __name__ == "__main__":
    main()
