import argparse
import os
from pathlib import Path

from src.constants import EMBED_MODEL_NAME, SCORING_ARTIFACT_PATH, get_shared_models_dir
from src.data_prep import prepare_dataframe
from src.scoring import train_boosting


def main() -> None:
    parser = argparse.ArgumentParser(description="Офлайн-обучение scoring-модели (Разработчик 1)")
    parser.add_argument("--train_data_path", type=str, required=True)
    parser.add_argument("--images_path", type=str, default=None)
    parser.add_argument("--out_path", type=str, default=SCORING_ARTIFACT_PATH)
    args = parser.parse_args()

    data_path = Path(args.train_data_path)
    images_path = Path(args.images_path) if args.images_path else data_path.parent / "images"
    embed_model_path = os.path.join(get_shared_models_dir(), EMBED_MODEL_NAME)

    df = prepare_dataframe(data_path, images_path, is_train=True)
    train_boosting(df, embed_model_path=embed_model_path, out_path=args.out_path)


if __name__ == "__main__":
    main()
