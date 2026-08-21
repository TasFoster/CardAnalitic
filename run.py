import argparse
from pathlib import Path

from src.data_prep import prepare_dataframe
from src.scoring import score_products
from src.explain import explain_products
from src.postprocess import finalize_results

# TODO (День 0): пути к моделям берутся из src/constants.py + SHARED_MODELS_PATH —
# подключить после того как constants.py будет заполнен.


def main() -> None:
    parser = argparse.ArgumentParser(description="Product quality predictor submit pipeline")
    parser.add_argument("--test_data_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    args = parser.parse_args()

    data_path = Path(args.test_data_path)
    images_path = data_path.parent / "images"

    df = prepare_dataframe(data_path, images_path)
    df = score_products(df, embed_model_path=None)  # TODO: путь из constants.py
    df = explain_products(df, vlm_model_path=None, llm_model_path=None)  # TODO: пути из constants.py
    result_df = finalize_results(df)

    result_df.to_csv(args.output_path, index=False)


if __name__ == "__main__":
    main()
