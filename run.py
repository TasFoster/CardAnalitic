import argparse
import os
from pathlib import Path

from src.constants import EMBED_MODEL_NAME, LLM_MODEL_NAME, VLM_MODEL_NAME, get_shared_models_dir
from src.data_prep import prepare_dataframe
from src.scoring import score_products
from src.explain import explain_products
from src.postprocess import finalize_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Product quality predictor submit pipeline")
    parser.add_argument("--test_data_path", "-i", type=str, required=True)
    parser.add_argument("--output_path", "-o", type=str, required=True)
    args = parser.parse_args()

    shared_models_dir = get_shared_models_dir()
    embed_model_path = os.path.join(shared_models_dir, EMBED_MODEL_NAME)
    vlm_model_path = os.path.join(shared_models_dir, VLM_MODEL_NAME)
    llm_model_path = os.path.join(shared_models_dir, LLM_MODEL_NAME)

    data_path = Path(args.test_data_path)
    images_path = data_path.parent / "images"

    df = prepare_dataframe(data_path, images_path)
    df = score_products(df, embed_model_path=embed_model_path)
    df = explain_products(df, vlm_model_path=vlm_model_path, llm_model_path=llm_model_path)
    result_df = finalize_results(df)

    result_df.to_csv(args.output_path, index=False)


if __name__ == "__main__":
    main()
