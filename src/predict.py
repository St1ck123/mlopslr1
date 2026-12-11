"""Пакетный прогноз качества вин из CSV локальной моделью или из MLflow."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.featurize import build
from src.schema import validate_features
from src.train import MODEL_OUT
from src.utils import ensure_parent, load_params

MODEL_FILE = Path(MODEL_OUT)


def load_local(path: Path = MODEL_FILE) -> tuple:
    bundle = joblib.load(path)
    return bundle["model"], bundle["features"]


def load_from_registry(model_name: str, alias: str) -> tuple:
    import mlflow.sklearn

    model = mlflow.sklearn.load_model(f"models:/{model_name}@{alias}")
    return model, list(model.feature_names_in_)


def prepare_features(
    frame: pd.DataFrame, params: dict, features: list[str]
) -> pd.DataFrame:
    built = build(
        validate_features(frame),
        target=params["data"]["target"],
        extra_features=params["featurize"]["extra_features"],
    )
    # Несовместимая модель должна завершиться ошибкой до вызова predict.
    return built.loc[:, features]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/predictions.csv"))
    parser.add_argument("--from-registry", help="алиас модели в реестре MLflow")
    args = parser.parse_args()

    params = load_params()
    if args.from_registry:
        model, features = load_from_registry(
            params["mlflow"]["model_name"], args.from_registry
        )
    else:
        model, features = load_local()
    frame = pd.read_csv(args.input)
    predictions = model.predict(prepare_features(frame, params, features))
    pd.DataFrame({"prediction": predictions}).to_csv(
        ensure_parent(args.output), index=False
    )


if __name__ == "__main__":
    main()
