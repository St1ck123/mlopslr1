"""Отчёт Evidently об изменении признаков и фактическом качестве champion."""

import argparse
import json
from pathlib import Path

import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.predict import load_from_registry, prepare_features
from src.utils import ensure_parent, load_params


def drift(reference: pd.DataFrame, current: pd.DataFrame, path: Path) -> dict:
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(numerical_columns=list(reference.columns))
    ref = Dataset.from_pandas(reference, data_definition=definition)
    cur = Dataset.from_pandas(current, data_definition=definition)
    # Одинаковый критерий KS для всех числовых признаков, p < 0.05.
    snapshot = Report([DataDriftPreset(method="ks", threshold=0.05)]).run(cur, ref)
    snapshot.save_html(str(ensure_parent(path)))
    columns = {}
    for metric in snapshot.dict()["metrics"]:
        name, value = metric["metric_name"], metric["value"]
        if name.startswith("ValueDrift(column="):
            column = name.split("column=", 1)[1].split(",", 1)[0].rstrip(")")
            columns[column] = float(value)
    if len(columns) != len(reference.columns):
        raise ValueError(f"Неожиданный формат Evidently: {columns}")
    count = sum(value < 0.05 for value in columns.values())
    return {
        "drifted": count,
        "n_features": len(columns),
        "share": count / len(columns),
        "p_values": columns,
    }


def scores(y, prediction) -> dict:
    return {
        "r2": float(r2_score(y, prediction)),
        "mae": float(mean_absolute_error(y, prediction)),
        "rmse": float(root_mean_squared_error(y, prediction)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument(
        "--reference", type=Path, default=Path("data/features/train.csv")
    )
    args = parser.parse_args()
    params = load_params()
    cfg, name = params["monitor"], params["mlflow"]["model_name"]
    target = params["data"]["target"]
    version = MlflowClient().get_model_version_by_alias(name, "champion")
    model, features = load_from_registry(name, "champion")
    raw = pd.read_csv(args.current)
    reference = pd.read_csv(args.reference)
    current = prepare_features(raw, params, features)
    summary = drift(reference[features], current, Path("reports/drift.html"))
    summary.update(champion_version=str(version.version), n_rows=len(raw))
    summary["quality"] = None
    summary["target_drift"] = None
    reasons = []
    if summary["share"] > cfg["drift_share_threshold"]:
        reasons.append(
            f"Дрейф {summary['share']:.1%} > {cfg['drift_share_threshold']:.0%}"
        )
    if target in raw and raw[target].notna().any():
        labeled = raw[target].notna()
        summary["quality"] = scores(
            raw.loc[labeled, target], model.predict(current.loc[labeled])
        )
        summary["target_drift"] = drift(
            reference[[target]],
            raw.loc[labeled, [target]],
            Path("reports/target_drift.html"),
        )
        r2 = summary["quality"]["r2"]
        if r2 < cfg["min_r2_on_stream"]:
            reasons.append(f"R2 = {r2:.4f} < {cfg['min_r2_on_stream']}")
    summary.update(status="alert" if reasons else "ok", reasons=reasons)
    result = json.dumps(summary, indent=2, ensure_ascii=False)
    ensure_parent("reports/drift.json").write_text(result, encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
