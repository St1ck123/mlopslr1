"""Входные данные Wine Quality и ограничения для новых наблюдений."""

import numpy as np
import pandas as pd
from pandera.pandas import Check, Column, DataFrameSchema

# Рабочие диапазоны шире наблюдаемых значений UCI для красных и белых вин.
FEATURE_RANGES = {
    "fixed_acidity": (0, 30),
    "volatile_acidity": (0, 5),
    "citric_acid": (0, 5),
    "residual_sugar": (0, 100),
    "chlorides": (0, 2),
    "free_sulfur_dioxide": (0, 500),
    "total_sulfur_dioxide": (0, 500),
    "density": (0.9, 1.2),
    "ph": (0, 14),
    "sulphates": (0, 5),
    "alcohol": (0, 100),
}


def feature_columns() -> dict[str, Column]:
    columns = {
        name: Column(float, Check.in_range(low, high), nullable=False)
        for name, (low, high) in FEATURE_RANGES.items()
    }
    columns["total_sulfur_dioxide"].checks.append(Check.gt(0))
    return columns


def has_rows(frame: pd.DataFrame) -> bool:
    return not frame.empty


FEATURE_SCHEMA = DataFrameSchema(
    feature_columns(), checks=Check(has_rows), coerce=True, name="wine_features"
)
RAW_SCHEMA = DataFrameSchema(
    {
        **feature_columns(),
        "quality": Column(
            float,
            [
                Check.in_range(0, 10),
                Check(
                    lambda values: np.floor(values) == values, name="integer_quality"
                ),
            ],
            nullable=False,
        ),
    },
    checks=Check(has_rows),
    coerce=True,
    strict="filter",
    name="wine_raw",
)


def validate_raw(frame: pd.DataFrame) -> pd.DataFrame:
    checked = RAW_SCHEMA.validate(frame, lazy=True)
    return checked[list(RAW_SCHEMA.columns)].astype({"quality": int})


def validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    return FEATURE_SCHEMA.validate(frame, lazy=True)[list(FEATURE_RANGES)]
