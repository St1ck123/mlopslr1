import joblib
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from src.featurize import build


@pytest.fixture
def wine_record():
    return {
        "fixed_acidity": 7.4,
        "volatile_acidity": 0.7,
        "citric_acid": 0.0,
        "residual_sugar": 1.9,
        "chlorides": 0.076,
        "free_sulfur_dioxide": 11.0,
        "total_sulfur_dioxide": 34.0,
        "density": 0.9978,
        "ph": 3.51,
        "sulphates": 0.56,
        "alcohol": 9.4,
    }


@pytest.fixture
def wine_model(tmp_path, wine_record):
    records = [wine_record, {**wine_record, "alcohol": 11.4}]
    frame = build(pd.DataFrame(records), "quality", extra_features=True)
    model = LinearRegression().fit(frame, [5.0, 7.0])
    path = tmp_path / "models/model.joblib"
    path.parent.mkdir()
    joblib.dump({"model": model, "features": list(frame.columns)}, path)
    return path
