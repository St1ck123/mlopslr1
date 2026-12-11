import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from src.predict import main, prepare_features
from src.utils import load_params


def test_keeps_model_order_and_excludes_target(wine_record):
    raw = pd.DataFrame([{**wine_record, "quality": 6}])
    columns = ["total_acidity", "alcohol", "free_so2_share"]
    built = prepare_features(raw, load_params(), columns)
    assert list(built.columns) == columns
    assert built.iloc[0].tolist() == pytest.approx([8.1, 9.4, 11 / 34])


def test_does_not_fill_missing_predictor_with_nan(wine_record):
    raw = pd.DataFrame([wine_record]).drop(columns=["ph"])
    with pytest.raises(SchemaErrors):
        prepare_features(raw, load_params(), ["ph"])


def test_batch_csv_loads_model_and_preserves_row_order(
    tmp_path, monkeypatch, wine_record, wine_model
):
    params = load_params()
    from src import predict

    monkeypatch.setattr(predict, "load_params", lambda: params)
    monkeypatch.chdir(tmp_path)
    assert wine_model.exists()
    pd.DataFrame([{**wine_record, "alcohol": 11.4}, wine_record]).to_csv(
        "wine.csv", index=False
    )
    monkeypatch.setattr("sys.argv", ["predict", "--input", "wine.csv"])
    main()
    output = pd.read_csv("reports/predictions.csv")
    assert output["prediction"].tolist() == pytest.approx([7.0, 5.0])
