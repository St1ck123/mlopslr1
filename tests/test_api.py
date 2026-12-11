import pytest
from fastapi.testclient import TestClient

from src import api
from src.predict import load_local

client = TestClient(api.app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_a_score_per_record(monkeypatch, wine_record, wine_model):
    monkeypatch.setattr(api, "get_model", lambda: load_local(wine_model))
    response = client.post(
        "/predict", json={"records": [wine_record, {**wine_record, "alcohol": 11.4}]}
    )
    assert response.status_code == 200
    assert response.json()["predictions"] == pytest.approx([5.0, 7.0])
    assert response.json()["model_version"] == "models/model.joblib"


@pytest.mark.parametrize("change", [{"ph": 42}, {"quality": 7}, {"alcohol": "9.4"}])
def test_invalid_record_is_rejected_before_loading_model(
    monkeypatch, wine_record, change
):
    def unexpected_load():
        pytest.fail("некорректный запрос не должен загружать модель")

    monkeypatch.setattr(api, "get_model", unexpected_load)
    response = client.post("/predict", json={"records": [{**wine_record, **change}]})
    assert response.status_code == 422


def test_empty_batch_is_rejected():
    assert client.post("/predict", json={"records": []}).status_code == 422


def test_missing_model_returns_503(monkeypatch, tmp_path, wine_record):
    monkeypatch.setattr(api, "get_model", lambda: load_local(tmp_path / "untrained"))
    response = client.post("/predict", json={"records": [wine_record]})
    assert response.status_code == 503
