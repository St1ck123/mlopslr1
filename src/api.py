"""HTTP-интерфейс предсказания для Wine Quality."""

from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictFloat

from src.predict import MODEL_FILE, load_local, prepare_features
from src.schema import FEATURE_RANGES
from src.utils import load_params

app = FastAPI(title="Wine Quality", version="1.0")
get_model = lru_cache(maxsize=1)(load_local)


def observation_field(name: str):
    lower, upper = FEATURE_RANGES[name]
    if name == "total_sulfur_dioxide":
        return Field(gt=lower, le=upper)
    return Field(ge=lower, le=upper)


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    fixed_acidity: StrictFloat = observation_field("fixed_acidity")
    volatile_acidity: StrictFloat = observation_field("volatile_acidity")
    citric_acid: StrictFloat = observation_field("citric_acid")
    residual_sugar: StrictFloat = observation_field("residual_sugar")
    chlorides: StrictFloat = observation_field("chlorides")
    free_sulfur_dioxide: StrictFloat = observation_field("free_sulfur_dioxide")
    total_sulfur_dioxide: StrictFloat = observation_field("total_sulfur_dioxide")
    density: StrictFloat = observation_field("density")
    ph: StrictFloat = observation_field("ph")
    sulphates: StrictFloat = observation_field("sulphates")
    alcohol: StrictFloat = observation_field("alcohol")


class PredictRequest(BaseModel):
    records: list[Observation] = Field(min_length=1)


class PredictResponse(BaseModel):
    predictions: list[float]
    model_version: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    frame = pd.DataFrame([record.model_dump() for record in request.records])
    params = load_params()
    try:
        model, features = get_model()
    except FileNotFoundError as exc:
        raise HTTPException(503, "Модель пока недоступна") from exc

    features_frame = prepare_features(frame, params, features)
    return PredictResponse(
        predictions=model.predict(features_frame).tolist(),
        model_version=str(MODEL_FILE),
    )
