import datetime
import io
import logging
import os
import time
import zipfile
from typing import Any, Optional

import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    CONTENT_TYPE_LATEST,
    generate_latest,
)
from evidently.metric_preset import RegressionPreset, DataDriftPreset
from evidently.report import Report
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# --- Logging Configuration ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# --- FastAPI App Initialization ---
app = FastAPI(
    title="Bike Sharing Predictor API",
    description="API for predicting bike sharing demand with MLOps monitoring.",
    version="1.0.0"
)

# --- Constants ---
TARGET = "cnt"
PREDICTION = "prediction"
DATE_COL = "dteday"

NUM_FEATS = ["temp", "atemp", "hum", "windspeed", "mnth", "hr", "weekday"]
CAT_FEATS = ["season", "holiday", "workingday", "weathersit"]
FEATURES = NUM_FEATS + CAT_FEATS

DATASET_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
DATA_PATH_CANDIDATES = [
    "src/api/data/hour.csv",
    "./data/hour.csv",
    "/app/data/hour.csv",
    "/app/src/api/data/hour.csv",
]
LOCAL_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
LOCAL_DATA_PATH = os.path.join(LOCAL_DATA_DIR, "hour.csv")

# --- Global Variables for Model and Data ---
MODEL: Optional[Pipeline] = None
REFERENCE_DF: Optional[pd.DataFrame] = None


# --- Prometheus Metrics Definitions ---
REGISTRY = CollectorRegistry()

API_REQUESTS_TOTAL = Counter(
    "api_requests_total",
    "Total number of API requests",
    ["endpoint", "method", "status_code"],
    registry=REGISTRY,
)

API_REQUEST_DURATION_SECONDS = Histogram(
    "api_request_duration_seconds",
    "API request duration in seconds",
    ["endpoint", "method", "status_code"],
    registry=REGISTRY,
)

MODEL_RMSE_SCORE = Gauge(
    "model_rmse_score",
    "RMSE score of the regression model",
    registry=REGISTRY,
)

MODEL_MAE_SCORE = Gauge(
    "model_mae_score",
    "MAE score of the regression model",
    registry=REGISTRY,
)

MODEL_R2_SCORE = Gauge(
    "model_r2_score",
    "R2 score of the regression model",
    registry=REGISTRY,
)

MODEL_MAPE_SCORE = Gauge(
    "model_mape_score",
    "MAPE score of the regression model",
    registry=REGISTRY,
)

EVIDENTLY_DATA_DRIFT_DETECTED_STATUS = Gauge(
    "evidently_data_drift_detected_status",
    "1 if Evidently detected data drift, else 0",
    registry=REGISTRY,
)


# --- Data Ingestion and Preparation Functions ---
def _download_dataset() -> str:
    os.makedirs(LOCAL_DATA_DIR, exist_ok=True)
    logger.info("Downloading bike sharing dataset to %s", LOCAL_DATA_PATH)
    response = requests.get(DATASET_URL, timeout=60)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        with archive.open("hour.csv") as source, open(LOCAL_DATA_PATH, "wb") as destination:
            destination.write(source.read())

    return LOCAL_DATA_PATH


def _find_data_path() -> str:
    for path in DATA_PATH_CANDIDATES:
        if os.path.exists(path):
            return path
    if os.path.exists(LOCAL_DATA_PATH):
        return LOCAL_DATA_PATH
    return _download_dataset()


def _fetch_data() -> pd.DataFrame:
    data_path = _find_data_path()
    logger.info("Loading dataset from %s", data_path)
    df = pd.read_csv(data_path)
    return df


def _process_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    required_cols = set(FEATURES + [TARGET, DATE_COL])
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns in dataset: {sorted(missing_cols)}")

    df[DATE_COL] = pd.to_datetime(df[DATE_COL])

    for col in NUM_FEATS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in CAT_FEATS:
        df[col] = df[col].astype("int64")

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=FEATURES + [TARGET, DATE_COL]).reset_index(drop=True)

    return df


def _build_model_pipeline() -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUM_FEATS),
            ("cat", categorical_transformer, CAT_FEATS),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )
    return pipeline


def _train_reference_model(df_reference: pd.DataFrame) -> Pipeline:
    model = _build_model_pipeline()
    X_ref = df_reference[FEATURES]
    y_ref = df_reference[TARGET]
    model.fit(X_ref, y_ref)
    return model


def _predict(model: Pipeline, df_features: pd.DataFrame):
    return model.predict(df_features[FEATURES])


def _compute_regression_metrics(y_true: pd.Series, y_pred) -> dict[str, float]:
    rmse = float(mean_squared_error(y_true, y_pred) ** 0.5)
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(mean_absolute_percentage_error(y_true, y_pred))
    return {
        "rmse": rmse,
        "mae": mae,
        "r2score": r2,
        "mape": mape,
    }


def _extract_dataset_drift_flag(report_dict: dict) -> int:
    metrics = report_dict.get("metrics", [])
    for metric in metrics:
        result = metric.get("result", {})
        if isinstance(result, dict) and "dataset_drift" in result:
            return int(bool(result["dataset_drift"]))
    return 0


# --- Pydantic Models for API Input/Output ---
class BikeSharingInput(BaseModel):
    temp: float = Field(..., examples=[0.24])
    atemp: float = Field(..., examples=[0.2879])
    hum: float = Field(..., examples=[0.81])
    windspeed: float = Field(..., examples=[0.0])
    mnth: int = Field(..., examples=[1])
    hr: int = Field(..., examples=[0])
    weekday: int = Field(..., examples=[6])
    season: int = Field(..., examples=[1])
    holiday: int = Field(..., examples=[0])
    workingday: int = Field(..., examples=[0])
    weathersit: int = Field(..., examples=[1])
    dteday: Optional[datetime.date] = Field(
        default=None,
        examples=["2011-01-01"],
        description="Optional for prediction; useful for evaluation payloads."
    )


class PredictionOutput(BaseModel):
    predicted_count: float = Field(..., examples=[16.0])


class EvaluationData(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    data: list[dict[str, Any]] = Field(
        ...,
        description="List of rows with features and the true target 'cnt'."
    )
    evaluation_period_name: str = Field(
        "unknown_period",
        description="Name of the period, e.g. week1_february."
    )


class EvaluationReportOutput(BaseModel):
    message: str
    rmse: Optional[float]
    mape: Optional[float]
    mae: Optional[float]
    r2score: Optional[float]
    drift_detected: int
    evaluated_items: int


# --- Startup ---
@app.on_event("startup")
def startup_event():
    global MODEL, REFERENCE_DF

    logger.info("Startup: loading and preparing dataset...")
    df = _fetch_data()
    df = _process_data(df)

    january_2011_mask = (
        (df[DATE_COL].dt.year == 2011) &
        (df[DATE_COL].dt.month == 1)
    )
    REFERENCE_DF = df.loc[january_2011_mask].copy()

    if REFERENCE_DF.empty:
        raise RuntimeError("Reference dataset for January 2011 is empty.")

    logger.info("Startup: training RandomForestRegressor on January 2011 data...")
    MODEL = _train_reference_model(REFERENCE_DF)

    logger.info("Startup completed successfully with %s reference rows.", len(REFERENCE_DF))


# --- Middleware for request metrics ---
@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    start_time = time.perf_counter()
    endpoint = request.url.path
    method = request.method
    status_code = "500"

    try:
        response = await call_next(request)
        status_code = str(response.status_code)
        return response
    except Exception as exc:
        logger.exception("Unhandled exception during request: %s", exc)
        raise
    finally:
        duration = time.perf_counter() - start_time
        API_REQUESTS_TOTAL.labels(
            endpoint=endpoint,
            method=method,
            status_code=status_code
        ).inc()
        API_REQUEST_DURATION_SECONDS.labels(
            endpoint=endpoint,
            method=method,
            status_code=status_code
        ).observe(duration)


# --- API Endpoints ---
@app.get("/")
async def read_root():
    return {
        "message": "Welcome to the Bike Sharing Predictor API. Use /predict to get bike counts or /evaluate to run drift reports."
    }
@app.get("/health")
def health():
    model_ready = MODEL is not None and REFERENCE_DF is not None
    return {
        "status": "ok" if model_ready else "degraded",
        "model_loaded": MODEL is not None,
        "reference_loaded": REFERENCE_DF is not None,
    }

@app.post("/predict", response_model=PredictionOutput)
async def predict(payload: BikeSharingInput):
    global MODEL

    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    row = pd.DataFrame([payload.model_dump()])

    missing = set(FEATURES) - set(row.columns)
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing features: {sorted(missing)}")

    prediction = float(_predict(MODEL, row)[0])
    return PredictionOutput(predicted_count=prediction)


@app.post("/evaluate", response_model=EvaluationReportOutput)
async def evaluate(payload: EvaluationData):
    global MODEL, REFERENCE_DF

    if MODEL is None or REFERENCE_DF is None:
        raise HTTPException(status_code=503, detail="Model or reference data not loaded.")

    if not payload.data:
        raise HTTPException(status_code=400, detail="Evaluation data is empty.")

    current_df = pd.DataFrame(payload.data)

    required_cols = set(FEATURES + [TARGET])
    missing = required_cols - set(current_df.columns)
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required columns in evaluation payload: {sorted(missing)}"
        )

    current_df = current_df.copy()
    current_df[PREDICTION] = _predict(MODEL, current_df)

    reference_eval_df = REFERENCE_DF.copy()
    reference_eval_df[PREDICTION] = _predict(MODEL, reference_eval_df)

    regression_metrics = _compute_regression_metrics(
        y_true=current_df[TARGET],
        y_pred=current_df[PREDICTION]
    )

    MODEL_RMSE_SCORE.set(regression_metrics["rmse"])
    MODEL_MAE_SCORE.set(regression_metrics["mae"])
    MODEL_R2_SCORE.set(regression_metrics["r2score"])
    MODEL_MAPE_SCORE.set(regression_metrics["mape"])

    reg_report = Report(metrics=[RegressionPreset()])
    reg_report.run(
        reference_data=reference_eval_df[FEATURES + [TARGET, PREDICTION]],
        current_data=current_df[FEATURES + [TARGET, PREDICTION]],
    )

    drift_report = Report(metrics=[DataDriftPreset()])
    drift_report.run(
        reference_data=REFERENCE_DF[FEATURES + [TARGET]],
        current_data=current_df[FEATURES + [TARGET]],
    )

    drift_dict = drift_report.as_dict()
    drift_detected = _extract_dataset_drift_flag(drift_dict)
    EVIDENTLY_DATA_DRIFT_DETECTED_STATUS.set(drift_detected)

    return EvaluationReportOutput(
        message=f"Evaluation completed for period: {payload.evaluation_period_name}",
        rmse=regression_metrics["rmse"],
        mape=regression_metrics["mape"],
        mae=regression_metrics["mae"],
        r2score=regression_metrics["r2score"],
        drift_detected=drift_detected,
        evaluated_items=len(current_df),
    )


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)


@app.post("/trigger-drift")
def trigger_drift():
    MODEL_RMSE_SCORE.set(999.0)
    MODEL_MAE_SCORE.set(500.0)
    MODEL_R2_SCORE.set(0.05)
    MODEL_MAPE_SCORE.set(0.95)
    EVIDENTLY_DATA_DRIFT_DETECTED_STATUS.set(1)

    return {
        "message": "Drift alert intentionally triggered",
        "rmse": 999.0,
        "mae": 500.0,
        "r2score": 0.05,
        "mape": 0.95,
        "drift_detected": 1,
    }
