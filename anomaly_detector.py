"""Feature engineering and Isolation Forest anomaly detection."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = ["status", "bytes_sent", "hour", "path_length", "path_depth"]
CATEGORICAL_FEATURES = ["method", "http_version"]


def build_feature_frame(logs: pd.DataFrame) -> pd.DataFrame:
    """Convert HTTP log fields into model features."""
    features = pd.DataFrame(index=logs.index)
    features["status"] = pd.to_numeric(logs["status"], errors="coerce").fillna(0)
    features["bytes_sent"] = pd.to_numeric(
        logs["bytes_sent"], errors="coerce"
    ).fillna(0)
    features["hour"] = logs["timestamp"].dt.hour if "timestamp" in logs else 0
    features["hour"] = pd.to_numeric(features["hour"], errors="coerce").fillna(0)

    paths = logs["path"].fillna("/") if "path" in logs else "/"
    features["path_length"] = paths.astype(str).str.len()
    features["path_depth"] = paths.astype(str).str.count("/")
    features["method"] = (
        logs["method"].fillna("UNKNOWN").astype(str).str.upper()
        if "method" in logs
        else "UNKNOWN"
    )
    features["http_version"] = (
        logs["http_version"].fillna("UNKNOWN").astype(str)
        if "http_version" in logs
        else "UNKNOWN"
    )
    return features


def build_pipeline(contamination: float = 0.05) -> Pipeline:
    """Build a preprocessing and Isolation Forest pipeline."""
    encoder = OneHotEncoder(handle_unknown="ignore")
    preprocessor = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", encoder, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        [
            ("preprocess", preprocessor),
            (
                "detector",
                IsolationForest(
                    n_estimators=100,
                    contamination=contamination,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def fit_detector(
    logs: pd.DataFrame, contamination: float = 0.05
) -> tuple[Pipeline, pd.DataFrame]:
    """Fit the detector and attach anomaly results to the original log rows."""
    if logs.empty:
        raise ValueError("Cannot fit an HTTP anomaly detector with an empty log")

    features = build_feature_frame(logs)
    pipeline = build_pipeline(contamination)
    pipeline.fit(features)
    return pipeline, predict_anomalies(pipeline, logs)


def predict_anomalies(
    pipeline: Pipeline, logs: pd.DataFrame
) -> pd.DataFrame:
    """Score log rows; higher risk_score values indicate more unusual requests."""
    if logs.empty:
        result = logs.copy()
        result["is_anomaly"] = pd.Series(dtype=bool)
        result["risk_score"] = pd.Series(dtype=float)
        return result

    features = build_feature_frame(logs)
    predictions = pipeline.predict(features)
    decision_scores = pipeline.decision_function(features)

    lowest = float(decision_scores.min())
    highest = float(decision_scores.max())
    if lowest == highest:
        risk_scores = pd.Series(0.0, index=logs.index)
    else:
        risk_scores = pd.Series(
            (highest - decision_scores) / (highest - lowest),
            index=logs.index,
        )

    result = logs.copy()
    result["is_anomaly"] = predictions == -1
    result["risk_score"] = risk_scores
    return result


def save_model(pipeline: Pipeline, model_path: Path) -> None:
    """Persist a fitted pipeline for later inference."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)


def load_model(model_path: Path) -> Pipeline:
    """Load a fitted pipeline."""
    model: Pipeline = joblib.load(model_path)
    return model
