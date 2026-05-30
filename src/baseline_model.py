"""
Delhivery Graph-Based Network Intelligence — Baseline XGBoost Model
===================================================================
Trains an XGBoost regressor to predict actual_time from trip-level features.
This serves as the non-graph baseline for comparison.
"""

import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error,
)
from pathlib import Path
from typing import Tuple, Dict, Optional
import joblib
import sys
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))
import config


# ==============================================================
# Feature columns for baseline model
# ==============================================================
BASELINE_FEATURES = [
    "osrm_time",
    "osrm_distance",
    "actual_distance_to_destination",
    "route_type_encoded",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "is_night",
    "month",
    "source_center_freq_log",
    "destination_center_freq_log",
    "corridor_freq_log",
    "segment_osrm_time",
    "segment_osrm_distance",
    "cutoff_factor",
    "start_scan_to_end_scan",
]

TARGET = "actual_time"


def prepare_features(
    df: pd.DataFrame,
    feature_cols: list = None,
    target_col: str = TARGET,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare feature matrix X and target y from processed data.
    Handles missing values and ensures numeric types.
    """
    feature_cols = feature_cols or BASELINE_FEATURES
    available_features = [c for c in feature_cols if c in df.columns]

    X = df[available_features].copy()
    y = df[target_col].copy()

    # Fill NaN with median for numeric columns
    for col in X.columns:
        if X[col].dtype in ["float64", "float32", "int64", "int32"]:
            X[col] = X[col].fillna(X[col].median())
        else:
            X[col] = X[col].fillna(0)

    # Ensure all columns are numeric
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

    return X, y


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute all evaluation metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    # MAPE (handle division by zero)
    mask = y_true > 0
    mape = mean_absolute_percentage_error(y_true[mask], y_pred[mask]) * 100

    # Business metric: % within 15% of actual
    relative_error = np.abs(y_pred - y_true) / np.clip(y_true, 1e-6, None)
    pct_within_15 = (relative_error < config.WITHIN_THRESHOLD).mean() * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R²": r2,
        "MAPE (%)": mape,
        f"% Within {config.WITHIN_THRESHOLD*100:.0f}%": pct_within_15,
    }


def compute_osrm_baseline_metrics(y_true: np.ndarray, osrm_pred: np.ndarray) -> Dict[str, float]:
    """Compute metrics for the raw OSRM baseline (no ML)."""
    return compute_metrics(y_true, osrm_pred)


def train_baseline_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list = None,
    save_model: bool = True,
) -> Tuple[XGBRegressor, Dict[str, float], Dict[str, float], np.ndarray]:
    """
    Train XGBoost baseline model and evaluate.
    Returns: (model, train_metrics, test_metrics, test_predictions)
    """
    print("\n" + "=" * 60)
    print("  BASELINE XGBoost MODEL")
    print("=" * 60)

    feature_cols = feature_cols or BASELINE_FEATURES

    X_train, y_train = prepare_features(train_df, feature_cols)
    X_test, y_test = prepare_features(test_df, feature_cols)

    print(f"[Baseline] Train: {len(X_train):,} samples, {len(X_train.columns)} features")
    print(f"[Baseline] Test:  {len(X_test):,} samples")
    print(f"[Baseline] Features: {list(X_train.columns)}")

    # --- OSRM raw baseline ---
    osrm_metrics = compute_osrm_baseline_metrics(
        y_test.values, test_df["osrm_time"].values
    )
    print(f"\n[Baseline] OSRM Raw Baseline:")
    for k, v in osrm_metrics.items():
        print(f"  {k}: {v:.4f}")

    # --- Train XGBoost ---
    params = config.XGBOOST_PARAMS.copy()
    early_stopping = params.pop("early_stopping_rounds", 30)

    model = XGBRegressor(**params)

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50,
    )

    # --- Evaluate ---
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    train_metrics = compute_metrics(y_train.values, y_pred_train)
    test_metrics = compute_metrics(y_test.values, y_pred_test)

    print(f"\n[Baseline] XGBoost Train Metrics:")
    for k, v in train_metrics.items():
        print(f"  {k}: {v:.4f}")

    print(f"\n[Baseline] XGBoost Test Metrics:")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    # --- Feature importance ---
    importance = pd.DataFrame({
        "feature": X_train.columns,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    print(f"\n[Baseline] Top 10 Feature Importances:")
    for _, row in importance.head(10).iterrows():
        print(f"  {row['feature']}: {row['importance']:.4f}")

    # --- Save ---
    if save_model:
        model_path = config.MODELS_DIR / "xgboost_baseline.joblib"
        joblib.dump(model, model_path)
        importance.to_csv(config.OUTPUT_DIR / "baseline_feature_importance.csv", index=False)
        print(f"\n[Baseline] Model saved to {model_path}")

    return model, train_metrics, test_metrics, y_pred_test


def train_xgboost_with_embeddings(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    node_embeddings: Dict[str, np.ndarray],
    embedding_dim: int = 64,
    save_model: bool = True,
) -> Tuple[XGBRegressor, Dict[str, float], np.ndarray]:
    """
    Train XGBoost with Node2Vec embeddings appended to features.
    This is the 'XGBoost + Node2Vec' variant.
    """
    print("\n" + "=" * 60)
    print("  XGBoost + Node2Vec MODEL")
    print("=" * 60)

    # Prepare base features
    X_train, y_train = prepare_features(train_df)
    X_test, y_test = prepare_features(test_df)

    # Append Node2Vec embeddings for source and destination
    def _add_embeddings(X, df, embeddings, dim):
        src_emb = np.zeros((len(df), dim))
        dst_emb = np.zeros((len(df), dim))

        for i, (_, row) in enumerate(df.iterrows()):
            src = row["source_center"]
            dst = row["destination_center"]
            if src in embeddings:
                src_emb[i] = embeddings[src]
            if dst in embeddings:
                dst_emb[i] = embeddings[dst]

        src_cols = [f"src_emb_{j}" for j in range(dim)]
        dst_cols = [f"dst_emb_{j}" for j in range(dim)]

        src_df = pd.DataFrame(src_emb, columns=src_cols, index=X.index)
        dst_df = pd.DataFrame(dst_emb, columns=dst_cols, index=X.index)

        return pd.concat([X, src_df, dst_df], axis=1)

    X_train = _add_embeddings(X_train, train_df, node_embeddings, embedding_dim)
    X_test = _add_embeddings(X_test, test_df, node_embeddings, embedding_dim)

    print(f"[XGB+N2V] Features: {X_train.shape[1]} (base + {embedding_dim*2} embeddings)")

    # Train
    params = config.XGBOOST_PARAMS.copy()
    params.pop("early_stopping_rounds", None)

    model = XGBRegressor(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50,
    )

    y_pred_test = model.predict(X_test)
    test_metrics = compute_metrics(y_test.values, y_pred_test)

    print(f"\n[XGB+N2V] Test Metrics:")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    if save_model:
        model_path = config.MODELS_DIR / "xgboost_node2vec.joblib"
        joblib.dump(model, model_path)
        print(f"[XGB+N2V] Model saved to {model_path}")

    return model, test_metrics, y_pred_test


if __name__ == "__main__":
    from data_pipeline import run_pipeline, get_train_test_split

    df = run_pipeline()
    train_df, test_df = get_train_test_split(df)
    model, train_m, test_m, preds = train_baseline_model(train_df, test_df)
