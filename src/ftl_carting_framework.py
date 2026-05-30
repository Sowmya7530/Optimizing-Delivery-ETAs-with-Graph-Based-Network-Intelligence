"""
Delhivery Graph-Based Network Intelligence — FTL vs Carting Framework
=====================================================================
ML-backed decision framework for route-type selection (FTL vs Carting).
Quantifies time-cost trade-offs across corridor profiles, accounting
for distance, time of day, and source facility's graph position.
"""

import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path
from typing import Dict, Tuple, Optional
import joblib
import sys
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))
import config


# ==============================================================
# 1. Data Preparation
# ==============================================================

def prepare_ftl_carting_data(
    df: pd.DataFrame,
    bottleneck_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Prepare data for FTL vs Carting analysis.
    Enriches trip data with graph position features.
    """
    print("[FTL/Carting] Preparing data...")

    # Filter to corridors that have BOTH route types
    corridor_routes = df.groupby("corridor")["route_type"].nunique()
    mixed_corridors = corridor_routes[corridor_routes > 1].index
    print(f"[FTL/Carting] Corridors with both route types: {len(mixed_corridors)}")

    # Build analysis DataFrame
    analysis_df = df.copy()

    # Map bottleneck metrics to source centers
    bottleneck_lookup = bottleneck_df.set_index("center_id")
    graph_features = [
        "betweenness", "pagerank", "clustering_coeff",
        "in_degree", "out_degree", "weighted_degree",
    ]

    for feat in graph_features:
        if feat in bottleneck_lookup.columns:
            analysis_df[f"src_{feat}"] = analysis_df["source_center"].map(
                bottleneck_lookup[feat]
            ).fillna(0)
            analysis_df[f"dst_{feat}"] = analysis_df["destination_center"].map(
                bottleneck_lookup[feat]
            ).fillna(0)

    # Distance bucket
    analysis_df["distance_bucket"] = pd.cut(
        analysis_df["actual_distance_to_destination"],
        bins=config.DISTANCE_BUCKETS,
        labels=config.DISTANCE_BUCKET_LABELS,
        right=False,
    )

    # Target: which route type has lower delay on this corridor?
    # We use a binary label: 1 = FTL was the better choice (lower delay), 0 = Carting
    analysis_df["optimal_route"] = (analysis_df["route_type"] == "FTL").astype(int)

    return analysis_df


# ==============================================================
# 2. Time-Cost Trade-off Analysis
# ==============================================================

def analyze_time_cost_tradeoffs(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each corridor profile (distance × time-of-day), compare
    FTL vs Carting on delay, cost, and efficiency.
    """
    print("\n[FTL/Carting] Analyzing time-cost trade-offs...")

    # Group by distance bucket, time bucket, route type
    tradeoff = df.groupby(["distance_bucket", "time_bucket", "route_type"]).agg(
        mean_delay_ratio=("delay_ratio", "mean"),
        median_delay_ratio=("delay_ratio", "median"),
        mean_actual_time=("actual_time", "mean"),
        mean_osrm_time=("osrm_time", "mean"),
        mean_distance=("actual_distance_to_destination", "mean"),
        trip_count=("trip_uuid", "count"),
        sla_breach_rate=("is_sla_breach", "mean"),
    ).reset_index()

    # Cost proxy
    tradeoff["cost_proxy"] = tradeoff.apply(
        lambda r: r["mean_distance"] * config.COST_PER_KM.get(r["route_type"], 1.0),
        axis=1,
    )

    # Time savings (FTL vs Carting)
    ftl = tradeoff[tradeoff["route_type"] == "FTL"].copy()
    carting = tradeoff[tradeoff["route_type"] == "Carting"].copy()

    comparison = pd.merge(
        ftl, carting,
        on=["distance_bucket", "time_bucket"],
        suffixes=("_ftl", "_carting"),
        how="outer",
    )

    # Time difference (positive = FTL is faster)
    comparison["time_savings_ftl"] = (
        comparison["mean_actual_time_carting"] - comparison["mean_actual_time_ftl"]
    )

    # Cost difference (positive = Carting is cheaper)
    comparison["cost_savings_carting"] = (
        comparison["cost_proxy_ftl"] - comparison["cost_proxy_carting"]
    )

    # Recommendation
    comparison["recommended_route"] = np.where(
        comparison["time_savings_ftl"] > 0, "FTL", "Carting"
    )

    print(f"[FTL/Carting] Generated {len(comparison)} corridor profile comparisons")
    return comparison, tradeoff


# ==============================================================
# 3. ML Classification Model
# ==============================================================

def train_route_classifier(
    df: pd.DataFrame,
    bottleneck_df: pd.DataFrame,
) -> Tuple[XGBClassifier, Dict[str, float], pd.DataFrame]:
    """
    Train a classifier to predict optimal route type (FTL vs Carting)
    based on corridor features + graph position metrics.
    """
    print("\n[FTL/Carting] Training route classifier...")

    feature_cols = [
        "osrm_time", "osrm_distance", "actual_distance_to_destination",
        "hour_of_day", "day_of_week", "is_weekend", "is_night",
        "source_center_freq_log", "destination_center_freq_log",
        "src_betweenness", "src_pagerank", "src_clustering_coeff",
        "src_in_degree", "src_out_degree", "src_weighted_degree",
        "dst_betweenness", "dst_pagerank", "dst_clustering_coeff",
        "dst_in_degree", "dst_out_degree", "dst_weighted_degree",
    ]

    available_features = [c for c in feature_cols if c in df.columns]

    # Target: which route type actually performed better?
    # For corridors with mixed types, find which type has lower delay
    corridor_perf = df.groupby(["corridor", "route_type"]).agg(
        median_delay=("delay_ratio", "median"),
    ).reset_index()

    corridor_best = corridor_perf.loc[
        corridor_perf.groupby("corridor")["median_delay"].idxmin()
    ][["corridor", "route_type"]].rename(columns={"route_type": "best_route"})

    df = df.merge(corridor_best, on="corridor", how="left")
    df["target"] = (df["best_route"] == "FTL").fillna(0).astype(int)

    # Prepare features
    X = df[available_features].fillna(0).apply(pd.to_numeric, errors="coerce").fillna(0)
    y = df["target"]

    # Train/test split (stratified)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=config.RANDOM_SEED, stratify=y
    )

    # Train classifier
    clf = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
        eval_metric="logloss",
    )

    clf.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50,
    )

    # Evaluate
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    try:
        auc = roc_auc_score(y_test, y_prob)
    except:
        auc = 0.0

    metrics = {
        "accuracy": accuracy,
        "f1_score": f1,
        "auc_roc": auc,
    }

    print(f"\n[FTL/Carting] Classifier Metrics:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  F1 Score: {f1:.4f}")
    print(f"  AUC-ROC:  {auc:.4f}")

    print(f"\n{classification_report(y_test, y_pred, target_names=['Carting', 'FTL'])}")

    # Feature importance
    importance = pd.DataFrame({
        "feature": available_features,
        "importance": clf.feature_importances_,
    }).sort_values("importance", ascending=False)

    print("[FTL/Carting] Top 10 Features for Route Decision:")
    for _, row in importance.head(10).iterrows():
        print(f"  {row['feature']}: {row['importance']:.4f}")

    # Save
    joblib.dump(clf, config.MODELS_DIR / "route_classifier.joblib")
    importance.to_csv(config.OUTPUT_DIR / "route_classifier_importance.csv", index=False)

    return clf, metrics, importance


# ==============================================================
# 4. Decision Matrix
# ==============================================================

def generate_decision_matrix(
    comparison: pd.DataFrame,
    tradeoff: pd.DataFrame,
) -> pd.DataFrame:
    """
    Generate a lookup table: for each (distance_bucket × time_bucket),
    recommend FTL or Carting with confidence.
    """
    print("\n[FTL/Carting] Generating decision matrix...")

    matrix = comparison.copy()
    matrix = matrix.dropna(subset=["distance_bucket", "time_bucket"])

    # Confidence based on sample size and performance gap
    matrix["confidence"] = "Medium"
    min_trips = matrix[["trip_count_ftl", "trip_count_carting"]].min(axis=1)
    gap = matrix["time_savings_ftl"].abs()

    matrix.loc[(min_trips > 50) & (gap > 10), "confidence"] = "High"
    matrix.loc[(min_trips < 10) | (gap < 2), "confidence"] = "Low"

    decision_cols = [
        "distance_bucket", "time_bucket", "recommended_route",
        "time_savings_ftl", "cost_savings_carting",
        "sla_breach_rate_ftl", "sla_breach_rate_carting",
        "trip_count_ftl", "trip_count_carting",
        "confidence",
    ]

    available = [c for c in decision_cols if c in matrix.columns]
    decision_matrix = matrix[available].copy()

    decision_matrix.to_csv(config.OUTPUT_DIR / "ftl_carting_decision_matrix.csv", index=False)
    print(f"[FTL/Carting] Decision matrix saved ({len(decision_matrix)} entries)")

    return decision_matrix


# ==============================================================
# 5. Visualizations
# ==============================================================

def plot_ftl_carting_analysis(
    tradeoff: pd.DataFrame,
    comparison: pd.DataFrame,
    clf_importance: pd.DataFrame,
    save_dir: Path = None,
) -> None:
    """Generate FTL vs Carting visualizations."""
    save_dir = save_dir or config.FIGURES_DIR

    # --- 1. Delay ratio by distance bucket and route type ---
    fig1 = px.box(
        tradeoff,
        x="distance_bucket",
        y="median_delay_ratio",
        color="route_type",
        title="Delay Ratio by Distance & Route Type",
        labels={
            "distance_bucket": "Distance Bucket (km)",
            "median_delay_ratio": "Median Delay Ratio",
            "route_type": "Route Type",
        },
        color_discrete_map={"FTL": "#00CC96", "Carting": "#EF553B"},
    )
    fig1.update_layout(
        plot_bgcolor="rgba(17,17,17,1)",
        paper_bgcolor="rgba(17,17,17,1)",
        font=dict(color="white"),
        height=500, width=900,
    )
    fig1.write_html(str(save_dir / "ftl_vs_carting_delay.html"))

    # --- 2. Time savings heatmap ---
    if "time_savings_ftl" in comparison.columns:
        pivot = comparison.pivot_table(
            index="distance_bucket",
            columns="time_bucket",
            values="time_savings_ftl",
            aggfunc="mean",
        )

        if not pivot.empty:
            fig2 = go.Figure(data=go.Heatmap(
                z=pivot.values,
                x=pivot.columns.tolist(),
                y=pivot.index.tolist(),
                colorscale="RdYlGn",
                colorbar=dict(title="Time Saved<br>(min, FTL)"),
                hovertemplate="Distance: %{y}<br>Time: %{x}<br>FTL Savings: %{z:.1f} min<extra></extra>",
            ))
            fig2.update_layout(
                title="FTL Time Savings vs Carting (positive = FTL faster)",
                xaxis_title="Time of Day",
                yaxis_title="Distance Bucket (km)",
                plot_bgcolor="rgba(17,17,17,1)",
                paper_bgcolor="rgba(17,17,17,1)",
                font=dict(color="white"),
                height=500, width=800,
            )
            fig2.write_html(str(save_dir / "ftl_time_savings_heatmap.html"))

    # --- 3. Classifier feature importance ---
    if clf_importance is not None and len(clf_importance) > 0:
        top15 = clf_importance.head(15)
        fig3 = go.Figure(go.Bar(
            y=top15["feature"],
            x=top15["importance"],
            orientation="h",
            marker_color="#AB63FA",
        ))
        fig3.update_layout(
            title="Route Type Classifier — Top 15 Feature Importances",
            xaxis_title="Importance",
            yaxis=dict(autorange="reversed"),
            plot_bgcolor="rgba(17,17,17,1)",
            paper_bgcolor="rgba(17,17,17,1)",
            font=dict(color="white"),
            height=500, width=800,
            margin=dict(l=220),
        )
        fig3.write_html(str(save_dir / "route_classifier_importance.html"))

    # --- 4. SLA breach rate comparison ---
    breach_by_route = tradeoff.groupby("route_type").agg(
        mean_breach=("sla_breach_rate", "mean"),
    ).reset_index()

    fig4 = go.Figure(go.Bar(
        x=breach_by_route["route_type"],
        y=breach_by_route["mean_breach"] * 100,
        marker_color=["#00CC96", "#EF553B"],
        text=[f"{v*100:.1f}%" for v in breach_by_route["mean_breach"]],
        textposition="outside",
    ))
    fig4.update_layout(
        title="Average SLA Breach Rate by Route Type",
        yaxis_title="SLA Breach Rate (%)",
        plot_bgcolor="rgba(17,17,17,1)",
        paper_bgcolor="rgba(17,17,17,1)",
        font=dict(color="white"),
        height=400, width=500,
    )
    fig4.write_html(str(save_dir / "sla_breach_by_route.html"))

    print(f"[FTL/Carting] Saved all visualizations to {save_dir}")


# ==============================================================
# 6. Full Framework Runner
# ==============================================================

def run_ftl_carting_framework(
    df: pd.DataFrame,
    bottleneck_df: pd.DataFrame,
) -> Dict:
    """Run the complete FTL vs Carting analysis framework."""
    print("\n\n" + "=" * 60)
    print("  FTL vs CARTING DECISION FRAMEWORK")
    print("=" * 60)

    # Prepare data
    analysis_df = prepare_ftl_carting_data(df, bottleneck_df)

    # Time-cost tradeoffs
    comparison, tradeoff = analyze_time_cost_tradeoffs(analysis_df)

    # Train classifier
    clf, clf_metrics, clf_importance = train_route_classifier(analysis_df, bottleneck_df)

    # Decision matrix
    decision_matrix = generate_decision_matrix(comparison, tradeoff)

    # Visualizations
    plot_ftl_carting_analysis(tradeoff, comparison, clf_importance)

    return {
        "comparison": comparison,
        "tradeoff": tradeoff,
        "classifier": clf,
        "clf_metrics": clf_metrics,
        "clf_importance": clf_importance,
        "decision_matrix": decision_matrix,
    }


if __name__ == "__main__":
    from data_pipeline import run_pipeline
    from graph_builder import build_full_graph
    from bottleneck_audit import run_audit

    df = run_pipeline()
    G, node_df, edge_df = build_full_graph(df)
    _, bottleneck_df, _ = run_audit(G, node_df, edge_df)
    results = run_ftl_carting_framework(df, bottleneck_df)
