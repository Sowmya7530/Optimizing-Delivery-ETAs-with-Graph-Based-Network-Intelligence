"""
Delhivery Graph-Based Network Intelligence — Model Benchmarking
===============================================================
Orchestrates training of all models and produces comparison tables
and visualizations for the baseline vs graph-enhanced approaches.

Models compared:
  1. OSRM Raw (no ML)
  2. XGBoost Baseline (trip features only)
  3. XGBoost + Node2Vec (trip features + graph embeddings)
  4. GraphSAGE (full graph neural network)
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from typing import Dict, Tuple
import sys
import time
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

from src.data_pipeline import run_pipeline, get_train_test_split
from src.graph_builder import build_full_graph, graph_to_pyg_data
from src.bottleneck_audit import run_audit
from src.baseline_model import (
    compute_metrics,
    compute_osrm_baseline_metrics,
    train_baseline_model,
    train_xgboost_with_embeddings,
)
from src.graph_embeddings import train_node2vec_embeddings, save_embeddings
from src.graphsage_model import (
    prepare_graphsage_data,
    train_graphsage_model,
)


def run_full_benchmark() -> Dict:
    """
    Execute the full benchmarking pipeline:
    1. Data pipeline
    2. Graph construction
    3. Bottleneck audit
    4. OSRM baseline
    5. XGBoost baseline
    6. Node2Vec embeddings
    7. XGBoost + Node2Vec
    8. GraphSAGE
    9. Comparison report
    """
    results = {}
    all_metrics = {}

    print("╔" + "═" * 58 + "╗")
    print("║   DELHIVERY GRAPH-BASED NETWORK INTELLIGENCE BENCHMARK   ║")
    print("╚" + "═" * 58 + "╝")
    total_start = time.time()

    # ============================================================
    # Step 1: Data Pipeline
    # ============================================================
    print("\n\n" + "▓" * 60)
    print("  STEP 1/8: DATA PIPELINE")
    print("▓" * 60)

    df = run_pipeline()
    train_df, test_df = get_train_test_split(df)
    results["df"] = df
    results["train_df"] = train_df
    results["test_df"] = test_df

    # ============================================================
    # Step 2: Graph Construction
    # ============================================================
    print("\n\n" + "▓" * 60)
    print("  STEP 2/8: GRAPH CONSTRUCTION")
    print("▓" * 60)

    G, node_df, edge_df = build_full_graph(df)
    results["G"] = G
    results["node_df"] = node_df
    results["edge_df"] = edge_df

    # ============================================================
    # Step 3: Bottleneck Audit
    # ============================================================
    print("\n\n" + "▓" * 60)
    print("  STEP 3/8: BOTTLENECK & CORRIDOR AUDIT")
    print("▓" * 60)

    centrality_df, bottleneck_df, chronic_corridors = run_audit(G, node_df, edge_df)
    results["centrality_df"] = centrality_df
    results["bottleneck_df"] = bottleneck_df
    results["chronic_corridors"] = chronic_corridors

    # ============================================================
    # Step 4: OSRM Baseline
    # ============================================================
    print("\n\n" + "▓" * 60)
    print("  STEP 4/8: OSRM BASELINE (NO ML)")
    print("▓" * 60)

    osrm_metrics = compute_osrm_baseline_metrics(
        test_df["actual_time"].values,
        test_df["osrm_time"].values,
    )
    all_metrics["OSRM Raw"] = osrm_metrics
    print("\n[Benchmark] OSRM Raw Metrics:")
    for k, v in osrm_metrics.items():
        print(f"  {k}: {v:.4f}")

    # ============================================================
    # Step 5: XGBoost Baseline
    # ============================================================
    print("\n\n" + "▓" * 60)
    print("  STEP 5/8: XGBoost BASELINE")
    print("▓" * 60)

    xgb_model, xgb_train_m, xgb_test_m, xgb_preds = train_baseline_model(
        train_df, test_df
    )
    all_metrics["XGBoost Baseline"] = xgb_test_m
    results["xgb_model"] = xgb_model
    results["xgb_preds"] = xgb_preds

    # ============================================================
    # Step 6: Node2Vec Embeddings
    # ============================================================
    print("\n\n" + "▓" * 60)
    print("  STEP 6/8: NODE2VEC EMBEDDINGS")
    print("▓" * 60)

    node_embeddings = train_node2vec_embeddings(G)
    save_embeddings(node_embeddings)
    results["node_embeddings"] = node_embeddings

    # ============================================================
    # Step 7: XGBoost + Node2Vec
    # ============================================================
    print("\n\n" + "▓" * 60)
    print("  STEP 7/8: XGBoost + Node2Vec")
    print("▓" * 60)

    xgb_n2v_model, xgb_n2v_metrics, xgb_n2v_preds = train_xgboost_with_embeddings(
        train_df, test_df, node_embeddings,
        embedding_dim=config.NODE2VEC_PARAMS["embedding_dim"],
    )
    all_metrics["XGBoost + Node2Vec"] = xgb_n2v_metrics
    results["xgb_n2v_model"] = xgb_n2v_model
    results["xgb_n2v_preds"] = xgb_n2v_preds

    # ============================================================
    # Step 8: GraphSAGE
    # ============================================================
    print("\n\n" + "▓" * 60)
    print("  STEP 8/8: GraphSAGE MODEL")
    print("▓" * 60)

    pyg_data = graph_to_pyg_data(G, node_df)

    train_sage_data = prepare_graphsage_data(
        train_df,
        pyg_data["node_to_idx"],
        pyg_data["node_features"],
        pyg_data["edge_index"],
        node_embeddings,
        config.NODE2VEC_PARAMS["embedding_dim"],
    )

    test_sage_data = prepare_graphsage_data(
        test_df,
        pyg_data["node_to_idx"],
        pyg_data["node_features"],
        pyg_data["edge_index"],
        node_embeddings,
        config.NODE2VEC_PARAMS["embedding_dim"],
    )

    sage_model, sage_metrics, sage_preds = train_graphsage_model(
        train_sage_data, test_sage_data
    )
    all_metrics["GraphSAGE"] = sage_metrics
    results["sage_model"] = sage_model
    results["sage_preds"] = sage_preds

    # ============================================================
    # Comparison Report
    # ============================================================
    total_elapsed = time.time() - total_start

    print("\n\n" + "═" * 70)
    print("  BENCHMARK RESULTS — MODEL COMPARISON")
    print("═" * 70)

    comparison_df = pd.DataFrame(all_metrics).T
    comparison_df.index.name = "Model"
    print("\n" + comparison_df.to_string())

    # Save comparison
    comparison_df.to_csv(config.OUTPUT_DIR / "model_comparison.csv")

    # Compute graph advantage
    print("\n\n" + "-" * 50)
    print("  GRAPH ADVANTAGE ANALYSIS")
    print("-" * 50)

    baseline_mae = all_metrics["XGBoost Baseline"]["MAE"]
    for model_name in ["XGBoost + Node2Vec", "GraphSAGE"]:
        if model_name in all_metrics:
            m_mae = all_metrics[model_name]["MAE"]
            improvement = ((baseline_mae - m_mae) / baseline_mae) * 100
            print(f"  {model_name}: MAE improvement = {improvement:+.2f}% vs XGBoost Baseline")

            b_within = all_metrics["XGBoost Baseline"][f"% Within {config.WITHIN_THRESHOLD*100:.0f}%"]
            m_within = all_metrics[model_name][f"% Within {config.WITHIN_THRESHOLD*100:.0f}%"]
            print(f"  {model_name}: Within-15% improvement = {m_within - b_within:+.2f}pp")

    print(f"\n  Total benchmark time: {total_elapsed:.1f}s")

    # Generate comparison visualization
    _plot_model_comparison(all_metrics)

    results["all_metrics"] = all_metrics
    results["comparison_df"] = comparison_df

    # Save all results
    import pickle
    with open(config.OUTPUT_DIR / "benchmark_results.pkl", "wb") as f:
        # Save only serializable items
        save_items = {
            "all_metrics": all_metrics,
            "comparison_df": comparison_df,
            "bottleneck_df": bottleneck_df,
            "chronic_corridors": chronic_corridors,
            "edge_df": edge_df,
            "node_df": node_df,
        }
        pickle.dump(save_items, f)

    print(f"\n[Benchmark] All results saved to {config.OUTPUT_DIR}")

    return results


def _plot_model_comparison(all_metrics: Dict[str, Dict]) -> None:
    """Generate comparison visualization."""
    models = list(all_metrics.keys())
    colors = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA"]

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=("MAE (lower is better)", "RMSE (lower is better)", "% Within 15% (higher is better)"),
        horizontal_spacing=0.08,
    )

    metric_key_within = f"% Within {config.WITHIN_THRESHOLD*100:.0f}%"

    for i, metric in enumerate(["MAE", "RMSE", metric_key_within]):
        values = [all_metrics[m].get(metric, 0) for m in models]
        fig.add_trace(
            go.Bar(
                x=models,
                y=values,
                marker_color=colors[:len(models)],
                text=[f"{v:.2f}" for v in values],
                textposition="outside",
                showlegend=False,
            ),
            row=1, col=i + 1,
        )

    fig.update_layout(
        title=dict(text="Model Performance Comparison", font=dict(size=20)),
        plot_bgcolor="rgba(17,17,17,1)",
        paper_bgcolor="rgba(17,17,17,1)",
        font=dict(color="white"),
        height=500,
        width=1400,
        margin=dict(t=80),
    )

    fig.write_html(str(config.FIGURES_DIR / "model_comparison.html"))
    print(f"[Benchmark] Saved comparison chart to {config.FIGURES_DIR / 'model_comparison.html'}")


if __name__ == "__main__":
    results = run_full_benchmark()
