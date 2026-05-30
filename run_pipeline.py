"""
Delhivery Graph-Based Network Intelligence — Main Runner
=========================================================
Orchestrates the complete pipeline:
  1. Data Pipeline
  2. Graph Construction
  3. Bottleneck Audit
  4. Model Training & Benchmarking (OSRM → XGBoost → Node2Vec → GraphSAGE)
  5. FTL vs Carting Framework
  6. Strategy Memo Generation

Run with: python run_pipeline.py
"""

import sys
import time
import pickle
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.data_pipeline import run_pipeline, get_train_test_split
from src.graph_builder import build_full_graph, graph_to_pyg_data
from src.bottleneck_audit import run_audit
from src.baseline_model import (
    compute_osrm_baseline_metrics,
    train_baseline_model,
    train_xgboost_with_embeddings,
)
from src.graph_embeddings import train_node2vec_embeddings, save_embeddings
from src.graphsage_model import prepare_graphsage_data, train_graphsage_model
from src.ftl_carting_framework import run_ftl_carting_framework
from src.strategy_memo import generate_strategy_memo


def main():
    """Run the complete Delhivery Network Intelligence pipeline."""

    print("╔" + "═" * 62 + "╗")
    print("║  DELHIVERY GRAPH-BASED NETWORK INTELLIGENCE — FULL PIPELINE  ║")
    print("╚" + "═" * 62 + "╝")
    total_start = time.time()

    all_metrics = {}

    # ============================================================
    # PHASE 1: Data Pipeline
    # ============================================================
    print("\n\n" + "█" * 60)
    print("  PHASE 1: DATA PIPELINE & FEATURE ENGINEERING")
    print("█" * 60)

    df = run_pipeline()
    train_df, test_df = get_train_test_split(df)

    # Save processed data
    df.to_parquet(config.OUTPUT_DIR / "processed_data.parquet", index=False)

    # ============================================================
    # PHASE 2: Graph Construction
    # ============================================================
    print("\n\n" + "█" * 60)
    print("  PHASE 2: GRAPH CONSTRUCTION")
    print("█" * 60)

    G, node_df, edge_df = build_full_graph(df)

    # Save graph
    with open(config.OUTPUT_DIR / "graph.pkl", "wb") as f:
        pickle.dump(G, f)
    node_df.to_parquet(config.OUTPUT_DIR / "node_attributes.parquet", index=False)
    edge_df.to_parquet(config.OUTPUT_DIR / "edge_attributes.parquet", index=False)

    # ============================================================
    # PHASE 3: Bottleneck & Corridor Audit
    # ============================================================
    print("\n\n" + "█" * 60)
    print("  PHASE 3: BOTTLENECK & CORRIDOR AUDIT")
    print("█" * 60)

    centrality_df, bottleneck_df, chronic_corridors = run_audit(G, node_df, edge_df)

    # Save audit results
    bottleneck_df.to_parquet(config.OUTPUT_DIR / "bottleneck_hubs.parquet", index=False)
    chronic_corridors.to_parquet(config.OUTPUT_DIR / "chronic_corridors.parquet", index=False)

    # ============================================================
    # PHASE 4: OSRM Baseline
    # ============================================================
    print("\n\n" + "█" * 60)
    print("  PHASE 4: OSRM BASELINE")
    print("█" * 60)

    osrm_metrics = compute_osrm_baseline_metrics(
        test_df["actual_time"].values,
        test_df["osrm_time"].values,
    )
    all_metrics["OSRM Raw"] = osrm_metrics
    print("[Runner] OSRM Raw Metrics:")
    for k, v in osrm_metrics.items():
        print(f"  {k}: {v:.4f}")

    # ============================================================
    # PHASE 5: XGBoost Baseline
    # ============================================================
    print("\n\n" + "█" * 60)
    print("  PHASE 5: XGBoost BASELINE")
    print("█" * 60)

    xgb_model, xgb_train_m, xgb_test_m, xgb_preds = train_baseline_model(
        train_df, test_df
    )
    all_metrics["XGBoost Baseline"] = xgb_test_m

    # ============================================================
    # PHASE 6: Node2Vec Embeddings
    # ============================================================
    print("\n\n" + "█" * 60)
    print("  PHASE 6: NODE2VEC EMBEDDINGS")
    print("█" * 60)

    node_embeddings = train_node2vec_embeddings(G)
    save_embeddings(node_embeddings)

    # ============================================================
    # PHASE 7: XGBoost + Node2Vec
    # ============================================================
    print("\n\n" + "█" * 60)
    print("  PHASE 7: XGBoost + Node2Vec")
    print("█" * 60)

    xgb_n2v_model, xgb_n2v_metrics, xgb_n2v_preds = train_xgboost_with_embeddings(
        train_df, test_df, node_embeddings,
        embedding_dim=config.NODE2VEC_PARAMS["embedding_dim"],
    )
    all_metrics["XGBoost + Node2Vec"] = xgb_n2v_metrics

    # ============================================================
    # PHASE 8: GraphSAGE Model
    # ============================================================
    print("\n\n" + "█" * 60)
    print("  PHASE 8: GraphSAGE ETA MODEL")
    print("█" * 60)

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

    # ============================================================
    # PHASE 9: FTL vs Carting Framework
    # ============================================================
    print("\n\n" + "█" * 60)
    print("  PHASE 9: FTL vs CARTING FRAMEWORK")
    print("█" * 60)

    ftl_results = run_ftl_carting_framework(df, bottleneck_df)

    # ============================================================
    # PHASE 10: Model Comparison Report
    # ============================================================
    print("\n\n" + "█" * 60)
    print("  PHASE 10: MODEL COMPARISON")
    print("█" * 60)

    import pandas as pd
    comparison_df = pd.DataFrame(all_metrics).T
    comparison_df.index.name = "Model"
    comparison_df.to_csv(config.OUTPUT_DIR / "model_comparison.csv")

    print("\n" + "═" * 70)
    print("  FINAL MODEL COMPARISON")
    print("═" * 70)
    print("\n" + comparison_df.to_string())

    # Graph advantage
    baseline_mae = all_metrics["XGBoost Baseline"]["MAE"]
    within_key = f"% Within {config.WITHIN_THRESHOLD*100:.0f}%"

    print("\n" + "-" * 50)
    print("  GRAPH ADVANTAGE")
    print("-" * 50)
    for model_name in ["XGBoost + Node2Vec", "GraphSAGE"]:
        if model_name in all_metrics:
            m_mae = all_metrics[model_name]["MAE"]
            improvement = ((baseline_mae - m_mae) / baseline_mae) * 100
            print(f"  {model_name}: MAE improvement = {improvement:+.2f}% vs XGBoost Baseline")

    # ============================================================
    # PHASE 11: Strategy Memo
    # ============================================================
    print("\n\n" + "█" * 60)
    print("  PHASE 11: STRATEGY MEMO GENERATION")
    print("█" * 60)

    memo = generate_strategy_memo(
        bottleneck_df, chronic_corridors, edge_df,
        all_metrics, ftl_results, df,
    )

    # ============================================================
    # Save all benchmark results for dashboard
    # ============================================================
    save_items = {
        "all_metrics": all_metrics,
        "comparison_df": comparison_df,
        "bottleneck_df": bottleneck_df,
        "chronic_corridors": chronic_corridors,
        "edge_df": edge_df,
        "node_df": node_df,
    }
    with open(config.OUTPUT_DIR / "benchmark_results.pkl", "wb") as f:
        pickle.dump(save_items, f)

    # ============================================================
    # Final Summary
    # ============================================================
    total_elapsed = time.time() - total_start

    print("\n\n" + "╔" + "═" * 62 + "╗")
    print("║           PIPELINE COMPLETE — ALL PHASES DONE              ║")
    print("╚" + "═" * 62 + "╝")
    print(f"\n  Total time: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    print(f"\n  Output files saved to: {config.OUTPUT_DIR}")
    print(f"  Strategy memo:         {config.DELIVERABLES_DIR / 'strategy_memo.md'}")
    print(f"  Visualizations:        {config.FIGURES_DIR}")
    print(f"\n  To launch the dashboard:")
    print(f"    streamlit run app.py")
    print()


if __name__ == "__main__":
    main()
