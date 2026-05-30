"""
Delhivery Graph-Based Network Intelligence — Graph Builder
==========================================================
Constructs a directed weighted graph from processed delivery data.
Nodes = facilities, Edges = corridors with rich attributes.
"""

import pandas as pd
import numpy as np
import networkx as nx
from pathlib import Path
from typing import Tuple, Dict, Optional
import sys
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))
import config


def compute_node_attributes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-facility (node) attributes from trip data.
    Each facility can be a source or destination, so we aggregate both views.
    """
    # --- Source-side metrics ---
    src_stats = df.groupby("source_center").agg(
        trips_out=("trip_uuid", "count"),
        src_median_delay_ratio=("delay_ratio", "median"),
        src_mean_actual_time=("actual_time", "mean"),
        src_sla_breach_rate=("is_sla_breach", "mean"),
        src_dominant_route=("route_type", lambda x: x.mode().iloc[0] if len(x) > 0 else "Unknown"),
        src_state=("source_state", "first"),
        src_facility_type=("source_facility_type", "first"),
        src_name=("source_name", "first"),
    ).reset_index().rename(columns={"source_center": "center_id"})

    # --- Destination-side metrics ---
    dst_stats = df.groupby("destination_center").agg(
        trips_in=("trip_uuid", "count"),
        dst_median_delay_ratio=("delay_ratio", "median"),
        dst_mean_actual_time=("actual_time", "mean"),
        dst_sla_breach_rate=("is_sla_breach", "mean"),
        dst_dominant_route=("route_type", lambda x: x.mode().iloc[0] if len(x) > 0 else "Unknown"),
        dst_state=("destination_state", "first"),
        dst_facility_type=("destination_facility_type", "first"),
        dst_name=("destination_name", "first"),
    ).reset_index().rename(columns={"destination_center": "center_id"})

    # --- Merge ---
    node_df = pd.merge(src_stats, dst_stats, on="center_id", how="outer")

    # Fill NaN for facilities that only appear as source or destination
    node_df["trips_out"] = node_df["trips_out"].fillna(0).astype(int)
    node_df["trips_in"] = node_df["trips_in"].fillna(0).astype(int)
    node_df["total_trips"] = node_df["trips_out"] + node_df["trips_in"]

    # Resolve state and facility type
    node_df["state"] = node_df["src_state"].fillna(node_df["dst_state"]).fillna("Unknown")
    node_df["facility_type"] = node_df["src_facility_type"].fillna(
        node_df["dst_facility_type"]
    ).fillna("Unknown")
    node_df["name"] = node_df["src_name"].fillna(node_df["dst_name"]).fillna("Unknown")

    # Composite delay metric
    node_df["median_delay_ratio"] = node_df[
        ["src_median_delay_ratio", "dst_median_delay_ratio"]
    ].mean(axis=1).fillna(1.0)

    node_df["sla_breach_rate"] = node_df[
        ["src_sla_breach_rate", "dst_sla_breach_rate"]
    ].mean(axis=1).fillna(0.0)

    # Flow asymmetry (positive = more outgoing)
    node_df["flow_asymmetry"] = (
        (node_df["trips_out"] - node_df["trips_in"])
        / node_df["total_trips"].clip(lower=1)
    )

    print(f"[Graph] Computed attributes for {len(node_df)} nodes")
    return node_df


def compute_edge_attributes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-corridor (edge) attributes from trip data.
    Each edge = (source_center → destination_center) with aggregated metrics.
    """
    # --- Overall corridor metrics ---
    edge_df = df.groupby(["source_center", "destination_center"]).agg(
        trip_count=("trip_uuid", "count"),
        median_delay_ratio=("delay_ratio", "median"),
        mean_delay_ratio=("delay_ratio", "mean"),
        std_delay_ratio=("delay_ratio", "std"),
        median_actual_time=("actual_time", "median"),
        mean_actual_time=("actual_time", "mean"),
        median_osrm_time=("osrm_time", "median"),
        mean_osrm_time=("osrm_time", "mean"),
        median_distance=("actual_distance_to_destination", "median"),
        mean_distance=("actual_distance_to_destination", "mean"),
        sla_breach_rate=("is_sla_breach", "mean"),
        sla_breach_count=("is_sla_breach", "sum"),
        pct_ftl=("route_type_encoded", "mean"),
        median_delay_minutes=("delay_minutes", "median"),
        mean_delay_minutes=("delay_minutes", "mean"),
    ).reset_index()

    edge_df["std_delay_ratio"] = edge_df["std_delay_ratio"].fillna(0)

    # --- Route type distribution ---
    edge_df["pct_carting"] = 1 - edge_df["pct_ftl"]
    edge_df["dominant_route"] = np.where(
        edge_df["pct_ftl"] > 0.5, "FTL", "Carting"
    )

    # --- Delay volatility (coefficient of variation) ---
    edge_df["delay_cv"] = edge_df["std_delay_ratio"] / edge_df["mean_delay_ratio"].clip(lower=0.01)

    # --- Is chronically delayed? (>20% over OSRM) ---
    edge_df["is_chronic_delay"] = (
        edge_df["median_delay_ratio"] > config.DELAY_THRESHOLD_RATIO
    ).astype(int)

    # --- Filter low-volume corridors ---
    edge_df = edge_df[edge_df["trip_count"] >= config.MIN_CORRIDOR_TRIPS]

    print(f"[Graph] Computed attributes for {len(edge_df)} edges (corridors)")
    return edge_df


def compute_edge_time_of_day_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute delay ratios stratified by time-of-day for each corridor.
    Returns a wide dataframe with delay_ratio columns per time bucket.
    """
    tod_stats = df.groupby(
        ["source_center", "destination_center", "time_bucket"]
    ).agg(
        delay_ratio_by_tod=("delay_ratio", "median"),
        trips_by_tod=("trip_uuid", "count"),
    ).reset_index()

    # Pivot to wide format
    delay_pivot = tod_stats.pivot_table(
        index=["source_center", "destination_center"],
        columns="time_bucket",
        values="delay_ratio_by_tod",
        fill_value=np.nan
    ).reset_index()

    delay_pivot.columns = [
        f"delay_ratio_{c}" if c not in ["source_center", "destination_center"]
        else c
        for c in delay_pivot.columns
    ]

    return delay_pivot


def build_graph(
    node_df: pd.DataFrame,
    edge_df: pd.DataFrame,
) -> nx.DiGraph:
    """
    Build a directed weighted graph from node and edge DataFrames.
    """
    G = nx.DiGraph()

    # --- Add nodes with attributes ---
    for _, row in node_df.iterrows():
        attrs = row.to_dict()
        center_id = attrs.pop("center_id")
        G.add_node(center_id, **attrs)

    # --- Add edges with attributes ---
    for _, row in edge_df.iterrows():
        attrs = row.to_dict()
        src = attrs.pop("source_center")
        dst = attrs.pop("destination_center")
        # Use median delay ratio as the primary weight
        G.add_edge(src, dst, weight=attrs.get("median_delay_ratio", 1.0), **attrs)

    print(f"[Graph] Built directed graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    print(f"[Graph] Connected components (weakly): {nx.number_weakly_connected_components(G)}")
    print(f"[Graph] Density: {nx.density(G):.6f}")

    return G


def build_full_graph(df: pd.DataFrame) -> Tuple[nx.DiGraph, pd.DataFrame, pd.DataFrame]:
    """
    End-to-end graph construction from processed data.
    Returns the graph and node/edge DataFrames.
    """
    print("\n" + "=" * 60)
    print("  GRAPH CONSTRUCTION")
    print("=" * 60)

    node_df = compute_node_attributes(df)
    edge_df = compute_edge_attributes(df)

    # Merge time-of-day profiles into edge_df
    tod_profiles = compute_edge_time_of_day_profiles(df)
    edge_df = pd.merge(
        edge_df, tod_profiles,
        on=["source_center", "destination_center"],
        how="left"
    )

    G = build_graph(node_df, edge_df)

    # --- Graph summary ---
    print("\n" + "-" * 40)
    print("  GRAPH SUMMARY")
    print("-" * 40)
    in_degrees = dict(G.in_degree())
    out_degrees = dict(G.out_degree())
    print(f"  Max in-degree:  {max(in_degrees.values())} ({max(in_degrees, key=in_degrees.get)})")
    print(f"  Max out-degree: {max(out_degrees.values())} ({max(out_degrees, key=out_degrees.get)})")
    print(f"  Avg degree:     {np.mean([d for _, d in G.degree()]):.1f}")

    # Edge weight statistics
    weights = [d["weight"] for _, _, d in G.edges(data=True)]
    print(f"  Median edge weight (delay ratio): {np.median(weights):.3f}")
    print(f"  Mean edge weight:                 {np.mean(weights):.3f}")

    # Chronic delay corridors
    chronic = sum(1 for _, _, d in G.edges(data=True) if d.get("is_chronic_delay", 0))
    print(f"  Chronic delay corridors (>20%):   {chronic} / {G.number_of_edges()} ({chronic/max(G.number_of_edges(),1)*100:.1f}%)")
    print("-" * 40)

    return G, node_df, edge_df


def graph_to_pyg_data(G: nx.DiGraph, node_df: pd.DataFrame) -> dict:
    """
    Convert NetworkX graph to PyTorch Geometric compatible format.
    Returns a dictionary with edge_index, node features, and mappings.
    """
    import torch

    # Create node index mapping
    nodes = list(G.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    idx_to_node = {i: n for n, i in node_to_idx.items()}

    # Build edge index
    edges = list(G.edges())
    edge_index = torch.tensor(
        [[node_to_idx[u], node_to_idx[v]] for u, v in edges],
        dtype=torch.long
    ).t().contiguous()

    # Build node feature matrix from node_df
    node_df_indexed = node_df.set_index("center_id").reindex(nodes)

    feature_cols = [
        "trips_out", "trips_in", "total_trips",
        "median_delay_ratio", "sla_breach_rate", "flow_asymmetry"
    ]

    # Fill NaN with 0 for nodes not in node_df
    node_features = node_df_indexed[feature_cols].fillna(0).values
    node_features = torch.tensor(node_features, dtype=torch.float)

    # Build edge weight tensor
    edge_weights = torch.tensor(
        [G[u][v].get("weight", 1.0) for u, v in edges],
        dtype=torch.float
    )

    return {
        "edge_index": edge_index,
        "node_features": node_features,
        "edge_weights": edge_weights,
        "node_to_idx": node_to_idx,
        "idx_to_node": idx_to_node,
        "feature_cols": feature_cols,
        "num_nodes": len(nodes),
        "num_edges": len(edges),
    }


if __name__ == "__main__":
    from data_pipeline import run_pipeline

    df = run_pipeline()
    G, node_df, edge_df = build_full_graph(df)

    # Save artifacts
    import pickle
    with open(config.OUTPUT_DIR / "graph.pkl", "wb") as f:
        pickle.dump(G, f)
    node_df.to_parquet(config.OUTPUT_DIR / "node_attributes.parquet", index=False)
    edge_df.to_parquet(config.OUTPUT_DIR / "edge_attributes.parquet", index=False)
    print("\n[Graph] Saved graph and attribute tables to outputs/")
