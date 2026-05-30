"""
Delhivery Graph-Based Network Intelligence — Bottleneck & Corridor Audit
=======================================================================
Computes graph centrality metrics, identifies chokepoint hubs and
chronically delayed corridors, and generates visualizations.
"""

import pandas as pd
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path
from typing import Tuple, Dict, List
import sys
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))
import config


# ==============================================================
# 1. Graph Centrality Metrics
# ==============================================================

def compute_centrality_metrics(G: nx.DiGraph) -> pd.DataFrame:
    """
    Compute comprehensive centrality metrics for all nodes in the graph.
    """
    print("[Audit] Computing centrality metrics...")

    metrics = {}

    # Betweenness centrality — identifies chokepoint hubs on shortest paths
    metrics["betweenness"] = nx.betweenness_centrality(G, weight="weight", normalized=True)

    # In-degree and out-degree
    metrics["in_degree"] = dict(G.in_degree())
    metrics["out_degree"] = dict(G.out_degree())
    metrics["total_degree"] = {n: G.in_degree(n) + G.out_degree(n) for n in G.nodes()}

    # Weighted degree — sum of edge weights (delay ratios) on adjacent edges
    metrics["weighted_in_degree"] = dict(G.in_degree(weight="weight"))
    metrics["weighted_out_degree"] = dict(G.out_degree(weight="weight"))
    metrics["weighted_degree"] = {
        n: metrics["weighted_in_degree"].get(n, 0) + metrics["weighted_out_degree"].get(n, 0)
        for n in G.nodes()
    }

    # Clustering coefficient (on undirected projection)
    G_undirected = G.to_undirected()
    metrics["clustering_coeff"] = nx.clustering(G_undirected)

    # PageRank — importance-weighted flow
    metrics["pagerank"] = nx.pagerank(G, weight="weight", alpha=0.85)

    # Closeness centrality
    metrics["closeness"] = nx.closeness_centrality(G, distance="weight")

    # Eigenvector centrality (try, may not converge for all graphs)
    try:
        metrics["eigenvector"] = nx.eigenvector_centrality(
            G, max_iter=1000, weight="weight"
        )
    except nx.PowerIterationFailedConvergence:
        metrics["eigenvector"] = {n: 0.0 for n in G.nodes()}
        print("  [Warning] Eigenvector centrality did not converge, set to 0")

    # Build DataFrame
    centrality_df = pd.DataFrame(metrics)
    centrality_df.index.name = "center_id"
    centrality_df = centrality_df.reset_index()

    print(f"[Audit] Computed {len(metrics)} centrality metrics for {len(centrality_df)} nodes")
    return centrality_df


# ==============================================================
# 2. Bottleneck Identification
# ==============================================================

def identify_bottleneck_hubs(
    centrality_df: pd.DataFrame,
    node_df: pd.DataFrame,
    G: nx.DiGraph,
) -> pd.DataFrame:
    """
    Identify bottleneck hubs using composite scoring.
    Score = weighted combination of betweenness, delay exposure, volume, breach rate.
    """
    print("[Audit] Identifying bottleneck hubs...")

    # Merge centrality with node attributes
    merged = pd.merge(centrality_df, node_df, on="center_id", how="left")

    # Normalize components to [0, 1]
    def _normalize(series):
        min_val, max_val = series.min(), series.max()
        if max_val - min_val == 0:
            return pd.Series(0.0, index=series.index)
        return (series - min_val) / (max_val - min_val)

    # Delay exposure = weighted degree normalized
    merged["norm_betweenness"] = _normalize(merged["betweenness"])
    merged["norm_delay_exposure"] = _normalize(merged["weighted_degree"])
    merged["norm_trip_volume"] = _normalize(merged["total_trips"])
    merged["norm_sla_breach"] = _normalize(merged["sla_breach_rate"])

    # Composite bottleneck score
    w = config.BOTTLENECK_WEIGHTS
    merged["bottleneck_score"] = (
        w["betweenness"] * merged["norm_betweenness"]
        + w["delay_exposure"] * merged["norm_delay_exposure"]
        + w["trip_volume"] * merged["norm_trip_volume"]
        + w["sla_breach_rate"] * merged["norm_sla_breach"]
    )

    # Rank
    merged = merged.sort_values("bottleneck_score", ascending=False).reset_index(drop=True)
    merged["bottleneck_rank"] = range(1, len(merged) + 1)

    # Compute SLA breach contribution (estimated)
    # = breached trips through this hub / total breached trips
    total_breach_trips = sum(
        d.get("sla_breach_count", 0) for _, _, d in G.edges(data=True)
    )
    hub_breach = {}
    for node in G.nodes():
        # Incoming breaches + outgoing breaches
        in_breach = sum(
            G[u][node].get("sla_breach_count", 0) for u in G.predecessors(node)
        )
        out_breach = sum(
            G[node][v].get("sla_breach_count", 0) for v in G.successors(node)
        )
        hub_breach[node] = (in_breach + out_breach) / max(total_breach_trips, 1)

    merged["sla_breach_contribution"] = merged["center_id"].map(hub_breach).fillna(0)

    print(f"[Audit] Top 5 bottleneck hubs:")
    top5 = merged.head(5)
    for _, row in top5.iterrows():
        name = row.get("name", row["center_id"])
        print(f"  #{int(row['bottleneck_rank'])}  {name}  "
              f"(score={row['bottleneck_score']:.3f}, "
              f"betweenness={row['betweenness']:.4f}, "
              f"breach_contrib={row['sla_breach_contribution']*100:.1f}%)")

    return merged


def identify_chronic_delay_corridors(
    edge_df: pd.DataFrame,
    top_n: int = 20,
) -> pd.DataFrame:
    """
    Identify corridors where actual time chronically exceeds OSRM by >20%.
    """
    chronic = edge_df[edge_df["is_chronic_delay"] == 1].copy()
    chronic = chronic.sort_values("median_delay_ratio", ascending=False)

    print(f"[Audit] Chronic delay corridors (>20% over OSRM): {len(chronic)}")
    print(f"[Audit] Top {min(top_n, len(chronic))} worst corridors:")

    for i, (_, row) in enumerate(chronic.head(top_n).iterrows()):
        print(f"  {i+1}. {row['source_center']} → {row['destination_center']}  "
              f"delay_ratio={row['median_delay_ratio']:.2f}  "
              f"trips={int(row['trip_count'])}  "
              f"breach_rate={row['sla_breach_rate']*100:.0f}%")

    return chronic


# ==============================================================
# 3. Visualizations
# ==============================================================

def plot_network_graph(
    G: nx.DiGraph,
    bottleneck_df: pd.DataFrame,
    save_path: Path = None,
) -> go.Figure:
    """
    Create an interactive Plotly network graph with node size proportional
    to betweenness centrality and color reflecting delay severity.
    """
    print("[Audit] Generating interactive network visualization...")

    # Use spring layout for positioning
    pos = nx.spring_layout(G, k=2.0, iterations=50, seed=config.RANDOM_SEED)

    # Build bottleneck lookup
    bottleneck_lookup = bottleneck_df.set_index("center_id").to_dict("index")

    # --- Edge traces ---
    edge_x, edge_y = [], []
    edge_colors = []
    for u, v, data in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        delay = data.get("median_delay_ratio", 1.0)
        edge_colors.append(delay)

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=0.5, color="rgba(150,150,150,0.3)"),
        hoverinfo="none",
        mode="lines",
        showlegend=False,
    )

    # --- Node traces ---
    node_x, node_y = [], []
    node_sizes = []
    node_colors = []
    node_text = []

    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)

        info = bottleneck_lookup.get(node, {})
        betweenness = info.get("betweenness", 0)
        score = info.get("bottleneck_score", 0)
        rank = info.get("bottleneck_rank", 999)
        name = info.get("name", node)
        state = info.get("state", "Unknown")
        trips = info.get("total_trips", 0)
        breach = info.get("sla_breach_rate", 0)

        node_sizes.append(max(5, betweenness * 1500 + 5))
        node_colors.append(score)
        node_text.append(
            f"<b>{name}</b><br>"
            f"ID: {node}<br>"
            f"State: {state}<br>"
            f"Rank: #{rank}<br>"
            f"Bottleneck Score: {score:.3f}<br>"
            f"Betweenness: {betweenness:.4f}<br>"
            f"Total Trips: {trips:,}<br>"
            f"SLA Breach Rate: {breach*100:.1f}%"
        )

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers",
        hoverinfo="text",
        text=node_text,
        marker=dict(
            size=node_sizes,
            color=node_colors,
            colorscale="YlOrRd",
            colorbar=dict(
                title="Bottleneck<br>Score",
                thickness=15,
                x=1.02,
            ),
            line=dict(width=0.5, color="white"),
            opacity=0.85,
        ),
        showlegend=False,
    )

    # --- Layout ---
    fig = go.Figure(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            title=dict(
                text="Delhivery Logistics Network — Bottleneck Analysis",
                font=dict(size=20),
            ),
            showlegend=False,
            hovermode="closest",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            plot_bgcolor="rgba(17,17,17,1)",
            paper_bgcolor="rgba(17,17,17,1)",
            font=dict(color="white"),
            margin=dict(l=20, r=20, t=60, b=20),
            width=1200,
            height=800,
        )
    )

    if save_path:
        fig.write_html(str(save_path))
        print(f"[Audit] Saved network graph to {save_path}")

    return fig


def plot_top_bottleneck_hubs(
    bottleneck_df: pd.DataFrame,
    top_n: int = 20,
    save_path: Path = None,
) -> go.Figure:
    """
    Bar chart of top bottleneck hubs ranked by composite score.
    """
    top = bottleneck_df.head(top_n).copy()
    top["label"] = top.apply(
        lambda r: r.get("name", r["center_id"])[:30], axis=1
    )

    fig = go.Figure()

    # Stacked components
    fig.add_trace(go.Bar(
        y=top["label"],
        x=top["norm_betweenness"] * config.BOTTLENECK_WEIGHTS["betweenness"],
        name="Betweenness",
        orientation="h",
        marker_color="#FF6B6B",
    ))
    fig.add_trace(go.Bar(
        y=top["label"],
        x=top["norm_delay_exposure"] * config.BOTTLENECK_WEIGHTS["delay_exposure"],
        name="Delay Exposure",
        orientation="h",
        marker_color="#FFE66D",
    ))
    fig.add_trace(go.Bar(
        y=top["label"],
        x=top["norm_trip_volume"] * config.BOTTLENECK_WEIGHTS["trip_volume"],
        name="Trip Volume",
        orientation="h",
        marker_color="#4ECDC4",
    ))
    fig.add_trace(go.Bar(
        y=top["label"],
        x=top["norm_sla_breach"] * config.BOTTLENECK_WEIGHTS["sla_breach_rate"],
        name="SLA Breach Rate",
        orientation="h",
        marker_color="#A855F7",
    ))

    fig.update_layout(
        barmode="stack",
        title=dict(text=f"Top {top_n} Bottleneck Hubs — Composite Score Breakdown", font=dict(size=18)),
        xaxis_title="Bottleneck Score",
        yaxis=dict(autorange="reversed"),
        plot_bgcolor="rgba(17,17,17,1)",
        paper_bgcolor="rgba(17,17,17,1)",
        font=dict(color="white"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=max(400, top_n * 28),
        width=1000,
        margin=dict(l=200),
    )

    if save_path:
        fig.write_html(str(save_path))
        print(f"[Audit] Saved bottleneck chart to {save_path}")

    return fig


def plot_corridor_delay_heatmap(
    edge_df: pd.DataFrame,
    top_n: int = 30,
    save_path: Path = None,
) -> go.Figure:
    """
    Heatmap of delay ratios by time-of-day for the worst corridors.
    """
    # Select worst corridors by median delay
    worst = edge_df.nlargest(top_n, "median_delay_ratio").copy()
    worst["corridor"] = worst["source_center"].str[:12] + " → " + worst["destination_center"].str[:12]

    tod_cols = [c for c in worst.columns if c.startswith("delay_ratio_")]
    tod_labels = [c.replace("delay_ratio_", "").title() for c in tod_cols]

    if not tod_cols:
        print("[Audit] No time-of-day profiles available for heatmap")
        return None

    heatmap_data = worst.set_index("corridor")[tod_cols].values

    fig = go.Figure(data=go.Heatmap(
        z=heatmap_data,
        x=tod_labels,
        y=worst["corridor"].values,
        colorscale="YlOrRd",
        colorbar=dict(title="Delay<br>Ratio"),
        hovertemplate="Corridor: %{y}<br>Time: %{x}<br>Delay Ratio: %{z:.2f}<extra></extra>",
    ))

    fig.update_layout(
        title=dict(text=f"Top {top_n} Delayed Corridors — Delay by Time of Day", font=dict(size=18)),
        xaxis_title="Time of Day",
        yaxis=dict(autorange="reversed"),
        plot_bgcolor="rgba(17,17,17,1)",
        paper_bgcolor="rgba(17,17,17,1)",
        font=dict(color="white"),
        height=max(400, top_n * 25),
        width=900,
        margin=dict(l=220),
    )

    if save_path:
        fig.write_html(str(save_path))
        print(f"[Audit] Saved delay heatmap to {save_path}")

    return fig


def plot_sla_breach_distribution(
    edge_df: pd.DataFrame,
    bottleneck_df: pd.DataFrame,
    save_path: Path = None,
) -> go.Figure:
    """
    Distribution of SLA breach rates and contribution by top hubs.
    """
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            "Distribution of Corridor SLA Breach Rates",
            "Top 10 Hubs by SLA Breach Contribution"
        ),
        horizontal_spacing=0.15,
    )

    # Left: Histogram of corridor breach rates
    fig.add_trace(
        go.Histogram(
            x=edge_df["sla_breach_rate"] * 100,
            nbinsx=40,
            marker_color="#FF6B6B",
            opacity=0.8,
            name="Corridors",
        ),
        row=1, col=1,
    )

    # Right: Top 10 hubs by SLA contribution
    top10 = bottleneck_df.nlargest(10, "sla_breach_contribution")
    top10["label"] = top10.apply(
        lambda r: str(r.get("name", r["center_id"]))[:25], axis=1
    )
    fig.add_trace(
        go.Bar(
            y=top10["label"],
            x=top10["sla_breach_contribution"] * 100,
            orientation="h",
            marker_color="#A855F7",
            name="Hubs",
        ),
        row=1, col=2,
    )

    fig.update_xaxes(title_text="SLA Breach Rate (%)", row=1, col=1)
    fig.update_yaxes(title_text="Number of Corridors", row=1, col=1)
    fig.update_xaxes(title_text="SLA Breach Contribution (%)", row=1, col=2)
    fig.update_yaxes(autorange="reversed", row=1, col=2)

    fig.update_layout(
        title=dict(text="SLA Breach Analysis", font=dict(size=18)),
        plot_bgcolor="rgba(17,17,17,1)",
        paper_bgcolor="rgba(17,17,17,1)",
        font=dict(color="white"),
        showlegend=False,
        height=500,
        width=1200,
        margin=dict(l=200),
    )

    if save_path:
        fig.write_html(str(save_path))
        print(f"[Audit] Saved SLA breach analysis to {save_path}")

    return fig


def plot_centrality_scatter(
    bottleneck_df: pd.DataFrame,
    save_path: Path = None,
) -> go.Figure:
    """
    Scatter plot: Betweenness vs Weighted Degree, colored by SLA breach rate.
    """
    df = bottleneck_df.copy()
    df["label"] = df.apply(lambda r: str(r.get("name", r["center_id"]))[:25], axis=1)

    fig = px.scatter(
        df,
        x="betweenness",
        y="weighted_degree",
        color="sla_breach_rate",
        size="total_trips",
        hover_name="label",
        hover_data={
            "betweenness": ":.4f",
            "weighted_degree": ":.2f",
            "sla_breach_rate": ":.2%",
            "bottleneck_rank": True,
        },
        color_continuous_scale="YlOrRd",
        size_max=30,
        title="Hub Analysis: Betweenness vs Delay Exposure",
        labels={
            "betweenness": "Betweenness Centrality",
            "weighted_degree": "Weighted Degree (Delay Exposure)",
            "sla_breach_rate": "SLA Breach Rate",
        },
    )

    fig.update_layout(
        plot_bgcolor="rgba(17,17,17,1)",
        paper_bgcolor="rgba(17,17,17,1)",
        font=dict(color="white"),
        height=600,
        width=900,
    )

    if save_path:
        fig.write_html(str(save_path))

    return fig


# ==============================================================
# 4. Full Audit Runner
# ==============================================================

def run_audit(
    G: nx.DiGraph,
    node_df: pd.DataFrame,
    edge_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Execute the full bottleneck and corridor audit.
    Returns: (centrality_df, bottleneck_df, chronic_corridors_df)
    """
    print("\n" + "=" * 60)
    print("  BOTTLENECK & CORRIDOR AUDIT")
    print("=" * 60)

    # Compute centrality
    centrality_df = compute_centrality_metrics(G)

    # Identify bottlenecks
    bottleneck_df = identify_bottleneck_hubs(centrality_df, node_df, G)

    # Identify chronic delay corridors
    chronic_corridors = identify_chronic_delay_corridors(edge_df)

    # Generate visualizations
    print("\n[Audit] Generating visualizations...")
    plot_network_graph(G, bottleneck_df, config.FIGURES_DIR / "network_graph.html")
    plot_top_bottleneck_hubs(bottleneck_df, 20, config.FIGURES_DIR / "top_bottleneck_hubs.html")
    plot_corridor_delay_heatmap(edge_df, 30, config.FIGURES_DIR / "corridor_delay_heatmap.html")
    plot_sla_breach_distribution(edge_df, bottleneck_df, config.FIGURES_DIR / "sla_breach_analysis.html")
    plot_centrality_scatter(bottleneck_df, config.FIGURES_DIR / "centrality_scatter.html")

    print("\n[Audit] Audit complete. All visualizations saved to outputs/figures/")

    return centrality_df, bottleneck_df, chronic_corridors


if __name__ == "__main__":
    import pickle
    from data_pipeline import run_pipeline
    from graph_builder import build_full_graph

    df = run_pipeline()
    G, node_df, edge_df = build_full_graph(df)
    centrality_df, bottleneck_df, chronic = run_audit(G, node_df, edge_df)

    # Save
    bottleneck_df.to_parquet(config.OUTPUT_DIR / "bottleneck_hubs.parquet", index=False)
    chronic.to_parquet(config.OUTPUT_DIR / "chronic_corridors.parquet", index=False)
