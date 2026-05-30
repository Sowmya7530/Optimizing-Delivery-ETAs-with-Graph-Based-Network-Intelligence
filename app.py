"""
Delhivery Graph-Based Network Intelligence — Streamlit Dashboard
================================================================
Interactive dashboard with 4 tabs:
  1. Network Overview — graph visualization with delay heatmap
  2. Bottleneck Analysis — ranked hubs, drill-down metrics
  3. ETA Predictor — compare model predictions vs OSRM
  4. FTL vs Carting Advisor — route-type recommendations
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import networkx as nx
from pathlib import Path
import pickle
import sys
import warnings

warnings.filterwarnings("ignore")

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))
import config

# ============================================================
# Page Config
# ============================================================
st.set_page_config(
    page_title=config.STREAMLIT_CONFIG["page_title"],
    page_icon=config.STREAMLIT_CONFIG["page_icon"],
    layout=config.STREAMLIT_CONFIG["layout"],
    initial_sidebar_state="expanded",
)

# ============================================================
# Custom CSS
# ============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main .block-container {
        padding-top: 1rem;
        max-width: 1400px;
    }

    .stMetric {
        background: linear-gradient(135deg, rgba(30,30,60,0.9), rgba(20,20,40,0.95));
        border: 1px solid rgba(100,100,200,0.2);
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }

    .stMetric label {
        color: #a0a0c0 !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
    }

    .stMetric [data-testid="stMetricValue"] {
        color: #e0e0ff !important;
        font-size: 1.8rem !important;
        font-weight: 700 !important;
    }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a0a1a 0%, #141428 100%);
        border-right: 1px solid rgba(100,100,200,0.15);
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: rgba(20,20,40,0.5);
        border-radius: 10px;
        padding: 4px;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        font-weight: 500;
        color: #a0a0c0;
        padding: 8px 20px;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
        color: white !important;
    }

    h1 {
        background: linear-gradient(135deg, #818cf8, #a78bfa, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 2.2rem !important;
    }

    h2, h3 {
        color: #c0c0e0 !important;
        font-weight: 600;
    }

    .status-card {
        background: linear-gradient(135deg, rgba(34,197,94,0.15), rgba(34,197,94,0.05));
        border: 1px solid rgba(34,197,94,0.3);
        border-radius: 10px;
        padding: 12px 18px;
        margin: 8px 0;
    }

    .warning-card {
        background: linear-gradient(135deg, rgba(245,158,11,0.15), rgba(245,158,11,0.05));
        border: 1px solid rgba(245,158,11,0.3);
        border-radius: 10px;
        padding: 12px 18px;
        margin: 8px 0;
    }

    .danger-card {
        background: linear-gradient(135deg, rgba(239,68,68,0.15), rgba(239,68,68,0.05));
        border: 1px solid rgba(239,68,68,0.3);
        border-radius: 10px;
        padding: 12px 18px;
        margin: 8px 0;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid rgba(100,100,200,0.2);
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Data Loading
# ============================================================

@st.cache_data(show_spinner=False)
def load_data():
    """Load all pre-computed results."""
    data = {}

    # Load benchmark results
    results_path = config.OUTPUT_DIR / "benchmark_results.pkl"
    if results_path.exists():
        with open(results_path, "rb") as f:
            data["benchmark"] = pickle.load(f)
    else:
        st.warning("⚠️ Benchmark results not found. Run `python -m src.model_benchmark` first.")
        data["benchmark"] = {}

    # Load graph
    graph_path = config.OUTPUT_DIR / "graph.pkl"
    if graph_path.exists():
        with open(graph_path, "rb") as f:
            data["graph"] = pickle.load(f)

    # Load processed data
    processed_path = config.OUTPUT_DIR / "processed_data.parquet"
    if processed_path.exists():
        data["df"] = pd.read_parquet(processed_path)

    # Load decision matrix
    dm_path = config.OUTPUT_DIR / "ftl_carting_decision_matrix.csv"
    if dm_path.exists():
        data["decision_matrix"] = pd.read_csv(dm_path)

    # Load model comparison
    mc_path = config.OUTPUT_DIR / "model_comparison.csv"
    if mc_path.exists():
        data["model_comparison"] = pd.read_csv(mc_path, index_col=0)

    return data


# ============================================================
# Sidebar
# ============================================================

def render_sidebar():
    st.sidebar.markdown("""
    <div style="text-align: center; padding: 20px 0;">
        <span style="font-size: 3rem;">🚛</span>
        <h2 style="margin: 0; background: linear-gradient(135deg, #818cf8, #a78bfa); 
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
            font-size: 1.5rem !important;">Delhivery</h2>
        <p style="color: #8080a0; font-size: 0.9rem; margin: 0;">Network Intelligence</p>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Quick Stats")

    data = load_data()
    benchmark = data.get("benchmark", {})

    if "bottleneck_df" in benchmark:
        bdf = benchmark["bottleneck_df"]
        st.sidebar.metric("Total Facilities", f"{len(bdf):,}")

    if "edge_df" in benchmark:
        edf = benchmark["edge_df"]
        st.sidebar.metric("Active Corridors", f"{len(edf):,}")
        chronic = edf[edf["is_chronic_delay"] == 1]
        st.sidebar.metric("Delayed Corridors", f"{len(chronic):,}",
                         delta=f"{len(chronic)/max(len(edf),1)*100:.1f}%",
                         delta_color="inverse")

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "<p style='color: #606080; font-size: 0.75rem; text-align: center;'>"
        "Powered by GraphSAGE + Node2Vec<br>"
        "Built with PyTorch Geometric</p>",
        unsafe_allow_html=True,
    )

    return data


# ============================================================
# Tab 1: Network Overview
# ============================================================

def render_network_overview(data):
    st.header("🌐 Network Overview")

    benchmark = data.get("benchmark", {})
    G = data.get("graph")
    bottleneck_df = benchmark.get("bottleneck_df")
    edge_df = benchmark.get("edge_df")

    if G is None or bottleneck_df is None:
        st.info("Run the benchmark pipeline first to generate network data.")
        return

    # Key metrics row
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Nodes", f"{G.number_of_nodes():,}")
    col2.metric("Edges", f"{G.number_of_edges():,}")
    col3.metric("Density", f"{nx.density(G):.5f}")
    col4.metric("Components", f"{nx.number_weakly_connected_components(G)}")

    weights = [d["weight"] for _, _, d in G.edges(data=True)]
    col5.metric("Median Delay Ratio", f"{np.median(weights):.3f}")

    st.markdown("---")

    # Network graph
    st.subheader("Interactive Network Graph")
    st.caption("Node size ∝ betweenness centrality | Color ∝ bottleneck score")

    # Build interactive graph
    pos = nx.spring_layout(G, k=2.5, iterations=50, seed=config.RANDOM_SEED)
    bottleneck_lookup = bottleneck_df.set_index("center_id").to_dict("index")

    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=0.3, color="rgba(120,120,180,0.2)"),
        hoverinfo="none", mode="lines", showlegend=False,
    )

    node_x, node_y, node_sizes, node_colors, node_text = [], [], [], [], []
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        info = bottleneck_lookup.get(node, {})
        betweenness = info.get("betweenness", 0)
        score = info.get("bottleneck_score", 0)
        name = info.get("name", node)
        rank = info.get("bottleneck_rank", 999)
        node_sizes.append(max(4, betweenness * 2000 + 4))
        node_colors.append(score)
        node_text.append(
            f"<b>{name}</b><br>Rank: #{rank}<br>"
            f"Score: {score:.3f}<br>Betweenness: {betweenness:.4f}"
        )

    node_trace = go.Scatter(
        x=node_x, y=node_y, mode="markers",
        hoverinfo="text", text=node_text,
        marker=dict(
            size=node_sizes, color=node_colors,
            colorscale="Viridis", colorbar=dict(title="Score", thickness=12),
            line=dict(width=0.3, color="rgba(255,255,255,0.3)"),
            opacity=0.9,
        ),
        showlegend=False,
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        showlegend=False, hovermode="closest",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor="rgba(10,10,26,1)",
        paper_bgcolor="rgba(10,10,26,1)",
        font=dict(color="#c0c0e0"),
        height=650, margin=dict(l=10, r=10, t=10, b=10),
    )

    st.plotly_chart(fig, use_container_width=True)

    # Degree distribution
    st.subheader("Degree Distribution")
    col1, col2 = st.columns(2)

    with col1:
        in_degrees = [d for _, d in G.in_degree()]
        fig_in = go.Figure(go.Histogram(
            x=in_degrees, nbinsx=50,
            marker_color="#818cf8", opacity=0.8,
        ))
        fig_in.update_layout(
            title="In-Degree Distribution",
            xaxis_title="In-Degree", yaxis_title="Count",
            plot_bgcolor="rgba(10,10,26,1)",
            paper_bgcolor="rgba(10,10,26,1)",
            font=dict(color="#c0c0e0"), height=350,
        )
        st.plotly_chart(fig_in, use_container_width=True)

    with col2:
        out_degrees = [d for _, d in G.out_degree()]
        fig_out = go.Figure(go.Histogram(
            x=out_degrees, nbinsx=50,
            marker_color="#a78bfa", opacity=0.8,
        ))
        fig_out.update_layout(
            title="Out-Degree Distribution",
            xaxis_title="Out-Degree", yaxis_title="Count",
            plot_bgcolor="rgba(10,10,26,1)",
            paper_bgcolor="rgba(10,10,26,1)",
            font=dict(color="#c0c0e0"), height=350,
        )
        st.plotly_chart(fig_out, use_container_width=True)


# ============================================================
# Tab 2: Bottleneck Analysis
# ============================================================

def render_bottleneck_analysis(data):
    st.header("🔍 Bottleneck Analysis")

    benchmark = data.get("benchmark", {})
    bottleneck_df = benchmark.get("bottleneck_df")
    edge_df = benchmark.get("edge_df")

    if bottleneck_df is None:
        st.info("Run the benchmark pipeline first.")
        return

    # Top bottleneck hubs
    st.subheader("🏭 Top Bottleneck Hubs")

    n_hubs = st.slider("Number of hubs to display", 5, 50, 20)
    top = bottleneck_df.head(n_hubs)

    # Stacked bar chart
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=top.apply(lambda r: str(r.get("name", r["center_id"]))[:30], axis=1),
        x=top["norm_betweenness"] * config.BOTTLENECK_WEIGHTS["betweenness"],
        name="Betweenness", orientation="h", marker_color="#ef4444",
    ))
    fig.add_trace(go.Bar(
        y=top.apply(lambda r: str(r.get("name", r["center_id"]))[:30], axis=1),
        x=top["norm_delay_exposure"] * config.BOTTLENECK_WEIGHTS["delay_exposure"],
        name="Delay Exposure", orientation="h", marker_color="#f59e0b",
    ))
    fig.add_trace(go.Bar(
        y=top.apply(lambda r: str(r.get("name", r["center_id"]))[:30], axis=1),
        x=top["norm_trip_volume"] * config.BOTTLENECK_WEIGHTS["trip_volume"],
        name="Trip Volume", orientation="h", marker_color="#10b981",
    ))
    fig.add_trace(go.Bar(
        y=top.apply(lambda r: str(r.get("name", r["center_id"]))[:30], axis=1),
        x=top["norm_sla_breach"] * config.BOTTLENECK_WEIGHTS["sla_breach_rate"],
        name="SLA Breach", orientation="h", marker_color="#8b5cf6",
    ))

    fig.update_layout(
        barmode="stack", yaxis=dict(autorange="reversed"),
        plot_bgcolor="rgba(10,10,26,1)",
        paper_bgcolor="rgba(10,10,26,1)",
        font=dict(color="#c0c0e0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=max(400, n_hubs * 25), margin=dict(l=220),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Hub details table
    st.subheader("📋 Hub Details")
    display_cols = [
        "bottleneck_rank", "center_id", "name", "state",
        "bottleneck_score", "betweenness", "pagerank",
        "total_trips", "sla_breach_rate", "sla_breach_contribution",
    ]
    available = [c for c in display_cols if c in top.columns]
    st.dataframe(
        top[available].style.format({
            "bottleneck_score": "{:.4f}",
            "betweenness": "{:.5f}",
            "pagerank": "{:.5f}",
            "sla_breach_rate": "{:.2%}",
            "sla_breach_contribution": "{:.2%}",
        }),
        use_container_width=True,
        height=400,
    )

    # Corridor delay analysis
    st.markdown("---")
    st.subheader("🛣️ Corridor Delay Analysis")

    if edge_df is not None:
        # Delay distribution
        col1, col2 = st.columns(2)

        with col1:
            fig_hist = go.Figure(go.Histogram(
                x=edge_df["median_delay_ratio"],
                nbinsx=60, marker_color="#818cf8", opacity=0.8,
            ))
            fig_hist.add_vline(
                x=config.DELAY_THRESHOLD_RATIO,
                line_dash="dash", line_color="#ef4444",
                annotation_text="SLA Threshold (1.2x)",
            )
            fig_hist.update_layout(
                title="Distribution of Corridor Delay Ratios",
                xaxis_title="Median Delay Ratio (actual/OSRM)",
                yaxis_title="Number of Corridors",
                plot_bgcolor="rgba(10,10,26,1)",
                paper_bgcolor="rgba(10,10,26,1)",
                font=dict(color="#c0c0e0"), height=400,
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        with col2:
            # Time-of-day patterns
            tod_cols = [c for c in edge_df.columns if c.startswith("delay_ratio_")]
            if tod_cols:
                tod_means = edge_df[tod_cols].mean()
                tod_labels = [c.replace("delay_ratio_", "").title() for c in tod_cols]

                fig_tod = go.Figure(go.Bar(
                    x=tod_labels, y=tod_means.values,
                    marker_color=["#818cf8", "#f59e0b", "#ef4444", "#6366f1"],
                ))
                fig_tod.update_layout(
                    title="Average Delay Ratio by Time of Day",
                    yaxis_title="Mean Delay Ratio",
                    plot_bgcolor="rgba(10,10,26,1)",
                    paper_bgcolor="rgba(10,10,26,1)",
                    font=dict(color="#c0c0e0"), height=400,
                )
                st.plotly_chart(fig_tod, use_container_width=True)

    # Centrality scatter
    st.subheader("📊 Centrality Analysis")
    fig_scatter = px.scatter(
        bottleneck_df.head(100),
        x="betweenness", y="weighted_degree",
        color="sla_breach_rate", size="total_trips",
        hover_name=bottleneck_df.head(100).apply(
            lambda r: str(r.get("name", r["center_id"]))[:25], axis=1
        ),
        color_continuous_scale="YlOrRd",
        size_max=25,
        labels={
            "betweenness": "Betweenness Centrality",
            "weighted_degree": "Weighted Degree (Delay Exposure)",
            "sla_breach_rate": "Breach Rate",
        },
    )
    fig_scatter.update_layout(
        plot_bgcolor="rgba(10,10,26,1)",
        paper_bgcolor="rgba(10,10,26,1)",
        font=dict(color="#c0c0e0"), height=500,
    )
    st.plotly_chart(fig_scatter, use_container_width=True)


# ============================================================
# Tab 3: ETA Predictor
# ============================================================

def render_eta_predictor(data):
    st.header("⏱️ ETA Prediction — Model Comparison")

    benchmark = data.get("benchmark", {})
    model_comparison = data.get("model_comparison")
    all_metrics = benchmark.get("all_metrics", {})

    if not all_metrics and model_comparison is not None:
        all_metrics = model_comparison.to_dict("index")

    if not all_metrics:
        st.info("Run the benchmark pipeline first.")
        return

    # Model comparison chart
    st.subheader("📊 Model Performance Comparison")

    models = list(all_metrics.keys())
    colors = ["#6366f1", "#ef4444", "#10b981", "#8b5cf6"]

    within_key = f"% Within {config.WITHIN_THRESHOLD*100:.0f}%"

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=("MAE (lower = better)", "RMSE (lower = better)", "% Within 15% (higher = better)"),
    )

    for i, metric in enumerate(["MAE", "RMSE", within_key]):
        values = [all_metrics[m].get(metric, 0) for m in models]
        fig.add_trace(go.Bar(
            x=models, y=values,
            marker_color=colors[:len(models)],
            text=[f"{v:.2f}" for v in values],
            textposition="outside",
            showlegend=False,
        ), row=1, col=i+1)

    fig.update_layout(
        plot_bgcolor="rgba(10,10,26,1)",
        paper_bgcolor="rgba(10,10,26,1)",
        font=dict(color="#c0c0e0"),
        height=450, margin=dict(t=60),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Detailed metrics table
    st.subheader("📋 Detailed Metrics")
    if model_comparison is not None:
        st.dataframe(
            model_comparison.style.format("{:.4f}").highlight_min(
                axis=0, subset=["MAE", "RMSE", "MAPE (%)"],
                props="background-color: rgba(16,185,129,0.3)"
            ).highlight_max(
                axis=0, subset=[within_key, "R²"],
                props="background-color: rgba(16,185,129,0.3)"
            ),
            use_container_width=True,
        )
    else:
        metrics_df = pd.DataFrame(all_metrics).T
        st.dataframe(metrics_df, use_container_width=True)

    # Graph advantage
    st.markdown("---")
    st.subheader("🧠 The Graph Advantage")

    baseline_mae = all_metrics.get("XGBoost Baseline", {}).get("MAE", 1)
    for model_name in ["XGBoost + Node2Vec", "GraphSAGE"]:
        if model_name in all_metrics:
            m_mae = all_metrics[model_name]["MAE"]
            improvement = ((baseline_mae - m_mae) / baseline_mae) * 100

            if improvement > 0:
                st.markdown(f"""
                <div class="status-card">
                    <strong>{model_name}</strong>: MAE improved by <strong>{improvement:.2f}%</strong> 
                    vs XGBoost Baseline
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="warning-card">
                    <strong>{model_name}</strong>: MAE change: <strong>{improvement:.2f}%</strong> 
                    vs XGBoost Baseline
                </div>
                """, unsafe_allow_html=True)


# ============================================================
# Tab 4: FTL vs Carting Advisor
# ============================================================

def render_ftl_advisor(data):
    st.header("🚚 FTL vs Carting Advisor")

    decision_matrix = data.get("decision_matrix")
    benchmark = data.get("benchmark", {})
    edge_df = benchmark.get("edge_df")

    if decision_matrix is None:
        st.info("Run the FTL/Carting framework first.")
        return

    # Summary metrics
    n_ftl = (decision_matrix["recommended_route"] == "FTL").sum()
    n_carting = (decision_matrix["recommended_route"] == "Carting").sum()

    col1, col2, col3 = st.columns(3)
    col1.metric("FTL Recommended", f"{n_ftl}")
    col2.metric("Carting Recommended", f"{n_carting}")
    col3.metric("Total Profiles", f"{len(decision_matrix)}")

    st.markdown("---")

    # Decision matrix heatmap
    st.subheader("📊 Route Recommendation Matrix")

    if "time_savings_ftl" in decision_matrix.columns:
        pivot = decision_matrix.pivot_table(
            index="distance_bucket",
            columns="time_bucket",
            values="time_savings_ftl",
            aggfunc="mean",
        )

        if not pivot.empty:
            fig = go.Figure(data=go.Heatmap(
                z=pivot.values,
                x=[str(c) for c in pivot.columns],
                y=[str(r) for r in pivot.index],
                colorscale="RdYlGn",
                colorbar=dict(title="FTL Time<br>Savings (min)"),
                hovertemplate=(
                    "Distance: %{y}<br>Time: %{x}<br>"
                    "FTL Savings: %{z:.1f} min<extra></extra>"
                ),
            ))
            fig.update_layout(
                xaxis_title="Time of Day",
                yaxis_title="Distance Bucket (km)",
                plot_bgcolor="rgba(10,10,26,1)",
                paper_bgcolor="rgba(10,10,26,1)",
                font=dict(color="#c0c0e0"),
                height=450,
            )
            st.plotly_chart(fig, use_container_width=True)

            st.caption("🟢 Green = FTL saves time | 🔴 Red = Carting is faster")

    # Decision table
    st.subheader("📋 Decision Matrix Details")
    st.dataframe(decision_matrix, use_container_width=True, height=400)

    # Route type comparison
    st.markdown("---")
    st.subheader("📈 Route Type Performance")

    if edge_df is not None and "pct_ftl" in edge_df.columns:
        col1, col2 = st.columns(2)

        with col1:
            fig_pie = go.Figure(go.Pie(
                labels=["FTL", "Carting"],
                values=[
                    edge_df["pct_ftl"].mean() * 100,
                    edge_df["pct_carting"].mean() * 100,
                ],
                marker_colors=["#10b981", "#ef4444"],
                hole=0.5,
            ))
            fig_pie.update_layout(
                title="Average Route Type Distribution",
                plot_bgcolor="rgba(10,10,26,1)",
                paper_bgcolor="rgba(10,10,26,1)",
                font=dict(color="#c0c0e0"), height=350,
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col2:
            fig_sla = go.Figure()
            ftl_mask = edge_df["dominant_route"] == "FTL"
            carting_mask = edge_df["dominant_route"] == "Carting"

            fig_sla.add_trace(go.Histogram(
                x=edge_df.loc[ftl_mask, "sla_breach_rate"] * 100,
                name="FTL Corridors",
                marker_color="#10b981", opacity=0.7, nbinsx=30,
            ))
            fig_sla.add_trace(go.Histogram(
                x=edge_df.loc[carting_mask, "sla_breach_rate"] * 100,
                name="Carting Corridors",
                marker_color="#ef4444", opacity=0.7, nbinsx=30,
            ))
            fig_sla.update_layout(
                title="SLA Breach Rate Distribution by Route Type",
                xaxis_title="SLA Breach Rate (%)",
                yaxis_title="Number of Corridors",
                barmode="overlay",
                plot_bgcolor="rgba(10,10,26,1)",
                paper_bgcolor="rgba(10,10,26,1)",
                font=dict(color="#c0c0e0"), height=350,
            )
            st.plotly_chart(fig_sla, use_container_width=True)


# ============================================================
# Main App
# ============================================================

def main():
    data = render_sidebar()

    st.title("🚛 Delhivery Network Intelligence")
    st.markdown(
        "<p style='color: #8080a0; margin-top: -10px;'>"
        "Graph-Based Logistics Network Analysis & ETA Optimization</p>",
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "🌐 Network Overview",
        "🔍 Bottleneck Analysis",
        "⏱️ ETA Predictor",
        "🚚 FTL vs Carting",
    ])

    with tab1:
        render_network_overview(data)

    with tab2:
        render_bottleneck_analysis(data)

    with tab3:
        render_eta_predictor(data)

    with tab4:
        render_ftl_advisor(data)


if __name__ == "__main__":
    main()
