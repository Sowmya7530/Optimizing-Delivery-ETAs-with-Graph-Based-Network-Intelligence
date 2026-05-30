"""
Delhivery Graph-Based Network Intelligence — Central Configuration
=================================================================
All project-wide constants, file paths, hyperparameters, and thresholds.
"""

import os
from pathlib import Path

# ============================================================
# Paths
# ============================================================
PROJECT_ROOT = Path(__file__).parent.resolve()
DATA_DIR = PROJECT_ROOT
RAW_DATA_PATH = DATA_DIR / "delivery_data.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
MODELS_DIR = OUTPUT_DIR / "models"
EMBEDDINGS_DIR = OUTPUT_DIR / "embeddings"
DELIVERABLES_DIR = PROJECT_ROOT / "deliverables"

# Create directories
for d in [OUTPUT_DIR, FIGURES_DIR, MODELS_DIR, EMBEDDINGS_DIR, DELIVERABLES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ============================================================
# Random Seed
# ============================================================
RANDOM_SEED = 42

# ============================================================
# Data Pipeline
# ============================================================
# Time-of-day buckets
TIME_BUCKETS = {
    "night":    (0, 6),    # 00:00 - 05:59
    "morning":  (6, 12),   # 06:00 - 11:59
    "afternoon":(12, 18),  # 12:00 - 17:59
    "evening":  (18, 24),  # 18:00 - 23:59
}

# Outlier thresholds for data cleaning
MAX_DELAY_RATIO = 10.0      # Trips with delay_ratio > 10x are outliers
MIN_ACTUAL_TIME = 0.5       # Minutes — filter out near-zero actual times
MAX_ACTUAL_TIME = 1440.0    # 24 hours — filter out extreme outliers
MIN_OSRM_TIME = 0.1         # Minutes — filter out near-zero OSRM times

# ============================================================
# Graph Construction
# ============================================================
# Minimum trips on a corridor to include it as an edge
MIN_CORRIDOR_TRIPS = 3

# ============================================================
# Bottleneck Audit
# ============================================================
# Delay threshold: corridors where actual exceeds OSRM by >20%
DELAY_THRESHOLD_RATIO = 1.20

# Number of top bottleneck hubs to surface
TOP_K_BOTTLENECK_HUBS = 5
TOP_K_BOTTLENECK_HUBS_EXTENDED = 20

# Composite bottleneck score weights
BOTTLENECK_WEIGHTS = {
    "betweenness":      0.35,
    "delay_exposure":   0.30,
    "trip_volume":      0.20,
    "sla_breach_rate":  0.15,
}

# ============================================================
# Node2Vec Hyperparameters
# ============================================================
NODE2VEC_PARAMS = {
    "embedding_dim": 64,
    "walk_length": 30,
    "context_size": 10,
    "walks_per_node": 200,
    "num_negative_samples": 1,
    "p": 1.0,   # Return parameter
    "q": 1.0,   # In-out parameter
    "learning_rate": 0.01,
    "epochs": 100,
    "batch_size": 128,
}

# ============================================================
# GraphSAGE Hyperparameters
# ============================================================
GRAPHSAGE_PARAMS = {
    "hidden_channels": 128,
    "num_layers": 2,
    "dropout": 0.3,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "epochs": 150,
    "batch_size": 512,
    "patience": 15,         # Early stopping patience
    "num_neighbors": [15, 10],  # Neighbors per layer for NeighborLoader
    "aggregator": "mean",
}

# ============================================================
# XGBoost Baseline Hyperparameters
# ============================================================
XGBOOST_PARAMS = {
    "n_estimators": 500,
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "early_stopping_rounds": 30,
}

# ============================================================
# Model Evaluation
# ============================================================
# Business metric: % of predictions within this relative error
WITHIN_THRESHOLD = 0.15  # 15%

# ============================================================
# FTL vs Carting Framework
# ============================================================
# Distance buckets for analysis (in km)
DISTANCE_BUCKETS = [0, 20, 50, 100, 200, 500, 1000, float("inf")]
DISTANCE_BUCKET_LABELS = ["0-20", "20-50", "50-100", "100-200", "200-500", "500-1000", "1000+"]

# Cost proxies (relative cost multipliers)
COST_PER_KM = {
    "FTL": 1.0,       # Base cost
    "Carting": 0.65,   # Carting is cheaper per km but slower
}

# ============================================================
# Strategy Memo
# ============================================================
# Revenue at risk per SLA breach (INR)
REVENUE_AT_RISK_PER_BREACH = 100  # ₹100 per breached shipment

# ============================================================
# Streamlit Dashboard
# ============================================================
STREAMLIT_CONFIG = {
    "page_title": "Delhivery Network Intelligence",
    "page_icon": "🚛",
    "layout": "wide",
}
