"""
Delhivery Graph-Based Network Intelligence — Data Pipeline
==========================================================
Handles data loading, cleaning, feature engineering, and preparation
for graph construction and model training.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import warnings
import sys

warnings.filterwarnings("ignore")

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
import config


def load_raw_data(filepath: Optional[Path] = None) -> pd.DataFrame:
    """Load raw delivery data from CSV."""
    filepath = filepath or config.RAW_DATA_PATH
    print(f"[Pipeline] Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    print(f"[Pipeline] Loaded {len(df):,} rows, {len(df.columns)} columns")
    return df


def parse_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """Parse all timestamp columns into datetime objects."""
    timestamp_cols = ["trip_creation_time", "od_start_time", "od_end_time", "cutoff_timestamp"]
    for col in timestamp_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def extract_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract time-of-day, day-of-week, and other temporal features."""
    # Use od_start_time as the primary timestamp for temporal features
    ts = df["od_start_time"]

    df["hour_of_day"] = ts.dt.hour
    df["day_of_week"] = ts.dt.dayofweek  # 0=Monday, 6=Sunday
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["is_night"] = df["hour_of_day"].apply(
        lambda h: 1 if (h >= 22 or h < 6) else 0
    )
    df["month"] = ts.dt.month

    # Time-of-day bucket
    def _time_bucket(hour):
        for bucket_name, (start, end) in config.TIME_BUCKETS.items():
            if start <= hour < end:
                return bucket_name
        return "night"

    df["time_bucket"] = df["hour_of_day"].apply(_time_bucket)

    return df


def extract_location_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract state/region from facility names."""

    def _extract_state(name):
        if pd.isna(name):
            return "Unknown"
        # Format is like "Anand_VUNagar_DC (Gujarat)"
        if "(" in str(name) and ")" in str(name):
            return str(name).split("(")[-1].replace(")", "").strip()
        return "Unknown"

    df["source_state"] = df["source_name"].apply(_extract_state)
    df["destination_state"] = df["destination_name"].apply(_extract_state)

    # Extract facility type (DC, Hub, etc.) from name
    def _extract_facility_type(name):
        if pd.isna(name):
            return "Unknown"
        name = str(name).upper()
        if "_DC" in name or "_DC " in name:
            return "DC"
        elif "_HUB" in name or "HUB_" in name:
            return "Hub"
        elif "_DPP" in name or "_DPP_" in name:
            return "DPP"
        elif "_PC" in name or "_PC " in name:
            return "PC"
        else:
            return "Other"

    df["source_facility_type"] = df["source_name"].apply(_extract_facility_type)
    df["destination_facility_type"] = df["destination_name"].apply(_extract_facility_type)

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean data: handle nulls, outliers, and invalid values."""
    initial_rows = len(df)

    # Drop rows with null critical fields
    critical_cols = [
        "source_center", "destination_center", "actual_time",
        "osrm_time", "osrm_distance", "route_type"
    ]
    df = df.dropna(subset=critical_cols)

    # Convert numeric columns
    numeric_cols = [
        "actual_time", "osrm_time", "osrm_distance",
        "actual_distance_to_destination", "segment_actual_time",
        "segment_osrm_time", "segment_osrm_distance",
        "start_scan_to_end_scan", "factor", "segment_factor",
        "cutoff_factor"
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Filter outliers
    df = df[df["actual_time"] >= config.MIN_ACTUAL_TIME]
    df = df[df["actual_time"] <= config.MAX_ACTUAL_TIME]
    df = df[df["osrm_time"] >= config.MIN_OSRM_TIME]

    # Remove self-loops (source == destination)
    df = df[df["source_center"] != df["destination_center"]]

    removed = initial_rows - len(df)
    print(f"[Pipeline] Cleaned: removed {removed:,} rows ({removed/initial_rows*100:.1f}%)")
    print(f"[Pipeline] Remaining: {len(df):,} rows")

    return df.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer features for modeling and graph construction."""

    # --- Delay metrics ---
    df["delay_ratio"] = df["actual_time"] / df["osrm_time"]
    df["delay_minutes"] = df["actual_time"] - df["osrm_time"]
    df["delay_pct"] = (df["delay_minutes"] / df["osrm_time"]) * 100

    # Segment-level delay metrics
    df["segment_delay_ratio"] = np.where(
        df["segment_osrm_time"] > 0,
        df["segment_actual_time"] / df["segment_osrm_time"],
        np.nan
    )
    df["segment_delay_minutes"] = df["segment_actual_time"] - df["segment_osrm_time"]

    # --- SLA breach flag ---
    df["is_sla_breach"] = (df["delay_ratio"] > config.DELAY_THRESHOLD_RATIO).astype(int)

    # --- Cap extreme delay ratios ---
    df["delay_ratio_capped"] = df["delay_ratio"].clip(upper=config.MAX_DELAY_RATIO)

    # --- Speed features ---
    df["actual_speed"] = np.where(
        df["actual_time"] > 0,
        df["actual_distance_to_destination"] / (df["actual_time"] / 60),
        np.nan
    )
    df["osrm_speed"] = np.where(
        df["osrm_time"] > 0,
        df["osrm_distance"] / (df["osrm_time"] / 60),
        np.nan
    )

    # --- Trip duration in hours ---
    df["actual_time_hours"] = df["actual_time"] / 60
    df["osrm_time_hours"] = df["osrm_time"] / 60

    # --- Route type encoding ---
    df["route_type_encoded"] = (df["route_type"] == "FTL").astype(int)

    # --- Corridor identifier ---
    df["corridor"] = df["source_center"] + " → " + df["destination_center"]

    print(f"[Pipeline] Engineered {len(df.columns)} features")

    return df


def compute_frequency_encodings(df: pd.DataFrame) -> pd.DataFrame:
    """Frequency-encode categorical center columns for modeling."""
    # Source center frequency
    src_freq = df["source_center"].value_counts().to_dict()
    dst_freq = df["destination_center"].value_counts().to_dict()
    corridor_freq = df["corridor"].value_counts().to_dict()

    df["source_center_freq"] = df["source_center"].map(src_freq)
    df["destination_center_freq"] = df["destination_center"].map(dst_freq)
    df["corridor_freq"] = df["corridor"].map(corridor_freq)

    # Log-transform frequencies
    for col in ["source_center_freq", "destination_center_freq", "corridor_freq"]:
        df[f"{col}_log"] = np.log1p(df[col])

    return df


def get_train_test_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split data using the pre-defined 'data' column."""
    train = df[df["data"] == "training"].copy()
    test = df[df["data"] == "testing"].copy()

    # If no explicit split, fall back to random 80/20
    if len(train) == 0 or len(test) == 0:
        from sklearn.model_selection import train_test_split
        train, test = train_test_split(
            df, test_size=0.2, random_state=config.RANDOM_SEED
        )

    print(f"[Pipeline] Train: {len(train):,} | Test: {len(test):,}")
    return train, test


def run_pipeline(filepath: Optional[Path] = None) -> pd.DataFrame:
    """Execute the full data pipeline end-to-end."""
    print("=" * 60)
    print("  DELHIVERY DATA PIPELINE")
    print("=" * 60)

    df = load_raw_data(filepath)
    df = parse_timestamps(df)
    df = extract_temporal_features(df)
    df = extract_location_features(df)
    df = clean_data(df)
    df = engineer_features(df)
    df = compute_frequency_encodings(df)

    # Summary statistics
    print("\n" + "-" * 40)
    print("  PIPELINE SUMMARY")
    print("-" * 40)
    print(f"  Total rows:            {len(df):,}")
    print(f"  Unique source centers: {df['source_center'].nunique()}")
    print(f"  Unique dest centers:   {df['destination_center'].nunique()}")
    print(f"  Unique corridors:      {df['corridor'].nunique()}")
    print(f"  Route types:           {df['route_type'].value_counts().to_dict()}")
    print(f"  SLA breach rate:       {df['is_sla_breach'].mean()*100:.1f}%")
    print(f"  Median delay ratio:    {df['delay_ratio'].median():.3f}")
    print(f"  Mean actual time:      {df['actual_time'].mean():.1f} min")
    print(f"  Mean OSRM time:        {df['osrm_time'].mean():.1f} min")
    print("-" * 40)

    return df


if __name__ == "__main__":
    df = run_pipeline()
    # Save processed data
    output_path = config.OUTPUT_DIR / "processed_data.parquet"
    df.to_parquet(output_path, index=False)
    print(f"\n[Pipeline] Saved processed data to {output_path}")
