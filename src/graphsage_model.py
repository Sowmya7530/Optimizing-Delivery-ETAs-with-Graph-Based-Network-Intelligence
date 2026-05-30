"""
Delhivery Graph-Based Network Intelligence — GraphSAGE ETA Model
================================================================
A Graph Neural Network model using GraphSAGE (SAGEConv) layers to
predict delivery ETAs by leveraging the logistics network structure.

Architecture:
  Node features + Node2Vec embeddings
  → SAGEConv layers (message passing over logistics graph)
  → Source/Destination node embedding lookup
  → Concatenation with edge/trip features
  → MLP head → Predicted actual_time
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path
from typing import Tuple, Dict, Optional, List
import sys
import warnings
import time

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))
import config


# ==============================================================
# GraphSAGE Model Definition
# ==============================================================

class GraphSAGEEncoder(nn.Module):
    """
    GraphSAGE encoder that produces node embeddings by aggregating
    information from neighbors in the logistics network.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        out_channels: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        from torch_geometric.nn import SAGEConv

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.num_layers = num_layers
        self.dropout = dropout

        # First layer
        self.convs.append(SAGEConv(in_channels, hidden_channels, aggr="mean"))
        self.bns.append(nn.BatchNorm1d(hidden_channels))

        # Middle layers
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels, aggr="mean"))
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        # Last layer
        if num_layers > 1:
            self.convs.append(SAGEConv(hidden_channels, out_channels, aggr="mean"))
            self.bns.append(nn.BatchNorm1d(out_channels))

    def forward(self, x, edge_index):
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            x = conv(x, edge_index)
            x = bn(x)
            if i < self.num_layers - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
            else:
                x = F.relu(x)
        return x


class ETAPredictionHead(nn.Module):
    """
    MLP head that takes concatenated source+destination node embeddings
    plus edge/trip features and predicts actual_time.
    """

    def __init__(self, input_dim: int, hidden_dims: List[int] = None):
        super().__init__()
        hidden_dims = hidden_dims or [128, 64, 32]

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(0.2),
            ])
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x).squeeze(-1)


class GraphSAGEETAModel(nn.Module):
    """
    Full GraphSAGE-based ETA prediction model.
    
    Flow:
    1. GraphSAGE encoder processes all node features via message passing
    2. For each trip, look up source and destination node embeddings
    3. Concatenate with edge-level trip features
    4. Pass through MLP head to predict actual_time
    """

    def __init__(
        self,
        node_feature_dim: int,
        edge_feature_dim: int,
        hidden_channels: int = 128,
        sage_out_channels: int = 64,
        num_sage_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.encoder = GraphSAGEEncoder(
            in_channels=node_feature_dim,
            hidden_channels=hidden_channels,
            out_channels=sage_out_channels,
            num_layers=num_sage_layers,
            dropout=dropout,
        )

        # MLP input: source embedding + destination embedding + edge features
        mlp_input_dim = sage_out_channels * 2 + edge_feature_dim

        self.prediction_head = ETAPredictionHead(
            input_dim=mlp_input_dim,
            hidden_dims=[128, 64, 32],
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        src_indices: torch.Tensor,
        dst_indices: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            node_features: [num_nodes, node_feature_dim] — all node features
            edge_index:    [2, num_graph_edges] — graph structure
            src_indices:   [batch_size] — source node indices for each trip
            dst_indices:   [batch_size] — destination node indices for each trip
            edge_features: [batch_size, edge_feature_dim] — trip-level features
        
        Returns:
            predictions: [batch_size] — predicted actual_time
        """
        # 1. Encode all nodes via GraphSAGE
        node_embeddings = self.encoder(node_features, edge_index)

        # 2. Look up source and destination embeddings for each trip
        src_emb = node_embeddings[src_indices]
        dst_emb = node_embeddings[dst_indices]

        # 3. Concatenate with edge features
        combined = torch.cat([src_emb, dst_emb, edge_features], dim=-1)

        # 4. Predict
        return self.prediction_head(combined)


# ==============================================================
# Data Preparation for GraphSAGE
# ==============================================================

# Trip-level features to use alongside graph embeddings
EDGE_FEATURES = [
    "osrm_time",
    "osrm_distance",
    "actual_distance_to_destination",
    "route_type_encoded",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "is_night",
    "segment_osrm_time",
    "segment_osrm_distance",
    "cutoff_factor",
    "start_scan_to_end_scan",
]


def prepare_graphsage_data(
    df: pd.DataFrame,
    node_to_idx: Dict[str, int],
    node_features: torch.Tensor,
    edge_index: torch.Tensor,
    node_embeddings_dict: Optional[Dict[str, np.ndarray]] = None,
    embedding_dim: int = 64,
) -> Dict[str, torch.Tensor]:
    """
    Prepare tensors for GraphSAGE training.
    
    If node_embeddings_dict is provided (from Node2Vec), append them
    to the node features.
    """
    # Build node feature matrix (potentially augmented with Node2Vec)
    if node_embeddings_dict is not None:
        num_nodes = node_features.shape[0]
        idx_to_node = {v: k for k, v in node_to_idx.items()}

        n2v_matrix = np.zeros((num_nodes, embedding_dim))
        for idx in range(num_nodes):
            node_id = idx_to_node[idx]
            if node_id in node_embeddings_dict:
                n2v_matrix[idx] = node_embeddings_dict[node_id]

        n2v_tensor = torch.tensor(n2v_matrix, dtype=torch.float)
        augmented_features = torch.cat([node_features, n2v_tensor], dim=-1)
    else:
        augmented_features = node_features

    # Map trips to node indices
    src_indices = []
    dst_indices = []
    valid_mask = []

    for _, row in df.iterrows():
        src = row["source_center"]
        dst = row["destination_center"]
        if src in node_to_idx and dst in node_to_idx:
            src_indices.append(node_to_idx[src])
            dst_indices.append(node_to_idx[dst])
            valid_mask.append(True)
        else:
            valid_mask.append(False)

    valid_df = df[valid_mask].copy()

    # Edge/trip features
    edge_feat_cols = [c for c in EDGE_FEATURES if c in valid_df.columns]
    edge_feats = valid_df[edge_feat_cols].fillna(0).values

    # Target
    targets = valid_df["actual_time"].values

    return {
        "node_features": augmented_features,
        "edge_index": edge_index,
        "src_indices": torch.tensor(src_indices, dtype=torch.long),
        "dst_indices": torch.tensor(dst_indices, dtype=torch.long),
        "edge_features": torch.tensor(edge_feats, dtype=torch.float),
        "targets": torch.tensor(targets, dtype=torch.float),
        "valid_df": valid_df,
        "edge_feature_cols": edge_feat_cols,
        "node_feature_dim": augmented_features.shape[1],
        "edge_feature_dim": len(edge_feat_cols),
    }


# ==============================================================
# Training Loop
# ==============================================================

def train_graphsage_model(
    train_data: Dict[str, torch.Tensor],
    test_data: Dict[str, torch.Tensor],
    params: Optional[Dict] = None,
    device: str = None,
) -> Tuple[GraphSAGEETAModel, Dict[str, float], np.ndarray]:
    """
    Train the GraphSAGE ETA model.
    
    Returns: (model, test_metrics, test_predictions)
    """
    from src.baseline_model import compute_metrics

    print("\n" + "=" * 60)
    print("  GraphSAGE ETA MODEL TRAINING")
    print("=" * 60)

    p = params or config.GRAPHSAGE_PARAMS

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[GraphSAGE] Device: {device}")

    # Initialize model
    model = GraphSAGEETAModel(
        node_feature_dim=train_data["node_feature_dim"],
        edge_feature_dim=train_data["edge_feature_dim"],
        hidden_channels=p["hidden_channels"],
        sage_out_channels=64,
        num_sage_layers=p["num_layers"],
        dropout=p["dropout"],
    ).to(device)

    # Move data to device
    node_features = train_data["node_features"].to(device)
    edge_index = train_data["edge_index"].to(device)

    train_src = train_data["src_indices"].to(device)
    train_dst = train_data["dst_indices"].to(device)
    train_edge_feats = train_data["edge_features"].to(device)
    train_targets = train_data["targets"].to(device)

    test_src = test_data["src_indices"].to(device)
    test_dst = test_data["dst_indices"].to(device)
    test_edge_feats = test_data["edge_features"].to(device)
    test_targets = test_data["targets"].to(device)

    # Normalize edge features
    train_mean = train_edge_feats.mean(dim=0)
    train_std = train_edge_feats.std(dim=0).clamp(min=1e-6)
    train_edge_feats = (train_edge_feats - train_mean) / train_std
    test_edge_feats = (test_edge_feats - train_mean) / train_std

    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=p["learning_rate"],
        weight_decay=p["weight_decay"],
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=p["epochs"], eta_min=1e-6)

    # Huber loss (robust to outliers)
    criterion = nn.HuberLoss(delta=10.0)

    # Training
    num_train = len(train_src)
    batch_size = p["batch_size"]
    best_test_mae = float("inf")
    patience_counter = 0

    print(f"[GraphSAGE] Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"[GraphSAGE] Training for up to {p['epochs']} epochs "
          f"(patience={p['patience']})...\n")

    start_time = time.time()

    for epoch in range(1, p["epochs"] + 1):
        model.train()

        # Mini-batch training
        perm = torch.randperm(num_train, device=device)
        epoch_loss = 0
        num_batches = 0

        for i in range(0, num_train, batch_size):
            batch_idx = perm[i:i + batch_size]

            optimizer.zero_grad()

            preds = model(
                node_features, edge_index,
                train_src[batch_idx],
                train_dst[batch_idx],
                train_edge_feats[batch_idx],
            )

            loss = criterion(preds, train_targets[batch_idx])
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        scheduler.step()

        avg_loss = epoch_loss / num_batches

        # Evaluate every 10 epochs
        if epoch % 10 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                test_preds = model(
                    node_features, edge_index,
                    test_src, test_dst, test_edge_feats,
                ).cpu().numpy()

            test_mae = np.mean(np.abs(test_preds - test_targets.cpu().numpy()))
            lr = scheduler.get_last_lr()[0]

            print(f"  Epoch {epoch:3d}/{p['epochs']}: "
                  f"Loss={avg_loss:.4f}  Test MAE={test_mae:.4f}  LR={lr:.6f}")

            # Early stopping
            if test_mae < best_test_mae:
                best_test_mae = test_mae
                patience_counter = 0
                # Save best model
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1

            if patience_counter >= p["patience"]:
                print(f"\n[GraphSAGE] Early stopping at epoch {epoch}")
                break

    elapsed = time.time() - start_time
    print(f"\n[GraphSAGE] Training complete in {elapsed:.1f}s")

    # Load best model
    model.load_state_dict(best_state)

    # Final evaluation
    model.eval()
    with torch.no_grad():
        test_predictions = model(
            node_features, edge_index,
            test_src, test_dst, test_edge_feats,
        ).cpu().numpy()

    test_metrics = compute_metrics(
        test_targets.cpu().numpy(), test_predictions
    )

    print(f"\n[GraphSAGE] Final Test Metrics:")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    # Save model
    model_path = config.MODELS_DIR / "graphsage_model.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "node_feature_dim": train_data["node_feature_dim"],
        "edge_feature_dim": train_data["edge_feature_dim"],
        "train_mean": train_mean.cpu(),
        "train_std": train_std.cpu(),
    }, str(model_path))
    print(f"[GraphSAGE] Model saved to {model_path}")

    return model, test_metrics, test_predictions


if __name__ == "__main__":
    print("Run via model_benchmark.py for full training pipeline.")
