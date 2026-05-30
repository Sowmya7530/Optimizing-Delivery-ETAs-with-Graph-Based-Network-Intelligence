"""
Delhivery Graph-Based Network Intelligence — Graph Embeddings (Node2Vec)
=======================================================================
Generates Node2Vec embeddings for all facilities in the logistics graph.
These embeddings capture structural position — central connectors vs
leaf nodes vs dense cluster members.
"""

import numpy as np
import torch
import networkx as nx
from pathlib import Path
from typing import Dict, Optional
import sys
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))
import config


def train_node2vec_embeddings(
    G: nx.DiGraph,
    params: Optional[Dict] = None,
    device: str = None,
) -> Dict[str, np.ndarray]:
    """
    Train Node2Vec embeddings on the logistics graph.
    
    Args:
        G: NetworkX directed graph
        params: Override default hyperparameters from config
        device: 'cuda' or 'cpu'
    
    Returns:
        Dictionary mapping center_id → embedding vector (numpy array)
    """
    from torch_geometric.nn import Node2Vec as PyGNode2Vec
    from torch_geometric.utils import from_networkx

    print("\n" + "=" * 60)
    print("  NODE2VEC EMBEDDING TRAINING")
    print("=" * 60)

    p = params or config.NODE2VEC_PARAMS

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Node2Vec] Device: {device}")

    # Convert NetworkX → PyG edge_index
    nodes = list(G.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodes)}

    edges = list(G.edges())
    if len(edges) == 0:
        print("[Node2Vec] WARNING: Graph has no edges!")
        return {}

    edge_index = torch.tensor(
        [[node_to_idx[u], node_to_idx[v]] for u, v in edges],
        dtype=torch.long,
    ).t().contiguous()

    num_nodes = len(nodes)
    print(f"[Node2Vec] Nodes: {num_nodes}, Edges: {len(edges)}")

    # Initialize Node2Vec
    model = PyGNode2Vec(
        edge_index,
        embedding_dim=p["embedding_dim"],
        walk_length=p["walk_length"],
        context_size=p["context_size"],
        walks_per_node=p["walks_per_node"],
        num_negative_samples=p["num_negative_samples"],
        p=p["p"],
        q=p["q"],
        num_nodes=num_nodes,
        sparse=True,
    ).to(device)

    loader = model.loader(batch_size=p["batch_size"], shuffle=True, num_workers=0)
    optimizer = torch.optim.SparseAdam(model.parameters(), lr=p["learning_rate"])

    # Training loop
    print(f"[Node2Vec] Training for {p['epochs']} epochs...")
    model.train()

    best_loss = float("inf")
    for epoch in range(1, p["epochs"] + 1):
        total_loss = 0
        for pos_rw, neg_rw in loader:
            optimizer.zero_grad()
            loss = model.loss(pos_rw.to(device), neg_rw.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        if epoch % 20 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{p['epochs']}: Loss = {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss

    print(f"[Node2Vec] Training complete. Best loss: {best_loss:.4f}")

    # Extract embeddings
    model.eval()
    with torch.no_grad():
        embeddings = model.embedding.weight.cpu().numpy()

    # Map back to center_ids
    embedding_dict = {}
    for node, idx in node_to_idx.items():
        embedding_dict[node] = embeddings[idx]

    print(f"[Node2Vec] Generated {len(embedding_dict)} embeddings "
          f"(dim={p['embedding_dim']})")

    return embedding_dict


def save_embeddings(
    embedding_dict: Dict[str, np.ndarray],
    save_path: Path = None,
) -> None:
    """Save embeddings to disk."""
    save_path = save_path or config.EMBEDDINGS_DIR / "node2vec_embeddings.npz"
    
    # Convert to arrays
    keys = list(embedding_dict.keys())
    values = np.array([embedding_dict[k] for k in keys])

    np.savez(str(save_path), keys=np.array(keys, dtype=object), values=values)
    print(f"[Node2Vec] Saved embeddings to {save_path}")


def load_embeddings(
    load_path: Path = None,
) -> Dict[str, np.ndarray]:
    """Load embeddings from disk."""
    load_path = load_path or config.EMBEDDINGS_DIR / "node2vec_embeddings.npz"

    data = np.load(str(load_path), allow_pickle=True)
    keys = data["keys"]
    values = data["values"]

    embedding_dict = {str(k): v for k, v in zip(keys, values)}
    print(f"[Node2Vec] Loaded {len(embedding_dict)} embeddings from {load_path}")
    return embedding_dict


if __name__ == "__main__":
    import pickle
    from data_pipeline import run_pipeline
    from graph_builder import build_full_graph

    df = run_pipeline()
    G, node_df, edge_df = build_full_graph(df)

    embeddings = train_node2vec_embeddings(G)
    save_embeddings(embeddings)
