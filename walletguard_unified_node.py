"""
WALLETGUARD AI: Complete Unified Neural Network Training & Live USSD Simulation Node
Aligned with: "WALLETGUARD AI: Memory-Bounded Inductive Graph Representation Learning
for Real-Time Mobile Money Fraud Detection" (ISBAT University, Nov 2026)

Features:
1. Automatic Dataset Loader (`load_datasets_from_directory`):
   - Scans your local folder (`Unifed Model/` or `./data/`) for `.csv` / `.parquet` files
   - Automatically maps standard PaySim & WalletGuard schemas (`step`, `nameOrig`/`sender`,
     `nameDest`/`receiver`, `type`/`tx_type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`,
     `oldbalanceDest`, `newbalanceDest`, `isFraud`/`is_fraud`)
   - Falls back cleanly to the synthetic Ugandan mobile money generator if no files exist yet
2. Model Artifact Persistence (`walletguard_neural_bundle.pt`):
   - Saves trained neural weights, scaler, isotonic calibrator, and FPR thresholds to disk
   - Loads instantly (<1s) on subsequent FastAPI startups instead of retraining every time
3. Unified End-to-End PyTorch Neural Network (`WalletGuardNeuralNet`):
   - Inductive 2-layer GraphSAGE encoder (`InductiveSAGEConv`) for cold-start & 1-hop wallets
   - Tabular neural branch over the 12 thesis domain features
   - Calibrated supervised classifier + Unsupervised Autoencoder anomaly ranker
4. Complete 9-Stage Pre-Authorization Pipeline + Live Subscriber Provisioning + FastAPI Node
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import glob
import time
import math
import uuid
import heapq
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False


# ==============================================================================
# 0. REPRODUCIBILITY & DETERMINISTIC SEEDING (Section 4.2.6 & 4.5)
# ==============================================================================
def set_global_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# 1. INDUCTIVE GRAPHSAGE LAYER & UNIFIED NEURAL NETWORK (Tiers 1, 3, 4)
# ==============================================================================
class InductiveSAGEConv(nn.Module):
    """
    Pure-PyTorch Inductive GraphSAGE Mean-Aggregator Layer (Hamilton et al., 2017):
    h_v^{(k)} = W_self * h_v^{(k-1)} + W_neigh * MEAN({h_u^{(k-1)} : u in N(v)})
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.lin_self = nn.Linear(in_channels, out_channels, bias=True)
        self.lin_neigh = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = x.size(0)
        self_part = self.lin_self(x)
        if edge_index.numel() == 0:
            return self_part

        src, dst = edge_index[0], edge_index[1]
        all_src = torch.cat([src, dst], dim=0)
        all_dst = torch.cat([dst, src], dim=0)

        agg = torch.zeros((num_nodes, x.size(1)), dtype=x.dtype, device=x.device)
        deg = torch.zeros((num_nodes, 1), dtype=x.dtype, device=x.device)

        agg.index_add_(0, all_dst, x[all_src])
        ones = torch.ones((all_dst.size(0), 1), dtype=x.dtype, device=x.device)
        deg.index_add_(0, all_dst, ones)

        mean_neigh = agg / deg.clamp(min=1.0)
        return self_part + self.lin_neigh(mean_neigh)


class WalletGuardNeuralNet(nn.Module):
    """
    Unified End-to-End Neural Network:
    - Inductive 2-layer GraphSAGE encoder (32-dim embeddings)
    - Tabular MLP branch (12 thesis domain features)
    - Supervised Classification Head -> calibrated fraud probability P
    - Unsupervised Autoencoder Head -> reconstruction anomaly rank r in [0, 1]
    """
    def __init__(self, node_feat_dim: int = 4, tabular_dim: int = 12, hidden_dim: int = 32):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.sage1 = InductiveSAGEConv(node_feat_dim, hidden_dim)
        self.sage2 = InductiveSAGEConv(hidden_dim, hidden_dim)

        self.tab_net = nn.Sequential(
            nn.Linear(tabular_dim, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Dropout(0.15)
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 32, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 1)
        )

        input_total = hidden_dim * 2 + tabular_dim  # 32 + 32 + 12 = 76
        self.ae_encoder = nn.Sequential(
            nn.Linear(input_total, 32),
            nn.ReLU(),
            nn.Linear(32, 12)
        )
        self.ae_decoder = nn.Sequential(
            nn.Linear(12, 32),
            nn.ReLU(),
            nn.Linear(32, input_total)
        )

    def encode_graph(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return torch.zeros((x.size(0), self.hidden_dim), device=x.device, dtype=x.dtype)
        h = F.relu(self.sage1(x, edge_index))
        h = self.sage2(h, edge_index)
        return h

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        sender_idx: torch.Tensor,
        receiver_idx: torch.Tensor,
        tabular_scaled: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        node_embs = self.encode_graph(x, edge_index)
        s_emb = node_embs[sender_idx]
        r_emb = node_embs[receiver_idx]

        t_hidden = self.tab_net(tabular_scaled)
        cls_in = torch.cat([s_emb, r_emb, t_hidden], dim=-1)
        logit = self.classifier(cls_in).squeeze(-1)

        ae_in = torch.cat([s_emb, r_emb, tabular_scaled], dim=-1)
        recon = self.ae_decoder(self.ae_encoder(ae_in))
        recon_error = torch.mean((ae_in - recon) ** 2, dim=-1)

        return logit, recon_error


# ==============================================================================
# 2. DATASET LOADER (Reads CSV/Parquet files in your `Unifed Model` folder)
# ==============================================================================
def _pick_column(df: pd.DataFrame, candidates: List[str], default: Any = None, required: bool = False) -> pd.Series:
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return df[lower_map[cand.lower()]]
    if required:
        raise ValueError(f"Required column missing. Tried {candidates}, found columns: {list(df.columns)}")
    return pd.Series([default] * len(df), index=df.index)


def load_datasets_from_directory(data_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Scans `data_dir` (defaults to the directory containing this script, e.g., `Unifed Model/`)
    and any `data/` or `datasets/` subfolders for `.csv` or `.parquet` files.
    Automatically normalizes PaySim & WalletGuard column conventions into chronological records.
    """
    base_dir = Path(data_dir) if data_dir else Path(__file__).resolve().parent
    search_patterns = [
        str(base_dir / "*.csv"),
        str(base_dir / "*.parquet"),
        str(base_dir / "data" / "*.csv"),
        str(base_dir / "data" / "*.parquet"),
        str(base_dir / "datasets" / "*.csv"),
        str(base_dir / "datasets" / "*.parquet"),
    ]
    files = sorted({f for pat in search_patterns for f in glob.glob(pat)})
    # Ignore any exported output/log CSVs if present
    files = [f for f in files if not Path(f).name.startswith(("audit_", "predictions_", "metrics_"))]

    if not files:
        print(f"[Dataset Loader] No CSV/Parquet files found in '{base_dir}'. Using built-in synthetic stream...")
        return generate_synthetic_momo_stream(num_tx=12000, seed=42)

    frames = []
    for fpath in files:
        print(f"[Dataset Loader] Reading dataset file: {Path(fpath).name}")
        df = pd.read_parquet(fpath) if fpath.endswith(".parquet") else pd.read_csv(fpath)
        if len(df) == 0:
            continue

        norm = pd.DataFrame(index=df.index)
        norm["tx_id"] = _pick_column(df, ["tx_id", "transaction_id", "id"], default=None)
        if norm["tx_id"].isna().all():
            norm["tx_id"] = [f"{Path(fpath).stem}-TX-{i:06d}" for i in range(len(df))]

        norm["step"] = pd.to_numeric(_pick_column(df, ["step", "time_step", "timestep"], default=1), errors="coerce").fillna(1).astype(int)
        norm["sender"] = _pick_column(df, ["sender", "sender_id", "nameOrig", "origin", "from_wallet"], required=True).astype(str)
        norm["receiver"] = _pick_column(df, ["receiver", "receiver_id", "nameDest", "destination", "to_wallet"], required=True).astype(str)
        norm["tx_type"] = _pick_column(df, ["tx_type", "type", "transaction_type"], default="TRANSFER").astype(str).str.upper()
        norm["amount"] = pd.to_numeric(_pick_column(df, ["amount", "tx_amount", "value"], required=True), errors="coerce").fillna(0.0)

        norm["sender_bal_before"] = pd.to_numeric(_pick_column(df, ["sender_bal_before", "oldbalanceOrg", "oldbalanceOrig", "sender_old_balance"], default=0.0), errors="coerce").fillna(0.0)
        norm["sender_bal_after"] = pd.to_numeric(_pick_column(df, ["sender_bal_after", "newbalanceOrig", "newbalanceOrg", "sender_new_balance"], default=0.0), errors="coerce").fillna(0.0)
        norm["receiver_bal_before"] = pd.to_numeric(_pick_column(df, ["receiver_bal_before", "oldbalanceDest", "receiver_old_balance"], default=0.0), errors="coerce").fillna(0.0)
        norm["receiver_bal_after"] = pd.to_numeric(_pick_column(df, ["receiver_bal_after", "newbalanceDest", "receiver_new_balance"], default=0.0), errors="coerce").fillna(0.0)

        s_agent_col = _pick_column(df, ["sender_is_agent", "is_agent_sender"], default=None)
        if s_agent_col.isna().all():
            norm["sender_is_agent"] = norm["sender"].str.startswith(("A", "M", "AGT")).astype(int)
        else:
            norm["sender_is_agent"] = pd.to_numeric(s_agent_col, errors="coerce").fillna(0).astype(int)

        r_agent_col = _pick_column(df, ["receiver_is_agent", "is_agent_receiver"], default=None)
        if r_agent_col.isna().all():
            norm["receiver_is_agent"] = (
                norm["receiver"].str.startswith(("A", "M", "AGT")) | (norm["tx_type"] == "CASH_OUT")
            ).astype(int)
        else:
            norm["receiver_is_agent"] = pd.to_numeric(r_agent_col, errors="coerce").fillna(0).astype(int)

        norm["is_fraud"] = pd.to_numeric(_pick_column(df, ["is_fraud", "isFraud", "fraud", "label", "target"], required=True), errors="coerce").fillna(0).astype(int)
        norm["scenario"] = _pick_column(df, ["scenario", "fraud_type", "attack_type"], default="DATASET").astype(str)
        frames.append(norm)

    combined = pd.concat(frames, ignore_index=True)
    # Sort strictly chronologically so temporal splits and prior_tx_count are 100% causal
    combined = combined.sort_values(by=["step"], kind="mergesort").reset_index(drop=True)

    # Normalize step range to [1..150] if dataset uses a different step scale (e.g. PaySim 1..743)
    min_s, max_s = int(combined["step"].min()), int(combined["step"].max())
    if max_s > min_s and (max_s > 200 or max_s < 50):
        combined["step"] = (1 + np.floor(((combined["step"] - min_s) / (max_s - min_s)) * 149.999)).astype(int)

    # Compute causal cumulative prior transaction count per sender
    combined["sender_prior_tx"] = combined.groupby("sender").cumcount()

    print(
        f"[Dataset Loader] Loaded {len(combined):,} total transactions "
        f"({int(combined['is_fraud'].sum()):,} fraud, {combined['sender'].nunique():,} unique senders) "
        f"across steps {combined['step'].min()}..{combined['step'].max()}."
    )
    return combined.to_dict(orient="records")


def generate_synthetic_momo_stream(num_tx: int = 12000, seed: int = 42) -> List[Dict[str, Any]]:
    """Fallback synthetic stream generator (used only if no dataset files are in the folder)."""
    rng = np.random.default_rng(seed)
    num_wallets = 2500
    wallets = {
        f"W{i:05d}": {
            "balance": float(rng.uniform(50_000, 1_500_000)),
            "is_agent": 1 if i < 150 else 0,
            "prior_tx_count": 0
        }
        for i in range(num_wallets)
    }
    wallet_ids = list(wallets.keys())
    agent_ids = wallet_ids[:150]
    user_ids = wallet_ids[150:]
    mule_collectors = user_ids[200:220]

    records = []
    for i in range(num_tx):
        step = int(1 + (i / num_tx) * 150)
        is_fraud = 0
        scenario = "NORMAL"

        roll = rng.random()
        if roll < 0.012:
            is_fraud = 1
            scenario = "ESTABLISHED_WALLET_TAKEOVER"
            sender = str(rng.choice(user_ids[:900]))
            receiver = str(rng.choice(user_ids[1800:]))
            tx_type = "TRANSFER"
            s_bal = max(wallets[sender]["balance"], float(rng.uniform(400_000, 1_800_000)))
            wallets[sender]["balance"] = s_bal
            amount = round(s_bal * float(rng.uniform(0.93, 0.99)), 2)
        elif roll < 0.022:
            is_fraud = 1
            scenario = "SIM_SWAP_CASCADE"
            sender = str(rng.choice(user_ids))
            receiver = str(rng.choice(agent_ids))
            tx_type = "CASH_OUT"
            s_bal = max(wallets[sender]["balance"], float(rng.uniform(300_000, 1_200_000)))
            wallets[sender]["balance"] = s_bal
            amount = round(s_bal * float(rng.uniform(0.95, 1.0)), 2)
        elif roll < 0.030:
            is_fraud = 1
            scenario = "MULE_FAN_OUT"
            if rng.random() < 0.5:
                sender = str(rng.choice(user_ids[400:1200]))
                receiver = str(rng.choice(mule_collectors))
            else:
                sender = str(rng.choice(mule_collectors))
                receiver = str(rng.choice(agent_ids))
            tx_type = "CASH_OUT" if wallets[receiver]["is_agent"] else "TRANSFER"
            s_bal = max(wallets[sender]["balance"], float(rng.uniform(150_000, 500_000)))
            wallets[sender]["balance"] = s_bal
            amount = round(float(rng.uniform(45_000, 95_000)), 2)
        elif roll < 0.035:
            is_fraud = 1
            scenario = "AGENT_FLOAT_MANIPULATION"
            sender = str(rng.choice(agent_ids))
            receiver = str(rng.choice(user_ids[:500]))
            tx_type = "CASH_OUT"
            s_bal = max(wallets[sender]["balance"], float(rng.uniform(800_000, 2_500_000)))
            wallets[sender]["balance"] = s_bal
            amount = round(s_bal * float(rng.uniform(0.85, 0.98)), 2)
        else:
            sender = str(rng.choice(user_ids))
            receiver = str(rng.choice(agent_ids if rng.random() < 0.3 else user_ids))
            if receiver == sender:
                receiver = user_ids[(user_ids.index(sender) + 1) % len(user_ids)]
            tx_type = "CASH_OUT" if wallets[receiver]["is_agent"] else "TRANSFER"
            s_bal = max(wallets[sender]["balance"], 20_000.0)
            wallets[sender]["balance"] = s_bal
            amount = round(min(s_bal * float(rng.uniform(0.05, 0.45)), float(rng.uniform(5_000, 250_000))), 2)

        r_bal = wallets[receiver]["balance"]
        s_after = round(max(0.0, s_bal - amount), 2)
        r_after = round(r_bal + amount, 2)

        records.append({
            "tx_id": f"TX-{i:06d}",
            "step": step,
            "sender": sender,
            "receiver": receiver,
            "tx_type": tx_type,
            "amount": amount,
            "sender_bal_before": s_bal,
            "sender_bal_after": s_after,
            "receiver_bal_before": r_bal,
            "receiver_bal_after": r_after,
            "sender_is_agent": wallets[sender]["is_agent"],
            "receiver_is_agent": wallets[receiver]["is_agent"],
            "sender_prior_tx": wallets[sender]["prior_tx_count"],
            "is_fraud": is_fraud,
            "scenario": scenario
        })

        wallets[sender]["balance"] = s_after
        wallets[receiver]["balance"] = r_after
        wallets[sender]["prior_tx_count"] += 1

    return records


# ==============================================================================
# 3. FEATURE ENGINEERING (12 Tabular Features - Section 3.3.4)
# ==============================================================================
def compute_12_tabular_features(
    amount: float,
    s_bal_before: float,
    s_bal_after: float,
    r_bal_before: float,
    r_bal_after: float,
    s_is_agent: int,
    r_is_agent: int,
    s_prior_tx: int
) -> np.ndarray:
    """Computes the exact 12 tabular features specified in Section 3.3.4."""
    s_err = (s_bal_after + amount) - s_bal_before
    r_err = (r_bal_before + amount) - r_bal_after
    ratio = amount / max(s_bal_before, 1.0)
    drain_flag = 1.0 if (s_bal_before > 0.0 and ratio >= 0.92) else 0.0

    return np.array([
        math.log1p(max(0.0, amount)),
        math.log1p(max(0.0, s_bal_before)),
        math.log1p(max(0.0, s_bal_after)),
        math.log1p(max(0.0, r_bal_before)),
        math.log1p(max(0.0, r_bal_after)),
        s_err / 1e5,
        r_err / 1e5,
        min(ratio, 5.0),
        drain_flag,
        float(s_is_agent),
        float(r_is_agent),
        math.log1p(float(s_prior_tx))
    ], dtype=np.float32)


# ==============================================================================
# 4. LIGHTWEIGHT CAUSAL GRAPH STORE & DEEPFLUX SAMPLER (Tier 2 - Section 3.4.2)
# ==============================================================================
class CausalTransactionGraph:
    """Fast adjacency store guaranteeing causal edge lookups (step < current_step)."""
    def __init__(self):
        self.out_edges: Dict[str, List[Dict[str, Any]]] = {}
        self.in_edges: Dict[str, List[Dict[str, Any]]] = {}
        self.node_meta: Dict[str, Dict[str, Any]] = {}

    def add_node(self, wallet_id: str, is_agent: int = 0, created_step: int = 0) -> None:
        if wallet_id not in self.node_meta:
            self.node_meta[wallet_id] = {"is_agent": is_agent, "created_step": created_step}
            self.out_edges[wallet_id] = []
            self.in_edges[wallet_id] = []

    def add_edge(self, src: str, dst: str, amount: float, tx_type: str, step: int) -> None:
        self.add_node(src)
        self.add_node(dst)
        edge = {"src": src, "dst": dst, "amount": amount, "tx_type": tx_type, "step": step}
        self.out_edges[src].append(edge)
        self.in_edges[dst].append(edge)

    def degree(self, wallet_id: str) -> int:
        return len(self.out_edges.get(wallet_id, [])) + len(self.in_edges.get(wallet_id, []))


class DeepFluxSampler:
    """
    Memory-Bounded Adaptive Graph Sampler using Financial Reflex Score (FRS):
    FRS(v) = alpha * V(v) + beta * Wr(v) + gamma * P(v)
    Hard memory cap: M = 2,000 nodes max.
    """
    def __init__(
        self,
        alpha: float = 0.45,
        beta: float = 0.30,
        gamma: float = 0.25,
        decay_lambda: float = 0.70,
        frs_prune_threshold: float = 0.25,
        memory_cap_m: int = 2000,
        delta_0: int = 2,
        delta_max: int = 4,
        tau: int = 5
    ):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.decay_lambda = decay_lambda
        self.frs_threshold = frs_prune_threshold
        self.memory_cap_m = memory_cap_m
        self.delta_0 = delta_0
        self.delta_max = delta_max
        self.tau = tau
        self.persistence_memory: Dict[str, float] = {}

    def compute_frs(self, node_id: str, recent_tx_count: int, tx_type: str) -> float:
        v_score = min(1.0, recent_tx_count / 10.0)
        w_r = 0.75 if tx_type == "CASH_OUT" else 0.40
        prev_p = self.persistence_memory.get(node_id, 0.0)
        frs = self.alpha * v_score + self.beta * w_r + self.gamma * prev_p
        self.persistence_memory[node_id] = self.decay_lambda * prev_p + (1.0 - self.decay_lambda) * frs
        return round(frs, 4)

    def sample_subgraph(self, graph: CausalTransactionGraph, root_sender: str, current_step: int) -> Dict[str, Any]:
        if root_sender not in graph.node_meta:
            return {"nodes": [root_sender], "edges": [], "evicted": 0, "cap_reached": False}

        visited = {root_sender: 1.0}
        frontier: List[Tuple[float, str, int]] = [(-1.0, root_sender, 0)]
        edges_collected = []
        evicted_count = 0
        cap_reached = False

        while frontier:
            _, curr, depth = heapq.heappop(frontier)
            allowed_depth = min(self.delta_max, self.delta_0 + (len(frontier) // max(1, self.tau)))
            if depth >= allowed_depth:
                continue

            for edge in graph.out_edges.get(curr, []):
                if edge["step"] >= current_step:
                    continue
                nbr = edge["dst"]
                frs = self.compute_frs(nbr, graph.degree(nbr), edge["tx_type"])
                if frs < self.frs_threshold and depth > 0:
                    continue

                edges_collected.append((curr, nbr, edge["amount"]))
                if nbr not in visited:
                    if len(visited) >= self.memory_cap_m:
                        lowest_node = min(visited, key=visited.get)
                        if frs > visited[lowest_node]:
                            del visited[lowest_node]
                            evicted_count += 1
                        else:
                            cap_reached = True
                            continue
                    visited[nbr] = frs
                    heapq.heappush(frontier, (-frs, nbr, depth + 1))

        return {
            "nodes": list(visited.keys()),
            "edges": edges_collected,
            "evicted": evicted_count,
            "cap_reached": cap_reached
        }


# ==============================================================================
# 5. TRAINING PIPELINE + ARTIFACT SAVING/LOADING
# ==============================================================================
def train_walletguard_neural_model(
    records: List[Dict[str, Any]],
    epochs: int = 25,
    seed: int = 42,
    save_path: Optional[str] = None
) -> Dict[str, Any]:
    set_global_seed(seed)
    device = torch.device("cpu")

    all_wallets = sorted({r["sender"] for r in records} | {r["receiver"] for r in records})
    wallet_to_idx = {w: i for i, w in enumerate(all_wallets)}

    node_feats = np.zeros((len(all_wallets), 4), dtype=np.float32)
    for r in records:
        s_i, r_i = wallet_to_idx[r["sender"]], wallet_to_idx[r["receiver"]]
        node_feats[s_i, 0] = r["sender_is_agent"]
        node_feats[r_i, 0] = r["receiver_is_agent"]
        node_feats[s_i, 3] = 1.0
        node_feats[r_i, 3] = 1.0

    X_tab = np.stack([
        compute_12_tabular_features(
            r["amount"], r["sender_bal_before"], r["sender_bal_after"],
            r["receiver_bal_before"], r["receiver_bal_after"],
            r["sender_is_agent"], r["receiver_is_agent"], r["sender_prior_tx"]
        )
        for r in records
    ])
    y = np.array([r["is_fraud"] for r in records], dtype=np.float32)
    steps = np.array([r["step"] for r in records])
    s_idx = np.array([wallet_to_idx[r["sender"]] for r in records], dtype=np.int64)
    r_idx = np.array([wallet_to_idx[r["receiver"]] for r in records], dtype=np.int64)

    # Temporal Split (Section 3.3.3): Train (1..105), Val (106..127), Test (128..150)
    train_mask = steps <= 105
    val_mask = (steps > 105) & (steps <= 127)
    test_mask = steps > 127

    scaler = StandardScaler()
    X_tab_scaled = np.zeros_like(X_tab)
    X_tab_scaled[train_mask] = scaler.fit_transform(X_tab[train_mask])
    X_tab_scaled[val_mask] = scaler.transform(X_tab[val_mask])
    X_tab_scaled[test_mask] = scaler.transform(X_tab[test_mask])

    train_edges = np.vstack([s_idx[train_mask], r_idx[train_mask]])
    edge_index_train = torch.tensor(train_edges, dtype=torch.long, device=device)
    x_tensor = torch.tensor(node_feats, dtype=torch.float32, device=device)

    model = WalletGuardNeuralNet(node_feat_dim=4, tabular_dim=12, hidden_dim=32).to(device)
    num_pos = max(1.0, float(y[train_mask].sum()))
    num_neg = max(1.0, float((1.0 - y[train_mask]).sum()))
    bce_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([num_neg / num_pos], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)

    t_s = torch.tensor(s_idx[train_mask], dtype=torch.long, device=device)
    t_r = torch.tensor(r_idx[train_mask], dtype=torch.long, device=device)
    t_x = torch.tensor(X_tab_scaled[train_mask], dtype=torch.float32, device=device)
    t_y = torch.tensor(y[train_mask], dtype=torch.float32, device=device)
    normal_train_mask = (t_y == 0)

    print(f"[Trainer] Training unified WalletGuardNeuralNet on {int(train_mask.sum()):,} training rows ({int(num_pos):,} fraud)...")
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits, recon_err = model(x_tensor, edge_index_train, t_s, t_r, t_x)
        loss_cls = bce_loss_fn(logits, t_y)
        loss_ae = recon_err[normal_train_mask].mean()
        loss = loss_cls + 0.10 * loss_ae
        loss.backward()
        optimizer.step()

    # Calibration & Threshold Selection on Validation Split (Steps 106..127)
    model.eval()
    with torch.no_grad():
        _, train_recon = model(x_tensor, edge_index_train, t_s, t_r, t_x)
        train_recon_sorted = np.sort(train_recon.cpu().numpy())

        val_edges = torch.tensor(np.vstack([s_idx[steps <= 127], r_idx[steps <= 127]]), dtype=torch.long)
        v_logits, v_recon = model(
            x_tensor, val_edges,
            torch.tensor(s_idx[val_mask]), torch.tensor(r_idx[val_mask]),
            torch.tensor(X_tab_scaled[val_mask])
        )
        v_raw_prob = torch.sigmoid(v_logits).cpu().numpy()
        v_rank = np.searchsorted(train_recon_sorted, v_recon.cpu().numpy()) / len(train_recon_sorted)

    calibrator = IsotonicRegression(out_of_bounds="clip")
    v_cal_prob = calibrator.fit_transform(v_raw_prob, y[val_mask])

    w_ensemble = 0.95
    v_score = w_ensemble * v_cal_prob + (1.0 - w_ensemble) * v_rank

    legit_v_scores = np.sort(v_score[y[val_mask] == 0])
    step_up_thresh = float(np.quantile(legit_v_scores, 0.95))   # 5.0% validation FPR budget
    freeze_thresh = float(np.quantile(legit_v_scores, 0.995))   # 0.5% validation FPR budget
    if freeze_thresh <= step_up_thresh:
        step_up_thresh = max(step_up_thresh, 0.35)
        freeze_thresh = max(freeze_thresh, 0.70)

    with torch.no_grad():
        all_edges = torch.tensor(np.vstack([s_idx, r_idx]), dtype=torch.long)
        te_logits, te_recon = model(
            x_tensor, all_edges,
            torch.tensor(s_idx[test_mask]), torch.tensor(r_idx[test_mask]),
            torch.tensor(X_tab_scaled[test_mask])
        )
        te_cal_prob = calibrator.transform(torch.sigmoid(te_logits).cpu().numpy())
        te_rank = np.searchsorted(train_recon_sorted, te_recon.cpu().numpy()) / len(train_recon_sorted)
        te_score = w_ensemble * te_cal_prob + (1.0 - w_ensemble) * te_rank

    test_pr_auc = average_precision_score(y[test_mask], te_score)
    print(f"[Trainer] Complete | Test PR-AUC: {test_pr_auc:.4f} | Step-Up Thresh: {step_up_thresh:.4f} | Freeze Thresh: {freeze_thresh:.4f}")

    artifacts = {
        "model": model,
        "scaler": scaler,
        "calibrator": calibrator,
        "train_recon_sorted": train_recon_sorted,
        "w_ensemble": w_ensemble,
        "step_up_thresh": step_up_thresh,
        "freeze_thresh": freeze_thresh,
        "test_pr_auc": float(test_pr_auc)
    }

    if save_path:
        torch.save({
            "model_state_dict": model.state_dict(),
            "scaler": scaler,
            "calibrator": calibrator,
            "train_recon_sorted": train_recon_sorted,
            "w_ensemble": w_ensemble,
            "step_up_thresh": step_up_thresh,
            "freeze_thresh": freeze_thresh,
            "test_pr_auc": float(test_pr_auc)
        }, save_path)
        print(f"[Trainer] Saved unified neural artifact bundle to: {save_path}")

    return artifacts


def load_or_train_artifacts(force_retrain: bool = False) -> Dict[str, Any]:
    base_dir = Path(__file__).resolve().parent
    bundle_path = base_dir / "walletguard_neural_bundle.pt"

    if bundle_path.exists() and not force_retrain:
        print(f"[Startup] Loading saved neural bundle from: {bundle_path.name}")
        ckpt = torch.load(bundle_path, map_location="cpu", weights_only=False)
        model = WalletGuardNeuralNet(node_feat_dim=4, tabular_dim=12, hidden_dim=32)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return {
            "model": model,
            "scaler": ckpt["scaler"],
            "calibrator": ckpt["calibrator"],
            "train_recon_sorted": ckpt["train_recon_sorted"],
            "w_ensemble": ckpt["w_ensemble"],
            "step_up_thresh": ckpt["step_up_thresh"],
            "freeze_thresh": ckpt["freeze_thresh"],
            "test_pr_auc": ckpt["test_pr_auc"]
        }

    records = load_datasets_from_directory(str(base_dir))
    return train_walletguard_neural_model(records, epochs=25, seed=42, save_path=str(bundle_path))


# ==============================================================================
# 6. LIVE PRE-AUTHORIZATION GATEKEEPER ENGINE & MOCK LEDGER (9-Stage Pipeline)
# ==============================================================================
@dataclass
class WalletAccount:
    wallet_id: str
    phone_number: str
    full_name: str
    available_balance: float
    held_balance: float = 0.0
    is_agent: int = 0
    prior_tx_count: int = 0


@dataclass
class PendingChallenge:
    challenge_id: str
    tx_id: str
    sender: str
    receiver: str
    amount: float
    created_at: float
    ttl_seconds: float = 120.0
    status: str = "PENDING"


class WalletGuardLiveNode:
    """
    Production-style inline pre-authorization middleware node.
    Connects directly to your USSD Simulator via REST/WebSocket.
    """
    def __init__(self, artifacts: Dict[str, Any]):
        self.model: WalletGuardNeuralNet = artifacts["model"]
        self.model.eval()
        self.scaler: StandardScaler = artifacts["scaler"]
        self.calibrator: IsotonicRegression = artifacts["calibrator"]
        self.train_recon_sorted: np.ndarray = artifacts["train_recon_sorted"]
        self.w_ensemble: float = artifacts["w_ensemble"]
        self.step_up_thresh: float = artifacts["step_up_thresh"]
        self.freeze_thresh: float = artifacts["freeze_thresh"]

        self.sampler = DeepFluxSampler(memory_cap_m=2000)
        self.ledger: Dict[str, WalletAccount] = {}
        self.graph = CausalTransactionGraph()
        self.processed_tx_ids: set = set()
        self.challenges: Dict[str, PendingChallenge] = {}
        self.audit_log: List[Dict[str, Any]] = []
        self.current_step: int = 151

    def register_subscriber(
        self,
        wallet_id: str,
        phone_number: str,
        full_name: str,
        initial_balance: float,
        is_agent: int = 0
    ) -> WalletAccount:
        """Provisions a brand-new subscriber (cold-start wallet) into the ledger and causal graph."""
        if wallet_id in self.ledger:
            return self.ledger[wallet_id]
        acct = WalletAccount(
            wallet_id=wallet_id,
            phone_number=phone_number,
            full_name=full_name,
            available_balance=float(initial_balance),
            is_agent=int(is_agent),
            prior_tx_count=0
        )
        self.ledger[wallet_id] = acct
        self.graph.add_node(wallet_id, is_agent=is_agent, created_step=self.current_step)
        return acct

    def _resolve_inductive_embeddings(
        self, sender_id: str, receiver_id: str, step: int
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, str]]:
        local_nodes = {sender_id, receiver_id}
        causal_edges = []
        paths = {}

        for target in (sender_id, receiver_id):
            nbrs = []
            for e in self.graph.in_edges.get(target, []):
                if e["step"] < step:
                    nbrs.append((e["src"], target))
            for e in self.graph.out_edges.get(target, []):
                if e["step"] < step:
                    nbrs.append((target, e["dst"]))
            nbrs = nbrs[:10]

            if not nbrs:
                paths[target] = "COLD_START_FALLBACK"
            else:
                paths[target] = "COMPUTED_ON_DEMAND"
                for u, v in nbrs:
                    local_nodes.add(u)
                    local_nodes.add(v)
                    causal_edges.append((u, v))

        node_list = sorted(local_nodes)
        idx_map = {nid: i for i, nid in enumerate(node_list)}
        x_local = torch.zeros((len(node_list), 4), dtype=torch.float32)
        for nid, i in idx_map.items():
            acct = self.ledger.get(nid)
            x_local[i, 0] = float(acct.is_agent) if acct else 0.0
            x_local[i, 3] = 1.0

        if causal_edges:
            edge_tensor = torch.tensor(
                [[idx_map[u], idx_map[v]] for u, v in causal_edges],
                dtype=torch.long
            ).t().contiguous()
        else:
            edge_tensor = torch.empty((2, 0), dtype=torch.long)

        with torch.no_grad():
            embs = self.model.encode_graph(x_local, edge_tensor)

        return embs[idx_map[sender_id]], embs[idx_map[receiver_id]], paths

    def _compute_reason_codes(
        self,
        verdict: str,
        raw_tab: np.ndarray,
        anomaly_rank: float,
        grad_attributions: np.ndarray,
        r_is_agent: int
    ) -> List[Dict[str, Any]]:
        if verdict == "ALLOW":
            return []

        codes = []
        ratio = float(raw_tab[7])
        drain_flag = float(raw_tab[8])
        prior_tx = float(raw_tab[11])

        if drain_flag == 1.0 and ratio >= 0.90 and abs(grad_attributions[8]) > 0.02:
            codes.append({
                "code": "RC_UNCHARACTERISTIC_SWEEP",
                "description": "Complete balance drain detected with supporting attribution",
                "attribution": round(float(grad_attributions[8]), 4)
            })

        if r_is_agent == 1 and (abs(grad_attributions[10]) > 0.01 or ratio >= 0.85):
            codes.append({
                "code": "RC_AGENT_FLOAT_ANOMALY",
                "description": "High-risk cash-out concentration involving agent party",
                "attribution": round(float(grad_attributions[10]), 4)
            })

        if anomaly_rank >= 0.70:
            codes.append({
                "code": "RC_ANOMALOUS_OUTLIER_BEHAVIOR",
                "description": "Unsupervised neural autoencoder outlier rank >= 0.70",
                "anomaly_rank": round(float(anomaly_rank), 4)
            })

        if prior_tx > 1.5 and abs(grad_attributions[11]) > 0.02:
            codes.append({
                "code": "RC_VELOCITY_SPIKE_HIGH",
                "description": "Unusual cumulative transaction velocity spike",
                "attribution": round(float(grad_attributions[11]), 4)
            })

        if not codes:
            codes.append({
                "code": "RC_COMPOSITE_RISK_THRESHOLD",
                "description": f"Combined neural risk score exceeded {verdict} threshold"
            })
        return codes

    def process_ussd_transfer(
        self,
        sender_id: str,
        receiver_id: str,
        amount: float,
        tx_type: str = "TRANSFER",
        tx_id: Optional[str] = None
    ) -> Dict[str, Any]:
        t0 = time.perf_counter_ns()
        stage_timings_ms = {}
        tx_id = tx_id or f"USSD-{uuid.uuid4().hex[:10].upper()}"

        if tx_id in self.processed_tx_ids:
            raise ValueError(f"Duplicate transaction ID rejected (idempotency): {tx_id}")
        if sender_id not in self.ledger or receiver_id not in self.ledger:
            raise KeyError("Sender or receiver wallet not registered in network.")
        if sender_id == receiver_id or amount <= 0:
            raise ValueError("Invalid transfer amount or self-transfer.")

        # --- STAGE 1: USSD Input & Available Balance Check ---
        s_t0 = time.perf_counter_ns()
        sender = self.ledger[sender_id]
        receiver = self.ledger[receiver_id]
        stage_timings_ms["1_ussd_input"] = (time.perf_counter_ns() - s_t0) / 1e6

        if sender.available_balance < amount:
            total_ms = (time.perf_counter_ns() - t0) / 1e6
            return {
                "tx_id": tx_id,
                "verdict": "REJECTED",
                "risk_score": 0.0,
                "reason_codes": [],
                "ledger_outcome": "NOT_ATTEMPTED",
                "ussd_message": "Insufficient Mobile Money balance.",
                "total_latency_ms": round(total_ms, 3),
                "stage_timings_ms": {k: round(v, 3) for k, v in stage_timings_ms.items()}
            }

        # --- STAGE 2: 12 Tabular Feature Engineering ---
        s_t0 = time.perf_counter_ns()
        s_bal_before = sender.available_balance
        r_bal_before = receiver.available_balance
        s_bal_after = round(s_bal_before - amount, 2)
        r_bal_after = round(r_bal_before + amount, 2)

        raw_tab = compute_12_tabular_features(
            amount, s_bal_before, s_bal_after, r_bal_before, r_bal_after,
            sender.is_agent, receiver.is_agent, sender.prior_tx_count
        )
        tab_scaled = self.scaler.transform(raw_tab.reshape(1, -1))
        stage_timings_ms["2_feature_engineering"] = (time.perf_counter_ns() - s_t0) / 1e6

        # --- STAGE 3: DEEPFLUX Bounded Investigation Subgraph ---
        s_t0 = time.perf_counter_ns()
        subgraph_view = self.sampler.sample_subgraph(self.graph, sender_id, self.current_step)
        stage_timings_ms["3_deepflux_sampler"] = (time.perf_counter_ns() - s_t0) / 1e6

        # --- STAGE 4: Inductive GraphSAGE Embedding ---
        s_t0 = time.perf_counter_ns()
        s_emb, r_emb, emb_paths = self._resolve_inductive_embeddings(
            sender_id, receiver_id, self.current_step
        )
        stage_timings_ms["4_graphsage_embedder"] = (time.perf_counter_ns() - s_t0) / 1e6

        # --- STAGE 5: Neural Ensemble Scoring ---
        s_t0 = time.perf_counter_ns()
        tab_tensor = torch.tensor(tab_scaled, dtype=torch.float32, requires_grad=True)
        with torch.enable_grad():
            t_hidden = self.model.tab_net(tab_tensor)
            cls_in = torch.cat([s_emb.unsqueeze(0), r_emb.unsqueeze(0), t_hidden], dim=-1)
            logit = self.model.classifier(cls_in).squeeze()
            raw_prob = float(torch.sigmoid(logit).item())

            ae_in = torch.cat([s_emb.unsqueeze(0), r_emb.unsqueeze(0), tab_tensor], dim=-1)
            recon = self.model.ae_decoder(self.model.ae_encoder(ae_in))
            recon_err = float(torch.mean((ae_in - recon) ** 2).item())

        cal_prob = float(self.calibrator.transform([raw_prob])[0])
        anomaly_rank = float(np.searchsorted(self.train_recon_sorted, recon_err) / len(self.train_recon_sorted))
        risk_score = self.w_ensemble * cal_prob + (1.0 - self.w_ensemble) * anomaly_rank
        stage_timings_ms["5_neural_ensemble"] = (time.perf_counter_ns() - s_t0) / 1e6

        # --- STAGE 6: Decision Gate ---
        s_t0 = time.perf_counter_ns()
        if risk_score < self.step_up_thresh:
            verdict = "ALLOW"
        elif risk_score < self.freeze_thresh:
            verdict = "STEP-UP AUTH"
        else:
            verdict = "FREEZE"
        stage_timings_ms["6_decision_gate"] = (time.perf_counter_ns() - s_t0) / 1e6

        # --- STAGE 7: Feature Attribution & Reason Codes ---
        s_t0 = time.perf_counter_ns()
        reason_codes = []
        if verdict != "ALLOW":
            logit.backward()
            grad_attr = (tab_tensor.grad * tab_tensor).detach().numpy().flatten()
            reason_codes = self._compute_reason_codes(
                verdict, raw_tab, anomaly_rank, grad_attr, receiver.is_agent
            )
        stage_timings_ms["7_explainer_reason_codes"] = (time.perf_counter_ns() - s_t0) / 1e6

        # --- STAGE 8 & 9: Step-Up Challenge & Idempotent Ledger Settlement ---
        s_t0 = time.perf_counter_ns()
        self.processed_tx_ids.add(tx_id)
        challenge_info = None

        if verdict == "ALLOW":
            sender.available_balance = round(sender.available_balance - amount, 2)
            receiver.available_balance = round(receiver.available_balance + amount, 2)
            sender.prior_tx_count += 1
            ledger_outcome = "POSTED"
            ussd_msg = f"Confirmed. UGX {amount:,.0f} sent to {receiver.full_name} ({receiver.phone_number}). Ref: {tx_id}"

            self.graph.add_edge(
                sender_id, receiver_id,
                amount=amount, tx_type=tx_type, step=self.current_step
            )
            self.current_step += 1

        elif verdict == "STEP-UP AUTH":
            sender.available_balance = round(sender.available_balance - amount, 2)
            sender.held_balance = round(sender.held_balance + amount, 2)
            ledger_outcome = "HELD_PENDING_CHALLENGE"
            ch_id = f"CH-{uuid.uuid4().hex[:8].upper()}"
            challenge = PendingChallenge(
                challenge_id=ch_id, tx_id=tx_id,
                sender=sender_id, receiver=receiver_id,
                amount=amount, created_at=time.time()
            )
            self.challenges[ch_id] = challenge
            challenge_info = {"challenge_id": ch_id, "ttl_seconds": 120}
            ussd_msg = f"Approve transfer of UGX {amount:,.0f} to {receiver.full_name}?\n1: Yes\n2: No"

        else:  # FREEZE
            sender.available_balance = round(sender.available_balance - amount, 2)
            sender.held_balance = round(sender.held_balance + amount, 2)
            ledger_outcome = "HELD"
            ussd_msg = f"Transaction could not be completed. Ref: {tx_id}"

        stage_timings_ms["8_9_challenge_and_ledger"] = (time.perf_counter_ns() - s_t0) / 1e6
        total_ms = (time.perf_counter_ns() - t0) / 1e6

        result = {
            "tx_id": tx_id,
            "verdict": verdict,
            "risk_score": round(risk_score, 6),
            "calibrated_prob": round(cal_prob, 6),
            "anomaly_rank": round(anomaly_rank, 6),
            "thresholds": {"step_up": round(self.step_up_thresh, 6), "freeze": round(self.freeze_thresh, 6)},
            "embedding_paths": emb_paths,
            "subgraph_summary": {
                "nodes_expanded": len(subgraph_view["nodes"]),
                "evicted": subgraph_view["evicted"],
                "memory_cap_m": self.sampler.memory_cap_m
            },
            "reason_codes": reason_codes,
            "challenge": challenge_info,
            "ledger_outcome": ledger_outcome,
            "ussd_message": ussd_msg,
            "total_latency_ms": round(total_ms, 3),
            "stage_timings_ms": {k: round(v, 3) for k, v in stage_timings_ms.items()}
        }
        self.audit_log.append(result)
        return result

    def resolve_step_up_challenge(
        self, challenge_id: str, user_choice: str, simulated_elapsed_sec: float = 0.0
    ) -> Dict[str, Any]:
        if challenge_id not in self.challenges:
            raise KeyError("Challenge ID not found.")
        ch = self.challenges[challenge_id]
        if ch.status != "PENDING":
            raise ValueError(f"Challenge already resolved as {ch.status}")

        sender = self.ledger[ch.sender]
        receiver = self.ledger[ch.receiver]
        elapsed = (time.time() - ch.created_at) + simulated_elapsed_sec

        if elapsed > ch.ttl_seconds or user_choice != "1":
            ch.status = "EXPIRED" if elapsed > ch.ttl_seconds else "DECLINED"
            return {
                "challenge_id": challenge_id,
                "status": ch.status,
                "final_verdict": "FREEZE",
                "ledger_outcome": "HELD",
                "ussd_message": f"Transaction could not be completed. Ref: {ch.tx_id}"
            }

        ch.status = "APPROVED"
        sender.held_balance = round(sender.held_balance - ch.amount, 2)
        receiver.available_balance = round(receiver.available_balance + ch.amount, 2)
        sender.prior_tx_count += 1
        self.graph.add_edge(
            ch.sender, ch.receiver,
            amount=ch.amount, tx_type="TRANSFER", step=self.current_step
        )
        self.current_step += 1

        return {
            "challenge_id": challenge_id,
            "status": "APPROVED",
            "final_verdict": "ALLOW",
            "ledger_outcome": "POSTED",
            "ussd_message": f"Confirmed. UGX {ch.amount:,.0f} sent to {receiver.full_name}. Ref: {ch.tx_id}"
        }


# ==============================================================================
# 7. FASTAPI MICROSERVICE NODE (Connects Your USSD Simulator to the AI Engine)
# ==============================================================================
if FASTAPI_AVAILABLE:
    app = FastAPI(title="WALLETGUARD AI Gatekeeper Node", version="2.0-Neural")
    LIVE_NODE: Optional[WalletGuardLiveNode] = None

    class CreateSubscriberRequest(BaseModel):
        wallet_id: str
        phone_number: str
        full_name: str
        initial_balance: float
        is_agent: int = 0

    class USSDTransferRequest(BaseModel):
        sender_id: str
        receiver_id: str
        amount: float
        tx_type: str = "TRANSFER"
        tx_id: Optional[str] = None

    class ChallengeResolveRequest(BaseModel):
        user_choice: str
        simulated_elapsed_sec: float = 0.0

    @app.on_event("startup")
    def startup_load_engine():
        global LIVE_NODE
        artifacts = load_or_train_artifacts(force_retrain=False)
        LIVE_NODE = WalletGuardLiveNode(artifacts)

    @app.post("/api/v1/subscribers")
    def api_create_subscriber(req: CreateSubscriberRequest):
        acct = LIVE_NODE.register_subscriber(
            req.wallet_id, req.phone_number, req.full_name, req.initial_balance, req.is_agent
        )
        return {"status": "CREATED", "account": acct}

    @app.post("/api/v1/ussd/transfer")
    def api_ussd_transfer(req: USSDTransferRequest):
        try:
            return LIVE_NODE.process_ussd_transfer(
                req.sender_id, req.receiver_id, req.amount, req.tx_type, req.tx_id
            )
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    @app.post("/api/v1/challenges/{challenge_id}/resolve")
    def api_resolve_challenge(challenge_id: str, req: ChallengeResolveRequest):
        try:
            return LIVE_NODE.resolve_step_up_challenge(
                challenge_id, req.user_choice, req.simulated_elapsed_sec
            )
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=422, detail=str(exc))


# ==============================================================================
# 8. STANDALONE END-TO-END RUNNER
# ==============================================================================
if __name__ == "__main__":
    print("=== 1. Loading Datasets from Folder & Training Unified Neural Network ===")
    artifacts = load_or_train_artifacts(force_retrain=True)

    print("\n=== 2. Initializing Live WALLETGUARD AI Node ===")
    node = WalletGuardLiveNode(artifacts)

    # Create brand-new subscribers in the USSD network (cold-start wallets!)
    node.register_subscriber("USR_NAKATO", "+256770111222", "Sarah Nakato", 500_000.0, is_agent=0)
    node.register_subscriber("USR_MUKASA", "+256700333444", "David Mukasa", 150_000.0, is_agent=0)
    node.register_subscriber("AGT_KAMPALA", "+256780999000", "Kampala Central Agent", 5_000_000.0, is_agent=1)

    # Warm-up inference pass
    _ = node.process_ussd_transfer("USR_NAKATO", "USR_MUKASA", 25_000.0, "TRANSFER")

    print("\n=== 3. Simulating Live USSD Transfers ===")
    res_normal = node.process_ussd_transfer("USR_MUKASA", "USR_NAKATO", 40_000.0, "TRANSFER")
    print(f"[NORMAL TRANSFER] Verdict: {res_normal['verdict']} | Score: {res_normal['risk_score']} | "
          f"Latency: {res_normal['total_latency_ms']} ms | Paths: {res_normal['embedding_paths']}")

    res_fraud = node.process_ussd_transfer("USR_NAKATO", "AGT_KAMPALA", 480_000.0, "CASH_OUT")
    print(f"[SUSPICIOUS DRAIN] Verdict: {res_fraud['verdict']} | Score: {res_fraud['risk_score']} | "
          f"Latency: {res_fraud['total_latency_ms']} ms | Outcome: {res_fraud['ledger_outcome']}")
    print(f"   USSD Screen: {res_fraud['ussd_message']}")
    print(f"   Audit Reason Codes: {res_fraud['reason_codes']}")
