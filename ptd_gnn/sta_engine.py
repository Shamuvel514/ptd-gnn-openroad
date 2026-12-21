"""Differentiable Topological Static Timing Analysis (STA) & ORFS Timing Parser.

Advancement over Base Paper 1 (PTA-GNN):
1. Replaces isolated edge-MSE delay accumulation with full forward/backward
   topological Arrival Time (AT) and Required Arrival Time (RAT) propagation.
2. Uses smooth LogSumExp (LSE) during PyTorch training so WNS/TNS/slack gradients
   flow directly back into GAT^s (sizing), GAT^b (buffering), and GAT^t.
3. Couples predicted f^RC routing congestion to Elmore wire detour delay, fixing
   Paper 1's post-routing TNS degradation (e.g., ecg +9.22% TNS regression).
"""

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@dataclass
class STASummary:
    wns_ns: float
    tns_ns: float
    nvp: int
    node_at_ns: np.ndarray
    node_rat_ns: np.ndarray
    node_slack_ns: np.ndarray
    critical_edges: List[int]


def topological_sort_dag(
    num_nodes: int,
    edge_index: np.ndarray,
    seq_mask: Optional[np.ndarray] = None,
) -> Tuple[List[int], np.ndarray]:
    """Compute topological order of combinational DAG edges, breaking sequential FF boundaries.

    Args:
        num_nodes: Total cell count.
        edge_index: Array of shape (2, E) with [src, dst].
        seq_mask: Optional boolean mask (num_nodes,) where True marks flip-flops/latches.
                  Outgoing edges from FFs start timing paths (AT=clk_to_q), while incoming
                  edges to FFs terminate timing paths (RAT=T_clk - T_setup).
    Returns:
        (topo_order, comb_edge_mask)
    """
    n_edges = edge_index.shape[1] if edge_index.size > 0 else 0
    comb_mask = np.ones(n_edges, dtype=bool)
    if n_edges == 0:
        return list(range(num_nodes)), comb_mask

    in_deg = np.zeros(num_nodes, dtype=np.int64)
    adj: List[List[int]] = [[] for _ in range(num_nodes)]

    for e_i in range(n_edges):
        u = int(edge_index[0, e_i])
        v = int(edge_index[1, e_i])
        if u == v:
            comb_mask[e_i] = False
            continue
        # Break sequential feedback loops at FF D-pins (incoming to FF terminates stage)
        if seq_mask is not None and seq_mask[v]:
            comb_mask[e_i] = False
            continue
        adj[u].append(v)
        in_deg[v] += 1

    q = deque([i for i in range(num_nodes) if in_deg[i] == 0])
    order: List[int] = []
    visited = np.zeros(num_nodes, dtype=bool)

    while q:
        u = q.popleft()
        order.append(u)
        visited[u] = True
        for v in adj[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                q.append(v)

    # Append any remaining nodes (e.g., combinational loops) safely
    if len(order) < num_nodes:
        for i in range(num_nodes):
            if not visited[i]:
                order.append(i)

    return order, comb_mask


def compute_congestion_detour_delays(
    base_arc_delays_ns: np.ndarray,
    edge_index: np.ndarray,
    edge_lengths_um: np.ndarray,
    rc_prob_map: Optional[np.ndarray],
    node_gcell: Optional[np.ndarray],
    detour_beta: float = 0.45,
    wire_delay_per_um_ns: float = 0.0018,
) -> np.ndarray:
    """Inflate wire arc delay along edges traversing predicted RC hotspot gcells.

    Models quadratic-like Elmore + detour impact:
        delay'(e) = base_delay(e) + wire_delay_per_um * L(e) * beta * max(f^RC(u), f^RC(v))^2
    """
    if base_arc_delays_ns.size == 0 or rc_prob_map is None or node_gcell is None:
        return base_arc_delays_ns

    flat_rc = rc_prob_map.reshape(-1)
    src = edge_index[0]
    dst = edge_index[1]
    rc_edge = np.maximum(flat_rc[node_gcell[src]], flat_rc[node_gcell[dst]])
    detour_penalty = wire_delay_per_um_ns * edge_lengths_um * detour_beta * (rc_edge ** 2)
    return base_arc_delays_ns + detour_penalty


def run_numpy_sta(
    num_nodes: int,
    edge_index: np.ndarray,
    arc_delays_ns: np.ndarray,
    clock_period_ns: float,
    node_cell_delays_ns: Optional[np.ndarray] = None,
    primary_inputs: Optional[Sequence[int]] = None,
    primary_outputs: Optional[Sequence[int]] = None,
    seq_mask: Optional[np.ndarray] = None,
    setup_margin_ns: float = 0.05,
) -> STASummary:
    """Exact forward AT / backward RAT STA on the netlist DAG."""
    cell_d = node_cell_delays_ns if node_cell_delays_ns is not None else np.zeros(num_nodes, dtype=np.float64)
    topo_order, comb_mask = topological_sort_dag(num_nodes, edge_index, seq_mask)

    n_edges = edge_index.shape[1] if edge_index.size > 0 else 0
    in_edges: List[List[Tuple[int, int]]] = [[] for _ in range(num_nodes)]
    out_edges: List[List[Tuple[int, int]]] = [[] for _ in range(num_nodes)]
    all_in_deg = np.zeros(num_nodes, dtype=np.int64)
    all_out_deg = np.zeros(num_nodes, dtype=np.int64)

    for e_i in range(n_edges):
        u = int(edge_index[0, e_i])
        v = int(edge_index[1, e_i])
        all_in_deg[v] += 1
        all_out_deg[u] += 1
        if comb_mask[e_i]:
            in_edges[v].append((u, e_i))
            out_edges[u].append((v, e_i))

    # Forward pass: Arrival Time
    at = np.full(num_nodes, -1e9, dtype=np.float64)
    pi_set = set(primary_inputs) if primary_inputs is not None else set(np.where(all_in_deg == 0)[0].tolist())
    if seq_mask is not None:
        pi_set.update(np.where(seq_mask)[0].tolist())
    for idx in pi_set:
        at[idx] = float(cell_d[idx])

    for u in topo_order:
        if in_edges[u]:
            cand = max(at[p] + float(arc_delays_ns[e_i]) for p, e_i in in_edges[u]) + float(cell_d[u])
            at[u] = max(at[u], cand)
        elif at[u] < -1e8:
            at[u] = float(cell_d[u])

    # Include FF D-pin capture arrival times across sequential boundary edges
    capture_at = at.copy()
    if seq_mask is not None:
        for e_i in range(n_edges):
            if not comb_mask[e_i]:
                u, v = int(edge_index[0, e_i]), int(edge_index[1, e_i])
                if seq_mask[v]:
                    capture_at[v] = max(capture_at[v], at[u] + float(arc_delays_ns[e_i]))

    # Backward pass: Required Arrival Time
    rat = np.full(num_nodes, 1e9, dtype=np.float64)
    po_set = set(primary_outputs) if primary_outputs is not None else set(np.where(all_out_deg == 0)[0].tolist())
    if seq_mask is not None:
        po_set.update(np.where(seq_mask)[0].tolist())

    target_rat = clock_period_ns - setup_margin_ns
    for idx in po_set:
        rat[idx] = target_rat

    for u in reversed(topo_order):
        if out_edges[u]:
            cand = min(rat[v] - float(arc_delays_ns[e_i]) - float(cell_d[v]) for v, e_i in out_edges[u])
            rat[u] = min(rat[u], cand)
        # Also constrain drivers of FF D-pins
        if seq_mask is not None:
            for e_i in range(n_edges):
                if not comb_mask[e_i] and int(edge_index[0, e_i]) == u:
                    v = int(edge_index[1, e_i])
                    if seq_mask[v]:
                        rat[u] = min(rat[u], target_rat - float(arc_delays_ns[e_i]))

    eval_at = capture_at if seq_mask is not None else at
    slack = rat - eval_at
    endpoint_indices = sorted(po_set) if po_set else list(range(num_nodes))
    ep_slacks = slack[endpoint_indices]
    neg_ep = ep_slacks[ep_slacks < 0.0]

    wns = float(np.min(ep_slacks)) if ep_slacks.size > 0 else 0.0
    tns = float(np.sum(neg_ep)) if neg_ep.size > 0 else 0.0
    nvp = int(neg_ep.size)

    crit_edges = [
        e_i for e_i in range(n_edges)
        if slack[int(edge_index[0, e_i])] < 0.0 or slack[int(edge_index[1, e_i])] < 0.0
    ]

    return STASummary(
        wns_ns=wns,
        tns_ns=tns,
        nvp=nvp,
        node_at_ns=eval_at,
        node_rat_ns=rat,
        node_slack_ns=slack,
        critical_edges=crit_edges,
    )


if HAS_TORCH:
    class DifferentiableSTA(nn.Module):
        """Smooth LogSumExp Topological STA for end-to-end GNN timing optimization."""

        def __init__(self, tau: float = 0.05):
            super().__init__()
            self.tau = tau

        def forward(
            self,
            num_nodes: int,
            edge_index: torch.Tensor,
            arc_delays: torch.Tensor,
            clock_period_ns: float,
            rc_probs: Optional[torch.Tensor] = None,
            node_gcell: Optional[torch.Tensor] = None,
            edge_lengths_um: Optional[torch.Tensor] = None,
            detour_beta: float = 0.45,
        ) -> Dict[str, torch.Tensor]:
            device = arc_delays.device
            delays = arc_delays
            if rc_probs is not None and node_gcell is not None and edge_lengths_um is not None:
                flat_rc = rc_probs.reshape(-1)
                rc_edge = torch.maximum(flat_rc[node_gcell[edge_index[0]]], flat_rc[node_gcell[edge_index[1]]])
                delays = delays + 0.0018 * edge_lengths_um * detour_beta * (rc_edge ** 2)

            edge_np = edge_index.detach().cpu().numpy()
            topo_order, _ = topological_sort_dag(num_nodes, edge_np)
            in_adj: List[List[Tuple[int, int]]] = [[] for _ in range(num_nodes)]
            out_adj: List[List[Tuple[int, int]]] = [[] for _ in range(num_nodes)]
            for e_i in range(edge_np.shape[1]):
                u, v = int(edge_np[0, e_i]), int(edge_np[1, e_i])
                in_adj[v].append((u, e_i))
                out_adj[u].append((v, e_i))

            at_list: List[Optional[torch.Tensor]] = [None] * num_nodes
            for u in topo_order:
                if not in_adj[u]:
                    at_list[u] = torch.zeros((), device=device, dtype=delays.dtype)
                else:
                    cands = torch.stack([at_list[p] + delays[e_i] for p, e_i in in_adj[u]])
                    at_list[u] = self.tau * torch.logsumexp(cands / self.tau, dim=0)
            at = torch.stack([t if t is not None else torch.zeros((), device=device) for t in at_list])

            rat_list: List[Optional[torch.Tensor]] = [None] * num_nodes
            for u in reversed(topo_order):
                if not out_adj[u]:
                    rat_list[u] = torch.tensor(clock_period_ns, device=device, dtype=delays.dtype)
                else:
                    cands = torch.stack([rat_list[v] - delays[e_i] for v, e_i in out_adj[u]])
                    rat_list[u] = -self.tau * torch.logsumexp(-cands / self.tau, dim=0)
            rat = torch.stack([t if t is not None else torch.tensor(clock_period_ns, device=device) for t in rat_list])

            slack = rat - at
            po_mask = torch.tensor([len(out_adj[i]) == 0 for i in range(num_nodes)], device=device, dtype=torch.bool)
            ep_slacks = slack[po_mask] if po_mask.any() else slack
            smooth_wns = -self.tau * torch.logsumexp(-ep_slacks / self.tau, dim=0)
            tns = torch.clamp(ep_slacks, max=0.0).sum()
            return {"at": at, "rat": rat, "slack": slack, "wns": smooth_wns, "tns": tns}


def parse_orfs_metrics_directory(orfs_logs_dir: str, orfs_reports_dir: Optional[str] = None) -> Dict[str, dict]:
    """Parse ORFS stage JSON logs (3_3_place_gp.json .. 6_report.json) and DRC reports."""
    logs_path = Path(orfs_logs_dir)
    stage_metrics: Dict[str, dict] = {}
    for jf in sorted(logs_path.glob("*.json")):
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
            stage_metrics[jf.stem] = data
        except Exception:
            continue

    if orfs_reports_dir:
        rep_path = Path(orfs_reports_dir)
        drc_file = rep_path / "5_route_drc.rpt"
        if drc_file.exists():
            txt = drc_file.read_text(encoding="utf-8", errors="ignore")
            viol_count = len(re.findall(r"violation type:", txt, flags=re.IGNORECASE))
            stage_metrics.setdefault("5_2_route_summary", {})["drc_violations"] = viol_count
    return stage_metrics
