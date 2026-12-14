"""Configuration dataclasses for PTD-GNN-OpenROAD.

Unifies and extends:
1. PTA-GNN (Cao et al., Electronics 2025) - Physical & Timing GNN guidance
2. PA/RC DRC Resolution (Kim et al., ISPD 2024) - GCE predictors & BO whitespace/routing resolution
"""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class ModelConfig:
    # Node & edge feature dimensions
    # Paper 1 specifies 13 node features:
    #   5 timing: wst_in_slack, wst_out_slack, max_in_slew, max_out_slew, wst_delay
    #   8 physical: area, x, y, drive_strength, total_out_cap, fanins, fanouts, max_cell_dist
    # We add 3 PA/RC-aware features (pin_density_local, rudy_local, slack_margin_ratio) -> 16 dims
    node_in_dim: int = 16
    edge_in_dim: int = 5  # [dx, dy, manhattan_dist, wire_cap_est, edge_congestion]

    # GATv2 hyperparameters (extending Paper 1's 3-layer 8-head GAT)
    gat_layers: int = 3
    gat_heads: int = 8
    gat_s_hidden: int = 32   # Sizing head hidden dim (Paper 1: 32)
    gat_b_hidden: int = 64   # Buffering head hidden dim (Paper 1: 64)
    gat_t_hidden: int = 256  # Timing head hidden dim (Paper 1: 256)
    dropout: float = 0.1

    # Sizing & Buffering classes
    num_drive_classes: int = 8    # e.g., X0, X1, X2, X4, X6, X8, X12, X16 (0 = keep/no-buf)
    buf_max_stages: int = 4       # Paper 1: s1..s4
    buf_drive_classes: int = 4    # {0: none, 1: BUF_X1, 2: BUF_X2, 3: BUF_X4}
    num_path_groups: int = 5      # Binned negative slack groups for OpenSTA group_path

    # Spatial U-Net DRC predictors (Paper 2: f^PA and f^RC)
    pa_in_channels: int = 6       # [pin_density, min_pin_pitch, blocked_track_ratio, cell_area_density, pred_buf_density, pred_size_delta]
    rc_in_channels: int = 6       # [rudy_long, rudy_short, global_net_cnt, local_net_cnt, h_cap_ratio, v_cap_ratio]
    unet_base_channels: int = 32
    gce_q: float = 0.3            # Generalized Cross Entropy q (Paper 2: q=0.3)


@dataclass
class OptimizationConfig:
    # Mitigating region extraction (Paper 2, Sec. 5.1)
    hotspot_threshold: float = 0.5  # Gamma_0
    n_expand_pa: int = 5            # N_expand for PA-1
    n_expand_rc: int = 0            # N_expand for RC-1

    # Perturbation graph & Bayesian Optimization (Paper 2, Sec. 5.2 + Timing/WL extensions)
    delta_disp: int = 5             # Max absolute cell displacement in sites
    w_max: int = 4                  # Max whitespace slots between adjacent cells
    n_d_rows: int = 5               # Max rows per BO subgroup N_D
    n_bo_iters: int = 40            # BO iteration limit N_I
    n_init_samples: int = 6         # Initial random/LHS samples for GP
    xi_ei: float = 0.01             # Expected Improvement exploration factor

    # Joint multi-objective BO weights (our improvement over Paper 2)
    lambda_rc: float = 0.35         # Penalize PA perturbations that worsen RC
    lambda_timing: float = 0.25     # Critical-path displacement penalty
    lambda_wl: float = 0.15         # HPWL delta penalty

    # Area recovery & congestion-aware buffering (our improvement over Paper 1)
    pos_slack_downsize_ratio: float = 0.15  # Downsize non-critical cells if slack > 15% T_clk
    buf_merge_dist_threshold: float = 12.0  # Microns: merge common trunk stages in buffer matrix
    buf_congestion_veto: float = 0.75       # Skip/reroute buffer insertion if gcell RC prob >= 0.75

    # OpenROAD RC adjustment parameters (replacing ICC2 routing blockages)
    rc_lower_layers: Tuple[str, ...] = ("met1", "met2", "met3")
    rc_upper_layers: Tuple[str, ...] = ("met4", "met5")
    rc_lower_adj_base: float = 0.60   # Reduce capacity up to 60% proportional to f^RC
    rc_upper_adj_base: float = 0.35   # Reduce upper capacity up to 35% proportional to f^RC


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 100
    batch_size: int = 4
    area_reg_weight: float = 0.05
    timing_loss_weight: float = 1.0
    drc_loss_weight: float = 0.5
    device: str = "cpu"
    seed: int = 42


@dataclass
class OpenROADConfig:
    tech_name: str = "sky130hd"
    site_width_um: float = 0.46
    row_height_um: float = 2.72
    gcell_size_um: float = 4.08
    clock_period_ns: float = 2.0
    max_utilization: float = 75.0
    dpl_max_disp_um: float = 5.0
    lib_drive_masters: List[str] = field(default_factory=lambda: [
        "X0", "X1", "X2", "X4", "X6", "X8", "X12", "X16"
    ])
    buf_masters: List[str] = field(default_factory=lambda: [
        "", "sky130_fd_sc_hd__buf_1", "sky130_fd_sc_hd__buf_2", "sky130_fd_sc_hd__buf_4"
    ])
