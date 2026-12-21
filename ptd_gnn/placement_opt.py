"""Lagrangian Net-Weighting & Zero-Displacement Cell-Flip Placement Optimizer.

Advances placement optimization beyond Base Paper 1 (PTA-GNN) and Paper 2 (ISPD '24):
1. Lagrangian Timing+Congestion Net Weighter: Computes per-net multipliers for
   OpenROAD incremental placement & critical-cone padding protection.
2. Zero-Displacement DP Orientation Flipper (R0 <-> MY): Resolves adjacent-cell
   pin-accessibility (PA) collisions in O(C_tot) per row via exact dynamic programming
   WITHOUT shifting cell centers (0 um displacement) prior to PA-2+ whitespace BO.
"""

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np


@dataclass
class CellPinProfile:
    inst_name: str
    width_um: float
    left_pin_density: float    # Pins near left boundary [0, 1]
    right_pin_density: float   # Pins near right boundary [0, 1]
    internal_wl_bias: float    # >0 if flipping R0<->MY reduces internal net span
    current_orient: str        # "R0", "MY", "MX", "R180"
    is_fixed: bool = False


@dataclass
class FlipDecision:
    inst_name: str
    old_orient: str
    new_orient: str
    pa_conflict_reduction: float


def toggle_horizontal_orient(orient: str) -> str:
    """Flip cell horizontally across Y-axis (preserving power/ground rail orientation)."""
    mapping = {
        "R0": "MY",
        "MY": "R0",
        "MX": "R180",
        "R180": "MX",
    }
    return mapping.get(orient, orient)


def optimize_pa_row_orientations_dp(
    row_cells: Sequence[CellPinProfile],
    gap_sites_between: Sequence[int],
    pa_hotspot_weight: float = 1.0,
    wl_flip_weight: float = 0.05,
) -> List[FlipDecision]:
    """Exact O(N) DP solver to choose horizontal cell flips minimizing adjacent pin conflicts.

    When two adjacent cells have high pin density on their facing edges with minimal
    whitespace gap, flipping one cell (R0 <-> MY) separates the dense pin clusters
    with ZERO cell center displacement.
    """
    n = len(row_cells)
    if n == 0:
        return []

    # dp[i][f] = min cost up to cell i with flip state f in {0 (keep), 1 (flip)}
    dp = np.full((n, 2), np.inf, dtype=np.float64)
    parent = np.zeros((n, 2), dtype=np.int64)

    def eff_pins(cell: CellPinProfile, flipped: int) -> Tuple[float, float]:
        if flipped == 0:
            return cell.left_pin_density, cell.right_pin_density
        return cell.right_pin_density, cell.left_pin_density

    # Base case for cell 0
    for f in (0, 1):
        if f == 1 and row_cells[0].is_fixed:
            continue
        dp[0, f] = wl_flip_weight * f * max(0.0, -row_cells[0].internal_wl_bias)

    for i in range(1, n):
        gap = gap_sites_between[i - 1] if i - 1 < len(gap_sites_between) else 1
        # Closer cells have stronger pin-access interference
        gap_factor = 1.0 / (1.0 + 0.6 * max(0, gap))
        for f_cur in (0, 1):
            if f_cur == 1 and row_cells[i].is_fixed:
                continue
            cur_l, _ = eff_pins(row_cells[i], f_cur)
            wl_pen = wl_flip_weight * f_cur * max(0.0, -row_cells[i].internal_wl_bias)

            for f_prev in (0, 1):
                if np.isinf(dp[i - 1, f_prev]):
                    continue
                _, prev_r = eff_pins(row_cells[i - 1], f_prev)
                # Facing pin density collision cost
                pair_cost = pa_hotspot_weight * gap_factor * (prev_r * cur_l)
                cand = dp[i - 1, f_prev] + pair_cost + wl_pen
                if cand < dp[i, f_cur]:
                    dp[i, f_cur] = cand
                    parent[i, f_cur] = f_prev

    # Backtrack optimal flip sequence
    best_f = int(np.argmin(dp[n - 1]))
    flips = [0] * n
    cur_f = best_f
    for i in range(n - 1, -1, -1):
        flips[i] = cur_f
        cur_f = int(parent[i, cur_f]) if i > 0 else 0

    orig_cost = float(dp[n - 1, 0]) if not np.isinf(dp[n - 1, 0]) else float(dp[n - 1, best_f])
    best_cost = float(dp[n - 1, best_f])
    reduction = max(0.0, orig_cost - best_cost)

    decisions: List[FlipDecision] = []
    for i, f in enumerate(flips):
        if f == 1 and not row_cells[i].is_fixed:
            old_o = row_cells[i].current_orient
            new_o = toggle_horizontal_orient(old_o)
            if new_o != old_o:
                decisions.append(
                    FlipDecision(
                        inst_name=row_cells[i].inst_name,
                        old_orient=old_o,
                        new_orient=new_o,
                        pa_conflict_reduction=reduction / max(1, sum(flips)),
                    )
                )
    return decisions


class LagrangianNetWeighter:
    """Momentum-based Lagrangian multiplier updates for timing- & congestion-driven placement."""

    def __init__(self, eta: float = 0.5, momentum: float = 0.7, max_weight: float = 8.0, rc_gamma: float = 0.4):
        self.eta = eta
        self.momentum = momentum
        self.max_weight = max_weight
        self.rc_gamma = rc_gamma
        self.weights: Dict[str, float] = {}
        self.velocity: Dict[str, float] = {}

    def update(
        self,
        net_names: Sequence[str],
        net_worst_slacks_ns: Sequence[float],
        net_rc_probs: Sequence[float],
        clock_period_ns: float,
    ) -> Dict[str, float]:
        """Update per-net weights proportional to normalized negative slack and RC congestion."""
        t_clk = max(clock_period_ns, 1e-6)
        for name, slk, rc_p in zip(net_names, net_worst_slacks_ns, net_rc_probs):
            w_prev = self.weights.get(name, 1.0)
            v_prev = self.velocity.get(name, 0.0)
            viol = max(0.0, -float(slk) / t_clk)
            grad = viol * (1.0 + self.rc_gamma * float(rc_p))
            v_new = self.momentum * v_prev + self.eta * grad
            w_new = float(np.clip(w_prev + v_new, 1.0, self.max_weight))
            self.velocity[name] = v_new
            self.weights[name] = w_new
        return dict(self.weights)

    def recommend_global_place_params(self, mean_pa: float, mean_rc: float, wns_ns: float, clock_period_ns: float) -> dict:
        """Recommend OpenROAD global_placement hyperparameters based on congestion & timing pressure."""
        neg_ratio = max(0.0, -wns_ns / max(clock_period_ns, 1e-6))
        # Lower target density slightly when PA/RC hotspots are high; tighten overflow when timing critical
        target_density = float(np.clip(0.68 - 0.14 * mean_rc - 0.10 * mean_pa, 0.45, 0.75))
        overflow = 0.08 if neg_ratio > 0.15 else 0.10
        global_pad = 1 if (mean_pa > 0.45 or mean_rc > 0.55) else 0
        return {
            "place_density": round(target_density, 3),
            "overflow": overflow,
            "global_pad_sites": global_pad,
            "routability_driven": bool(mean_rc > 0.35),
            "timing_driven": bool(neg_ratio > 0.0),
        }
