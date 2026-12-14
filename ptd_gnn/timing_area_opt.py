"""Timing Path Grouping, Positive-Slack Area Recovery, and Guidance Plan Builder.

Extends Paper 1 (Sec. 3.4.1 & 3.5) with:
1. Positive-slack area recovery: downsizes non-critical cells when slack margin
   exceeds threshold, freeing cell area and routing tracks for PA/RC relief.
2. Congestion-aware timing path binning for OpenSTA `group_path -weight`.
"""

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np


@dataclass
class CellSizingDecision:
    inst_name: str
    current_master: str
    target_master: str
    action: str  # "upsize", "downsize", "area_recover", "keep"
    area_delta_um2: float


@dataclass
class PathGroupSpec:
    group_name: str
    weight: float
    startpoint: str
    endpoint: str
    pred_slack_ns: float


def select_sizing_with_area_recovery(
    inst_names: Sequence[str],
    current_masters: Sequence[str],
    pred_drive_classes: Sequence[int],
    available_masters_by_family: Dict[str, List[Tuple[str, float]]],
    inst_families: Sequence[str],
    pred_slacks_ns: Sequence[float],
    clock_period_ns: float,
    pos_slack_downsize_ratio: float = 0.15,
    pa_hotspot_flags: Sequence[bool] = (),
) -> List[CellSizingDecision]:
    """Resolve predicted gate sizing classes to legal masters with area recovery.

    Paper 1 Sec. 3.4.1 falls back to closest smaller drive strength if class is unavailable.
    We additionally perform slack-guarded area recovery: if a cell has ample positive
    slack (> pos_slack_downsize_ratio * T_clk) or lies in a PA hotspot with positive slack,
    we allow 1-step downsizing to reclaim area and pin-access whitespace.
    """
    decisions: List[CellSizingDecision] = []
    slack_thresh = pos_slack_downsize_ratio * clock_period_ns

    for i, inst in enumerate(inst_names):
        cur_m = current_masters[i]
        fam = inst_families[i]
        ladder = available_masters_by_family.get(fam, [])
        if not ladder:
            continue

        # Locate current master index in drive ladder sorted ascending by area/strength
        cur_idx = next((idx for idx, (m, _) in enumerate(ladder) if m == cur_m), 0)
        cur_area = ladder[cur_idx][1]

        pred_cls = int(np.clip(pred_drive_classes[i], 0, len(ladder) - 1))
        in_pa_hotspot = pa_hotspot_flags[i] if i < len(pa_hotspot_flags) else False
        slack = float(pred_slacks_ns[i])

        if slack > slack_thresh and pred_cls <= cur_idx and cur_idx > 0:
            # Non-critical path: reclaim area & pin access tracks
            target_idx = max(0, cur_idx - 1)
            action = "area_recover"
        elif in_pa_hotspot and slack > 0.5 * slack_thresh and pred_cls > cur_idx:
            # Suppress upsizing inside a PA hotspot if timing already has safe positive margin
            target_idx = cur_idx
            action = "keep"
        else:
            target_idx = min(pred_cls, len(ladder) - 1)
            if target_idx > cur_idx:
                action = "upsize"
            elif target_idx < cur_idx:
                action = "downsize"
            else:
                action = "keep"

        target_m, target_area = ladder[target_idx]
        if target_m != cur_m:
            decisions.append(
                CellSizingDecision(
                    inst_name=inst,
                    current_master=cur_m,
                    target_master=target_m,
                    action=action,
                    area_delta_um2=target_area - cur_area,
                )
            )

    return decisions


def bin_violated_paths_for_opensta(
    paths: List[Tuple[str, str, float]],
    clock_period_ns: float,
    num_groups: int = 5,
    max_weight: float = 10.0,
) -> List[PathGroupSpec]:
    """Bin predicted violated paths by normalized negative slack (Paper 1 Sec. 3.5).

    Emits OpenSTA-compatible `group_path` specs where worse slack bins receive
    exponentially higher weights to steer `repair_timing` and `detailed_placement`.
    """
    violated = [(sp, ep, slk) for sp, ep, slk in paths if slk < 0.0]
    if not violated:
        return []

    slacks = np.array([v[2] for v in violated], dtype=np.float64)
    norm_neg = np.clip(-slacks / max(clock_period_ns, 1e-6), 0.0, 1.0)
    # Bin edges in (0, 1]
    edges = np.linspace(0.0, float(np.max(norm_neg)) + 1e-6, num_groups + 1)

    specs: List[PathGroupSpec] = []
    for sp, ep, slk in violated:
        nn = float(np.clip(-slk / max(clock_period_ns, 1e-6), 0.0, 1.0))
        b_idx = int(np.clip(np.searchsorted(edges, nn, side="right") - 1, 0, num_groups - 1))
        # Weight scales from 2.0 (mildly violated) up to max_weight (worst bin)
        weight = round(2.0 + (max_weight - 2.0) * (b_idx / max(1, num_groups - 1)), 2)
        specs.append(
            PathGroupSpec(
                group_name=f"ptd_gnn_crit_bin_{b_idx}",
                weight=weight,
                startpoint=sp,
                endpoint=ep,
                pred_slack_ns=float(slk),
            )
        )
    return specs
