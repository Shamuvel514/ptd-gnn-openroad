"""Directional Layer-Selective Global & Detailed Routing Optimizer (RC-2++).

Improves on Paper 2 (ISPD '24 RC-2) by:
1. Replacing uniform omnidirectional track blockages with H/V-directional,
   layer-selective OpenROAD `set_global_routing_region_adjustment` directives.
2. Parsing OpenROAD `congestion.rpt` / `5_1_grt.log` overflow feedback for
   closed-loop capacity tuning.
3. Emitting OpenROAD Non-Default Rules (NDRs) for top timing-critical nets
   identified by TopologicalSTA + GAT^t to reduce wire RC delay.
"""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .drc_resolver import MitigatingRegion, RCAdjustmentBox


@dataclass
class LayerCongestionStats:
    layer_name: str
    direction: str  # "H" or "V"
    capacity: int
    demand: int
    overflow: int

    @property
    def utilization(self) -> float:
        return self.demand / max(1, self.capacity)


@dataclass
class NDRRecommendation:
    ndr_name: str
    width_multiplier: float
    spacing_multiplier: float
    net_names: List[str]


DEFAULT_SKY130_LAYER_DIRS: Dict[str, str] = {
    "met1": "H",
    "met2": "V",
    "met3": "H",
    "met4": "V",
    "met5": "H",
}


def parse_orfs_congestion_report(report_path: str) -> Dict[str, LayerCongestionStats]:
    """Parse OpenROAD `congestion.rpt` / `5_1_grt.log` per-layer routing summary."""
    p = Path(report_path)
    if not p.exists():
        return {}

    text = p.read_text(encoding="utf-8", errors="ignore")
    stats: Dict[str, LayerCongestionStats] = {}
    # Match lines like: met2   12400   9850   79.44%   0 / 0 / 0
    pattern = re.compile(
        r"^\s*(met\d+|metal\d+|M\d+)\s+(\d+)\s+(\d+)\s+[\d.]+%\s+(\d+)",
        flags=re.IGNORECASE | re.MULTILINE,
    )
    for m in pattern.finditer(text):
        lyr = m.group(1)
        cap = int(m.group(2))
        dem = int(m.group(3))
        ovf = int(m.group(4))
        direction = DEFAULT_SKY130_LAYER_DIRS.get(lyr.lower(), "H")
        stats[lyr] = LayerCongestionStats(
            layer_name=lyr,
            direction=direction,
            capacity=cap,
            demand=dem,
            overflow=ovf,
        )
    return stats


def compute_directional_rc_adjustments(
    rc_regions: List[MitigatingRegion],
    h_rudy_map: np.ndarray,
    v_rudy_map: np.ndarray,
    gcell_size_um: float,
    origin_xy_um: Tuple[float, float] = (0.0, 0.0),
    layer_dirs: Optional[Dict[str, str]] = None,
    layer_stats: Optional[Dict[str, LayerCongestionStats]] = None,
    max_adj: float = 0.80,
) -> List[RCAdjustmentBox]:
    """Generate H/V-directional `set_global_routing_region_adjustment` boxes.

    Only penalizes layers aligned with the dominant local RUDY congestion direction,
    reducing unnecessary detours and cutting Paper 2's +1.0% wirelength penalty.
    """
    dirs = layer_dirs or DEFAULT_SKY130_LAYER_DIRS
    ox, oy = origin_xy_um
    gh, gw = h_rudy_map.shape
    boxes: List[RCAdjustmentBox] = []

    for reg in rc_regions:
        llx, lly, urx, ury = reg.bbox_um
        h_vals = []
        v_vals = []
        for gy, gx in reg.gcells:
            if 0 <= gy < gh and 0 <= gx < gw:
                h_vals.append(float(h_rudy_map[gy, gx]))
                v_vals.append(float(v_rudy_map[gy, gx]))

        h_mean = float(np.mean(h_vals)) if h_vals else 1.0
        v_mean = float(np.mean(v_vals)) if v_vals else 1.0
        total = max(1e-6, h_mean + v_mean)
        h_ratio = h_mean / total
        v_ratio = v_mean / total
        severity = float(np.clip((reg.mean_prob - 0.5) / 0.5 * 0.5 + 0.5, 0.30, 1.0))

        for lyr, d in dirs.items():
            dir_factor = h_ratio if d == "H" else v_ratio
            # Boost penalty slightly if global route report already showed overflow on this layer
            ovf_boost = 0.15 if (layer_stats and lyr in layer_stats and layer_stats[lyr].overflow > 0) else 0.0
            # Lower layers carry tighter pin access; upper layers get gentler detours
            is_lower = lyr.lower() in ("met1", "met2", "met3", "metal1", "metal2", "metal3")
            base = 0.65 if is_lower else 0.35
            adj = float(np.clip(base * severity * (0.4 + 1.2 * dir_factor) + ovf_boost, 0.10, max_adj))
            if adj >= 0.15:
                boxes.append(RCAdjustmentBox(llx, lly, urx, ury, lyr, round(adj, 3)))

    return boxes


def recommend_critical_net_ndrs(
    net_names: Sequence[str],
    net_slacks_ns: Sequence[float],
    net_rc_probs: Sequence[float],
    clock_period_ns: float,
    max_ndr_nets: int = 24,
) -> Optional[NDRRecommendation]:
    """Select severe negative-slack nets outside congested gcells for 2x-spacing NDR."""
    candidates: List[Tuple[float, str]] = []
    t_clk = max(clock_period_ns, 1e-6)
    for name, slk, rc_p in zip(net_names, net_slacks_ns, net_rc_probs):
        # Avoid 2W2S NDR inside severe RC hotspots to protect DRC cleanliness
        if slk < -0.05 * t_clk and rc_p < 0.60:
            candidates.append((slk, name))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    chosen = [name for _, name in candidates[:max_ndr_nets]]
    return NDRRecommendation(
        ndr_name="ptd_gnn_ndr_2s",
        width_multiplier=1.0,
        spacing_multiplier=2.0,
        net_names=chosen,
    )


def emit_routing_optimization_tcl(
    output_tcl_path: str,
    rc_boxes: List[RCAdjustmentBox],
    ndr_rec: Optional[NDRRecommendation] = None,
    min_routing_layer: str = "met1",
    max_routing_layer: str = "met5",
) -> str:
    """Emit OpenROAD Tcl procs for NDR assignment and directional RC adjustments."""
    out = Path(output_tcl_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [
        "# ============================================================================",
        "# Auto-generated by PTD-GNN-OpenROAD Directional Routing Optimizer (RC-2++)",
        "# ============================================================================",
        f"set_routing_layers -signal {min_routing_layer}-{max_routing_layer}",
        "",
        "proc ptd_apply_ndr {} {",
    ]
    if ndr_rec and ndr_rec.net_names:
        lines.append(
            f"    catch {{ create_ndr -name {ndr_rec.ndr_name} "
            f"-spacing {{* {ndr_rec.spacing_multiplier:.1f}}} }}"
        )
        for net_n in ndr_rec.net_names:
            lines.append(f"    catch {{ assign_ndr -ndr {ndr_rec.ndr_name} -net {net_n} }}")
    lines.extend(["}", "", "proc ptd_apply_rc_adjustments {} {"])
    for box in rc_boxes:
        lines.append(
            f"    set_global_routing_region_adjustment {{{box.llx:.3f} {box.lly:.3f} {box.urx:.3f} {box.ury:.3f}}} "
            f"-layer {box.layer} -adjustment {box.adjustment:.3f}"
        )
    lines.extend(["}", "", "proc ptd_clear_rc_adjustments {} {"])
    for box in rc_boxes:
        lines.append(
            f"    set_global_routing_region_adjustment {{{box.llx:.3f} {box.lly:.3f} {box.urx:.3f} {box.ury:.3f}}} "
            f"-layer {box.layer} -adjustment 0.0"
        )
    lines.append("}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(out)
