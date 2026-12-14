"""Buffer Matrix Encoder & Congestion/Steiner-Aware Buffer Tree Decoder.

Extends Paper 1 (Sec. 3.4.2, Fig. 3) by:
1. Encoding arbitrary fanout buffer trees into an F x S drive-strength matrix.
2. Decoding predicted matrices into physical buffer trees with Steiner-centroid
   common-trunk merging (reducing buffer count & area) and RC-hotspot avoidance.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class BufferNodeSpec:
    node_id: int
    drive_class: int  # 1: 1X, 2: 2X, 3: 4X
    x_um: float
    y_um: float
    stage: int
    fanout_indices: Tuple[int, ...]
    parent_node_id: Optional[int]  # None means driven directly by driver cell


@dataclass
class BufferTreePlan:
    driver_name: str
    net_name: str
    buffers: List[BufferNodeSpec]
    sink_attachments: Dict[int, Optional[int]]  # sink_idx -> driving BufferNodeSpec.node_id (or None=driver)
    estimated_area_delta: float
    suppressed_count: int


def encode_buffer_tree_matrix(
    num_fanouts: int,
    max_stages: int,
    fanout_paths: List[List[int]],
) -> np.ndarray:
    """Encode a netlist buffer tree into an (F, S) integer matrix (Paper 1 Fig. 3).

    Args:
        num_fanouts: Number of fanout sinks on the net (F).
        max_stages: Maximum buffer depth (S, default 4).
        fanout_paths: List of length F, where each element is a sequence of buffer
            drive classes [1..3] from driver to that sink.

    Returns:
        matrix: np.ndarray of shape (F, S), dtype int64. 0 indicates blank/no buffer.
    """
    mat = np.zeros((num_fanouts, max_stages), dtype=np.int64)
    for r, path in enumerate(fanout_paths[:num_fanouts]):
        for s, drive_cls in enumerate(path[:max_stages]):
            mat[r, s] = int(drive_cls)
    return mat


def _gcell_prob_at(
    prob_map: Optional[np.ndarray],
    x_um: float,
    y_um: float,
    gcell_size_um: float,
) -> float:
    if prob_map is None or prob_map.size == 0:
        return 0.0
    h, w = prob_map.shape
    gx = int(np.clip(x_um / gcell_size_um, 0, w - 1))
    gy = int(np.clip(y_um / gcell_size_um, 0, h - 1))
    return float(prob_map[gy, gx])


def _nudge_away_from_congestion(
    x_um: float,
    y_um: float,
    rc_map: Optional[np.ndarray],
    pa_map: Optional[np.ndarray],
    gcell_size_um: float,
    core_bbox: Tuple[float, float, float, float],
) -> Tuple[float, float]:
    """Shift a candidate buffer coordinate toward the lowest combined PA+RC neighbor gcell."""
    if rc_map is None and pa_map is None:
        return x_um, y_um
    ref_map = rc_map if rc_map is not None else pa_map
    h, w = ref_map.shape
    gx = int(np.clip(x_um / gcell_size_um, 0, w - 1))
    gy = int(np.clip(y_um / gcell_size_um, 0, h - 1))

    best_score = float("inf")
    best_gx, best_gy = gx, gy
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nx, ny = gx + dx, gy + dy
            if 0 <= nx < w and 0 <= ny < h:
                rc_val = float(rc_map[ny, nx]) if rc_map is not None else 0.0
                pa_val = float(pa_map[ny, nx]) if pa_map is not None else 0.0
                # Slight penalty on moving away from ideal Steiner point
                dist_pen = 0.08 * (abs(dx) + abs(dy))
                score = rc_val + 0.8 * pa_val + dist_pen
                if score < best_score:
                    best_score = score
                    best_gx, best_gy = nx, ny

    if (best_gx, best_gy) == (gx, gy):
        return x_um, y_um

    min_x, min_y, max_x, max_y = core_bbox
    new_x = float(np.clip((best_gx + 0.5) * gcell_size_um, min_x, max_x))
    new_y = float(np.clip((best_gy + 0.5) * gcell_size_um, min_y, max_y))
    return new_x, new_y


def decode_buffer_matrix_to_tree(
    driver_name: str,
    net_name: str,
    driver_xy: Tuple[float, float],
    sink_xys: List[Tuple[float, float]],
    pred_matrix: np.ndarray,
    sink_slacks_norm: Optional[np.ndarray] = None,
    rc_map: Optional[np.ndarray] = None,
    pa_map: Optional[np.ndarray] = None,
    gcell_size_um: float = 4.08,
    merge_dist_um: float = 12.0,
    congestion_veto: float = 0.75,
    core_bbox: Tuple[float, float, float, float] = (0.0, 0.0, 1000.0, 1000.0),
) -> BufferTreePlan:
    """Decode predicted F x S buffer matrix into a Steiner-merged, congestion-aware buffer tree.

    Improvements over Paper 1:
    1. Common-trunk merging: fanouts sharing the same predicted stage drive class and
       within `merge_dist_um` share a single upstream buffer (saving area & routing).
    2. Congestion veto: non-critical (positive slack) buffer stages falling in severe RC
       hotspots (>= congestion_veto) are pruned to avoid exacerbating DRC violations.
    3. Congestion-aware coordinate nudging: buffers are nudged to lower-PA/RC neighbor gcells.
    """
    num_fanouts, num_stages = pred_matrix.shape
    assert len(sink_xys) == num_fanouts

    buffers: List[BufferNodeSpec] = []
    # Current driving parent node_id for each sink (None = original driver cell)
    sink_parent: List[Optional[int]] = [None] * num_fanouts
    parent_xy: List[Tuple[float, float]] = [driver_xy] * num_fanouts
    suppressed = 0
    next_id = 0

    drive_area_cost = {1: 1.0, 2: 1.6, 3: 2.8}
    area_delta = 0.0

    for stage in range(num_stages):
        # Group sinks by (current_parent_id, predicted_drive_class)
        groups: Dict[Tuple[Optional[int], int], List[int]] = {}
        for f_idx in range(num_fanouts):
            cls = int(pred_matrix[f_idx, stage])
            if cls <= 0:
                continue
            groups.setdefault((sink_parent[f_idx], cls), []).append(f_idx)

        for (p_id, cls), member_sinks in groups.items():
            # Spatial clustering within each group so distant fanouts don't merge badly
            remaining = list(member_sinks)
            clusters: List[List[int]] = []
            while remaining:
                seed = remaining.pop(0)
                sx0, sy0 = sink_xys[seed]
                cluster = [seed]
                still_rem = []
                for other in remaining:
                    ox, oy = sink_xys[other]
                    if abs(ox - sx0) + abs(oy - sy0) <= merge_dist_um:
                        cluster.append(other)
                    else:
                        still_rem.append(other)
                remaining = still_rem
                clusters.append(cluster)

            for cluster in clusters:
                px, py = parent_xy[cluster[0]]
                cx = float(np.mean([sink_xys[i][0] for i in cluster]))
                cy = float(np.mean([sink_xys[i][1] for i in cluster]))
                # Place stage buffer linearly along parent->sink centroid based on remaining stages
                alpha = (stage + 1) / (num_stages + 1)
                cand_x = px + alpha * (cx - px)
                cand_y = py + alpha * (cy - py)

                rc_prob = _gcell_prob_at(rc_map, cand_x, cand_y, gcell_size_um)
                min_slack = (
                    float(np.min([sink_slacks_norm[i] for i in cluster]))
                    if sink_slacks_norm is not None
                    else -0.1
                )

                # Congestion veto for non-critical paths
                if rc_prob >= congestion_veto and min_slack > 0.05:
                    suppressed += 1
                    continue

                opt_x, opt_y = _nudge_away_from_congestion(
                    cand_x, cand_y, rc_map, pa_map, gcell_size_um, core_bbox
                )
                buf_spec = BufferNodeSpec(
                    node_id=next_id,
                    drive_class=cls,
                    x_um=opt_x,
                    y_um=opt_y,
                    stage=stage,
                    fanout_indices=tuple(cluster),
                    parent_node_id=p_id,
                )
                buffers.append(buf_spec)
                area_delta += drive_area_cost.get(cls, 1.0)
                for i in cluster:
                    sink_parent[i] = next_id
                    parent_xy[i] = (opt_x, opt_y)
                next_id += 1

    return BufferTreePlan(
        driver_name=driver_name,
        net_name=net_name,
        buffers=buffers,
        sink_attachments={i: sink_parent[i] for i in range(num_fanouts)},
        estimated_area_delta=area_delta,
        suppressed_count=suppressed,
    )
