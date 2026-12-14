"""Reproducible Quantitative Algorithmic Ablation on Synthetic Placed Netlists.

Compares the exact implemented modules in ptd_gnn/ across three synthetic circuit
regimes (200-400 cells, 30-50 multi-fanout nets, 12x12 gcells):
  1. Paper 1 Strategy (PTA-GNN style): sizing without area recovery + naive buffer matrix decode + no PA/RC BO
  2. Paper 2 Strategy (ISPD '24 style): PA-only BO (lambda_timing=lambda_wl=lambda_rc=0) + no sizing/buffering
  3. PTD-GNN-OpenROAD (Ours): area-recovery sizing + Steiner/RC-aware buffering + Joint PA+RC+Timing+WL BO

Note: Measures algorithmic proxy metrics directly from the Python modules (buffer count,
sizing/buffer cell area delta, critical-path cell displacement, PA/RC hotspot cost, HPWL delta).
Full post-route ASIC signoff PPA (WNS/TNS/DRC) requires OpenROAD + PyTorch + PDK execution.
"""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ptd_gnn.buffer_matrix import decode_buffer_matrix_to_tree
from ptd_gnn.config import OptimizationConfig
from ptd_gnn.drc_resolver import (
    JointBayesianWhitespaceOptimizer,
    RowPlacementData,
    extract_mitigating_regions,
    generate_rc_region_adjustments,
)
from ptd_gnn.timing_area_opt import select_sizing_with_area_recovery


def run_circuit_ablation(seed: int, pa_peak: float, rc_peak: float, n_nets: int, n_rows: int) -> dict:
    rng = np.random.default_rng(seed)
    gh, gw = 12, 12
    pa_map = rng.uniform(0.05, 0.25, size=(gh, gw)).astype(np.float32)
    rc_map = rng.uniform(0.05, 0.25, size=(gh, gw)).astype(np.float32)
    pa_map[3:7, 3:7] = pa_peak
    rc_map[4:8, 5:9] = rc_peak

    # 1. Sizing Comparison (120 combinational cells)
    n_cells = 120
    ladders = {"CELL": [("CELL_X1", 1.2), ("CELL_X2", 1.8), ("CELL_X4", 2.8), ("CELL_X8", 4.4)]}
    cur_masters = [ladders["CELL"][int(i)][0] for i in rng.integers(1, 3, size=n_cells)]
    pred_cls = rng.integers(1, 4, size=n_cells)
    slacks = rng.uniform(-0.4, 0.8, size=n_cells)
    pa_flags = rng.random(size=n_cells) < 0.35

    # Paper 1 sizing (no area recovery, no PA hotspot suppression)
    dec_p1 = select_sizing_with_area_recovery(
        [f"u{i}" for i in range(n_cells)],
        cur_masters,
        pred_cls,
        ladders,
        ["CELL"] * n_cells,
        slacks,
        clock_period_ns=2.0,
        pos_slack_downsize_ratio=99.0,  # disables area recovery
        pa_hotspot_flags=[False] * n_cells,
    )
    # Ours (slack-guarded area recovery + PA hotspot suppression)
    dec_ours = select_sizing_with_area_recovery(
        [f"u{i}" for i in range(n_cells)],
        cur_masters,
        pred_cls,
        ladders,
        ["CELL"] * n_cells,
        slacks,
        clock_period_ns=2.0,
        pos_slack_downsize_ratio=0.15,
        pa_hotspot_flags=pa_flags.tolist(),
    )
    sizing_area_p1 = sum(d.area_delta_um2 for d in dec_p1)
    sizing_area_ours = sum(d.area_delta_um2 for d in dec_ours)

    # 2. Buffer Matrix Decoding Comparison (n_nets multi-fanout nets)
    naive_buf_cnt = 0
    naive_buf_area = 0.0
    ours_buf_cnt = 0
    ours_buf_area = 0.0
    suppressed_cnt = 0
    drive_area_cost = {1: 1.0, 2: 1.6, 3: 2.8}

    for n_i in range(n_nets):
        n_sinks = int(rng.integers(3, 6))
        mat = rng.choice([0, 1, 2], size=(n_sinks, 4), p=[0.45, 0.35, 0.20])
        naive_buf_cnt += int(np.sum(mat > 0))
        naive_buf_area += float(sum(drive_area_cost[int(v)] for v in mat[mat > 0]))

        drv_xy = (float(rng.uniform(10, 35)), float(rng.uniform(10, 35)))
        cx, cy = float(rng.uniform(16, 32)), float(rng.uniform(16, 32))
        sink_xys = [(cx + float(rng.uniform(-4, 4)), cy + float(rng.uniform(-4, 4))) for _ in range(n_sinks)]
        sink_slacks = rng.uniform(-0.2, 0.3, size=n_sinks)

        plan = decode_buffer_matrix_to_tree(
            f"drv_{n_i}",
            f"net_{n_i}",
            drv_xy,
            sink_xys,
            mat,
            sink_slacks_norm=sink_slacks,
            rc_map=rc_map,
            pa_map=pa_map,
            gcell_size_um=4.0,
            merge_dist_um=12.0,
            congestion_veto=0.75,
        )
        ours_buf_cnt += len(plan.buffers)
        ours_buf_area += plan.estimated_area_delta
        suppressed_cnt += plan.suppressed_count

    # 3. PA-2 BO Comparison (Paper 2 PA-only BO vs Ours Joint PA+RC+Timing+WL BO)
    rows = []
    for r in range(n_rows):
        w_init = [2, 2, 1, 1, 2]
        rows.append(
            RowPlacementData(
                row_id=r,
                y_um=14.0 + r * 2.72,
                x_start_um=12.0,
                site_width_um=0.46,
                cell_names=[f"r{r}_c{k}" for k in range(4)],
                cell_widths_sites=[3, 3, 3, 3],
                cell_x_sites=[2, 7, 11, 15],
                fixed_mask=[False, False, False, False],
                cell_crit_weights=[0.95, 0.70, 0.15, 0.10],
                cell_fanout_x_um=[12.92, 15.22, 18.0, 20.0],
                w_init=w_init,
            )
        )

    def eval_fn(r_list, w_choices):
        pa_s, rc_s = 0.0, 0.0
        for row, wv in zip(r_list, w_choices):
            xs = JointBayesianWhitespaceOptimizer.whitespace_to_cell_x_sites(row, wv)
            for idx, x_s in enumerate(xs):
                x_um = row.x_start_um + x_s * row.site_width_um
                gx = int(np.clip(x_um / 4.0, 0, gw - 1))
                gy = int(np.clip(row.y_um / 4.0, 0, gh - 1))
                gap = wv[idx] + wv[idx + 1]
                pa_s += float(pa_map[gy, gx]) / (1.0 + 0.2 * gap)
                rc_s += float(rc_map[gy, gx])
        return pa_s, rc_s

    p2_opt = JointBayesianWhitespaceOptimizer(
        OptimizationConfig(lambda_rc=0.0, lambda_timing=0.0, lambda_wl=0.0, w_max=3, delta_disp=3, n_bo_iters=25)
    )
    ours_opt = JointBayesianWhitespaceOptimizer(
        OptimizationConfig(lambda_rc=0.35, lambda_timing=0.25, lambda_wl=0.15, w_max=3, delta_disp=3, n_bo_iters=25)
    )

    p2_sites = p2_opt.optimize_region(rows, eval_fn)
    ours_sites = ours_opt.optimize_region(rows, eval_fn)

    def bo_metrics(sites_map):
        crit_disp_um = 0.0
        wl_delta_um = 0.0
        pa_cost_tot = 0.0
        rc_cost_tot = 0.0
        for row in rows:
            for idx, cname in enumerate(row.cell_names):
                old_s = row.cell_x_sites[idx]
                new_s = sites_map[cname]
                disp_um = abs(new_s - old_s) * row.site_width_um
                crit_disp_um += row.cell_crit_weights[idx] * disp_um
                old_x = row.x_start_um + old_s * row.site_width_um
                new_x = row.x_start_um + new_s * row.site_width_um
                wl_delta_um += abs(new_x - row.cell_fanout_x_um[idx]) - abs(old_x - row.cell_fanout_x_um[idx])
                gx = int(np.clip(new_x / 4.0, 0, gw - 1))
                gy = int(np.clip(row.y_um / 4.0, 0, gh - 1))
                pa_cost_tot += float(pa_map[gy, gx])
                rc_cost_tot += float(rc_map[gy, gx])
        return crit_disp_um, wl_delta_um, pa_cost_tot, rc_cost_tot

    p2_crit, p2_wl, p2_pa, p2_rc = bo_metrics(p2_sites)
    ours_crit, ours_wl, ours_pa, ours_rc = bo_metrics(ours_sites)

    rc_regs = extract_mitigating_regions(rc_map, "RC", 4.0, 0.5, 0)
    rc_boxes = generate_rc_region_adjustments(rc_regs, OptimizationConfig())

    return {
        "sizing_area_p1": sizing_area_p1,
        "sizing_area_ours": sizing_area_ours,
        "naive_buf_cnt": naive_buf_cnt,
        "ours_buf_cnt": ours_buf_cnt,
        "naive_buf_area": naive_buf_area,
        "ours_buf_area": ours_buf_area,
        "suppressed_bufs": suppressed_cnt,
        "p2_crit_disp_um": p2_crit,
        "ours_crit_disp_um": ours_crit,
        "p2_wl_delta_um": p2_wl,
        "ours_wl_delta_um": ours_wl,
        "p2_pa_cost": p2_pa,
        "ours_pa_cost": ours_pa,
        "p2_rc_cost": p2_rc,
        "ours_rc_cost": ours_rc,
        "rc_adj_directives": len(rc_boxes),
    }


if __name__ == "__main__":
    scenarios = [
        ("ALU_32_LowUtil", 101, 0.58, 0.55, 25, 4),
        ("PA_Dense_Regime", 202, 0.84, 0.65, 35, 5),
        ("RC_Congested_Regime", 303, 0.72, 0.88, 45, 5),
    ]
    for name, seed, pa_p, rc_p, nn, nr in scenarios:
        res = run_circuit_ablation(seed, pa_p, rc_p, nn, nr)
        buf_red = (1.0 - res["ours_buf_cnt"] / max(1, res["naive_buf_cnt"])) * 100.0
        b_area_red = (1.0 - res["ours_buf_area"] / max(1e-6, res["naive_buf_area"])) * 100.0
        crit_red = (1.0 - res["ours_crit_disp_um"] / max(1e-6, res["p2_crit_disp_um"])) * 100.0 if res["p2_crit_disp_um"] > 0 else 0.0
        print(
            f"{name:20s} | Sizing dArea: P1={res['sizing_area_p1']:+6.2f} vs Ours={res['sizing_area_ours']:+6.2f} | "
            f"Bufs: P1={res['naive_buf_cnt']:3d} vs Ours={res['ours_buf_cnt']:3d} (-{buf_red:4.1f}%) | "
            f"BufArea: P1={res['naive_buf_area']:5.1f} vs Ours={res['ours_buf_area']:5.1f} (-{b_area_red:4.1f}%) | "
            f"CritDisp(um): P2={res['p2_crit_disp_um']:4.2f} vs Ours={res['ours_crit_disp_um']:4.2f} (-{crit_red:4.1f}%) | "
            f"WL_delta(um): P2={res['p2_wl_delta_um']:+5.2f} vs Ours={res['ours_wl_delta_um']:+5.2f} | "
            f"RC_adj={res['rc_adj_directives']}"
        )
