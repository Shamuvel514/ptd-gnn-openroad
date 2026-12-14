"""End-to-End Verification & Comparative Ablation Suite for PTD-GNN-OpenROAD.

Tests:
1. Exact reproduction of Paper 2 Fig. 6 Perturbation Graph encodings.
2. Buffer Matrix encoding & Steiner-merged congestion-aware decoding vs. Paper 1 naive decode.
3. PA-1/RC-1 mitigating region extraction & PA-2+ Joint BO vs. PA-only BO.
4. Slack-guarded gate sizing area recovery & OpenSTA path group binning.
5. OpenROAD Tcl guidance generation & tclsh syntax/execution verification.
"""

import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ptd_gnn.buffer_matrix import decode_buffer_matrix_to_tree, encode_buffer_tree_matrix
from ptd_gnn.config import OpenROADConfig, OptimizationConfig
from ptd_gnn.drc_resolver import (
    JointBayesianWhitespaceOptimizer,
    RowPlacementData,
    build_perturbation_graph_encodings,
    extract_mitigating_regions,
    generate_rc_region_adjustments,
)
from ptd_gnn.openroad_emitter import emit_openroad_guidance_tcl
from ptd_gnn.timing_area_opt import bin_violated_paths_for_opensta, select_sizing_with_area_recovery


def test_paper2_fig6_perturbation_graph() -> None:
    """Verify exact reproduction of Paper 2 Fig. 6(a)-(c)."""
    w_init = [2, 2, 1, 1, 2]
    # c3 is a fixed CTS cell (on the right of w3 -> index 2 in 0-based fixed_right_cell)
    fixed_right_cell = [False, False, True, False]
    encodings = build_perturbation_graph_encodings(
        w_init=w_init,
        fixed_right_cell=fixed_right_cell,
        delta_disp=2,
        w_max=2,
    )
    expected = {
        (1, 2, 2, 1, 2),
        (1, 2, 2, 2, 1),
        (2, 1, 2, 1, 2),
        (2, 1, 2, 2, 1),
        (2, 2, 1, 1, 2),
        (2, 2, 1, 2, 1),
    }
    got = {tuple(e) for e in encodings}
    assert got == expected, f"Expected {expected}, got {got}"
    print(f"[PASS] Paper 2 Fig. 6 Perturbation Graph: matched all {len(got)} exact encodings.")


def test_buffer_matrix_steiner_vs_naive() -> None:
    """Verify Buffer Matrix encoding & Steiner-merged congestion-aware decoding."""
    paths = [
        [1, 2, 0, 0],
        [1, 2, 1, 0],
        [1, 2, 0, 0],
        [2, 1, 0, 0],
    ]
    mat = encode_buffer_tree_matrix(num_fanouts=4, max_stages=4, fanout_paths=paths)
    assert mat.shape == (4, 4)

    rc_map = np.zeros((10, 10), dtype=np.float32)
    rc_map[4:6, 4:6] = 0.85  # Congested central region
    pa_map = np.zeros((10, 10), dtype=np.float32)
    pa_map[4:6, 4:6] = 0.70

    # Co-located cluster (sinks 0,1,2 near (20,20)) + distant sink 3 near (5,5)
    plan = decode_buffer_matrix_to_tree(
        driver_name="u_drv",
        net_name="n_crit",
        driver_xy=(10.0, 10.0),
        sink_xys=[(20.0, 20.0), (22.0, 21.0), (19.0, 22.0), (5.0, 5.0)],
        pred_matrix=mat,
        sink_slacks_norm=np.array([-0.15, -0.10, 0.12, 0.20]),
        rc_map=rc_map,
        pa_map=pa_map,
        gcell_size_um=4.0,
        merge_dist_um=12.0,
        congestion_veto=0.75,
    )
    naive_buf_count = int(np.sum(mat > 0))
    assert len(plan.buffers) < naive_buf_count, "Steiner merging should use fewer buffers than naive matrix count"
    print(
        f"[PASS] Buffer Matrix Decode: naive={naive_buf_count} bufs -> "
        f"Steiner+RC-aware={len(plan.buffers)} bufs (area_delta={plan.estimated_area_delta:.2f}, suppressed={plan.suppressed_count})."
    )


def test_joint_bo_vs_pa_only_bo() -> None:
    """Compare Paper 2 PA-only BO against our Joint PA+RC+Timing+WL BO."""
    gh, gw = 12, 12
    pa_map = np.full((gh, gw), 0.15, dtype=np.float32)
    rc_map = np.full((gh, gw), 0.15, dtype=np.float32)
    # PA hotspot block
    pa_map[4:7, 4:7] = 0.78
    # RC hotspot overlaps right side of PA region
    rc_map[4:7, 6:9] = 0.82

    pa_regs = extract_mitigating_regions(pa_map, "PA", gcell_size_um=4.0, threshold=0.5, n_expand=2)
    rc_regs = extract_mitigating_regions(rc_map, "RC", gcell_size_um=4.0, threshold=0.5, n_expand=0)
    assert len(pa_regs) == 1 and len(rc_regs) == 1

    # Synthetic 3-row placement inside PA region (first cell is timing-critical)
    rows = [
        RowPlacementData(
            row_id=r,
            y_um=18.0 + r * 2.72,
            x_start_um=12.0,
            site_width_um=0.46,
            cell_names=[f"c_{r}_0", f"c_{r}_1", f"c_{r}_2", f"c_{r}_3"],
            cell_widths_sites=[3, 3, 3, 3],
            cell_x_sites=[2, 7, 11, 15],
            fixed_mask=[False, False, False, False],
            cell_crit_weights=[0.95, 0.10, 0.15, 0.20],  # c_*_0 is on critical timing path!
            cell_fanout_x_um=[12.92, 16.0, 17.5, 20.0],
            w_init=[2, 2, 1, 1, 2],
        )
        for r in range(3)
    ]

    def eval_fn(r_list, w_choices):
        pa_s, rc_s = 0.0, 0.0
        for row, wv in zip(r_list, w_choices):
            xs = JointBayesianWhitespaceOptimizer.whitespace_to_cell_x_sites(row, wv)
            for i, x_s in enumerate(xs):
                x_um = row.x_start_um + x_s * row.site_width_um
                gx = int(np.clip(x_um / 4.0, 0, gw - 1))
                gy = int(np.clip(row.y_um / 4.0, 0, gh - 1))
                gap = wv[i] + wv[i + 1]
                pa_s += float(pa_map[gy, gx]) / (1.0 + 0.2 * gap)
                rc_s += float(rc_map[gy, gx])
        return pa_s, rc_s

    # Paper 2 PA-only BO (lambdas = 0)
    pa_only_cfg = OptimizationConfig(lambda_rc=0.0, lambda_timing=0.0, lambda_wl=0.0, w_max=3, delta_disp=3, n_bo_iters=25)
    pa_only_opt = JointBayesianWhitespaceOptimizer(pa_only_cfg)
    sites_pa_only = pa_only_opt.optimize_region(rows, eval_fn)

    # Joint PA+RC+Timing+WL BO (ours)
    joint_cfg = OptimizationConfig(lambda_rc=0.35, lambda_timing=0.25, lambda_wl=0.15, w_max=3, delta_disp=3, n_bo_iters=25)
    joint_opt = JointBayesianWhitespaceOptimizer(joint_cfg)
    sites_joint = joint_opt.optimize_region(rows, eval_fn)

    def crit_disp(sites_map):
        return sum(abs(sites_map[r.cell_names[0]] - r.cell_x_sites[0]) for r in rows)

    crit_pa_only = crit_disp(sites_pa_only)
    crit_joint = crit_disp(sites_joint)
    assert crit_joint <= crit_pa_only, "Joint BO should protect critical-path cells better than PA-only BO"
    print(
        f"[PASS] Joint BO vs PA-only BO: critical-path cell displacement = {crit_joint} sites (ours) "
        f"vs {crit_pa_only} sites (Paper 2 PA-only)."
    )


def test_sizing_path_groups_and_openroad_tcl() -> None:
    """Verify sizing area recovery, path grouping, RC adjustments, and Tcl syntax via tclsh."""
    ladders = {
        "NAND2": [("NAND2_X1", 1.2), ("NAND2_X2", 1.8), ("NAND2_X4", 2.8), ("NAND2_X8", 4.4)],
    }
    decisions = select_sizing_with_area_recovery(
        inst_names=["u_crit", "u_slack_ok", "u_pa_dense"],
        current_masters=["NAND2_X1", "NAND2_X4", "NAND2_X2"],
        pred_drive_classes=[2, 2, 3],
        available_masters_by_family=ladders,
        inst_families=["NAND2", "NAND2", "NAND2"],
        pred_slacks_ns=[-0.25, 0.60, 0.30],
        clock_period_ns=2.0,
        pos_slack_downsize_ratio=0.15,
        pa_hotspot_flags=[False, False, True],
    )
    actions = {d.inst_name: d.action for d in decisions}
    assert actions["u_crit"] == "upsize"
    assert actions["u_slack_ok"] == "area_recover"
    assert "u_pa_dense" not in actions  # suppressed upsizing inside PA hotspot

    path_groups = bin_violated_paths_for_opensta(
        [("ff1", "ff2", -0.10), ("ff3", "ff4", -0.85)],
        clock_period_ns=2.0,
        num_groups=5,
    )
    assert path_groups[1].weight > path_groups[0].weight

    or_cfg = OpenROADConfig()
    opt_cfg = OptimizationConfig()
    rc_map = np.zeros((8, 8), dtype=np.float32)
    rc_map[2:4, 2:4] = 0.80
    rc_regs = extract_mitigating_regions(rc_map, "RC", or_cfg.gcell_size_um, 0.5, 0)
    rc_boxes = generate_rc_region_adjustments(rc_regs, opt_cfg)
    assert len(rc_boxes) == len(opt_cfg.rc_lower_layers) + len(opt_cfg.rc_upper_layers)

    buf_plan = decode_buffer_matrix_to_tree(
        driver_name="u_crit",
        net_name="net_crit",
        driver_xy=(10.0, 10.0),
        sink_xys=[(30.0, 12.0), (32.0, 14.0)],
        pred_matrix=np.array([[1, 2, 0, 0], [1, 2, 0, 0]], dtype=np.int64),
    )

    tmp_dir = ROOT / "tests" / "_tmp_tcl_check"
    pre_tcl, rc_tcl = emit_openroad_guidance_tcl(
        str(tmp_dir / "guidance.tcl"),
        sizing_decisions=decisions,
        buffer_plans=[buf_plan],
        path_groups=path_groups,
        pa_cell_locations_dbu={"u_slack_ok": (12000, 27200)},
        pa_padding_sites={"u_slack_ok": (1, 1)},
        rc_adjustments=rc_boxes,
        or_cfg=or_cfg,
    )

    tclsh = shutil.which("tclsh")
    if tclsh:
        # Mock OpenROAD/OpenDB Tcl procs to validate syntax & control flow in real tclsh
        harness = tmp_dir / "mock_openroad.tcl"
        harness.write_text(
            """
namespace eval ord { proc get_db_block {} { return "MOCK_BLOCK" } }
namespace eval odb {
    proc dbInst_create {b m n} { return "MOCK_INST" }
    proc dbNet_create {b n} { return "MOCK_NET" }
}
proc MOCK_BLOCK {args} {
    set cmd [lindex $args 0]
    if {$cmd eq "getDbUnitsPerMicron"} { return 1000 }
    if {$cmd eq "findNet"} { return "MOCK_NET" }
    if {$cmd eq "getDb"} { return "MOCK_DB" }
    if {$cmd eq "findInst"} { return "MOCK_INST" }
    return "NULL"
}
proc MOCK_DB {args} { return "MOCK_MASTER" }
proc MOCK_NET {args} {
    if {[lindex $args 0] eq "getITerms"} { return [list "MOCK_IT1" "MOCK_IT2"] }
    return ""
}
proc MOCK_IT1 {args} { if {[lindex $args 0] eq "getIoType"} { return "OUTPUT" }; return "" }
proc MOCK_IT2 {args} { if {[lindex $args 0] eq "getIoType"} { return "INPUT" }; return "" }
proc MOCK_INST {args} {
    if {[lindex $args 0] eq "getITerms"} { return [list] }
    return ""
}
proc replace_cell {args} {}
proc set_placement_padding {args} {}
proc group_path {args} {}
proc get_pins {args} { return $args }
proc set_global_routing_region_adjustment {args} {}
source [lindex $argv 0]
source [lindex $argv 1]
ptd_apply_rc_adjustments
ptd_clear_rc_adjustments
puts "TCLSH_SYNTAX_AND_EXEC_OK"
""",
            encoding="utf-8",
        )
        res = subprocess.run([tclsh, str(harness), pre_tcl, rc_tcl], capture_output=True, text=True, check=True)
        assert "TCLSH_SYNTAX_AND_EXEC_OK" in res.stdout, res.stdout + res.stderr
        print("[PASS] OpenROAD Tcl guidance & RC adjustment scripts validated with tclsh.")
    shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    test_paper2_fig6_perturbation_graph()
    test_buffer_matrix_steiner_vs_naive()
    test_joint_bo_vs_pa_only_bo()
    test_sizing_path_groups_and_openroad_tcl()
    print("\nALL VERIFICATION CHECKS PASSED.")
