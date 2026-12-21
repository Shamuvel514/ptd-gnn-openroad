"""Verification suite for advanced STA, Placement, Routing, and ORFS Closed-Loop modules."""

import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.orfs_closed_loop import ORFSFlowParEGOOptimizer, ORFSRunMetrics, format_research_comparison_markdown
from ptd_gnn.config import OpenROADConfig
from ptd_gnn.drc_resolver import extract_mitigating_regions
from ptd_gnn.openroad_emitter import emit_openroad_guidance_tcl
from ptd_gnn.placement_opt import CellPinProfile, LagrangianNetWeighter, optimize_pa_row_orientations_dp
from ptd_gnn.routing_opt import compute_directional_rc_adjustments, recommend_critical_net_ndrs
from ptd_gnn.sta_engine import compute_congestion_detour_delays, run_numpy_sta


def test_topological_sta_and_detour() -> None:
    # 5-node DAG: 0 -> 1 -> 3 -> 4 and 0 -> 2 -> 4
    edge_index = np.array([[0, 1, 3, 0, 2], [1, 3, 4, 2, 4]], dtype=np.int64)
    base_delays = np.array([0.45, 0.65, 0.70, 0.25, 0.30], dtype=np.float64)
    edge_lengths = np.array([25.0, 40.0, 35.0, 10.0, 12.0], dtype=np.float64)

    rc_map = np.zeros((4, 4), dtype=np.float32)
    rc_map[1, 1] = 0.90  # Node 1 & 3 sit inside RC hotspot
    node_gcell = np.array([0, 5, 2, 5, 10], dtype=np.int64)

    sta_clean = run_numpy_sta(5, edge_index, base_delays, clock_period_ns=1.70, setup_margin_ns=0.05)
    detour_delays = compute_congestion_detour_delays(base_delays, edge_index, edge_lengths, rc_map, node_gcell)
    sta_detour = run_numpy_sta(5, edge_index, detour_delays, clock_period_ns=1.70, setup_margin_ns=0.05)

    assert sta_clean.wns_ns < 0.0
    assert sta_detour.wns_ns < sta_clean.wns_ns, "RC detour should capture additional timing degradation"
    print(f"[PASS] TopologicalSTA: clean WNS={sta_clean.wns_ns:.4f} ns, RC-detour WNS={sta_detour.wns_ns:.4f} ns, NVP={sta_detour.nvp}")


def test_zero_disp_dp_flip_and_lagrangian() -> None:
    # Two adjacent cells with facing high pin densities (0.9 right facing 0.9 left, 0 gap)
    cells = [
        CellPinProfile("u0", 1.84, left_pin_density=0.1, right_pin_density=0.9, internal_wl_bias=0.0, current_orient="R0"),
        CellPinProfile("u1", 1.84, left_pin_density=0.9, right_pin_density=0.1, internal_wl_bias=0.0, current_orient="R0"),
        CellPinProfile("u2", 1.84, left_pin_density=0.1, right_pin_density=0.8, internal_wl_bias=0.0, current_orient="R0"),
    ]
    flips = optimize_pa_row_orientations_dp(cells, gap_sites_between=[0, 0])
    assert len(flips) >= 1, "DP flipper should resolve facing pin-density collisions"

    lnw = LagrangianNetWeighter()
    weights = lnw.update(["n_crit", "n_ok"], [-0.35, 0.25], [0.80, 0.10], clock_period_ns=2.0)
    assert weights["n_crit"] > weights["n_ok"] == 1.0
    gp_rec = lnw.recommend_global_place_params(mean_pa=0.60, mean_rc=0.70, wns_ns=-0.35, clock_period_ns=2.0)
    assert gp_rec["routability_driven"] and gp_rec["timing_driven"]
    print(f"[PASS] Placement Opt: {len(flips)} zero-disp flips, crit net weight={weights['n_crit']:.3f}, GP density={gp_rec['place_density']}")


def test_directional_rc_and_orfs_bo() -> None:
    rc_map = np.zeros((8, 8), dtype=np.float32)
    rc_map[3:5, 3:5] = 0.85
    h_rudy = np.full((8, 8), 2.5, dtype=np.float32)  # Strongly horizontal congestion
    v_rudy = np.full((8, 8), 0.5, dtype=np.float32)

    regs = extract_mitigating_regions(rc_map, "RC", gcell_size_um=4.0, threshold=0.5, n_expand=0)
    boxes = compute_directional_rc_adjustments(regs, h_rudy, v_rudy, gcell_size_um=4.0)
    h_adjs = [b.adjustment for b in boxes if b.layer == "met1"]
    v_adjs = [b.adjustment for b in boxes if b.layer == "met2"]
    assert h_adjs and v_adjs and h_adjs[0] > v_adjs[0], "Horizontal layers should get stronger adjustment under H-RUDY"

    ndr = recommend_critical_net_ndrs(["n_crit", "n_cong"], [-0.40, -0.40], [0.30, 0.85], clock_period_ns=2.0)
    assert ndr is not None and ndr.net_names == ["n_crit"]

    # Validate ORFS ParEGO BO loop + Markdown formatting
    base = ORFSRunMetrics("Baseline_ORFS", wns_ns=-0.42, tns_ns=-18.5, stdcell_area_um2=1200.0, wirelength_um=9500.0, drc_violations=28, grt_overflow=14)
    bo = ORFSFlowParEGOOptimizer(clock_period_ns=2.0)
    for step in range(4):
        u, cfg = bo.suggest_next_config()
        sim_m = ORFSRunMetrics(
            f"PTD_iter_{step}",
            wns_ns=-0.22 + 0.02 * step,
            tns_ns=-9.0 + 0.8 * step,
            stdcell_area_um2=1140.0,
            wirelength_um=9100.0,
            drc_violations=16,
            grt_overflow=4,
        )
        bo.observe(u, cfg, sim_m, base)
    md = format_research_comparison_markdown(base, [bo.history[-1][1]])
    assert "PTD_iter_3" in md

    # Validate updated emitter with flips + NDR via tclsh
    tmp_dir = ROOT / "tests" / "_tmp_adv_tcl"
    pre_tcl, rc_tcl = emit_openroad_guidance_tcl(
        str(tmp_dir / "guidance.tcl"),
        sizing_decisions=[],
        buffer_plans=[],
        path_groups=[],
        pa_cell_locations_dbu={},
        pa_padding_sites={},
        rc_adjustments=boxes,
        or_cfg=OpenROADConfig(),
        pa_flip_orients={"u0": "MY"},
        ndr_rec=ndr,
    )
    tclsh = shutil.which("tclsh")
    if tclsh:
        harness = tmp_dir / "mock_adv.tcl"
        harness.write_text(
            """
namespace eval ord { proc get_db_block {} { return "MOCK_BLOCK" } }
proc MOCK_BLOCK {args} {
    if {[lindex $args 0] eq "getDbUnitsPerMicron"} { return 1000 }
    if {[lindex $args 0] eq "findInst"} { return "MOCK_INST" }
    return "NULL"
}
proc MOCK_INST {args} {}
proc create_ndr {args} {}
proc assign_ndr {args} {}
proc set_global_routing_region_adjustment {args} {}
source [lindex $argv 0]
source [lindex $argv 1]
ptd_apply_ndr
ptd_apply_rc_adjustments
ptd_clear_rc_adjustments
puts "ADV_TCL_OK"
""",
            encoding="utf-8",
        )
        res = subprocess.run([tclsh, str(harness), pre_tcl, rc_tcl], capture_output=True, text=True, check=True)
        assert "ADV_TCL_OK" in res.stdout
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[PASS] Directional RC-2++ (H_adj={h_adjs[0]}, V_adj={v_adjs[0]}), NDR={ndr.net_names}, and ORFS ParEGO BO verified.")


if __name__ == "__main__":
    test_topological_sta_and_detour()
    test_zero_disp_dp_flip_and_lagrangian()
    test_directional_rc_and_orfs_bo()
    print("\nALL ADVANCED MODULE TESTS PASSED.")
