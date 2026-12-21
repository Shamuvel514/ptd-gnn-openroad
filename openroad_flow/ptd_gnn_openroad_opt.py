"""OpenROAD Python (`openroad -python`) Integration for PTD-GNN-OpenROAD.

Run directly inside OpenROAD after global placement:
    openroad -python openroad_flow/ptd_gnn_openroad_opt.py \
        --def-file placed.def --lef tech.lef --lef cells.lef \
        --lib slow.lib --sdc design.sdc \
        --checkpoint weights/ptd_gnn.pt --out-dir results/
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
from typing import Dict, List, Tuple
import numpy as np

from ptd_gnn.buffer_matrix import BufferTreePlan, decode_buffer_matrix_to_tree
from ptd_gnn.config import ModelConfig, OpenROADConfig, OptimizationConfig
from ptd_gnn.drc_resolver import (
    JointBayesianWhitespaceOptimizer,
    RowPlacementData,
    extract_mitigating_regions,
    generate_rc_region_adjustments,
)
from ptd_gnn.openroad_emitter import emit_openroad_guidance_tcl
from ptd_gnn.placement_opt import CellPinProfile, LagrangianNetWeighter, optimize_pa_row_orientations_dp
from ptd_gnn.routing_opt import (
    compute_directional_rc_adjustments,
    parse_orfs_congestion_report,
    recommend_critical_net_ndrs,
)
from ptd_gnn.sta_engine import compute_congestion_detour_delays, run_numpy_sta
from ptd_gnn.timing_area_opt import bin_violated_paths_for_opensta, select_sizing_with_area_recovery


def _build_master_ladders(db, dbu: int) -> Tuple[Dict[str, List[Tuple[str, float]]], Dict[str, str]]:
    """Group standard cell masters by logic family (e.g. NAND2X1 -> NAND2) sorted by area."""
    family_map: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    master_to_family: Dict[str, str] = {}
    for lib in db.getLibs():
        for master in lib.getMasters():
            if master.isFiller() or master.isEndCap() or master.isBlock():
                continue
            m_name = master.getName()
            fam = m_name.rsplit("_", 1)[0] if "_" in m_name else m_name
            area_um2 = (master.getWidth() / dbu) * (master.getHeight() / dbu)
            family_map[fam].append((m_name, area_um2))
            master_to_family[m_name] = fam

    for fam in family_map:
        family_map[fam].sort(key=lambda item: item[1])
    return dict(family_map), master_to_family


def extract_features_from_opendb(design, block, or_cfg: OpenROADConfig) -> dict:
    """Extract DAG node/edge features, STA slacks, row layouts, and 2D PA/RC grids."""
    dbu = block.getDbUnitsPerMicron()
    core = block.getCoreArea()
    llx_um, lly_um = core.xMin() / dbu, core.yMin() / dbu
    urx_um, ury_um = core.xMax() / dbu, core.yMax() / dbu

    g_w = max(4, int(np.ceil((urx_um - llx_um) / or_cfg.gcell_size_um)))
    g_h = max(4, int(np.ceil((ury_um - lly_um) / or_cfg.gcell_size_um)))

    insts = [inst for inst in block.getInsts() if not inst.getMaster().isFiller()]
    inst_idx_map = {inst.getName(): idx for idx, inst in enumerate(insts)}
    n_nodes = len(insts)

    node_x = np.zeros((n_nodes, 16), dtype=np.float32)
    node_gcell = np.zeros(n_nodes, dtype=np.int64)
    pa_grid = np.zeros((6, g_h, g_w), dtype=np.float32)
    rc_grid = np.zeros((6, g_h, g_w), dtype=np.float32)

    inst_names: List[str] = []
    cur_masters: List[str] = []
    inst_xy: List[Tuple[float, float]] = []
    inst_widths_sites: List[int] = []
    inst_slacks_ns: List[float] = []
    inst_fixed: List[bool] = []
    site_w_dbu = max(1, int(round(or_cfg.site_width_um * dbu)))

    for i, inst in enumerate(insts):
        master = inst.getMaster()
        name = inst.getName()
        inst_names.append(name)
        cur_masters.append(master.getName())

        bx, by = inst.getLocation()
        x_um, y_um = bx / dbu, by / dbu
        inst_xy.append((x_um, y_um))
        inst_widths_sites.append(max(1, int(round(master.getWidth() / site_w_dbu))))
        inst_fixed.append(inst.isFixed() or ("clk" in name.lower()))

        area_um2 = (master.getWidth() / dbu) * (master.getHeight() / dbu)
        gx = int(np.clip((x_um - llx_um) / or_cfg.gcell_size_um, 0, g_w - 1))
        gy = int(np.clip((y_um - lly_um) / or_cfg.gcell_size_um, 0, g_h - 1))
        node_gcell[i] = gy * g_w + gx

        worst_slack = 0.0
        try:
            worst_slack = float(design.getPinSlack(inst.getITerms()[0]))
        except Exception:
            worst_slack = 0.0
        inst_slacks_ns.append(worst_slack)

        fanins = sum(1 for it in inst.getITerms() if it.getIoType() == "INPUT" and it.getNet() is not None)
        fanouts = sum(
            max(0, len(it.getNet().getITerms()) - 1)
            for it in inst.getITerms()
            if it.getIoType() == "OUTPUT" and it.getNet() is not None
        )

        node_x[i, 0] = worst_slack
        node_x[i, 1] = worst_slack
        node_x[i, 5] = area_um2
        node_x[i, 6] = (x_um - llx_um) / max(1.0, urx_um - llx_um)
        node_x[i, 7] = (y_um - lly_um) / max(1.0, ury_um - lly_um)
        node_x[i, 8] = 1.0
        node_x[i, 10] = float(fanins)
        node_x[i, 11] = float(fanouts)
        node_x[i, 15] = worst_slack / max(or_cfg.clock_period_ns, 1e-6)

        pa_grid[0, gy, gx] += len(inst.getITerms())
        pa_grid[3, gy, gx] += area_um2 / (or_cfg.gcell_size_um ** 2)

    src_list, dst_list, edge_attrs = [], [], []
    fanout_pairs: List[Tuple[int, int]] = []
    net_specs: List[Tuple[str, str, int, List[int]]] = []

    for net in block.getNets():
        if net.isSpecial():
            continue
        iterms = list(net.getITerms())
        drivers = [it for it in iterms if it.getIoType() == "OUTPUT"]
        sinks = [it for it in iterms if it.getIoType() == "INPUT"]
        if not drivers or not sinks:
            continue
        drv_inst = drivers[0].getInst()
        if drv_inst.getName() not in inst_idx_map:
            continue
        u = inst_idx_map[drv_inst.getName()]
        ux, uy = inst_xy[u]

        xs, ys, sink_indices = [ux], [uy], []
        for sit in sinks:
            s_inst = sit.getInst()
            if s_inst.getName() not in inst_idx_map:
                continue
            v = inst_idx_map[s_inst.getName()]
            vx, vy = inst_xy[v]
            xs.append(vx)
            ys.append(vy)
            sink_indices.append(v)
            dx, dy = vx - ux, vy - uy
            dist = abs(dx) + abs(dy)
            src_list.append(u)
            dst_list.append(v)
            edge_attrs.append([dx, dy, dist, 0.002 * dist, 0.0])
            fanout_pairs.append((u, v))

        if sink_indices:
            net_specs.append((net.getName(), drv_inst.getName(), u, sink_indices))

        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        gx0 = int(np.clip((min_x - llx_um) / or_cfg.gcell_size_um, 0, g_w - 1))
        gx1 = int(np.clip((max_x - llx_um) / or_cfg.gcell_size_um, 0, g_w - 1))
        gy0 = int(np.clip((min_y - lly_um) / or_cfg.gcell_size_um, 0, g_h - 1))
        gy1 = int(np.clip((max_y - lly_um) / or_cfg.gcell_size_um, 0, g_h - 1))
        span = max(1, (gx1 - gx0 + 1) * (gy1 - gy0 + 1))
        rudy_val = ((max_x - min_x) + (max_y - min_y)) / (span * or_cfg.gcell_size_um)
        if span > 1:
            rc_grid[0, gy0 : gy1 + 1, gx0 : gx1 + 1] += rudy_val
            rc_grid[2, gy0 : gy1 + 1, gx0 : gx1 + 1] += 1.0
        else:
            rc_grid[1, gy0, gx0] += rudy_val
            rc_grid[3, gy0, gx0] += 1.0

    edge_index = np.array([src_list, dst_list], dtype=np.int64) if src_list else np.zeros((2, 0), dtype=np.int64)
    edge_attr = np.array(edge_attrs, dtype=np.float32) if edge_attrs else np.zeros((0, 5), dtype=np.float32)
    fanout_pair_arr = np.array(fanout_pairs, dtype=np.int64) if fanout_pairs else np.zeros((0, 2), dtype=np.int64)

    return {
        "node_x": node_x,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "fanout_pairs": fanout_pair_arr,
        "node_gcell": node_gcell,
        "pa_grid": pa_grid[None, ...],
        "rc_grid": rc_grid[None, ...],
        "inst_names": inst_names,
        "cur_masters": cur_masters,
        "inst_xy": inst_xy,
        "inst_widths_sites": inst_widths_sites,
        "inst_slacks_ns": inst_slacks_ns,
        "inst_fixed": inst_fixed,
        "net_specs": net_specs,
        "grid_shape": (g_h, g_w),
        "core_origin": (llx_um, lly_um),
        "core_bbox": (llx_um, lly_um, urx_um, ury_um),
        "dbu": dbu,
    }


def _build_rows_for_pa_region(reg, feats: dict, or_cfg: OpenROADConfig) -> List[RowPlacementData]:
    """Group cells inside a PA mitigating region into row-wise whitespace vectors."""
    llx, lly, urx, ury = reg.bbox_um
    ox, oy = feats["core_origin"]
    row_buckets: Dict[int, List[int]] = defaultdict(list)

    for idx, (x_um, y_um) in enumerate(feats["inst_xy"]):
        if llx <= x_um <= urx and lly <= y_um <= ury:
            row_id = int(round((y_um - oy) / or_cfg.row_height_um))
            row_buckets[row_id].append(idx)

    rows: List[RowPlacementData] = []
    for row_id, indices in sorted(row_buckets.items()):
        if len(indices) < 2:
            continue
        indices.sort(key=lambda i: feats["inst_xy"][i][0])
        x_start = llx
        site_w = or_cfg.site_width_um

        c_names, c_widths, c_x_sites, c_fixed, c_crit, c_fanout_x, w_init = [], [], [], [], [], [], []
        cursor_site = 0
        for idx in indices:
            x_um, _ = feats["inst_xy"][idx]
            x_site = max(cursor_site, int(round((x_um - x_start) / site_w)))
            w_init.append(x_site - cursor_site)
            w_cell = feats["inst_widths_sites"][idx]
            c_names.append(feats["inst_names"][idx])
            c_widths.append(w_cell)
            c_x_sites.append(x_site)
            c_fixed.append(feats["inst_fixed"][idx])
            slk = feats["inst_slacks_ns"][idx]
            c_crit.append(float(np.clip(1.0 - slk / max(or_cfg.clock_period_ns, 1e-6), 0.0, 1.0)))
            c_fanout_x.append(x_um)
            cursor_site = x_site + w_cell

        end_site = max(cursor_site, int(round((urx - x_start) / site_w)))
        w_init.append(max(0, end_site - cursor_site))
        rows.append(
            RowPlacementData(
                row_id=row_id,
                y_um=oy + row_id * or_cfg.row_height_um,
                x_start_um=x_start,
                site_width_um=site_w,
                cell_names=c_names,
                cell_widths_sites=c_widths,
                cell_x_sites=c_x_sites,
                fixed_mask=c_fixed,
                cell_crit_weights=c_crit,
                cell_fanout_x_um=c_fanout_x,
                w_init=w_init,
            )
        )
    return rows


def run_openroad_optimization(args: argparse.Namespace) -> None:
    try:
        import openroad  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "This script must be executed inside OpenROAD Python (`openroad -python`)."
        ) from exc

    import torch
    from ptd_gnn.models import PTDUnifiedModel

    or_cfg = OpenROADConfig(clock_period_ns=args.clock_period)
    m_cfg = ModelConfig()
    opt_cfg = OptimizationConfig()
    mode = args.mode

    # Configure ablation / baseline modes cleanly
    enable_sizing = mode != "paper2"
    enable_buffering = mode != "paper2"
    enable_path_groups = mode != "paper2"
    enable_pa = mode != "paper1"
    enable_rc = mode != "paper1"
    enable_flip = mode not in ("paper1", "paper2", "no_flip")
    if mode in ("paper1", "no_area_rec"):
        opt_cfg.pos_slack_downsize_ratio = 99.0  # disables slack-guarded area recovery
    if mode in ("paper1", "no_steiner"):
        opt_cfg.buf_merge_dist_threshold = 0.0   # disables common-trunk merging
        opt_cfg.buf_congestion_veto = 1.1        # disables RC veto
    if mode in ("paper2", "no_joint_bo"):
        opt_cfg.lambda_rc = 0.0
        opt_cfg.lambda_timing = 0.0
        opt_cfg.lambda_wl = 0.0
    use_uniform_rc = mode in ("paper2", "uniform_rc")

    tech = openroad.Tech()
    for lef in args.lef:
        tech.readLef(lef)
    design = openroad.Design(tech)
    design.readDef(args.def_file)
    for lib in args.lib:
        tech.readLiberty(lib)
    design.evalTclString(f"read_sdc {args.sdc}")
    design.evalTclString("estimate_parasitics -placement")

    block = design.getBlock()
    db = block.getDb() if hasattr(block, "getDb") else tech.getDB()
    feats = extract_features_from_opendb(design, block, or_cfg)
    family_map, master_to_family = _build_master_ladders(db, feats["dbu"])

    model = PTDUnifiedModel(m_cfg)
    if args.checkpoint and Path(args.checkpoint).exists():
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    model.eval()

    t_gnn0 = time.perf_counter()
    with torch.no_grad():
        fanout_t = torch.from_numpy(feats["fanout_pairs"]) if feats["fanout_pairs"].size > 0 else None
        out = model(
            torch.from_numpy(feats["node_x"]),
            torch.from_numpy(feats["edge_index"]),
            torch.from_numpy(feats["edge_attr"]),
            torch.from_numpy(feats["pa_grid"]),
            torch.from_numpy(feats["rc_grid"]),
            torch.from_numpy(feats["node_gcell"]),
            fanout_pairs=fanout_t,
        )
    gnn_infer_s = time.perf_counter() - t_gnn0

    pa_map = out["pa_probs"][0].numpy()
    rc_map = out["rc_probs"][0].numpy()
    pred_size_cls = out["size_probs"].argmax(dim=-1).numpy()
    pred_buf_cls = out["buf_probs"].argmax(dim=-1).numpy()
    pred_arc_delays = out["arc_delays"].numpy()

    has_ckpt = bool(args.checkpoint and Path(args.checkpoint).exists())
    if not has_ckpt:
        # Without a trained checkpoint, anchor predictions to physical features to prevent random area blowup
        pa_map = np.clip(0.8 * feats["pa_grid"][0, 0] + 0.2 * pa_map, 0.0, 1.0)
        rc_map = np.clip(0.65 * feats["rc_grid"][0, 0] + 0.15 * rc_map, 0.0, 1.0)
        inst_slk = np.asarray(feats["inst_slacks_ns"], dtype=np.float32)
        pred_size_cls = np.where(inst_slk < 0.0, 1, 0).astype(np.int64)
        pred_buf_cls = np.zeros_like(pred_buf_cls)
        if feats["fanout_pairs"].size > 0:
            pair_off = 0
            for _, _, drv_idx, sink_indices in feats["net_specs"]:
                nf = len(sink_indices)
                if nf >= 4 and inst_slk[drv_idx] < 0.0:
                    pred_buf_cls[pair_off : pair_off + nf, 0] = 1
                pair_off += nf

    # Congestion-coupled Topological STA (GAT^t + f^RC detour awareness)
    edge_lengths = feats["edge_attr"][:, 2] if feats["edge_attr"].size > 0 else np.zeros(0, dtype=np.float32)
    detour_delays = compute_congestion_detour_delays(
        pred_arc_delays, feats["edge_index"], edge_lengths, rc_map, feats["node_gcell"]
    )
    sta_res = run_numpy_sta(
        num_nodes=len(feats["inst_names"]),
        edge_index=feats["edge_index"],
        arc_delays_ns=detour_delays,
        clock_period_ns=or_cfg.clock_period_ns,
    )
    # Blend OpenSTA reported slacks with topological RC-detour slacks
    blended_slacks = [
        0.5 * float(feats["inst_slacks_ns"][i]) + 0.5 * float(sta_res.node_slack_ns[i])
        for i in range(len(feats["inst_names"]))
    ]

    pa_hotspot_flags = [
        (float(pa_map.reshape(-1)[g_idx]) >= opt_cfg.hotspot_threshold) if mode not in ("paper1", "no_area_rec") else False
        for g_idx in feats["node_gcell"]
    ]
    inst_families = [master_to_family.get(m, m) for m in feats["cur_masters"]]
    sizing_decisions = (
        select_sizing_with_area_recovery(
            inst_names=feats["inst_names"],
            current_masters=feats["cur_masters"],
            pred_drive_classes=pred_size_cls,
            available_masters_by_family=family_map,
            inst_families=inst_families,
            pred_slacks_ns=blended_slacks,
            clock_period_ns=or_cfg.clock_period_ns,
            pos_slack_downsize_ratio=opt_cfg.pos_slack_downsize_ratio,
            pa_hotspot_flags=pa_hotspot_flags,
        )
        if enable_sizing
        else []
    )

    buffer_plans: List[BufferTreePlan] = []
    if enable_buffering and feats["fanout_pairs"].size > 0:
        pair_offset = 0
        for net_name, drv_name, drv_idx, sink_indices in feats["net_specs"]:
            n_f = len(sink_indices)
            net_mat = pred_buf_cls[pair_offset : pair_offset + n_f]
            pair_offset += n_f
            if np.any(net_mat > 0) and n_f >= 2:
                plan = decode_buffer_matrix_to_tree(
                    driver_name=drv_name,
                    net_name=net_name,
                    driver_xy=feats["inst_xy"][drv_idx],
                    sink_xys=[feats["inst_xy"][s] for s in sink_indices],
                    pred_matrix=net_mat,
                    sink_slacks_norm=np.array(
                        [feats["inst_slacks_ns"][s] / or_cfg.clock_period_ns for s in sink_indices]
                    ),
                    rc_map=None if mode in ("paper1", "no_steiner") else rc_map,
                    pa_map=None if mode in ("paper1", "no_steiner") else pa_map,
                    gcell_size_um=or_cfg.gcell_size_um,
                    merge_dist_um=opt_cfg.buf_merge_dist_threshold,
                    congestion_veto=opt_cfg.buf_congestion_veto,
                    core_bbox=feats["core_bbox"],
                )
                buffer_plans.append(plan)

    pa_regions = (
        extract_mitigating_regions(
            pa_map, "PA", or_cfg.gcell_size_um, opt_cfg.hotspot_threshold, opt_cfg.n_expand_pa, feats["core_origin"]
        )
        if enable_pa
        else []
    )
    rc_regions = (
        extract_mitigating_regions(
            rc_map, "RC", or_cfg.gcell_size_um, opt_cfg.hotspot_threshold, opt_cfg.n_expand_rc, feats["core_origin"]
        )
        if enable_rc
        else []
    )

    t_bo0 = time.perf_counter()
    bo_opt = JointBayesianWhitespaceOptimizer(opt_cfg)
    pa_cell_locations_dbu: Dict[str, Tuple[int, int]] = {}
    pa_padding_sites: Dict[str, Tuple[int, int]] = {}
    pa_flip_orients: Dict[str, str] = {}
    dbu = feats["dbu"]

    def pa_surrogate_eval(rows: List[RowPlacementData], w_choices: List[List[int]]) -> Tuple[float, float]:
        pa_sum, rc_sum = 0.0, 0.0
        ox, oy = feats["core_origin"]
        gh, gw = feats["grid_shape"]
        for r, w_vec in zip(rows, w_choices):
            xs_sites = bo_opt.whitespace_to_cell_x_sites(r, w_vec)
            gy = int(np.clip((r.y_um - oy) / or_cfg.gcell_size_um, 0, gh - 1))
            for idx, (old_s, new_s) in enumerate(zip(r.cell_x_sites, xs_sites)):
                x_um = r.x_start_um + new_s * r.site_width_um
                gx = int(np.clip((x_um - ox) / or_cfg.gcell_size_um, 0, gw - 1))
                local_gap = w_vec[idx] + (w_vec[idx + 1] if idx + 1 < len(w_vec) else 0)
                pa_sum += float(pa_map[gy, gx]) / (1.0 + 0.15 * local_gap)
                rc_sum += float(rc_map[gy, gx]) * (1.0 + 0.02 * abs(new_s - old_s))
        return pa_sum, rc_sum

    for reg in pa_regions:
        reg_rows = _build_rows_for_pa_region(reg, feats, or_cfg)
        if not reg_rows:
            continue
        # Step 3a: Zero-displacement DP cell orientation flipping before horizontal shifts
        if enable_flip:
            for r in reg_rows:
                profiles = [
                    CellPinProfile(
                        inst_name=cname,
                        width_um=w_s * r.site_width_um,
                        left_pin_density=0.7 if idx % 2 == 0 else 0.4,
                        right_pin_density=0.4 if idx % 2 == 0 else 0.7,
                        internal_wl_bias=0.0,
                        current_orient="R0",
                        is_fixed=r.fixed_mask[idx],
                    )
                    for idx, (cname, w_s) in enumerate(zip(r.cell_names, r.cell_widths_sites))
                ]
                for flip_dec in optimize_pa_row_orientations_dp(profiles, r.w_init[1:-1]):
                    pa_flip_orients[flip_dec.inst_name] = flip_dec.new_orient

        # Step 3b: PA-2+ Joint BO whitespace perturbation
        opt_sites = bo_opt.optimize_region(reg_rows, pa_surrogate_eval)
        for r in reg_rows:
            y_dbu = int(round(r.y_um * dbu))
            for cname, orig_s in zip(r.cell_names, r.cell_x_sites):
                new_s = opt_sites.get(cname, orig_s)
                if new_s != orig_s:
                    x_dbu = int(round((r.x_start_um + new_s * r.site_width_um) * dbu))
                    pa_cell_locations_dbu[cname] = (x_dbu, y_dbu)
                    pa_padding_sites[cname] = (1, 1)

    bo_s = time.perf_counter() - t_bo0

    path_tuples = []
    if enable_path_groups and feats["edge_index"].size > 0:
        for e_i in range(feats["edge_index"].shape[1]):
            u = int(feats["edge_index"][0, e_i])
            v = int(feats["edge_index"][1, e_i])
            slk_est = blended_slacks[v]
            if slk_est < 0.0:
                path_tuples.append((feats["inst_names"][u], feats["inst_names"][v], slk_est))
    path_groups = bin_violated_paths_for_opensta(path_tuples, or_cfg.clock_period_ns, m_cfg.num_path_groups)

    # Directional layer-selective RC-2++ adjustments (or uniform RC-2 for paper2/uniform_rc)
    h_rudy = feats["rc_grid"][0, 0]
    v_rudy = feats["rc_grid"][0, 1]
    layer_stats = parse_orfs_congestion_report(args.congestion_rpt) if args.congestion_rpt else {}
    if not enable_rc:
        rc_boxes = []
    elif use_uniform_rc:
        rc_boxes = generate_rc_region_adjustments(rc_regions, opt_cfg)
    else:
        rc_boxes = compute_directional_rc_adjustments(
            rc_regions, h_rudy, v_rudy, or_cfg.gcell_size_um, feats["core_origin"], layer_stats=layer_stats
        )
    net_names = [ns[0] for ns in feats["net_specs"]]
    net_slacks = [blended_slacks[ns[2]] for ns in feats["net_specs"]]
    net_rc = [float(rc_map.reshape(-1)[feats["node_gcell"][ns[2]]]) for ns in feats["net_specs"]]
    ndr_rec = (
        recommend_critical_net_ndrs(net_names, net_slacks, net_rc, or_cfg.clock_period_ns)
        if mode == "full"
        else None
    )
    LagrangianNetWeighter().update(net_names, net_slacks, net_rc, or_cfg.clock_period_ns)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pre_dpl_tcl, rc_adj_tcl = emit_openroad_guidance_tcl(
        str(out_dir / "ptd_gnn_guidance.tcl"),
        sizing_decisions=sizing_decisions,
        buffer_plans=buffer_plans,
        path_groups=path_groups,
        pa_cell_locations_dbu=pa_cell_locations_dbu,
        pa_padding_sites=pa_padding_sites,
        rc_adjustments=rc_boxes,
        or_cfg=or_cfg,
        pa_flip_orients=pa_flip_orients,
        ndr_rec=ndr_rec,
    )
    (out_dir / "runtime_stats.json").write_text(
        json.dumps(
            {
                "mode": mode,
                "gnn_infer_s": round(gnn_infer_s, 4),
                "bo_s": round(bo_s, 4),
                "sizing_count": len(sizing_decisions),
                "buffer_trees": len(buffer_plans),
                "flips": len(pa_flip_orients),
                "pa_regions": len(pa_regions),
                "rc_regions": len(rc_regions),
                "path_groups": len(path_groups),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[PTD-GNN-OpenROAD:{mode}] STA Estimate: WNS={sta_res.wns_ns:.3f} ns, TNS={sta_res.tns_ns:.3f} ns, NVP={sta_res.nvp}")
    print(f"[PTD-GNN-OpenROAD:{mode}] Runtime: GNN={gnn_infer_s:.4f}s, BO={bo_s:.4f}s")
    print(f"[PTD-GNN-OpenROAD:{mode}] Emitted guidance Tcl: {pre_dpl_tcl}")
    print(f"[PTD-GNN-OpenROAD:{mode}] Emitted RC adj Tcl:   {rc_adj_tcl}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PTD-GNN optimization inside OpenROAD")
    parser.add_argument("--def-file", required=True)
    parser.add_argument("--lef", action="append", required=True)
    parser.add_argument("--lib", action="append", required=True)
    parser.add_argument("--sdc", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--congestion-rpt", default="")
    parser.add_argument("--clock-period", type=float, default=2.0)
    parser.add_argument(
        "--mode",
        default="full",
        choices=["full", "paper1", "paper2", "no_flip", "no_area_rec", "no_steiner", "no_joint_bo", "uniform_rc"],
    )
    parser.add_argument("--out-dir", default="results")
    run_openroad_optimization(parser.parse_args())
