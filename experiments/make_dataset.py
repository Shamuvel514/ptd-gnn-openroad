#!/usr/bin/env python3
"""Build training .pt samples from routed ORFS runs (run inside openroad -python).

Usage:
  openroad -python experiments/make_dataset.py <run_name> <out_dir>
"""
import os, sys
import openroad
import numpy as np
import torch

REPO = os.path.expanduser("~/EDA/OpenROAD-flow-scripts/ptd-gnn-openroad")
sys.path.insert(0, REPO)
from ptd_gnn.config import OpenROADConfig
from openroad_flow.ptd_gnn_openroad_opt import extract_features_from_opendb

PLAT = os.path.expanduser("~/EDA/OpenROAD-flow-scripts/flow/platforms/sky130hd")
FLOW = os.path.expanduser("~/EDA/OpenROAD-flow-scripts/flow")


def drc_gcell_labels(feats, run):
    """UNVERIFIED stub: returns all-zero labels until the DRC report parser is written."""
    g_h, g_w = feats["grid_shape"]
    labels = np.zeros(g_h * g_w, dtype=np.float32)
    # TODO: parse violation (x, y) from the detailed-route DRC report and set labels.
    return labels.reshape(g_h, g_w)


def main():
    run, out_dir = sys.argv[1], sys.argv[2]
    base = os.path.join(FLOW, "results", "sky130hd", run, "base")
    tech = openroad.Tech()
    for lef in [f"{PLAT}/lef/sky130_fd_sc_hd.tlef", f"{PLAT}/lef/sky130_fd_sc_hd_merged.lef"]:
        tech.readLef(lef)
    design = openroad.Design(tech)
    design.readDb(os.path.join(base, "6_final.odb"))
    tech.readLiberty(os.path.join(PLAT, "lib", "sky130_fd_sc_hd__tt_025C_1v80.lib"))
    design.evalTclString(f"read_sdc {os.path.join(base, '6_final.sdc')}")
    design.evalTclString("estimate_parasitics -placement")

    feats = extract_features_from_opendb(design, design.getBlock(), OpenROADConfig())
    g_h, g_w = feats["grid_shape"]
    drc = drc_gcell_labels(feats, run)
    node_drc = drc.reshape(-1)[feats["node_gcell"]]

    sample = {
        "node_x": torch.from_numpy(feats["node_x"]),
        "edge_index": torch.from_numpy(feats["edge_index"]),
        "edge_attr": torch.from_numpy(feats["edge_attr"]),
        "fanout_pairs": torch.from_numpy(feats["fanout_pairs"]),
        "node_gcell": torch.from_numpy(feats["node_gcell"]),
        "pa_grid": torch.from_numpy(feats["pa_grid"]),
        "rc_grid": torch.from_numpy(feats["rc_grid"]),
        "drc_labels": torch.from_numpy(drc.reshape(1, g_h, g_w)),
        "node_drc": torch.from_numpy(node_drc),
    }
    os.makedirs(out_dir, exist_ok=True)
    torch.save(sample, os.path.join(out_dir, f"{run}.pt"))
    print(f"saved {run}.pt  nodes={feats['node_x'].shape[0]}  edges={feats['edge_index'].shape[1]}")


if __name__ == "__main__":
    main()
