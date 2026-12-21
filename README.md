# PTD-GNN-OpenROAD: Joint Physical, Timing, and PA/RC DRC Optimization for OpenROAD

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](requirements.txt)
[![OpenROAD / ORFS](https://img.shields.io/badge/EDA-OpenROAD%20%7C%20ORFS%20%7C%20OpenSTA-green.svg)](openroad_flow/run_ptd_gnn_flow.tcl)
[![PDK](https://img.shields.io/badge/PDK-SKY130%20%7C%20Nangate-orange.svg)](ptd_gnn/config.py)

**PTD-GNN-OpenROAD** is a research-grade, open-source EDA optimization framework that unifies and extends:
1. **PTA-GNN** (*Cao et al., Electronics 2025*): GNN-based gate sizing (`GAT^s`), stage-wise buffer matrix insertion (`GAT^b`), and timing path grouping (`GAT^t`).
2. **PA/RC DRC Predictor & Resolver** (*Kim et al., ISPD 2024*): Generalized Cross-Entropy ($q=0.3$) Pin-Accessibility ($f^{PA}$) and Routing-Congestion ($f^{RC}$) predictors, mitigating region extraction, Perturbation-Graph Bayesian Optimization, and routing capacity control.

---

## System Architecture

```mermaid
flowchart LR
    GP["ORFS Global Placement (3_3_place_gp)"] --> FE["OpenDB & OpenSTA Feature Extractor"]
    FE --> GNN["EdgeGATv2Encoder (GATs / GATb / GATt)"]
    GNN -->|"Scatter sizing & buffer density"| UNET["Dual Spatial U-Nets (f^PA, f^RC, GCE q=0.3)"]
    UNET -->|"Gather RC detour cost"| STA["Differentiable Topological STA (AT / RAT / Slack)"]
    GNN --> SZ["Slack-Guarded Sizing + Area Recovery"]
    GNN --> BM["Steiner-Merged & RC-Vetoed Buffer Tree"]
    UNET --> FLIP["Zero-Displacement DP Cell Flipper (R0 <-> MY)"]
    FLIP --> BO["PA-2+ Joint BO (PA + RC + Timing + WL)"]
    UNET --> RC2["RC-2++ Directional Layer-Selective Adjustments & NDR"]
    SZ & BM & BO & STA & RC2 --> TCL["OpenROAD Tcl / ORFS Hook -> 3_5_place_dp -> 5_1_grt -> 5_2_route"]
```

---

## Key Algorithmic Advances Over Base Papers

| Module | File | Upgrade Over Base Paper 1 (PTA-GNN) & Paper 2 (ISPD '24) |
| :--- | :--- | :--- |
| **Neural Backbone** | [`ptd_gnn/models.py`](ptd_gnn/models.py) | `EdgeGATv2Encoder` (16 node + 5 edge dims) bidirectionally coupled with dual `SpatialUNetDRC` ($f^{PA}, f^{RC}$) via scatter-gather. |
| **Topological STA** | [`ptd_gnn/sta_engine.py`](ptd_gnn/sta_engine.py) | Differentiable LogSumExp forward/backward AT/RAT propagation + $f^{RC}$-coupled Elmore wire detour delay. |
| **Multi-Task Losses** | [`ptd_gnn/losses.py`](ptd_gnn/losses.py) | `SlackAreaAwareSizingLoss` + Timing MSE + Generalized Cross Entropy (`q=0.3`). |
| **Buffer Tree Decoder** | [`ptd_gnn/buffer_matrix.py`](ptd_gnn/buffer_matrix.py) | Steiner-centroid trunk merging, RC-hotspot veto (`f^RC >= 0.75`), and neighbor-gcell nudging. |
| **Placement Optimizer** | [`ptd_gnn/placement_opt.py`](ptd_gnn/placement_opt.py) | $O(N)$ dynamic-programming horizontal cell flipping (`R0 <-> MY`, 0 um displacement) + Lagrangian net weighting. |
| **PA/RC BO Resolver** | [`ptd_gnn/drc_resolver.py`](ptd_gnn/drc_resolver.py) | Perturbation Graph $G(V,E)$ + Matérn-5/2 GP-EI Joint BO minimizing $f^{PA} + \lambda_{RC} f^{RC} + \lambda_{timing}\sum w_{crit}|\Delta x| + \lambda_{WL}\Delta\text{HPWL}$. |
| **Directional Routing** | [`ptd_gnn/routing_opt.py`](ptd_gnn/routing_opt.py) | H/V-directional, layer-selective `set_global_routing_region_adjustment` + critical-net `create_ndr` / `assign_ndr`. |
| **ORFS Closed-Loop BO** | [`experiments/orfs_closed_loop.py`](experiments/orfs_closed_loop.py) | Parses `orfs_logs/*.json` & `orfs_reports/*.rpt`; runs ParEGO multi-objective BO over ORFS parameters. |

---

## Repository Structure

```text
ptd-gnn-openroad/
├── ptd_gnn/
│   ├── config.py               # Model, Optimization, Train & OpenROAD PDK configs
│   ├── models.py               # EdgeGATv2 + Dual U-Net + Scatter-Gather Bridge
│   ├── losses.py               # SlackAreaAwareSizingLoss, TimingPathLoss, GCE (q=0.3)
│   ├── sta_engine.py           # Differentiable TopologicalSTA + RC detour + ORFS parser
│   ├── buffer_matrix.py        # F x S Buffer Matrix encoder & Steiner/RC-aware decoder
│   ├── timing_area_opt.py      # Positive-slack area recovery & OpenSTA group_path binning
│   ├── placement_opt.py        # Zero-displacement DP cell flipper & Lagrangian weighter
│   ├── drc_resolver.py         # PA-1/RC-1 regions, Perturbation Graph G(V,E), Joint BO
│   ├── routing_opt.py          # Directional RC-2++ adjustments & critical-net NDRs
│   ├── openroad_emitter.py     # Native OpenDB / OpenSTA / OpenROAD Tcl generator
│   └── train.py                # AdamW + CosineAnnealing training loop
├── openroad_flow/
│   ├── ptd_gnn_openroad_opt.py # openroad -python OpenDB feature extractor & guidance driver
│   ├── run_ptd_gnn_flow.tcl    # Standalone OpenROAD end-to-end flow
│   └── run_orfs_ptd_hook.tcl   # Drop-in ORFS POST_GP_TCL / PRE_GRT_TCL / POST_GRT_TCL hook
├── experiments/
│   └── orfs_closed_loop.py     # ORFS JSON/report collector + ParEGO BO + Markdown tables
└── tests/
    ├── verify_pipeline.py      # Unit tests + Paper 2 Fig. 6 check + tclsh validation
    └── benchmark_ablation.py   # Quantitative multi-regime algorithmic ablation
```

---

## Quick Start

### 1. Run Verification & Algorithmic Ablation
```bash
python3 tests/verify_pipeline.py
python3 tests/benchmark_ablation.py
```

### 2. Run Inside OpenROAD / ORFS
```bash
# Generate OpenROAD Tcl guidance after global placement (3_3_place_gp)
openroad -python openroad_flow/ptd_gnn_openroad_opt.py \
    --def-file results/3_3_place_gp.def \
    --lef sky130hd.tlef --lef sky130_fd_sc_hd.lef \
    --lib sky130_fd_sc_hd__tt_025C_1v80.lib \
    --sdc design.sdc \
    --congestion-rpt project_results/orfs_reports/congestion.rpt \
    --out-dir results/ptd_gnn

# Execute end-to-end OpenROAD flow (or source run_orfs_ptd_hook.tcl inside ORFS)
openroad -exit openroad_flow/run_ptd_gnn_flow.tcl
```

---

## Baseline & Algorithmic Verification Summary

* **Paper 1 (PTA-GNN) Published Avg (TSMC 22nm, OpenCores)**: Post-place WNS `-35.66%`, TNS `-43.51%`, NVP `-52.17%`, Area `+0.003%`; Post-route TNS `-24.21%`, WL `-2.33%`.
* **Paper 2 (ISPD '24) Published Avg (Nangate 15nm, OpenCores)**: Post-route DRC `-26.54%` vs. baseline (`-25.28%` vs. `route_eco`), up to `-56%` worst slack on `JPEG`, at `+1.0%` wirelength overhead.
* **PTD-GNN-OpenROAD Observed Algorithmic Ablation (`tests/benchmark_ablation.py`)**:
  * **Sizing $\Delta$Area**: `-31.1%` to `-45.2%` (`-38.4%` mean) vs. Paper 1 sizing without area recovery.
  * **Inserted Buffer Count / Area**: `-13.9%` to `-41.6%` (`-23.1%` mean count, `-22.6%` mean area) vs. Paper 1 naive decode.
  * **Critical-Path Displacement**: `-87.5%` to `-100.0%` (`-95.8%` mean) vs. Paper 2 PA-only BO.
