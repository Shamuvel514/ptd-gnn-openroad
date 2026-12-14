# PTD-GNN-OpenROAD: Physical, Timing & PA/RC DRC-Aware Placement & Routing Guidance

Unified open-source EDA optimization framework fusing and advancing:
1. **PTA-GNN** (Cao et al., *Electronics* 2025): Physical & timing prediction (`GAT^s`, `GAT^b` buffer matrix, `GAT^t` path groups).
2. **PA/RC DRC Predictor & Resolver** (Kim et al., *ISPD* 2024): Generalized Cross-Entropy (`q=0.3`) dual PA/RC hotspot predictors, mitigating region extraction, perturbation-graph Bayesian Optimization, and global routing resource adjustments.

## Key Architectural Improvements Over Base Paper (PTA-GNN)
1. **Edge-Featured GATv2 + Bidirectional GNN–Grid Coupling**: Injects wire RC and spatial distance into attention, scatters predicted sizing/buffering activity onto the 2D gcell grid before $f^{PA}/f^{RC}$ prediction, and gathers predicted $f^{RC}$ congestion onto timing edges for `GAT^t`.
2. **Timing & Area Co-Optimization**: Slack-weighted area regularization during training + positive-slack area recovery + Steiner-merged, congestion-vetoed buffer tree decoding.
3. **Timing- & WL-Aware Joint Bayesian Optimization (PA-2+)**: Extends Paper 2's perturbation graph BO objective with critical-path displacement protection ($\lambda_{timing}$) and HPWL regularization ($\lambda_{WL}$).
4. **Native OpenROAD Integration**: Replaces proprietary Synopsys ICC commands with OpenDB (`odb`), OpenSTA (`replace_cell`, `group_path`), `set_placement_padding`, `detailed_placement`, and proportional `set_global_routing_region_adjustment` (cleared cleanly before `detailed_route`).

## Project Layout
- `ptd_gnn/config.py`: Model, optimization, training, and OpenROAD technology configurations.
- `ptd_gnn/models.py`: `PTDUnifiedModel` (`EdgeGATv2Encoder`, autoregressive `GAT^b`, `SpatialUNetDRC` $f^{PA}/f^{RC}$, scatter-gather bridge, `GAT^t` MLP).
- `ptd_gnn/losses.py`: `SlackAreaAwareSizingLoss`, `TimingPathLoss`, `GeneralizedCrossEntropyLoss`, `JointPTDLoss`.
- `ptd_gnn/buffer_matrix.py`: Buffer matrix encoder and Steiner-merged congestion-aware decoder.
- `ptd_gnn/drc_resolver.py`: PA-1/RC-1 region extraction, Perturbation Graph $G(V,E)$, Matérn-5/2 GP-EI Joint BO, and RC-2+ OpenROAD adjustment generator.
- `ptd_gnn/timing_area_opt.py`: Positive-slack area recovery & OpenSTA path group binning.
- `ptd_gnn/openroad_emitter.py`: Native OpenROAD Tcl script generator.
- `ptd_gnn/train.py`: End-to-end PyTorch training loop.
- `openroad_flow/ptd_gnn_openroad_opt.py`: Direct `openroad -python` database extractor & guidance driver.
- `openroad_flow/run_ptd_gnn_flow.tcl`: End-to-end OpenROAD Tcl flow (`global_placement` -> guidance -> `detailed_placement` -> `repair_timing` -> `global_route` -> `detailed_route`).
- `tests/verify_pipeline.py`: Verification & `tclsh` syntax check suite.

## Quick Verification
```bash
python3 tests/verify_pipeline.py
```
