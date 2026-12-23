# IEEE Research Paper Master Prompt (`PTD-GNN-OpenROAD`)

Use this `.md` prompt with any research writing assistant (Claude, Anara, GPT) once your remaining ORFS runs (`[PENDING ORFS RUN]` cells) are populated in `project_results/sta/final_comparison.md`.

```markdown
You are a senior EDA and graph-ML researcher writing an IEEE research paper (target: DAC, ICCAD, ISPD, or IEEE TCAD). Use IEEEtran two-column LaTeX. Write `paper/main.tex`.

=====================================================================
1. RULES (non-negotiable)
=====================================================================
1. Use only the data in Section 3. If a value is not listed there, write `[PENDING ORFS RUN]` in that cell. Never estimate, round up, or fill gaps.
2. Keep three result types separate and labelled:
   (a) Published baseline numbers from Cao et al. (Electronics 2025) and Kim et al. (ISPD 2024).
   (b) Synthetic model results from `tests/benchmark_ablation.py`. These are NOT OpenROAD PPA. Never present them as PPA improvements.
   (c) Real OpenROAD/ORFS signoff results. Currently only the baseline exists.
3. Do not claim a timing improvement. The baseline has positive slack (WNS +2.535 ns, TNS 0), so there is no violation to fix. Frame timing results as pending a tighter-clock experiment.
4. Flag these in a "Threats to Validity" paragraph rather than hiding them:
   - The 0.00 um critical-path displacement and 0.00 um WL delta in two ablation regimes.
   - The `ORFSRunMetrics` line in `reports_ablation.txt` reports `wirelength_um = 0.0`, while the ORFS table reports `48079` um. Resolve this against `project_results/orfs_reports` before citing WL.
   - Baselines (Paper-1 mode, Paper-2 mode) are re-implementations, not the published tools.
   - Single PDK, small design count.
5. State design count, PDK, clock period(s), random seeds, and train/test split for every experiment.
6. Avoid unsupported superlatives ("significantly", "state-of-the-art") unless a measured number backs them.
7. Any reference not verified against a provided PDF is marked `[VERIFY]`.

=====================================================================
2. PAPER REQUIREMENTS
=====================================================================
Title: PTD-GNN-OpenROAD: Joint Physical-, Timing-, and DRC-Aware Placement and Routing Optimization via Coupled Edge-GATv2 and Spatial U-Nets

Structure:
- Title, abstract (<=200 words: problem, method, setup, measured results only), keywords.
- I. Introduction: sizing/buffering changes invalidate placement timing estimates while triggering PA/RC DRC violations. Gaps in PTA-GNN and Kim et al. Four contributions, each stated as a testable claim.
- II. Related Work: timing-driven sizing and buffering with GNNs; DRC prediction and resolution; Generalized Cross-Entropy (Zhang & Sabuncu, 2018); Bayesian optimization in physical design.
- III. Method:
  A. EdgeGATv2 encoder (16 node, 5 edge features; hidden 32/64/256; 3 layers; 8 heads) with dual SpatialUNetDRC (f^PA, f^RC) scatter-gather bridge. Give attention and GCE (q=0.3) equations.
  B. Differentiable topological STA: LogSumExp forward AT / backward RAT, plus quadratic f^RC detour delay. Give equations.
  C. Slack-guarded area recovery (downsize if slack > 0.15*T_clk; suppress upsizing in PA hotspots) and Steiner-merged, RC-vetoed buffer decoding (merge distance 12 um; veto when f^RC >= 0.75).
  D. O(N) zero-displacement DP cell flipping (R0<->MY) and joint PA-2+ Perturbation-Graph BO minimizing f^PA + lambda_RC*f^RC + lambda_timing*sum(w_crit*|Delta x|) + lambda_WL*Delta HPWL, with lambda_RC=0.35, lambda_timing=0.25, lambda_WL=0.15. Include Algorithm 1 pseudocode.
  E. Directional layer-selective RC-2++ region adjustments and critical-net NDRs; ORFS closed-loop ParEGO optimizer.
- IV. Implementation: map proprietary commands (`size_cell`, `insert_buffer`, ICC2 blockages) to native OpenDB/OpenSTA/ORFS calls (`replace_cell`, `dbInst_create`, `setOrient`, `group_path`, `set_global_routing_region_adjustment`, `create_ndr`). Name hook points: `3_3_place_gp`, `3_5_place_dp`, `5_1_grt`, `5_2_route`.
- V. Experiments:
  A. Setup: designs, SKY130HD, clock period(s), tool versions (Section 3.4), seeds, split.
  B. Predictor accuracy: F1 and timing MAE on seen vs. unseen designs. `[PENDING ORFS RUN]` where not measured.
  C. Real ORFS PPA: Baseline vs. Paper-1 mode vs. Paper-2 mode vs. PTD-GNN. Columns: WNS, TNS, NVP, area, WL, GRT overflow, DRC, runtime. Mean +/- std over seeds.
  D. Component ablation with real ORFS runs (DP flip, area recovery, buffer tree, joint BO, RC-2++). Report the synthetic ablation in a separate, labelled subsection.
  E. Runtime and congestion/DRC heatmaps.
- VI. Threats to Validity.
- VII. Conclusion and Future Work (MCMM, power-aware extensions).
- References (IEEE style): Cao et al. 2025; Kim et al. 2024; Zhang & Sabuncu 2018; DREAMPlace 4.0; TransSizer; BufFormer; RouteNet; OpenROAD. Mark unverified entries `[VERIFY]`.

=====================================================================
3. DATA (the only numbers you may use)
=====================================================================

3.1 Our framework configuration (`ptd_gnn/config.py`)
- Model: 16 node dims, 5 edge dims, 3-layer 8-head EdgeGATv2, hidden 32/64/256, GCE q=0.3.
- Optimization: hotspot_threshold 0.5; n_expand_pa 5; n_expand_rc 0; delta_disp 5 sites; n_d_rows 5; n_bo_iters 40; lambda_RC 0.35; lambda_timing 0.25; lambda_WL 0.15; pos_slack_downsize_ratio 0.15; buf_merge_dist 12.0 um; buf_congestion_veto 0.75.
- OpenROAD: sky130hd; site width 0.46 um; row height 2.72 um; gcell 4.08 um.

3.2 Real ORFS data (Baseline only)
| Metric | Baseline ORFS | PTD-GNN-OpenROAD | Paper-1 mode | Paper-2 mode |
| :--- | :---: | :---: | :---: | :---: |
| WNS (ns) | 2.535 | [PENDING ORFS RUN] | [PENDING ORFS RUN] | [PENDING ORFS RUN] |
| TNS (ns) | 0.000 | [PENDING ORFS RUN] | [PENDING ORFS RUN] | [PENDING ORFS RUN] |
| Stdcell area (um^2) | 10177.3 | [PENDING ORFS RUN] | [PENDING ORFS RUN] | [PENDING ORFS RUN] |
| Routed WL (um) | 48079.0 (see rule 4) | [PENDING ORFS RUN] | [PENDING ORFS RUN] | [PENDING ORFS RUN] |
| GRT WL (um) | 69841 | [PENDING ORFS RUN] | [PENDING ORFS RUN] | [PENDING ORFS RUN] |
| DRC violations | 0 | [PENDING ORFS RUN] | [PENDING ORFS RUN] | [PENDING ORFS RUN] |
| GRT overflow | 0 | [PENDING ORFS RUN] | [PENDING ORFS RUN] | [PENDING ORFS RUN] |
Source: `project_results/orfs_logs` and `orfs_reports`. Verify the GRT WL value.

3.3 Synthetic algorithmic ablation (`tests/benchmark_ablation.py`; NOT PPA)
| Regime | Sizing dArea P1->Ours | Buffers P1->Ours | Buffer area P1->Ours | Crit. disp. P2->Ours | WL d P2->Ours | RC_adj |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ALU_32_LowUtil` | +97.80->+67.40 (-31.1%) | 209->180 (-13.9%) | 261.8->226.8 (-13.4%) | 3.31->0.41 um (-87.5%) | +2.30->-0.46 um | 5 |
| `PA_Dense_Regime` | +85.40->+46.80 (-45.2%) | 287->247 (-13.9%) | 350.0->303.4 (-13.3%) | 3.29->0.00 um (-100%) | +1.38->0.00 um | 5 |
| `RC_Congested_Regime` | +89.20->+54.60 (-38.8%) | 404->236 (-41.6%) | 477.8->281.6 (-41.1%) | 3.29->0.00 um (-100%) | +1.38->0.00 um | 5 |
3-regime means: sizing dArea -38.4%; buffer count -23.1%; buffer area -22.6%; critical-path displacement -95.8%.
Unit checks passed: Paper-2 Fig. 6 perturbation graph (6/6 encodings); buffer decode naive 9 -> Steiner+RC-aware 5 buffers; TopologicalSTA clean WNS -0.1500 ns, RC-detour WNS -0.2156 ns, NVP 1; placement flip 1 zero-displacement flip; directional RC-2++ H_adj 0.516, V_adj 0.221; NDR `['n_crit']`.

3.4 Environment (`env_info.txt`, captured 2026-12-18)
Python 3.14.4; OpenROAD 26Q4-2853-g93e80ffb10; Yosys 0.68+; torch 2.16.0; torch-geometric 2.8.1; scikit-optimize 0.10.2; scipy 1.18.1; numpy 2.5.5; scikit-learn 1.10.0.

3.5 Published baselines (verified against attached PDFs)
Cao et al., *Electronics* 2025 (PTA-GNN):
- TSMC 22nm, Synopsys DC/ICC/PrimeTime, 9 OpenCores designs (6 train; 3 test: `ecg`, `mc`, `systemcdes`).
- Test F1: sizing 80.32%, buffering 78.93%, path group 77.17%.
- Post-place avg vs. ICC baseline: WNS -35.66%, TNS -43.51%, NVP -52.17%, area +0.003%.
- Post-route avg: TNS -24.21%, NVP -31.32%, WL -2.33%. Regressions: `ecg` TNS +9.22%, `mc` WL +7.01%.
- Inference < 1 s.
Kim et al., *ISPD* 2024 (PA/RC DRC):
- Nangate 15nm, Synopsys DC/ICC2/`route_eco`, 8 OpenCores designs, 392 placements, 2.19% DRC gcells.
- Predictor F1: f^PA 51.78% (Acc 98.66%); f^RC 64.32% (Acc 99.00%).
- Post-route DRC: -26.54% avg (-25.28% vs. `route_eco`; -20.34% vs. Chan et al.); worst slack up to -56% (`JPEG`); WL overhead +1.0% avg.
- Parameters: Gamma_0 0.5; N_expand 5 (PA-1) / 0 (RC-1); Delta_disp 5 sites; N_D 5 rows; N_I 40 BO iterations.
```
