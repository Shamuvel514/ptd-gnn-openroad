# An Adaptive Framework for Improving Timing and Routing in ASIC Physical Design

## Experimental configuration

- Design: ALU32
- Technology: SKY130HD
- Framework: OpenROAD Flow Scripts
- Optimization: Two-stage Bayesian optimization
- Surrogate: Gaussian process with Matérn 5/2 kernel
- Acquisition: Expected improvement
- Baseline trials: 1
- Timing trials: 6
- Routing trials: 4
- Clock period for normalization: 10.0 ns
- Selected timing trial: 4
- Selected final trial: 7

## Table II — Bayesian optimization trials

# BO trial evidence (alternative Table II)

| Trial | Phase | Status | Parameters | Worst setup slack (ns) | TNS (ns) | Area (um²) | Routed WL (um) | DRC | Feasible |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | baseline | ok |  | 2.8041 | 0 | 10217.3 | 45359 | 0 | -- |
| 1 | timing | ok | CORE_UTILIZATION=50, PLACE_DENSITY=0.65, SETUP_SLACK_MARGIN=0.0 | 2.2541 | 0 | 9999.59 | 42620 | 0 | False |
| 2 | timing | ok | CORE_UTILIZATION=30, PLACE_DENSITY=0.6, SETUP_SLACK_MARGIN=2.5 | 2.7945 | 0 | 10313.6 | 45317 | 0 | False |
| 3 | timing | ok | CORE_UTILIZATION=30, PLACE_DENSITY=0.55, SETUP_SLACK_MARGIN=2.5 | 2.4377 | 0 | 10207.3 | 46709 | 0 | False |
| 4 | timing | ok | CORE_UTILIZATION=30, PLACE_DENSITY=0.65, SETUP_SLACK_MARGIN=2.5 | 2.9679 | 0 | 10298.6 | 44243 | 0 | True |
| 5 | timing | ok | CORE_UTILIZATION=30, PLACE_DENSITY=0.7, SETUP_SLACK_MARGIN=2.5 | 2.8689 | 0 | 10231.1 | 43669 | 0 | True |
| 6 | timing | ok | CORE_UTILIZATION=30, PLACE_DENSITY=0.7, SETUP_SLACK_MARGIN=1.5 | 2.8689 | 0 | 10231.1 | 43669 | 0 | True |
| 7 | routing | ok | CORE_UTILIZATION=30, PLACE_DENSITY=0.65, SETUP_SLACK_MARGIN=2.5, GLOBAL_ROUTE_CUGR_ADJUSTMENT_SCALE=0.1 | 2.9584 | 0 | 10298.6 | 44158 | 0 | True |
| 8 | routing | ok | CORE_UTILIZATION=30, PLACE_DENSITY=0.65, SETUP_SLACK_MARGIN=2.5, GLOBAL_ROUTE_CUGR_ADJUSTMENT_SCALE=1.0 | 2.9291 | 0 | 10298.6 | 44526 | 0 | False |
| 9 | routing | ok | CORE_UTILIZATION=30, PLACE_DENSITY=0.65, SETUP_SLACK_MARGIN=2.5, GLOBAL_ROUTE_CUGR_ADJUSTMENT_SCALE=0.25 | 2.9039 | 0 | 10308.6 | 44385 | 0 | False |
| 10 | routing | ok | CORE_UTILIZATION=30, PLACE_DENSITY=0.65, SETUP_SLACK_MARGIN=2.5, GLOBAL_ROUTE_CUGR_ADJUSTMENT_SCALE=0.65 | 2.9869 | 0 | 10298.6 | 44158 | 0 | True |


## Table III — Physical design comparison

# Measured BO-only ORFS comparison

| Method | Worst setup slack (ns) | WNS (ns) | TNS (ns) | Setup violations | Hold violations | Stdcell area (um²) | Routed WL (um) | GRT WL (um) | DRC | GRT overflow | CUGR congestion | NVP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (fresh ORFS) | 2.8041 | 0 | 0 | 0 | 0 | 10217.3 | 45359 | 66447 | 0 | -- | 0 | -- |
| Stage 1 selected (timing BO) | 2.9679 | 0 | 0 | 0 | 0 | 10298.6 | 44243 | 63804 | 0 | -- | 0 | -- |
| Stage 2 selected (timing + routing BO) | 2.9584 | 0 | 0 | 0 | 0 | 10298.6 | 44158 | 63514 | 0 | -- | 0 | -- |

Routing search: GLOBAL_ROUTE_CUGR_ADJUSTMENT_SCALE tested within the same timing configuration. Verify effective routing adjustments in the logs; a platform FASTROUTE_TCL may override generic routing adjustment. Selected run may remain the timing incumbent.

Worst slack gain: +0.1543 ns.
Routed wirelength reduction: +2.65%.
Area reduction: -0.80%.

If a metric is absent it remains --. CUGR total congestion is not track overflow; setup violation count is not declared to be the number of paths. These are selected in-loop observations and require multi-design and seed validation for generalization. The original GNN paper Table II and Table III are unchanged.


## Measured improvements

- worst_setup_slack_gain_ns: 0.154310
- timing_stage_slack_gain_ns: 0.163850
- routed_wirelength_reduction_pct: 2.647766
- global_wirelength_reduction_pct: 4.414044
- area_reduction_pct: -0.795709
- tns_gain_ns: 0.000000
- drc_reduction_count: 0.000000
- setup_violation_reduction_count: 0.000000
- hold_violation_reduction_count: 0.000000

## Separate GNN pilot

# GNN pilot evaluation

Physical-feature sizing and buffering pilot.
GCD training and ALU32 held-out evaluation.
No independent validation split.

| Metric | GCD seen | ALU32 unseen |
|---|---:|---:|
| target_drive_rank_macro_f1 | 0.562030 | 0.182611 |
| resize_action_macro_f1 | 0.388646 | N/A |
| positive_buffer_stage_macro_f1 | 0.516129 | N/A |
| path_group_f1 | N/A | N/A |
| pa_f1 | N/A | N/A |
| rc_f1 | N/A | N/A |
| timing_mae_ns | N/A | N/A |

## Experimental limitations

- The optimization experiment uses BO without trained GNN guidance.
- Results are selected from the optimization trials.
- Independent multi-design and multi-seed validation remains pending.
- Missing measurements remain unavailable.
- Positive worst setup slack is reported separately from WNS.
- CUGR congestion and global routing overflow are distinct.
- The GNN pilot does not establish full-model performance.
- Effective routing adjustments require confirmation from ORFS logs.

## Graph generation

Seven performance graphs generated.
