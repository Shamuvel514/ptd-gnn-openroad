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
