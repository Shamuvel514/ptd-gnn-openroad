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
