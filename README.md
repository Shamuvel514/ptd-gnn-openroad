<div align="center">

# PTD-GNN-OpenROAD

<sub>An Adaptive Framework for Improving Timing and Routing in ASIC Physical Design</sub>

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenROAD](https://img.shields.io/badge/OpenROAD-15375B?style=for-the-badge&logo=openroad&logoColor=white)](https://theopenroadproject.org/)
[![OpenSTA](https://img.shields.io/badge/OpenSTA-1F6F61?style=for-the-badge&logoColor=white)](https://github.com/The-OpenROAD-Project/OpenSTA)
[![OpenDB](https://img.shields.io/badge/OpenDB-15375B?style=for-the-badge&logoColor=white)](https://github.com/The-OpenROAD-Project/OpenDB)
[![ORFS](https://img.shields.io/badge/ORFS-2F74C0?style=for-the-badge&logoColor=white)](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts)
[![SKY130HD](https://img.shields.io/badge/SKY130HD-7A5AF8?style=for-the-badge&logoColor=white)](https://github.com/google/skywater-pdk)
[![WSL2](https://img.shields.io/badge/WSL2-0078D4?style=for-the-badge&logo=windows&logoColor=white)](https://learn.microsoft.com/windows/wsl/)

</div>

---

## Overview

This research framework combines circuit graph representations with measurement-driven, two-stage Bayesian optimization. It targets timing and routing quality in ASIC physical design. The completed ALU32 BO-only workflow is distinct from the original multi-task GNN and the independent graph-guided extension.

## System Architecture

```mermaid
flowchart TB
    subgraph IN["Inputs"]
        A["RTL + SDC + SKY130HD<br/>Design and technology inputs"]
    end

    subgraph FLOW["OpenROAD Flow"]
        B["OpenROAD Flow Scripts<br/>Synthesis / floorplan / global placement"]
    end

    subgraph EXTRACT["Data extraction"]
        C["Baseline QoR<br/>Measured ALU32 baseline"]
        D["OpenDB graph extraction<br/>Cell-net graph and baseline features"]
    end

    subgraph OPT["Optimisation"]
        E["Stage 1: timing BO<br/>Utilization / density / slack margin"]
        F["Stage 2: routing BO<br/>Routing adjustment and constraints"]
        G["Graph-level QoR surrogate<br/>GNN and MLP comparator"]
        H["GNN-guided two-stage BO<br/>Ranked candidates and Bayesian search"]
    end

    subgraph VERIFY["Verification and results"]
        I["OpenROAD physical verification<br/>Setup slack / WNS / TNS / routing / area / DRC"]
        J["Research outputs<br/>Tables / plots / evidence / manuscript"]
    end

    subgraph OUT["Research tracks"]
        K["Verified BO-only results"]
        L["GNN-guided research extension"]
        M["Original multi-head PTD-GNN: separate sizing, buffering and spatial research"]
    end

    A --> B
    B --> C
    B --> D
    C --> E
    E --> F
    D --> G
    G --> H
    F --> I
    H --> I
    I --> J

    classDef navy fill:#15375b,stroke:#15375b,color:#ffffff
    classDef green fill:#dcfce7,stroke:#15803d,color:#111827
    classDef blue fill:#dbeafe,stroke:#2563eb,color:#111827
    classDef slate fill:#f1f5f9,stroke:#cbd5e1,color:#111827
    classDef muted fill:#ffffff,stroke:#cbd5e1,color:#334155

    class B,J navy
    class C,E,F,K green
    class D,G,H,L blue
    class A,I,M muted
```

*The diagram separates the measured BO workflow from the independent graph-guided research extension.*

1. **Inputs:** Supply the RTL, constraints and SKY130HD technology data to the flow.
2. **OpenROAD Flow:** Run synthesis, floorplanning and global placement through OpenROAD Flow Scripts.
3. **Data extraction:** Measure baseline QoR and extract the cell-net graph and baseline features.
4. **Optimisation:** Search timing and routing parameters and compare graph-level QoR with GNN and MLP models.
5. **Verification and results:** Re-run OpenROAD physical verification and collect tables, plots, evidence and manuscript outputs.

<details>
<summary>Original architecture diagram</summary>

![Original system architecture](docs/images/system_architecture.png)

[Download original vector architecture](docs/images/system_architecture.svg)

</details>

## Methodology

1. Execute the ORFS baseline and extract physical-design measurements.
2. Search core utilization, placement density and setup slack margin using Bayesian optimization.
3. Search routing adjustment parameters under measured timing and feasibility constraints.
4. Verify final timing, wirelength, area and DRC with OpenROAD.
5. Separately evaluate graph-guided candidate ranking using the GNN and MLP comparator.

## Verified ALU32 Results

11 completed trials on SKY130HD. All recorded evidence hashes were checked.

- Worst setup slack change: **+5.50%**
- Detailed wirelength change: **-2.65%**
- Global wirelength change: **-4.41%**
- Standard-cell area change: **+0.80%**

| Metric | Baseline ORFS | Timing BO | Timing + Routing BO |
|---|---:|---:|---:|
| Worst setup slack (ns) | 2.80409 | 2.96794 | 2.9584 |
| Detailed wirelength (µm) | 45359 | 44243 | 44158 |
| Global wirelength (µm) | 66447 | 63804 | 63514 |
| Standard-cell area (µm²) | 10217.3 | 10298.6 | 10298.6 |
| WNS (ns) | 0 | 0 | 0 |
| TNS (ns) | 0 | 0 | 0 |
| DRC violations | 0 | 0 | 0 |
| Setup violations | 0 | 0 | 0 |
| Hold violations | 0 | 0 | 0 |
| Routing overflow | N/A | N/A | N/A |
| Violating paths | N/A | N/A | N/A |

![Performance comparison](docs/images/performance_comparison.png)

Positive worst setup slack is not WNS. Missing metrics remain N/A.

## Research Tables and Figures

- [Table_II_BO.csv](final_results/bo_20261223T054432214795Z/Table_II_BO.csv)
- [Table_III.csv](final_results/bo_20261223T054432214795Z/Table_III.csv)
- [Table_II_GNN_Pilot.md](final_results/bo_20261223T054432214795Z/Table_II_GNN_Pilot.md)
- [GNN_Pilot_Results.json](final_results/bo_20261223T054432214795Z/GNN_Pilot_Results.json)
- [improvements.json](final_results/bo_20261223T054432214795Z/improvements.json)
- [validation.json](final_results/bo_20261223T054432214795Z/validation.json)
- [trials.csv](final_results/bo_20261223T054432214795Z/trials.csv)
- [BO_Trial_History.png](final_results/bo_20261223T054432214795Z/graphs/BO_Trial_History.png)
- [drc.png](final_results/bo_20261223T054432214795Z/graphs/drc.png)
- [grt_wl_um.png](final_results/bo_20261223T054432214795Z/graphs/grt_wl_um.png)
- [routed_wl_um.png](final_results/bo_20261223T054432214795Z/graphs/routed_wl_um.png)
- [stdcell_area_um2.png](final_results/bo_20261223T054432214795Z/graphs/stdcell_area_um2.png)
- [tns_ns.png](final_results/bo_20261223T054432214795Z/graphs/tns_ns.png)
- [worst_setup_slack_ns.png](final_results/bo_20261223T054432214795Z/graphs/worst_setup_slack_ns.png)

[Verified raw evidence](project_results/bayesian_optimization/bo_20261223T054432214795Z/)

## Implementation

- **Original multi-task GNN:** [ptd_gnn/models.py](ptd_gnn/models.py)
- **Timing analysis:** [ptd_gnn/sta_engine.py](ptd_gnn/sta_engine.py)
- **Buffer matrix:** [ptd_gnn/buffer_matrix.py](ptd_gnn/buffer_matrix.py)
- **OpenROAD integration:** [openroad_flow/ptd_gnn_openroad_opt.py](openroad_flow/ptd_gnn_openroad_opt.py)
- **Two-stage Bayesian optimization:** [experiments/run_timing_routing_bo.py](experiments/run_timing_routing_bo.py)
- **Graph QoR surrogate:** [experiments/gnn_bo_extension/gnn_bo.py](experiments/gnn_bo_extension/gnn_bo.py)
- **Graph extraction:** [experiments/gnn_bo_extension/extract_graph.tcl](experiments/gnn_bo_extension/extract_graph.tcl)
- **Distinct benchmark selection:** [experiments/run_distinct_designs.py](experiments/run_distinct_designs.py)
- **Research workflow:** [experiments/finish_project.py](experiments/finish_project.py)

## Repository Structure

- [ptd_gnn/](ptd_gnn/) — original model and physical-design modules
- [openroad_flow/](openroad_flow/) — OpenROAD integration
- [experiments/](experiments/) — optimization and learning workflows
- [tests/](tests/) — verification code
- [docs/images/](docs/images/) — architecture and figures
- [final_results/](final_results/bo_20261223T054432214795Z/) — verified ALU32 output

## Reproduction

Use an existing ORFS installation with SKY130HD and the project Python environment.

- Activate: `source .venv/bin/activate`
- Configure: `export PYTHONPATH="$PWD"`
- BO tests: `python tests/test_timing_routing_bo.py`
- After sourcing the ORFS environment, run: `python experiments/finish_project.py run`
- After successful independent experiments: `python experiments/finish_project.py paper`

## Research Manuscript

- [main.tex](paper/main.tex)

## Base Research

- Cao et al., *A GNN-Based Placement Optimization Guidance Framework by Physical and Timing Prediction*, Electronics (2025).
- Kim et al., *Methodology of Resolving Design Rule Checking Violations Coupled with Fully Compatible Prediction Model*, ISPD (2024).

## Research Status

- ALU32 BO-only workflow: verified.
- Original sizing and buffering model: pilot evaluation.
- Independent graph-guided BO workflow: implemented; completion requires verified independent measurements.
- Original full multi-task GNN: complete labelled evaluation pending.

The current figures do not establish full-model performance or foundry signoff. Base-paper results obtained under other conditions are not directly comparable.


## Final Measured Optimization Results

| Configuration | Slack gain | Detailed WL reduction | Global WL reduction | Area overhead |
|---|---:|---:|---:|---:|
| Timing priority | 6.52% | 2.65% | 3.44% | 0.80% |
| Balanced optimization | 2.31% | 3.73% | 4.53% | 0.14% |

These are separate measured ALU32 configurations
compared with the ORFS baseline.

### Final Tables

- [GNN Pilot - Table II](final_results/final_comparison/Table_II_GNN_Pilot.csv)
- [BO Comparison - Table III](final_results/final_comparison/Table_III_BO_Comparison.csv)

### Final Research Graphs

![Timing](final_results/final_comparison/graphs/timing.png)

![Detailed routing](final_results/final_comparison/graphs/detailed_routing.png)

![Global routing](final_results/final_comparison/graphs/global_routing.png)

![Area](final_results/final_comparison/graphs/area.png)

### Research Limitations

The full GNN-guided optimization has not been
experimentally validated. Direct superiority over
the base papers has not been established.
