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

<div align="center">

[Start here](#what-is-this-project) · [Glossary](#key-concepts-and-glossary) · [Architecture](#architecture) · [Getting started](#getting-started) · [Results](#results-and-visuals) · [Contributing](#contributing)

</div>

---

## What is this project?

Physical chip design is a search for a working layout that meets timing, wire length, area, and manufacturing rules. This project uses measured results from OpenROAD to test two optimization stages: timing first, then routing. It also contains a separate graph-based research extension that may rank candidates before Bayesian optimization.

The result is a research framework, not a ready-made foundry sign-off tool. It combines Python, circuit graph representations, measured OpenROAD data, and Bayesian optimization. The measured ALU32 experiment is separate from the original multi-task graph neural network (GNN) implementation.

### Who is this for?

| Reader | What to read first |
|---|---|
| Beginner | [Choose your path](#choose-your-path), [How it works](#how-it-works), and [Getting started](#getting-started) |
| Student | [Key concepts](#key-concepts-and-glossary), [Architecture](#architecture), and [Results](#results-and-visuals) |
| Engineer | [Getting started](#getting-started), [Project structure](#project-structure), and [Implementation details](#implementation-details) |
| Researcher | [Architecture](#architecture), [Results](#results-and-visuals), and [the research manuscript](paper/main.txt) |

---

## Choose your path

| Your goal | Read these sections in order |
|---|---|
| I am new to chip design | [What is this project?](#what-is-this-project) → [Key concepts](#key-concepts-and-glossary) → [How it works](#how-it-works) |
| I want to run it | [Getting started](#getting-started) → [How it works](#how-it-works) → [Results](#results-and-visuals) |
| I want to understand the method | [How it works](#how-it-works) → [Architecture](#architecture) → [Results](#results-and-visuals) |
| I want to extend it | [Architecture](#architecture) → [Implementation details](#implementation-details) → [Project structure](#project-structure) |

---

## How it works

1. **Prepare the design inputs.** The design provides register-transfer level (RTL) code, Synopsys Design Constraints (SDC), and SKY130HD technology data.
2. **Build and place the circuit.** OpenROAD Flow Scripts (ORFS) synthesize the design, create the floorplan, and place standard cells.
3. **Measure and extract data.** OpenROAD reports baseline quality of results (QoR), while OpenDB provides the cell-net graph and baseline features.
4. **Search for better settings.** Bayesian optimization tests core utilization, placement density, setup slack margin, and routing adjustments.
5. **Verify the selected result.** OpenROAD checks timing, wire length, area, and design-rule checking (DRC) violations.

```mermaid
flowchart TB
    subgraph INPUTS["1. Inputs"]
        A["RTL + SDC + SKY130HD<br/>Design and technology inputs"]
    end

    subgraph FLOW["2. OpenROAD Flow"]
        B["OpenROAD Flow Scripts<br/>Synthesis / floorplan / global placement"]
    end

    subgraph DATA["3. Measurement and extraction"]
        C["Baseline QoR<br/>Measured ALU32 baseline"]
        D["OpenDB graph extraction<br/>Cell-net graph and baseline features"]
    end

    subgraph OPT["4. Optimisation"]
        E["Timing BO<br/>Utilization / density / slack margin"]
        F["Routing BO<br/>Routing adjustment and constraints"]
        G["Graph-level QoR surrogate<br/>GNN and MLP comparator"]
        H["GNN-guided two-stage BO<br/>Ranked candidates and Bayesian search"]
    end

    subgraph RESULTS["5. Verification and results"]
        I["OpenROAD physical verification<br/>Setup slack / WNS / TNS / routing / area / DRC"]
        J["Tables / plots / evidence / manuscript"]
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

    class B,I,J navy
    class C,E,F green
    class D,G,H blue
    class A slate
```

<details>
<summary>Show technical details for stage 1: Prepare the design inputs</summary>

- **Tools:** RTL source, SDC constraints, SKY130HD PDK.
- **Files:** Design-specific `config.mk` and `constraint.sdc` files in an external ORFS installation.
- **Output:** A design name, clock period, libraries, netlist, constraints, and platform data for ORFS.
- **Code:** [run_timing_routing_bo.py](experiments/run_timing_routing_bo.py) validates the configuration and reads the clock from the SDC.

</details>

<details>
<summary>Show technical details for stage 2: Build and place the circuit</summary>

- **Tools:** OpenROAD Flow Scripts, OpenROAD, global placement.
- **Files:** ORFS `Makefile`, design `config.mk`, and flow scripts.
- **Metrics:** The flow writes JSON reports and final databases for each trial variant.
- **Code:** [run_timing_routing_bo.py](experiments/run_timing_routing_bo.py) runs `make ... finish` for each trial.

</details>

<details>
<summary>Show technical details for stage 3: Measure and extract data</summary>

- **Tools:** OpenDB, OpenSTA, ORFS JSON reports.
- **Files:** `6_report.json`, `5_1_grt.json`, `5_2_route.json`, and optional stage logs.
- **Metrics:** Worst setup slack, total negative slack (TNS), setup and hold violations, standard-cell area, routed wire length, global wire length, DRC, and congestion fields.
- **Code:** [run_timing_routing_bo.py](experiments/run_timing_routing_bo.py) reads and validates metrics. [extract_graph.tcl](experiments/gnn_bo_extension/extract_graph.tcl) exports graph data for the separate graph experiment.

</details>

<details>
<summary>Show technical details for stage 4: Search for better settings</summary>

- **Tools:** NumPy, SciPy, and the repository's Matérn 5/2 Gaussian-process implementation.
- **Variables:** `CORE_UTILIZATION`, `PLACE_DENSITY`, `SETUP_SLACK_MARGIN`, and `GLOBAL_ROUTE_CUGR_ADJUSTMENT_SCALE` when the installed ORFS scripts expose it.
- **Selection:** Failed trials are excluded. Hard feasibility checks preserve timing, violation, and area limits.
- **Code:** [drc_resolver.py](ptd_gnn/drc_resolver.py) contains the Gaussian-process and expected-improvement implementation. [run_timing_routing_bo.py](experiments/run_timing_routing_bo.py) runs the measured BO-only experiment.

</details>

<details>
<summary>Show technical details for stage 5: Verify the selected result</summary>

- **Tools:** OpenROAD detailed routing and static timing analysis.
- **Files:** The best trial is recorded in `selection.json`, with hashes in `validation.json` and full trial history in `trials.csv`.
- **Metrics:** Setup and hold timing, wire length, area, and DRC.
- **Evidence:** [Verified ALU32 results](final_results/bo_20261223T054432214795Z/README.md), [trials](final_results/bo_20261223T054432214795Z/trials.csv), and [raw JSON](project_results/bayesian_optimization/bo_20261223T054432214795Z/).

</details>

---

## Key concepts and glossary

| Term | Plain-English definition |
|---|---|
| RTL | Register-transfer level: code that describes how data moves and changes between registers. |
| SDC | Synopsys Design Constraints: a file that describes clocks and timing rules. |
| SKY130HD | SkyWater 130-nanometre high-density PDK: the manufacturing technology and standard-cell library used in the measured examples. |
| PDK | Process design kit: the foundry files that tell physical design tools about transistors, cells, and routing layers. |
| Placement | Deciding where each standard cell sits in the chip layout. |
| Routing | Drawing metal connections between placed circuit components. |
| Timing slack | The time margin between a signal's arrival and the timing limit. Positive slack means the signal arrived within the limit. |
| WNS | Worst negative slack: the most negative timing slack. A zero WNS can mean no negative slack. |
| TNS | Total negative slack: the sum of negative timing margins. |
| QoR | Quality of results: measured timing, area, wire length, and DRC outcomes. |
| DRC | Design-rule checking: checks that a layout follows manufacturing rules. |
| GNN | Graph neural network: a machine-learning model that learns from nodes and connections. |
| Bayesian optimisation | A search method that uses earlier measurements to choose later test settings. |
| Gaussian process | A statistical model that predicts a value and its uncertainty from earlier observations. |
| MLP | Multilayer perceptron: a basic neural network used as a graph-free comparison model. |

<details>
<summary>Show analogy for RTL, placement, and routing</summary>

RTL is the room-by-room description of a building. Placement decides where furniture goes. Routing adds the pipes and wires that connect it.

</details>

<details>
<summary>Show analogy for timing slack</summary>

Timing slack is like the margin on a train schedule. A positive margin means the train arrived early enough.

</details>

<details>
<summary>Show analogy for Bayesian optimisation</summary>

Bayesian optimization is like adjusting an oven using a few measured temperature readings. It decides where to test next instead of trying every setting.

</details>

<details>
<summary>Show analogy for a graph neural network</summary>

A GNN is a model that learns from objects and their connections. In this project, circuit cells are objects and nets are connections.

</details>

---

## Architecture

The native diagram below separates the measured BO-only workflow from the graph-guided and original GNN paths.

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
        M["Original multi-head PTD-GNN<br/>Separate sizing, buffering and spatial research"]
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

    class B,I,J navy
    class C,E,F,K green
    class D,G,H,L blue
    class A,M slate
```

| Block | Role | Input | Output |
|---|---|---|---|
| RTL + SDC + SKY130HD | Defines the circuit and technology | Source, constraints, PDK | An ORFS design run |
| OpenROAD Flow Scripts | Synthesizes, places, and routes | Design inputs | Layout, timing, wire length, area, DRC |
| Baseline QoR | Records the first measured result | ORFS reports | Baseline metrics |
| OpenDB graph extraction | Builds circuit graph features | Final placement database | Cell-net graph and baseline features |
| Stage 1 timing BO | Searches timing-related settings | Baseline and candidate settings | Selected timing trial |
| Stage 2 routing BO | Searches routing settings | Timing result and routing settings | Selected final trial |
| Graph-level QoR surrogate | Compares GNN and MLP prediction | Baseline graph and candidate controls | Predicted QoR changes |
| GNN-guided two-stage BO | Warms the search with graph rankings | Predictions and measured constraints | Ranked candidate BO |
| Physical verification | Measures final candidates | Final layout and reports | Timing, wire length, area, DRC |
| Research outputs | Publishes evidence | Measured reports | Tables, plots, JSON, and manuscript |

<details>
<summary>Show implementation details for the architecture</summary>

- OpenDB feature extraction is in [ptd_gnn/openroad_emitter.py](ptd_gnn/openroad_emitter.py) and [ptd_gnn_openroad_opt.py](openroad_flow/ptd_gnn_openroad_opt.py).
- Graph-level extraction and model code are in [gnn_bo_extension](experiments/gnn_bo_extension/).
- Measured two-stage BO is in [run_timing_routing_bo.py](experiments/run_timing_routing_bo.py).
- Original GNN, STA, placement, sizing, buffer, and routing modules are in [ptd_gnn](ptd_gnn/).

</details>

<details>
<summary>Original architecture diagram</summary>

![Original system architecture](docs/images/system_architecture.png)

[Download original vector architecture](docs/images/system_architecture.svg)

</details>

---

## Results and visuals

The repository contains verified measured results for ALU32 and pilot or planned research outputs. The GNN-guided and original full-model results are not presented as complete validation.

| Figure | What this shows |
|---|---|
| <div align="center"><img src="docs/images/performance_comparison.png" alt="Four-bar chart comparing baseline, timing BO, and timing plus routing BO for ALU32" width="720"><br><sub>**Figure 1.** Verified ALU32 BO metrics.</sub></div> | It compares worst setup slack, detailed wire length, global wire length, and standard-cell area for three ALU32 configurations. |
| <div align="center"><img src="final_results/final_comparison/graphs/timing.png" alt="Bar chart of worst setup slack for baseline and four ALU32 optimization configurations" width="720"><br><sub>**Figure 2.** Worst setup slack across ALU32 configurations.</sub></div> | It shows which tested configuration has the largest measured positive slack margin. |
| <div align="center"><img src="final_results/final_comparison/graphs/detailed_routing.png" alt="Bar chart of detailed wire length for baseline and ALU32 configurations" width="720"><br><sub>**Figure 3.** Detailed wire length across ALU32 configurations.</sub></div> | It shows how much routing wire length changed in each tested configuration. |
| <div align="center"><img src="final_results/final_comparison/graphs/global_routing.png" alt="Bar chart of global wire length for baseline and ALU32 configurations" width="720"><br><sub>**Figure 4.** Global wire length across ALU32 configurations.</sub></div> | It compares estimated wire length before detailed routing. |
| <div align="center"><img src="final_results/final_comparison/graphs/area.png" alt="Bar chart of standard-cell area for baseline and ALU32 configurations" width="720"><br><sub>**Figure 5.** Standard-cell area across ALU32 configurations.</sub></div> | It shows the area change associated with the selected configurations. |
| <div align="center"><img src="final_results/bo_20261223T054432214795Z/graphs/BO_Trial_History.png" alt="Line chart of setup slack and routed wire length across eleven BO trials" width="720"><br><sub>**Figure 6.** Measured trial history.</sub></div> | It shows how measured timing and wire length changed across the 11 completed ALU32 trials. |

<details>
<summary>Show deeper analysis of the verified ALU32 result</summary>

The verified ALU32 run contains 11 completed trials: one baseline, six timing trials, and four routing trials.

| Metric | Baseline ORFS | Timing BO | Timing + routing BO |
|---|---:|---:|---:|
| Worst setup slack (ns) | 2.80409 | 2.96794 | 2.95840 |
| Detailed wire length (µm) | 45359 | 44243 | 44158 |
| Global wire length (µm) | 66447 | 63804 | 63514 |
| Standard-cell area (µm²) | 10217.3 | 10298.6 | 10298.6 |
| WNS (ns) | 0 | 0 | 0 |
| TNS (ns) | 0 | 0 | 0 |
| DRC violations | 0 | 0 | 0 |
| Setup violations | 0 | 0 | 0 |
| Hold violations | 0 | 0 | 0 |

- Worst setup slack improved by 0.154310 ns in the final selected routing result.
- Detailed wire length decreased by 2.65%.
- Global wire length decreased by 4.41%.
- Standard-cell area increased by 0.80%.
- DRC and setup/hold violation counts remained zero in the recorded selected results.

Positive worst setup slack is not the same metric as worst negative slack (WNS). Missing routing overflow and violating-path values remain unavailable. These are single-design, selected observations and do not establish generalization or foundry signoff.

</details>

<details>
<summary>Show separate GNN and pilot evidence</summary>

The repository records a separate physical-feature sizing and buffering pilot.

| Metric | GCD seen | ALU32 unseen |
|---|---:|---:|
| Target drive rank macro F1 | 0.562030 | 0.182611 |
| Resize action macro F1 | 0.388646 | N/A |
| Positive buffer-stage macro F1 | 0.516129 | N/A |
| Path-group F1 | N/A | N/A |
| PA F1 | N/A | N/A |
| RC F1 | N/A | N/A |
| Timing MAE (ns) | N/A | N/A |

PA means pin accessibility and RC means routing congestion. These pilot values do not establish full GNN performance. Evidence is in [Table_II_GNN_Pilot.md](final_results/bo_20261223T054432214795Z/Table_II_GNN_Pilot.md) and [GNN_Pilot_Results.json](final_results/bo_20261223T054432214795Z/GNN_Pilot_Results.json).

</details>

---

## Getting started

<details open>
<summary>Quick run (5 minutes): run the verified unit-level checks</summary>

This quick run checks BO metric parsing and report generation. It does not run a chip-layout flow.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
export PYTHONPATH="$PWD"
python3 -m unittest tests.test_timing_routing_bo tests.test_collect_table3 -v
```

Expected output: 10 tests run, with `OK` at the end. The test run includes a report-fixture check that creates no experimental claims.

</details>

<details>
<summary>Full setup: install dependencies and run the available workflows</summary>

### Prerequisites

- Python 3 and `pip`
- NumPy, SciPy, PyTorch, PyTorch Geometric, and `scikit-optimize` from [requirements.txt](requirements.txt)
- A Tcl-enabled shell for Tcl syntax checks
- For measured ORFS runs: an existing OpenROAD Flow Scripts installation, OpenROAD with Python support, a compatible config, SKY130HD data, and enough disk and runtime

### Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
export PYTHONPATH="$PWD"
```

### Run lightweight verification

```bash
python3 -m unittest tests.test_timing_routing_bo tests.test_collect_table3 -v
bash -n experiments/run_full_orfs_benchmark.sh
bash -n experiments/run_table3_orfs.sh
python3 tests/test_collect_table3.py
```

### Run the advanced module script

```bash
python3 tests/test_advanced_modules.py
```

This script checks numerical STA, placement, routing, and BO helpers. It does not verify a real physical-design signoff.

### Run the BO-only ORFS workflow

Source the ORFS environment and set the actual flow and design paths.

```bash
export ORFS_FLOW="/actual/path/to/OpenROAD-flow-scripts/flow"
export DESIGN_CONFIG="$ORFS_FLOW/designs/sky130hd/alu32/config.mk"
export OPENROAD="/actual/path/to/openroad"
python3 experiments/run_timing_routing_bo.py \
  --flow "$ORFS_FLOW" \
  --config "$DESIGN_CONFIG" \
  --openroad "$OPENROAD" \
  --repo "$PWD" \
  --platform sky130hd \
  --nickname alu32
```

The script creates a timestamped directory under `project_results/bayesian_optimization/` containing history, selected trials, metrics, logs, and hashes.

### Run the graph-level extension

```bash
python3 experiments/finish_project.py run
```

This command requires a configured ORFS flow, the completed ALU32 run, and additional design configurations. It can take many hours or days and performs many new ORFS runs. The graph extension is documented in [gnn_bo_extension/README.md](experiments/gnn_bo_extension/README.md).

### Prepare the graph extension report

```bash
python3 experiments/finish_project.py paper
```

Only run this after the independent experiment has completed. It requires the `project_results/gnn_bo_distinct_v2/report/summary.json` evidence.

</details>

<details>
<summary>Troubleshooting: confirmed errors and fixes</summary>

| Error | Confirmed cause | Fix |
|---|---|---|
| `Missing ORFS config or executable` | The flow Makefile, design config, or OpenROAD executable path is missing or not executable. | Check `--flow`, `--config`, and `--openroad`; use real absolute paths. |
| `Installed ORFS does not expose SETUP_SLACK_MARGIN` | The installed ORFS Tcl scripts do not provide the timing search variable. | Use a compatible ORFS installation or continue only with a supported flow. |
| `Baseline failed; no comparison claimed` | The first ORFS trial did not finish successfully. | Read the trial `make_finish.log` under the timestamped run directory. |
| `Missing final ODB` | The flow finished without a complete `6_final.odb`. | Verify the ORFS stage output and design configuration. |
| `Missing/invalid metric ...` | A required report JSON field is absent or malformed. | Use the exact report evidence; do not substitute an estimate. |
| `Missing successful evidence` | A graph-run result lacks the required report hashes or status. | Re-run or resume without deleting completed evidence. |
| `No .pt dataset files` | The original GNN training script found no placement graph sample files. | Use real `.pt` files with the expected schema; do not create an empty checkpoint. |
| `No package named numpy` | Python dependencies are not installed in the active environment. | Create the virtual environment and install [requirements.txt](requirements.txt). |

</details>

---

## Project structure

| Path | Purpose |
|---|---|
| [ptd_gnn/](ptd_gnn/) | Original GNN, STA, placement, sizing, buffering, routing, and DRC modules |
| [openroad_flow/](openroad_flow/) | OpenROAD Python integration and Tcl hooks |
| [experiments/](experiments/) | BO, graph extraction, result collection, training, and benchmark scripts |
| [tests/](tests/) | Unit and Tcl syntax verification |
| [docs/](docs/) | Architecture assets and supporting documentation |
| [final_results/](final_results/) | Selected ALU32 trial tables and result graphs |
| [project_results/](project_results/) | Raw run evidence, pilot data, and generated figures |
| [paper/](paper/) | Preserved manuscript text and architecture assets |
| [thesis/](thesis/) | Draft or supporting thesis material |

Beginner readers can ignore `.pt` checkpoints, large layout databases, and the original GNN implementation until they understand the measured BO workflow. A beginner should start with `README.md`, `final_results/`, and `tests/`.

---

## Implementation details

<details>
<summary>Show original GNN and physical-design modules</summary>

- [ptd_gnn/models.py](ptd_gnn/models.py): GNN and sizing, buffering, timing, and spatial model definitions.
- [ptd_gnn/sta_engine.py](ptd_gnn/sta_engine.py): Timing and congestion-delay helpers.
- [ptd_gnn/buffer_matrix.py](ptd_gnn/buffer_matrix.py): Buffer-tree matrix encoding and decoding.
- [ptd_gnn/timing_area_opt.py](ptd_gnn/timing_area_opt.py): Slack-aware sizing and area recovery.
- [ptd_gnn/placement_opt.py](ptd_gnn/placement_opt.py): Placement and cell-orientation helpers.
- [ptd_gnn/routing_opt.py](ptd_gnn/routing_opt.py): Routing adjustment and critical-net helpers.
- [ptd_gnn/drc_resolver.py](ptd_gnn/drc_resolver.py): DRC region extraction and Bayesian optimization.
- [ptd_gnn/train.py](ptd_gnn/train.py): Training entry point for `.pt` placement graph samples.

</details>

<details>
<summary>Show graph-level extension file formats</summary>

The graph extension uses a tab-separated graph file containing `C` cell rows, `N` net rows, and `E` cell-net edges. It converts that file to a PyTorch graph with node features and a bidirectional edge index.

Training data uses baseline-context features, four candidate controls, and normalized targets for worst setup slack, detailed wire length, global wire length, and area. The graph model is compared with a graph-free MLP.

</details>

<details>
<summary>Show measured BO result files</summary>

- [selection.json](final_results/bo_20261223T054432214795Z/selection.json): selected baseline, timing, and routing trials.
- [trials.csv](final_results/bo_20261223T054432214795Z/trials.csv): all trial metrics and parameters.
- [improvements.json](final_results/bo_20261223T054432214795Z/improvements.json): measured percentage changes.
- [validation.json](final_results/bo_20261223T054432214795Z/validation.json): evidence-hash validation status.
- [Table_III.csv](final_results/bo_20261223T054432214795Z/Table_III.csv): the measured comparison table.

</details>

---

## FAQ

<details>
<summary>Does this project finish a chip layout automatically?</summary>

No. It generates candidate settings and, when a configured ORFS installation is available, runs real layout flows. It does not establish foundry signoff.

</details>

<details>
<summary>Is the GNN trained in the verified ALU32 BO run?</summary>

No. The verified ALU32 run is BO-only. It uses a Gaussian process and real ORFS measurements without applying the GNN.

</details>

<details>
<summary>What does positive worst setup slack mean?</summary>

It is the amount of positive setup timing margin. It is not WNS, which is conventionally the worst negative slack. The repository reports them separately.

</details>

<details>
<summary>Can I compare these results directly with published papers?</summary>

No controlled result establishes that comparison. The repository labels base-paper results as different experimental settings and notes that direct superiority is not established.

</details>

<details>
<summary>Why are some metrics shown as unavailable?</summary>

The run did not collect a valid value for those fields. Missing metrics remain unavailable instead of being estimated or filled from another phase.

</details>

<details>
<summary>Is there a trained GNN checkpoint in the repository?</summary>

No. `.pt` files are ignored by the repository, and the README does not provide a trained checkpoint. Real labelled placement data is required.

</details>

<details>
<summary>Do I need WSL2?</summary>

No evidence in the repository requires WSL2 for every workflow. The existing measured work was performed in a WSL2 environment, and Linux/WSL2 with an ORFS installation is the documented setup.

</details>

<details>
<summary>Where should I start to modify the project?</summary>

Start with [run_timing_routing_bo.py](experiments/run_timing_routing_bo.py) for measured search behavior, [gnn_bo.py](experiments/gnn_bo_extension/gnn_bo.py) for graph-guided BO, or [ptd_gnn](ptd_gnn/) for model components.

</details>

---

## Roadmap

Supported future work identified in the repository:

- Add independent multi-design and multi-seed validation.
- Complete labelled evaluation of the original multi-task GNN.
- Validate the graph-guided BO extension on more held-out designs.
- Add valid supervision for PA, RC, path-group, and timing-arc tasks.
- Reproduce the reported workflows with controlled tool versions and configurations.
- Confirm effective routing adjustments in installed ORFS logs.

---

## Contributing

No `CONTRIBUTING.md` file is currently present. For a contribution, preserve measured evidence, use the existing tests, and do not add unsupported performance claims.

- Check changes with `git diff --check`.
- Run the unit tests in [Getting started](#getting-started).
- Run `bash -n` for changed shell scripts.
- Keep failed or missing metrics unavailable.
- Do not upload licensed PDK files, private RTL, large layout databases, secrets, or confidential evidence without permission.

---

## License

No licence file is present in this repository. Review the repository ownership and add or identify an explicit licence before reuse or redistribution.

## Acknowledgements

- The [OpenROAD Project](https://theopenroadproject.org/) and OpenROAD Flow Scripts.
- [OpenSTA](https://github.com/The-OpenROAD-Project/OpenSTA), [OpenDB](https://github.com/The-OpenROAD-Project/OpenDB), and [SkyWater PDK](https://github.com/google/skywater-pdk).
- Cao et al., *A GNN-Based Placement Optimization Guidance Framework by Physical and Timing Prediction*, Electronics (2025).
- Kim et al., *Methodology of Resolving Design Rule Checking Violations Coupled with Fully Compatible Prediction Model*, ISPD (2024).

The measured ORFS experiments are separate from these publications. Published base-paper values under other settings are not direct controlled comparisons.
