# Table III — real ORFS measurements

Add these files to the existing PTD-GNN-OpenROAD repository, not a new repo.
They are based on the supplied source snapshot, not a live Git checkout.

## 1. If a completed full ORFS run already exists

Use the directory containing 6_report.json, 5_1_grt.json, 5_2_route.json
and preferably 5_1_grt.log, for the SAME full-method run. Confirm it also has
a finished 6_final.odb and applied guidance; do not use paper1 or paper2 logs.

    python3 experiments/collect_table3.py --logs-dir /actual/full/orfs/logs --out-dir project_results/sta/table3_full

The collector produces metrics.json, table3_row.md and table3_row.tex,
with exact source keys and SHA-256 hashes of inputs. It refuses missing metrics.
Do not use test fixture values as experimental results.

If ORFS has only finish__timing__drv__setup_violation_count, append
--nvp-endpoints to collect it as an explicitly marked proxy (setup-violating
endpoints, not necessarily all paths). Do not mix definitions in Table III.
If a metric is absent, examine the actual JSON keys and reports before adding
an alias; no early-stage estimates or blank reports are accepted as signoff.

## 2. If the full run is incomplete

From the existing repository root, make a branch and overlay the supplied
experiments/, openroad_flow/, tests/ and this README. Apply the patch only once:

    git apply --check optimizer_optional.patch
    git apply optimizer_optional.patch
    python3 tests/test_collect_table3.py
    bash -n experiments/run_table3_orfs.sh

The patch adds explicit seed/RC script/checkpoint metadata, loads Liberty before
the DEF, and stops on errors in previously catch-wrapped guidance commands.
It may expose errors in the original emitter. Do not suppress them to produce
results; diagnose and correct the failing guidance command. OpenROAD versions
may differ, and syntax/API support must be checked against your build.

Run in your original Linux/WSL/native ORFS environment; the runner does not
install ORFS. If using Docker, run it within the existing container with both
repositories mounted. openroad -python must be available and import Torch,
PyG, NumPy and the project modules in that exact process.

    export ORFS_FLOW="$HOME/OpenROAD-flow-scripts/flow"
    export DESIGN_CONFIG="$ORFS_FLOW/designs/sky130hd/alu32/config.mk"
    export PTD_SET_RC_TCL="$ORFS_FLOW/platforms/sky130hd/setRC.tcl"
    export PTD_OPENROAD="$(command -v openroad)"
    export PTD_CHECKPOINT="$PWD/weights/ptd_gnn_best.pt"
    read -rp "Actual period in original SDC (ns): " PTD_CLOCK_NS
    export PTD_CLOCK_NS

These paths are examples. Locate your actual design config and RC Tcl, e.g.
find "$ORFS_FLOW" -iname '*alu32*' -o -iname '*set*rc*.tcl'.
Check config and SDC. Match the original RTL, timing constraints, tool commits,
PDK, density, seeds, routing options, threads, and extraction corner.
PTD_CLOCK_NS is given to the optimizer only, not used to rewrite the SDC.
PTD_SEED seeds Python/NumPy/Torch, not ORFS placement/routing; preserve
the ORFS config's seed settings. If your original ORFS uses nondefault WORK_HOME
or design nickname, adapt the evidence directory paths first.

    bash experiments/run_table3_orfs.sh full ptd_full_01

The script uses POST_GLOBAL_PLACE_TCL, PRE_GLOBAL_ROUTE_TCL and
POST_GLOBAL_ROUTE_TCL (check that your installed ORFS supports the hooks).
It generates fresh guidance from that actual global placement, finishes
the ORFS flow, checks all three hook markers and 6_final.odb, and copies logs,
reports and provenance to results/table3/ptd_full_01.
It assumes the design has no existing custom hooks at those three stages;
if it does, explicitly chain them rather than override.
Some ORFS versions filter stage variables; check TECH_LEF, SC_LEF, LIB_FILES,
ADDITIONAL_LEFS and PTD_* availability in the hook on your installation.
It is not a substitute for checking functional equivalence, PG connectivity,
legalization, warnings, timing corners and whether intended guidance was applied.

No trained checkpoint is present in the supplied source dump. The existing
training script can train only if you have real labelled dataset .pt files
with the expected schema. The old runner references experiments/make_dataset.py,
which was not in the supplied repository. Do not create an empty checkpoint
or claim training on synthetic fixtures. To debug the installation only:

    unset PTD_CHECKPOINT
    PTD_ALLOW_UNTRAINED=1 bash experiments/run_table3_orfs.sh full ptd_pilot_01

The pilot uses the repository's existing heuristic/random fallback. Label it
as an untrained pilot in any report (not the trained full model). Its results
must not be inserted as trained PTD-GNN.

## 3. Collect and inspect

    python3 experiments/collect_table3.py \
      --logs-dir results/table3/ptd_full_01/orfs_logs \
      --out-dir project_results/sta/table3_full

Check actual units are ns and um, final WNS/WS definition, TNS, NVP
and detailed-route DRC. The paper calls positive worst setup slack "WNS";
strict WNS is min(0, WS), so label the column "Worst setup slack" consistently.
Do not claim improvement just because a violation metric remains at zero.

If the historical baseline used different settings, re-run all comparison modes:

    bash experiments/run_table3_orfs.sh baseline ptd_base_01
    bash experiments/run_table3_orfs.sh paper1 ptd_paper1_01
    bash experiments/run_table3_orfs.sh paper2 ptd_paper2_01

Use identical configuration, identical seed settings and clock. Run collector on
each mode with --label "Baseline ORFS", "Paper-1 Mode", or "Paper-2 Mode" and a
different out-dir. Rebuild the table together from those runs; do not mix a
tightened-clock candidate with the unstressed original baseline. If you have
only endpoint counts, change the table header and all methods consistently.

Once you have confirmed fully applied trained guidance, true path count (or a
separately reconciled definition), identical original settings and metrics,
the following replaces the single pending row of paper/main.tex:

    python3 experiments/collect_table3.py \
      --logs-dir results/table3/ptd_full_01/orfs_logs \
      --out-dir project_results/sta/table3_full \
      --update-paper paper/main.tex --confirm-comparable

Review Section V-C, runtime notes and future work; update only the claims that
are now supported. Training/test F1, multi-seed results and real component
ablations remain pending unless separately measured. Recompile the LaTeX.
This package intentionally doesn't rewrite all paper sections or infer values
from runtime_stats.json.

## 4. Push to the existing GitHub repository

    git status
    git diff --check
    git diff -- paper/main.tex
    git add experiments/collect_table3.py experiments/run_table3_orfs.sh
    git add openroad_flow/table3_post_gp.tcl openroad_flow/table3_pre_grt.tcl openroad_flow/table3_post_grt.tcl
    git add openroad_flow/ptd_gnn_openroad_opt.py ptd_gnn/openroad_emitter.py
    git add tests/test_collect_table3.py TABLE3_README.md
    git add project_results/sta/table3_full paper/main.tex

Only after checking that evidence contains no confidential design/project
information, include the actual JSON and relevant text logs plus provenance:

    git add results/table3/ptd_full_01/orfs_logs results/table3/ptd_full_01/provenance.txt

Avoid uploading large .odb/.def/GDS, weights, licensed PDKs, secrets and private
RTL without permission. Do not force-add ignored files blindly. If ignored,
inspect .gitignore and add only explicitly approved evidence files.

    git diff --cached --stat
    git commit -m "Collect measured PTD-GNN ORFS Table III metrics"
    git push -u origin "$(git branch --show-current)"

Open a pull request on GitHub. Verify the branch diff and merge when ready.

## Validation and limits

The four collector unit tests and bash syntax check were executed in the
delivery environment; git apply --check succeeded against the uploaded code
snapshot. No local OpenROAD/ORFS binary or full design logs were available
there. The actual end-to-end EDA flow has NOT been executed or verified.
No research metrics are invented.
