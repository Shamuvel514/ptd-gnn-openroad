import sys
import json
import csv
import hashlib
import shutil
import math
from pathlib import Path
from datetime import datetime

repo = Path.cwd()
root = repo / "project_results/bayesian_optimization"

sys.path.insert(0, str(repo / "experiments"))
import run_timing_routing_bo as bo

print("\n===== PTD FINAL EXPERIMENT PROCESSING =====")

runs = sorted(
    p for p in root.glob("bo_*")
    if (p / "history.json").is_file()
    and (p / "selection.json").is_file()
)

if not runs:
    raise SystemExit("ERROR: No completed BO experiment found.")

run = runs[-1]

def load(path):
    return json.loads(path.read_text())

def save(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )

history = load(run / "history.json")
selection = load(run / "selection.json")
metadata = load(run / "run_metadata.json")

print("Experiment:", run)
print("Total trials:", len(history))

if len(history) != 11:
    raise SystemExit(
        "Expected 11 trials. Inspect history.json before publishing."
    )

expected = ["baseline"] + ["timing"] * 6 + ["routing"] * 4

verified = []

for i, row in enumerate(history):

    if row["trial"] != i or row["phase"] != expected[i]:
        raise SystemExit(f"Unexpected trial order at {i}")

    if row["status"] != "ok":
        raise SystemExit(
            f"Trial {i} failed: {row.get('error')}"
        )

    folder = run / f"{i:02d}_{row['phase']}"
    logs = folder / "orfs_logs"

    hashes = row.get("sha256", {})

    required = {
        "6_report.json",
        "5_1_grt.json",
        "5_2_route.json"
    }

    if not required.issubset(hashes):
        raise SystemExit(f"Missing evidence for trial {i}")

    for name, digest in hashes.items():
        path = logs / name

        if not path.is_file():
            raise SystemExit(f"Missing file: {path}")

        actual = hashlib.sha256(path.read_bytes()).hexdigest()

        if actual != digest:
            raise SystemExit(f"Evidence mismatch: {path}")

    actual = bo.read_metrics(logs)

    if actual != row["metrics"]:
        raise SystemExit(f"Metric mismatch in trial {i}")

    verified.append({
        "trial": i,
        "phase": row["phase"],
        "status": "verified",
        "runtime_s": row.get("runtime_s")
    })

    print(f"Trial {i:02d} | {row['phase']} | VERIFIED")

print("\nAll 11 trial records verified.")

for key in ["baseline", "timing", "routing"]:
    record = selection[key]
    index = record["trial"]

    if not 0 <= index < len(history):
        raise SystemExit("Invalid selected trial")

    if record["metrics"] != history[index]["metrics"]:
        raise SystemExit(f"Selection mismatch: {key}")

b = history[0]["metrics"]
clock = metadata["clock_ns_for_normalization"]
constraints = metadata["constraints"]
limit = constraints["max_area_ratio"]
tol = constraints["routing_ws_tolerance_ns"]

timing_candidates = [
    r for r in history
    if r["phase"] in ("baseline", "timing")
    and bo.feasible(r["metrics"], b, b, limit, 0)
]

timing = min(
    timing_candidates,
    key=lambda r: (
        -r["metrics"]["worst_setup_slack_ns"],
        -r["metrics"]["tns_ns"],
        r["metrics"]["stdcell_area_um2"]
    )
)

t = timing["metrics"]

routing_candidates = [timing]

for r in history:
    if r["phase"] != "routing":
        continue

    m = r["metrics"]

    if (
        bo.feasible(m, b, t, limit, tol)
        and m["routed_wl_um"] <= t["routed_wl_um"]
    ):
        routing_candidates.append(r)

best = min(
    routing_candidates,
    key=lambda r: (
        r["metrics"]["routed_wl_um"],
        bo.route_cost(
            r["metrics"], b, t, clock, limit, tol
        )
    )
)

if (
    selection["baseline"]["trial"] != 0
    or selection["timing"]["trial"] != timing["trial"]
    or selection["routing"]["trial"] != best["trial"]
):
    raise SystemExit("Selected trials disagree with recomputed selection.")

m = best["metrics"]

out = repo / "final_results" / run.name

if out.exists():
    out = out.parent / (
        run.name + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

out.mkdir(parents=True)
graphs = out / "graphs"
graphs.mkdir()

print("\n===== SELECTED TRIALS =====")
print("Baseline:", 0)
print("Timing BO:", timing["trial"])
print("Timing + Routing BO:", best["trial"])

def reduction(old, new):
    if old is None or new is None or old == 0:
        return None
    return 100 * (old - new) / old

improvements = {
    "worst_setup_slack_gain_ns":
        m["worst_setup_slack_ns"] - b["worst_setup_slack_ns"],
    "timing_stage_slack_gain_ns":
        t["worst_setup_slack_ns"] - b["worst_setup_slack_ns"],
    "routed_wirelength_reduction_pct":
        reduction(b["routed_wl_um"], m["routed_wl_um"]),
    "global_wirelength_reduction_pct":
        reduction(b["grt_wl_um"], m["grt_wl_um"]),
    "area_reduction_pct":
        reduction(b["stdcell_area_um2"], m["stdcell_area_um2"]),
    "tns_gain_ns":
        m["tns_ns"] - b["tns_ns"],
    "drc_reduction_count":
        b["drc"] - m["drc"],
    "setup_violation_reduction_count":
        b["setup_violation_count"] - m["setup_violation_count"],
    "hold_violation_reduction_count":
        b["hold_violation_count"] - m["hold_violation_count"]
}

save(out / "improvements.json", improvements)
save(out / "validation.json", verified)

print("\n===== ACTUAL IMPROVEMENTS =====")

for key, value in improvements.items():
    print(key, "=", round(value, 6) if value is not None else "N/A")

methods = [
    ("Baseline ORFS", b),
    ("Timing BO", t),
    ("Timing + Routing BO", m)
]

keys = [
    "worst_setup_slack_ns",
    "wns_ns",
    "tns_ns",
    "setup_violation_count",
    "hold_violation_count",
    "stdcell_area_um2",
    "routed_wl_um",
    "grt_wl_um",
    "drc",
    "grt_overflow",
    "cugr_total_congestion",
    "nvp"
]

with (out / "Table_III.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Method"] + keys)

    for label, metrics in methods:
        writer.writerow([
            label,
            *[
                metrics[k] if metrics[k] is not None else "N/A"
                for k in keys
            ]
        ])

with (out / "Table_II_BO.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Trial", "Phase", "Parameters", "Runtime_s", *keys
    ])

    for row in history:
        writer.writerow([
            row["trial"],
            row["phase"],
            json.dumps(row["parameters"]),
            row.get("runtime_s"),
            *[
                row["metrics"][k]
                if row["metrics"][k] is not None else "N/A"
                for k in keys
            ]
        ])

class ReportFlow:
    pass

report_flow = ReportFlow()
report_flow.rows = history
report_flow.out = out

bo.report(
    report_flow,
    history[0],
    timing,
    best,
    clock,
    metadata.get("routing_knob"),
    selection.get("routing_note", "Measured ORFS experiment")
)

save(out / "improvements.json", improvements)

public_selection = {
    "baseline_trial": 0,
    "timing_trial": timing["trial"],
    "routing_trial": best["trial"],
    "timing_parameters": timing["parameters"],
    "routing_parameters": best["parameters"],
    "routing_control": metadata.get("routing_knob"),
    "clock_ns": clock,
    "constraints": constraints,
    "tool_version": metadata.get("tool_version"),
    "orfs_commit": metadata.get("orfs_commit"),
    "project_commit": metadata.get("project_commit"),
    "config_sha256": metadata.get("config_sha256"),
    "sdc_sha256": metadata.get("constraint_sdc_sha256"),
    "scope": "Bayesian optimization only"
}

save(out / "experiment_summary.json", public_selection)

print("\n===== GNN PILOT RESULTS =====")

pilots = sorted(
    (repo / "project_results/table2").rglob("pilot_metrics.json")
)

pilot_text = "No pilot metrics found."

if pilots:
    pilot = load(pilots[-1])
    save(out / "GNN_Pilot_Results.json", pilot)

    pilot_lines = [
        "# GNN pilot evaluation",
        "",
        "Physical-feature sizing and buffering pilot.",
        "GCD training and ALU32 held-out evaluation.",
        "No independent validation split.",
        "",
        "| Metric | GCD seen | ALU32 unseen |",
        "|---|---:|---:|"
    ]

    for key in [
        "target_drive_rank_macro_f1",
        "resize_action_macro_f1",
        "positive_buffer_stage_macro_f1",
        "path_group_f1",
        "pa_f1",
        "rc_f1",
        "timing_mae_ns"
    ]:
        a = pilot.get("seen_gcd", {}).get(key)
        c = pilot.get("unseen_alu32", {}).get(key)

        def show(v):
            return "N/A" if v is None else f"{v:.6f}"

        pilot_lines.append(
            f"| {key} | {show(a)} | {show(c)} |"
        )

    pilot_text = "\n".join(pilot_lines)
    (out / "Table_II_GNN_Pilot.md").write_text(pilot_text + "\n")
    print(pilot_text)

print("\n===== GENERATING GRAPHS =====")

graph_status = "Matplotlib unavailable. CSV files generated."

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Baseline", "Timing BO", "Timing + Routing BO"]
    colors = ["#64748B", "#2563EB", "#059669"]

    plots = [
        ("worst_setup_slack_ns", "Worst setup slack", "ns"),
        ("stdcell_area_um2", "Standard-cell area", "µm²"),
        ("routed_wl_um", "Routed wirelength", "µm"),
        ("grt_wl_um", "Global routing wirelength", "µm"),
        ("drc", "DRC violations", "Count"),
        ("tns_ns", "Total negative slack", "ns")
    ]

    for key, title, unit in plots:
        values = [x[key] for _, x in methods]

        fig, ax = plt.subplots(figsize=(9, 5))
        bars = ax.bar(labels, values, color=colors, width=0.55)

        ax.set_title(title, fontsize=15, weight="bold")
        ax.set_ylabel(unit)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

        if all(v == 0 for v in values):
            ax.set_ylim(0, 1)
        else:
            ax.margins(y=0.22)

        ax.bar_label(
            bars,
            labels=[f"{v:.5f}".rstrip("0").rstrip(".")
                    for v in values],
            padding=4
        )

        fig.tight_layout()
        fig.savefig(graphs / f"{key}.png", dpi=300)
        plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    x = [r["trial"] for r in history]

    for ax, key, label in [
        (axes[0], "worst_setup_slack_ns", "Worst setup slack (ns)"),
        (axes[1], "routed_wl_um", "Routed wirelength (µm)")
    ]:
        y = [r["metrics"][key] for r in history]
        ax.plot(x, y, marker="o", linewidth=2, color="#2563EB")
        ax.axvline(6.5, linestyle="--", color="#059669")
        ax.set_ylabel(label)
        ax.set_xticks(x)
        ax.grid(alpha=0.2)

    axes[1].set_xlabel("Trial number")
    fig.suptitle("Two-stage Bayesian optimization trial measurements")
    fig.tight_layout()
    fig.savefig(graphs / "BO_Trial_History.png", dpi=300)
    plt.close(fig)

    graph_status = "Seven performance graphs generated."
    print(graph_status)

except ImportError:
    print(graph_status)

print("\n===== PREPARING RESEARCH SUMMARY =====")

summary = [
    "# An Adaptive Framework for Improving Timing and Routing in ASIC Physical Design",
    "",
    "## Experimental configuration",
    "",
    "- Design: ALU32",
    "- Technology: SKY130HD",
    "- Framework: OpenROAD Flow Scripts",
    "- Optimization: Two-stage Bayesian optimization",
    "- Surrogate: Gaussian process with Matérn 5/2 kernel",
    "- Acquisition: Expected improvement",
    "- Baseline trials: 1",
    "- Timing trials: 6",
    "- Routing trials: 4",
    f"- Clock period for normalization: {clock} ns",
    f"- Selected timing trial: {timing['trial']}",
    f"- Selected final trial: {best['trial']}",
    "",
    "## Table II — Bayesian optimization trials",
    "",
    (out / "table2_bo_trials.md").read_text(),
    "",
    "## Table III — Physical design comparison",
    "",
    (out / "table3_bo_comparison.md").read_text(),
    "",
    "## Measured improvements",
    "",
]

for key, value in improvements.items():
    display = "N/A" if value is None else f"{value:.6f}"
    summary.append(f"- {key}: {display}")

summary.extend([
    "",
    "## Separate GNN pilot",
    "",
    pilot_text,
    "",
    "## Experimental limitations",
    "",
    "- The optimization experiment uses BO without trained GNN guidance.",
    "- Results are selected from the optimization trials.",
    "- Independent multi-design and multi-seed validation remains pending.",
    "- Missing measurements remain unavailable.",
    "- Positive worst setup slack is reported separately from WNS.",
    "- CUGR congestion and global routing overflow are distinct.",
    "- The GNN pilot does not establish full-model performance.",
    "- Effective routing adjustments require confirmation from ORFS logs.",
    "",
    "## Graph generation",
    "",
    graph_status,
    ""
])

(out / "README.md").write_text("\n".join(summary))

archive = shutil.make_archive(
    str(Path.home() / ("PTD_Final_" + out.name)),
    "zip",
    root_dir=out
)

(repo / ".ptd_latest_results").write_text(
    str(out.relative_to(repo))
)

print("\n========================================")
print("FINAL RESULT PROCESSING COMPLETED")
print("========================================")
print("Results directory:", out)
print("Submission ZIP:", archive)
print("Verified trials:", len(verified))
print("Graph status:", graph_status)
print("\nSelected parameters:")
print(json.dumps(public_selection, indent=2))
print("\nActual improvements:")
print(json.dumps(improvements, indent=2))
print("\nOriginal research paper unchanged.")
print("Original experiment files preserved.")
