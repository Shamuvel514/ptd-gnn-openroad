"""Generate Detailed Publication-Quality Research Figures for PTD-GNN-OpenROAD.

Produces 4 figures in project_results/figures/:
  1. fig1_orfs_stage_progression.png : Real WNS, Area, & Wirelength across ORFS stages (3_3 -> 6_report)
  2. fig2_algorithmic_ablation.png    : 3-Regime % improvements from tests/benchmark_ablation.py vs Paper 1/2
  3. fig3_pa_rc_and_directional.png   : PA-1/RC-1 mitigating regions & directional H/V RC-2++ adjustments
  4. fig4_literature_vs_ours_summary.png : Base Paper 1 & Base Paper 2 published % metrics overview
"""

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ptd_gnn.drc_resolver import extract_mitigating_regions
from ptd_gnn.routing_opt import compute_directional_rc_adjustments
from tests.benchmark_ablation import run_circuit_ablation


def _load_json(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def plot_orfs_stage_progression(orfs_logs_dir: Path, out_dir: Path) -> None:
    """Plot real ORFS stage-by-stage WNS, Area, and Wirelength from JSON logs."""
    stages = [
        ("3_3_place_gp.json", "Global\nPlace", "globalplace"),
        ("3_4_place_resized.json", "Resizer", "resizer"),
        ("3_5_place_dp.json", "Detail\nPlace", "detailedplace"),
        ("4_1_cts.json", "CTS", "cts"),
        ("5_1_grt.json", "Global\nRoute", "globalroute"),
        ("5_2_route.json", "Detail\nRoute", "detailedroute"),
        ("6_report.json", "Signoff\nReport", "finish"),
    ]

    labels, wns_vals, area_vals, wl_vals = [], [], [], []
    for fname, lbl, prefix in stages:
        data = _load_json(orfs_logs_dir / fname)
        if not data:
            continue
        wns = (
            data.get(f"{prefix}__timing__setup__ws")
            or data.get("route__timing__setup__ws")
            or data.get("finish__timing__setup__ws")
        )
        area = (
            data.get(f"{prefix}__design__instance__area__stdcell")
            or data.get(f"{prefix}__design__instance__area")
            or data.get("finish__design__instance__area__stdcell")
        )
        wl = (
            data.get(f"{prefix}__route__wirelength")
            or data.get(f"{prefix}__global_route__wirelength")
            or data.get(f"{prefix}__dpl__route__wirelength__estimated")
            or data.get(f"{prefix}__route__wirelength__estimated")
        )
        if wns is not None or area is not None or wl is not None:
            labels.append(lbl)
            wns_vals.append(float(wns) if wns is not None else np.nan)
            area_vals.append(float(area) if area is not None else np.nan)
            wl_vals.append(float(wl) if wl is not None else np.nan)

    if not labels:
        print(f"[SKIP] No ORFS JSON logs found in {orfs_logs_dir}; skipping fig1_orfs_stage_progression.png")
        return

    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=200)

    axes[0].plot(x, wns_vals, marker="o", linewidth=2.2, color="#1f77b4")
    axes[0].axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
    axes[0].set_title("Setup WNS Across ORFS Stages", fontweight="bold")
    axes[0].set_ylabel("WNS (ns)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].bar(x, area_vals, color="#2ca02c", alpha=0.85, edgecolor="black", linewidth=0.6)
    axes[1].set_title("Standard-Cell Area Across Stages", fontweight="bold")
    axes[1].set_ylabel("Area (um^2)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.3)

    axes[2].bar(x, wl_vals, color="#ff7f0e", alpha=0.85, edgecolor="black", linewidth=0.6)
    axes[2].set_title("Estimated / Routed Wirelength", fontweight="bold")
    axes[2].set_ylabel("Wirelength (um)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=8)
    axes[2].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Observed OpenROAD-flow-scripts (ORFS) Stage-by-Stage Progression", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_path = out_dir / "fig1_orfs_stage_progression.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")


def plot_algorithmic_ablation(out_dir: Path) -> None:
    """Plot directly observed % improvements from tests/benchmark_ablation.py."""
    scenarios = [
        ("ALU_32\n(Low Util)", 101, 0.58, 0.55, 25, 4),
        ("PA-Dense\nRegime", 202, 0.84, 0.65, 35, 5),
        ("RC-Congested\nRegime", 303, 0.72, 0.88, 45, 5),
    ]
    names, size_red, buf_cnt_red, buf_area_red, crit_disp_red = [], [], [], [], []
    for lbl, seed, pa_p, rc_p, nn, nr in scenarios:
        res = run_circuit_ablation(seed, pa_p, rc_p, nn, nr)
        names.append(lbl)
        size_red.append((1.0 - res["sizing_area_ours"] / max(1e-6, res["sizing_area_p1"])) * 100.0)
        buf_cnt_red.append((1.0 - res["ours_buf_cnt"] / max(1, res["naive_buf_cnt"])) * 100.0)
        buf_area_red.append((1.0 - res["ours_buf_area"] / max(1e-6, res["naive_buf_area"])) * 100.0)
        crit_disp_red.append((1.0 - res["ours_crit_disp_um"] / max(1e-6, res["p2_crit_disp_um"])) * 100.0)

    x = np.arange(len(names))
    w = 0.2
    fig, ax = plt.subplots(figsize=(10, 5), dpi=200)
    b1 = ax.bar(x - 1.5 * w, size_red, width=w, label="Sizing Area Overhead Cut vs. Paper 1", color="#1f77b4")
    b2 = ax.bar(x - 0.5 * w, buf_cnt_red, width=w, label="Inserted Buffer Count Cut vs. Paper 1", color="#2ca02c")
    b3 = ax.bar(x + 0.5 * w, buf_area_red, width=w, label="Buffer Area Cut vs. Paper 1", color="#ff7f0e")
    b4 = ax.bar(x + 1.5 * w, crit_disp_red, width=w, label="Critical-Path Disp. Cut vs. Paper 2", color="#d62728")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10, fontweight="bold")
    ax.set_ylabel("Reduction / Improvement (%)", fontweight="bold")
    ax.set_ylim(0, 115)
    ax.set_title("PTD-GNN-OpenROAD Verified Algorithmic Ablation (% Reduction Over Baselines)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out_path = out_dir / "fig2_algorithmic_ablation.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")


def plot_pa_rc_and_directional(out_dir: Path) -> None:
    """Visualize PA-1/RC-1 mitigating region clustering and H/V-selective RC-2++ penalties."""
    rng = np.random.default_rng(7)
    pa_map = rng.uniform(0.05, 0.25, size=(12, 12)).astype(np.float32)
    rc_map = rng.uniform(0.05, 0.25, size=(12, 12)).astype(np.float32)
    pa_map[3:6, 3:6] = 0.82
    rc_map[6:9, 6:9] = 0.88

    h_rudy = np.full((12, 12), 2.8, dtype=np.float32)
    v_rudy = np.full((12, 12), 0.7, dtype=np.float32)

    pa_regs = extract_mitigating_regions(pa_map, "PA", gcell_size_um=4.08, threshold=0.5, n_expand=2)
    rc_regs = extract_mitigating_regions(rc_map, "RC", gcell_size_um=4.08, threshold=0.5, n_expand=0)
    boxes = compute_directional_rc_adjustments(rc_regs, h_rudy, v_rudy, gcell_size_um=4.08)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=200)

    im0 = axes[0].imshow(pa_map, cmap="YlOrRd", vmin=0, vmax=1, origin="lower")
    pa_mask = np.zeros_like(pa_map)
    for reg in pa_regs:
        for gy, gx in reg.gcells:
            pa_mask[gy, gx] = 1.0
    axes[0].contour(pa_mask, levels=[0.5], colors="blue", linewidths=2.0)
    axes[0].set_title("PA Hotspot Map + PA-1 Expanded Region", fontweight="bold")
    axes[0].set_xlabel("Gcell X")
    axes[0].set_ylabel("Gcell Y")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(rc_map, cmap="PuRd", vmin=0, vmax=1, origin="lower")
    rc_mask = np.zeros_like(rc_map)
    for reg in rc_regs:
        for gy, gx in reg.gcells:
            rc_mask[gy, gx] = 1.0
    axes[1].contour(rc_mask, levels=[0.5], colors="cyan", linewidths=2.0)
    axes[1].set_title("RC Hotspot Map + RC-1 Region", fontweight="bold")
    axes[1].set_xlabel("Gcell X")
    axes[1].set_ylabel("Gcell Y")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    layers = [b.layer for b in boxes]
    adjs = [b.adjustment * 100.0 for b in boxes]
    colors = ["#1f77b4" if lyr in ("met1", "met3", "met5") else "#ff7f0e" for lyr in layers]
    axes[2].bar(layers, adjs, color=colors, edgecolor="black", linewidth=0.6)
    axes[2].set_title("RC-2++ H/V-Directional Layer Adjustments\n(Blue=H Layers, Orange=V Layers)", fontweight="bold")
    axes[2].set_ylabel("Capacity Reduction (%)")
    axes[2].set_ylim(0, 90)
    axes[2].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out_path = out_dir / "fig3_pa_rc_and_directional.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")


def plot_literature_baselines(out_dir: Path) -> None:
    """Plot exact published % improvements from Base Paper 1 (PTA-GNN) and Base Paper 2 (ISPD '24)."""
    metrics = [
        "Post-Place\nWNS (P1)",
        "Post-Place\nTNS (P1)",
        "Post-Place\nNVP (P1)",
        "Post-Route\nTNS (P1)",
        "Post-Route\nWL (P1)",
        "Post-Route\nDRC (P2)",
        "Post-Route\nWL (P2 RC-2)",
    ]
    # Negative = reduction/improvement, Positive = regression/overhead (from Paper 1 Tables 3-4 & Paper 2 Table 3/Sec 6.3)
    values = [-35.66, -43.51, -52.17, -24.21, -2.33, -26.54, +1.00]
    bar_colors = ["#2ca02c" if v < 0 else "#d62728" for v in values]

    fig, ax = plt.subplots(figsize=(10.5, 4.5), dpi=200)
    bars = ax.bar(metrics, values, color=bar_colors, edgecolor="black", linewidth=0.6)
    ax.axhline(0.0, color="black", linewidth=1.0)
    for bar, val in zip(bars, values):
        y_off = -12 if val < 0 else 4
        ax.annotate(f"{val:+.2f}%", xy=(bar.get_x() + bar.get_width() / 2, val),
                    xytext=(0, y_off), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold")

    ax.set_ylabel("Change vs. Conventional Tool Baseline (%)")
    ax.set_ylim(-62, 12)
    ax.set_title("Published Base Paper Benchmarks: Paper 1 (PTA-GNN, 2025) & Paper 2 (ISPD '24)", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out_path = out_dir / "fig4_literature_baselines.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate research figures for PTD-GNN-OpenROAD")
    parser.add_argument("--orfs-logs", default="project_results/orfs_logs")
    parser.add_argument("--out-dir", default="project_results/figures")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_orfs_stage_progression(Path(args.orfs_logs), out_dir)
    plot_algorithmic_ablation(out_dir)
    plot_pa_rc_and_directional(out_dir)
    plot_literature_baselines(out_dir)


if __name__ == "__main__":
    main()
