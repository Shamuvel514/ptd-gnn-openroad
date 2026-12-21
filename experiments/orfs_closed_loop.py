"""ORFS Closed-Loop Multi-Objective Bayesian Optimization & Metrics Collector.

Designed specifically for the user's OpenROAD-flow-scripts (ORFS) directory layout:
  - project_results/orfs_logs/*.json (3_3_place_gp.json .. 6_report.json)
  - project_results/orfs_reports/*.rpt (5_route_drc.rpt, congestion.rpt, 6_finish.rpt)
  - experiments/bo_flow_tuning.py replacement/upgrade with ParEGO scalarized GP-EI
"""

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple
import numpy as np

from ptd_gnn.drc_resolver import GaussianProcessBO


@dataclass
class ORFSRunMetrics:
    run_name: str
    wns_ns: float
    tns_ns: float
    stdcell_area_um2: float
    wirelength_um: float
    drc_violations: int
    grt_overflow: int
    grt_wirelength_um: float = 0.0
    nvp: Optional[int] = None
    runtime_s: Optional[float] = None


def collect_orfs_run_metrics(logs_dir: str, reports_dir: str, run_name: str = "orfs_run") -> ORFSRunMetrics:
    """Parse standard ORFS JSON logs and report files into structured PPA + DRC metrics."""
    logs = Path(logs_dir)
    reps = Path(reports_dir)

    def _load_json(fname: str) -> dict:
        fp = logs / fname
        if fp.exists():
            try:
                return json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    finish_j = _load_json("6_report.json")
    grt_j = _load_json("5_1_grt.json")
    route_j = _load_json("5_2_route.json")
    dp_j = _load_json("3_5_place_dp.json")

    wns = float(
        finish_j.get("finish__timing__setup__ws")
        or route_j.get("route__timing__setup__ws")
        or dp_j.get("detailedplace__timing__setup__ws")
        or 0.0
    )
    tns = float(
        finish_j.get("finish__timing__setup__tns")
        or route_j.get("route__timing__setup__tns")
        or dp_j.get("detailedplace__timing__setup__tns")
        or 0.0
    )
    area = float(
        finish_j.get("finish__design__instance__area__stdcell")
        or finish_j.get("finish__design__instance__area")
        or dp_j.get("detailedplace__design__instance__area__stdcell")
        or 0.0
    )
    grt_wl = float(
        grt_j.get("globalroute__global_route__wirelength")
        or grt_j.get("globalroute__wirelength")
        or 0.0
    )
    wl = float(
        route_j.get("detailedroute__route__wirelength")
        or route_j.get("route__wirelength")
        or grt_wl
        or dp_j.get("detailedplace__dpl__route__wirelength__estimated")
        or dp_j.get("detailedplace__route__wirelength__estimated")
        or 0.0
    )
    grt_ovf = int(grt_j.get("globalroute__route__overflow", 0) or 0)

    # Parse NVP if present in JSON or finish/timing reports (leave None if absent)
    nvp_val = finish_j.get("finish__timing__setup__violating_paths")
    if nvp_val is None:
        nvp_val = route_j.get("route__timing__setup__violating_paths")
    nvp_out: Optional[int] = int(nvp_val) if nvp_val is not None else None
    if nvp_out is None:
        for rpt_name in ("6_finish.rpt", "5_route.rpt"):
            rfp = reps / rpt_name
            if rfp.exists():
                rtxt = rfp.read_text(encoding="utf-8", errors="ignore")
                m_nvp = re.search(r"(?:violating paths|number of violating paths)[:\s]+(\d+)", rtxt, flags=re.IGNORECASE)
                if m_nvp:
                    nvp_out = int(m_nvp.group(1))
                    break

    # Parse cumulative runtime seconds from ORFS logs if available
    runtime_vals: List[float] = []
    for lf in sorted(logs.glob("*.log")):
        ltxt = lf.read_text(encoding="utf-8", errors="ignore")
        for m_rt in re.finditer(r"Elapsed time:\s*(?:(\d+):)?(\d+):([\d.]+)", ltxt):
            hrs = int(m_rt.group(1) or 0)
            mins = int(m_rt.group(2))
            secs = float(m_rt.group(3))
            runtime_vals.append(hrs * 3600.0 + mins * 60.0 + secs)
    runtime_out = round(sum(runtime_vals), 2) if runtime_vals else None

    drc_val = route_j.get("detailedroute__route__drc_errors")
    if drc_val is None:
        drc_val = route_j.get("route__drc_errors")
    if drc_val is not None:
        drc_cnt = int(drc_val)
    else:
        drc_file = reps / "5_route_drc.rpt"
        if drc_file.exists():
            txt = drc_file.read_text(encoding="utf-8", errors="ignore")
            drc_cnt = len(re.findall(r"violation type:", txt, flags=re.IGNORECASE))
        else:
            drc_cnt = 0

    return ORFSRunMetrics(
        run_name=run_name,
        wns_ns=wns,
        tns_ns=tns,
        stdcell_area_um2=area,
        wirelength_um=wl,
        drc_violations=drc_cnt,
        grt_overflow=grt_ovf,
        grt_wirelength_um=grt_wl,
        nvp=nvp_out,
        runtime_s=runtime_out,
    )


class ORFSFlowParEGOOptimizer:
    """Multi-objective ParEGO Bayesian Optimizer for ORFS + PTD-GNN closed-loop tuning.

    Parameter Space (normalized [0, 1] internally):
      0: PLACE_DENSITY                 in [0.45, 0.78]
      1: CELL_PAD_GLOBAL_PLACEMENT     in [0, 2] (int)
      2: CELL_PAD_DETAIL_PLACEMENT     in [0, 2] (int)
      3: TNS_END_PERCENT               in [20, 100] (int)
      4: PTD_AREA_LAMBDA               in [0.01, 0.15]
      5: PTD_RC_ADJ_SCALE              in [0.30, 0.85]
    """

    BOUNDS = np.array([
        [0.45, 0.78],
        [0.0, 2.0],
        [0.0, 2.0],
        [20.0, 100.0],
        [0.01, 0.15],
        [0.30, 0.85],
    ], dtype=np.float64)

    def __init__(self, clock_period_ns: float = 2.0, seed: int = 42):
        self.clock_period_ns = clock_period_ns
        self.rng = np.random.default_rng(seed)
        self.gp = GaussianProcessBO(xi=0.015)
        self.history: List[Tuple[dict, ORFSRunMetrics, float]] = []

    def scalarized_ppa_cost(self, m: ORFSRunMetrics, base: ORFSRunMetrics) -> float:
        """Compute normalized Tchebycheff + linear PPA cost (lower is better)."""
        t_clk = max(self.clock_period_ns, 1e-6)
        wns_term = max(0.0, -m.wns_ns) / t_clk
        tns_term = max(0.0, -m.tns_ns) / max(1e-6, abs(base.tns_ns) if base.tns_ns < 0 else t_clk)
        area_term = m.stdcell_area_um2 / max(1e-6, base.stdcell_area_um2)
        wl_term = m.wirelength_um / max(1e-6, base.wirelength_um)
        drc_term = m.drc_violations / max(1, base.drc_violations)

        # Balanced weights prioritizing timing closure & DRC cleanliness while reducing area/WL
        weights = np.array([0.30, 0.25, 0.15, 0.15, 0.15])
        terms = np.array([wns_term, tns_term, area_term - 1.0, wl_term - 1.0, drc_term - 1.0])
        return float(np.dot(weights, terms) + 0.05 * np.max(weights * terms))

    def _decode_params(self, u: np.ndarray) -> dict:
        vals = self.BOUNDS[:, 0] + u * (self.BOUNDS[:, 1] - self.BOUNDS[:, 0])
        return {
            "PLACE_DENSITY": round(float(vals[0]), 3),
            "CELL_PAD_IN_SITES_GLOBAL_PLACEMENT": int(round(vals[1])),
            "CELL_PAD_IN_SITES_DETAIL_PLACEMENT": int(round(vals[2])),
            "TNS_END_PERCENT": int(round(vals[3])),
            "PTD_AREA_LAMBDA": round(float(vals[4]), 4),
            "PTD_RC_ADJ_SCALE": round(float(vals[5]), 3),
        }

    def suggest_next_config(self, n_pool: int = 256) -> Tuple[np.ndarray, dict]:
        """Suggest next ORFS configuration vector maximizing Expected Improvement."""
        pool = self.rng.uniform(0.0, 1.0, size=(n_pool, len(self.BOUNDS)))
        idx = self.gp.suggest(pool)
        u = pool[idx]
        return u, self._decode_params(u)

    def observe(self, u: np.ndarray, cfg: dict, metrics: ORFSRunMetrics, baseline: ORFSRunMetrics) -> float:
        cost = self.scalarized_ppa_cost(metrics, baseline)
        self.gp.observe(u, cost)
        self.history.append((cfg, metrics, cost))
        return cost


def format_research_comparison_markdown(baseline: ORFSRunMetrics, candidates: List[ORFSRunMetrics]) -> str:
    """Format ORFS runs into a % improvement table ready for GitHub README or paper."""
    lines = [
        "| Flow / Method | WNS (ns) | TNS (ns) | Area (um^2) | Wirelength (um) | DRC Violations |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| **{baseline.run_name}** | {baseline.wns_ns:.3f} | {baseline.tns_ns:.3f} | {baseline.stdcell_area_um2:.1f} | {baseline.wirelength_um:.1f} | {baseline.drc_violations} |",
    ]

    def _pct(new: float, old: float) -> str:
        if abs(old) < 1e-9:
            return "0.0%"
        return f"{((new - old) / abs(old)) * 100.0:+.2f}%"

    for m in candidates:
        lines.append(
            f"| **{m.run_name}** | "
            f"{m.wns_ns:.3f} ({_pct(m.wns_ns, baseline.wns_ns)}) | "
            f"{m.tns_ns:.3f} ({_pct(m.tns_ns, baseline.tns_ns)}) | "
            f"{m.stdcell_area_um2:.1f} ({_pct(m.stdcell_area_um2, baseline.stdcell_area_um2)}) | "
            f"{m.wirelength_um:.1f} ({_pct(m.wirelength_um, baseline.wirelength_um)}) | "
            f"{m.drc_violations} ({_pct(float(m.drc_violations), float(max(1, baseline.drc_violations)))}) |"
        )
    return "\n".join(lines)
