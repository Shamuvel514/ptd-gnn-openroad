#!/usr/bin/env python3
"""Bayesian optimization over ORFS flow knobs for the alu32 design (no GNN).

Search space: CORE_UTILIZATION (%), PLACE_DENSITY, clock period (ns).
Objective (minimize): cost = -setup_WNS_ns + W_DRC*DRC + W_VIO*setup_violations
Every evaluation is a full ORFS run. Results: experiments/results/bo_history.csv
"""
import csv, json, os, re, subprocess
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import norm

FLOW = os.path.expanduser("~/EDA/OpenROAD-flow-scripts/flow")
REPO = os.path.expanduser("~/EDA/OpenROAD-flow-scripts/ptd-gnn-openroad")
OUT = os.path.join(REPO, "experiments", "results")
OR_BIN = os.path.expanduser("~/EDA/OpenROAD-flow-scripts/tools/install/OpenROAD/bin")
ENV = dict(os.environ, PATH=f"{OR_BIN}:{os.environ['PATH']}")

# [utilization %, placement density, clock period ns]
LOW = np.array([25.0, 0.45, 4.0])
HIGH = np.array([55.0, 0.75, 8.0])
W_DRC, W_VIO, FAIL_COST = 0.05, 0.5, 10.0


def to_physical(x):
    return LOW + np.clip(x, 0, 1) * (HIGH - LOW)


def write_design(name, util, dens, period):
    d = os.path.join(FLOW, "designs", "sky130hd", name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.mk"), "w") as f:
        f.write(f"""export PLATFORM = sky130hd
export DESIGN_NAME = alu32
export DESIGN_NICKNAME = {name}
export VERILOG_FILES = $(wildcard $(DESIGN_HOME)/src/alu32/*.v)
export SDC_FILE = $(DESIGN_HOME)/sky130hd/{name}/constraint.sdc
export CORE_UTILIZATION = {util:.2f}
export PLACE_DENSITY = {dens:.3f}
""")
    with open(os.path.join(d, "constraint.sdc"), "w") as f:
        f.write(f"""create_clock -name clk -period {period:.3f} [get_ports clk]
set_input_delay 2 -clock clk [get_ports {{a[*] b[*] op[*]}}]
set_output_delay 2 -clock clk [get_ports {{y[*] zero}}]
""")


def read_results(name):
    base = os.path.join(FLOW, "logs", "sky130hd", name, "base")
    m = json.load(open(os.path.join(base, "6_report.json")))
    ws = m["finish__timing__setup__ws"]
    if abs(ws) < 1:  # stored in seconds; convert to ns
        ws = ws * 1e9
    vio = m.get("finish__timing__drv__setup_violation_count", 0)
    drc = 0
    log = os.path.join(base, "5_2_route.log")
    if os.path.exists(log):
        for line in open(log):
            mm = re.search(r"DRT-0199\].*= (\d+)", line)
            if mm:
                drc = int(mm.group(1))
    return ws, vio, drc


def evaluate(i, x):
    util, dens, period = to_physical(x)
    name = f"alu32_bo{i:02d}"
    write_design(name, util, dens, period)
    log = os.path.join(OUT, "logs", f"{name}.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "w") as lf:
        rc = subprocess.run(
            ["make", f"DESIGN_CONFIG=./designs/sky130hd/{name}/config.mk"],
            cwd=FLOW, stdout=lf, stderr=subprocess.STDOUT, env=ENV,
        ).returncode
    try:
        ws, vio, drc = read_results(name)
        cost = -ws + W_DRC * drc + W_VIO * vio
    except (OSError, KeyError, ValueError):
        ws, vio, drc, cost = float("nan"), -1, -1, FAIL_COST
    row = dict(eval=i, util=round(util, 2), density=round(dens, 3), period_ns=round(period, 3),
               setup_ws_ns=ws, setup_violations=vio, drc=drc, make_exit=rc, cost=cost)
    print(row, flush=True)
    return cost, row


def matern52(A, B, ls):
    d = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)) / ls
    s = np.sqrt(5) * d
    return (1 + s + 5 * d ** 2 / 3) * np.exp(-s)


def expected_improvement(Xtr, ytr, Xc, ls=0.3, noise=1e-4):
    mu_y, sd_y = ytr.mean(), ytr.std() + 1e-9
    yn = (ytr - mu_y) / sd_y
    c = cho_factor(matern52(Xtr, Xtr, ls) + noise * np.eye(len(Xtr)))
    alpha = cho_solve(c, yn)
    Ks = matern52(Xc, Xtr, ls)
    mu = Ks @ alpha
    v = cho_solve(c, Ks.T)
    sd = np.sqrt(np.maximum(1 - (Ks * v.T).sum(1), 1e-12))
    best = yn.min()
    z = (best - mu) / sd
    return (best - mu) * norm.cdf(z) + sd * norm.pdf(z)


def main(n_init=5, n_iter=10, seed=0):
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(seed)
    X, Y, rows = [], [], []
    i = 0
    for _ in range(n_init):
        x = rng.random(3)
        cost, row = evaluate(i, x); i += 1
        X.append(x); Y.append(cost); rows.append(row)
    for _ in range(n_iter):
        cand = rng.random((2000, 3))
        x = cand[np.argmax(expected_improvement(np.array(X), np.array(Y), cand))]
        cost, row = evaluate(i, x); i += 1
        X.append(x); Y.append(cost); rows.append(row)

    with open(os.path.join(OUT, "bo_history.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    best = min(rows, key=lambda r: r["cost"])
    print("\nBEST:", best)


if __name__ == "__main__":
    main()
