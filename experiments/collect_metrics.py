"""Collect ORFS final metrics for every alu32 run into experiments/results/metrics.csv."""
import csv, glob, json, os, statistics

ORFS = os.path.expanduser("~/EDA/OpenROAD-flow-scripts/flow")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "metrics.csv")
KEYS = [
    "timing__setup__ws", "timing__setup__tns", "timing__hold__ws",
    "design__instance__area", "route__wirelength__estimated",
    "route__drc_errors__count",
]

rows = []
# ORFS writes the metrics JSON under logs/ or reports/ depending on version.
for path in glob.glob(f"{ORFS}/logs/sky130hd/alu32/*/6_report.json") + \
            glob.glob(f"{ORFS}/reports/sky130hd/alu32/*/6_report.json"):
    variant = path.split(os.sep)[-2]
    with open(path) as fh:
        m = json.load(fh)
    row = {"variant": variant}
    row.update({k: m.get(k) for k in KEYS})
    rows.append(row)

if not rows:
    raise SystemExit("No 6_report.json found. Run: find $ORFS -name 6_report.json")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["variant"] + KEYS)
    w.writeheader()
    w.writerows(sorted(rows, key=lambda r: r["variant"]))

print(f"{'variant':<12}" + "".join(f"{k.split('__')[-2]:>14}" for k in KEYS[:4]))
for r in sorted(rows, key=lambda r: r["variant"]):
    print(f"{r['variant']:<12}" + "".join(f"{str(r[k]):>14}" for k in KEYS[:4]))

print("\nMean / stdev across runs:")
for k in KEYS:
    vals = [r[k] for r in rows if isinstance(r[k], (int, float))]
    if len(vals) > 1:
        print(f"  {k}: {statistics.mean(vals):.4g} +/- {statistics.stdev(vals):.4g} (n={len(vals)})")
print(f"\nWrote {OUT}")
