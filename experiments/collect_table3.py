#!/usr/bin/env python3
"""Extract actual final ORFS metrics; never replace missing data with zero."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

ROW = "PTD-GNN-OpenROAD (Ours, ORFS)"
FIELDS = ("worst_setup_slack_ns", "tns_ns", "nvp", "stdcell_area_um2",
          "routed_wirelength_um", "grt_wirelength_um", "grt_overflow", "drc")
HEAD = "| Flow / Mode | Worst setup slack (ns) | TNS (ns) | NVP | Stdcell area (um²) | Routed WL (um) | GRT WL (um) | GRT Ovf | DRC |"
RULE = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def collect(logs, nvp_endpoints=False):
    evidence = {}
    files = {}
    def load(name):
        p = logs / name
        data = json.loads(p.read_text())
        if not isinstance(data, dict):
            raise ValueError(f"{p}: expected JSON object")
        files[name] = sha(p)
        return data
    finish = load("6_report.json")
    route = load("5_2_route.json")
    grt = load("5_1_grt.json")
    grt_log = logs / "5_1_grt.log"
    log_text = grt_log.read_text(errors="replace") if grt_log.is_file() else ""
    if grt_log.is_file():
        files[grt_log.name] = sha(grt_log)
    def value(field, data, filename, keys, integer=False, fallback=None):
        for key in keys:
            if key in data and data[key] is not None:
                raw = data[key]
                evidence[field] = f"{filename}:{key}"
                break
        else:
            if fallback is None:
                raise ValueError(f"Missing {field} in {filename}; expected {keys}. No zero assumed.")
            raw, source = fallback
            evidence[field] = source
        if isinstance(raw, bool):
            raise ValueError(f"{field}: invalid boolean")
        num = float(raw)
        if not math.isfinite(num):
            raise ValueError(f"{field}: not finite")
        if integer and (num < 0 or not num.is_integer()):
            raise ValueError(f"{field}: invalid nonnegative count {raw}")
        return int(num) if integer else num
    wls = re.findall(r"\[INFO GRT-0018\]\s*Total wirelength:\s*([\d.]+)\s*um", log_text)
    totals = re.findall(r"^\s*(?:\[INFO[^\]]*\]\s*)?Total\s+\d+\s+\d+\s+[\d.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)\s*$", log_text, re.M)
    # This fallback is the final Total Overflow entry, not the number of congestion markers.
    nvp_keys = ["finish__timing__setup__violating_paths"]
    if nvp_endpoints:
        nvp_keys = ["finish__timing__drv__setup_violation_count"]
    m = {
        "worst_setup_slack_ns": value(FIELDS[0], finish, "6_report.json", ["finish__timing__setup__ws"]),
        "tns_ns": value(FIELDS[1], finish, "6_report.json", ["finish__timing__setup__tns"]),
        "nvp": value(FIELDS[2], finish, "6_report.json", nvp_keys, True),
        "stdcell_area_um2": value(FIELDS[3], finish, "6_report.json", ["finish__design__instance__area__stdcell"]),
        "routed_wirelength_um": value(FIELDS[4], route, "5_2_route.json", ["detailedroute__route__wirelength", "route__wirelength"]),
        "grt_wirelength_um": value(FIELDS[5], grt, "5_1_grt.json", ["globalroute__global_route__wirelength", "globalroute__wirelength"], fallback=(wls[-1], "5_1_grt.log:last GRT-0018") if wls else None),
        "grt_overflow": value(FIELDS[6], grt, "5_1_grt.json", ["globalroute__route__overflow", "globalroute__global_route__overflow"], True, (totals[-1], "5_1_grt.log:last Total Overflow") if totals else None),
        "drc": value(FIELDS[7], route, "5_2_route.json", ["detailedroute__route__drc_errors", "route__drc_errors"], True),
    }
    if any(m[x] <= 0 for x in FIELDS[3:6]) or m["tns_ns"] > 0:
        raise ValueError("Unexpected area/wirelength or positive TNS; inspect reports.")
    return {"metrics": m, "sources": evidence, "sha256": files,
            "nvp_definition": "violating setup endpoints (proxy)" if nvp_endpoints else "violating paths"}

def columns(result):
    m = result["metrics"]
    return [f'{m[FIELDS[0]]:.3f}', f'{m[FIELDS[1]]:.3f}', str(m[FIELDS[2]]),
            f'{m[FIELDS[3]]:.1f}', f'{m[FIELDS[4]]:.1f}', f'{m[FIELDS[5]]:.1f}',
            str(m[FIELDS[6]]), str(m[FIELDS[7]])]

def replace_row(tex, vals):
    pattern = r"^" + re.escape(ROW) + r"\s*&[^\n]*?\\\\\s*$"
    new_row = ROW + " & " + " & ".join(vals) + r" \\"
    updated, count = re.subn(pattern, lambda _: new_row, tex, flags=re.M)
    if count != 1:
        raise ValueError(f"Expected exactly one Table III row; found {count}.")
    return updated

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--logs-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--label", default=ROW)
    p.add_argument("--nvp-endpoints", action="store_true", help="Use explicit setup violation count proxy; relabel paper column if used.")
    p.add_argument("--update-paper", type=Path, help="Update the Ours row only.")
    p.add_argument("--confirm-comparable", action="store_true", help="I verified full trained guidance and identical original baseline configuration, metric definitions and units.")
    a = p.parse_args()
    if a.update_paper and (not a.confirm_comparable or a.nvp_endpoints or a.label != ROW):
        p.error("Paper update requires --confirm-comparable, actual NVP, and default full-method label.")
    result = collect(a.logs_dir, a.nvp_endpoints)
    result["label"] = a.label
    vals = columns(result)
    latex = a.label + " & " + " & ".join(vals) + r" \\" + "\n"
    new_tex = replace_row(a.update_paper.read_text(), vals) if a.update_paper else None
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    (a.out_dir / "table3_row.tex").write_text(latex)
    (a.out_dir / "table3_row.md").write_text(HEAD + "\n" + RULE + "\n| " + a.label + " | " + " | ".join(vals) + " |\n\nNVP definition: " + result["nvp_definition"] + "\n")
    if a.update_paper:
        a.update_paper.write_text(new_tex)
    print(latex, end="")
    print("Saved metrics and source keys to", a.out_dir)

if __name__ == "__main__":
    main()
