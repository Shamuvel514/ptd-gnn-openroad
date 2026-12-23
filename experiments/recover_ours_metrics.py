import os
import re
import csv
import json
from pathlib import Path

flow = Path(os.environ["ORFS_FLOW"])

output = Path("project_results/table3")
output.mkdir(parents=True,exist_ok=True)

runs = [
    "base",
    "u30_d055",
    "u30_d065",
    "u40_d055",
    "u40_d065",
    "u50_d055",
    "u50_d065"
]

rows = []

def read_json(path):
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception as e:
        print("JSON ERROR:",path,e)
        return {}

def get_value(data,*keys):
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return None

for run in runs:

    logs = flow/"logs"/"sky130hd"/"alu32"/run
    results = flow/"results"/"sky130hd"/"alu32"/run
    reports = flow/"reports"/"sky130hd"/"alu32"/run

    finish = read_json(logs/"6_report.json")
    route = read_json(logs/"5_2_route.json")
    grt = read_json(logs/"5_1_grt.json")

    grt_log = logs/"5_1_grt.log"

    text = (
        grt_log.read_text(errors="ignore")
        if grt_log.exists() else ""
    )

    wl = re.findall(
        r"GRT-0018\]\s*Total wirelength:\s*([\d.]+)\s*um",
        text
    )

    overflow = re.findall(
        r"^\s*Total\s+\d+\s+\d+\s+[\d.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)\s*$",
        text,
        re.MULTILINE
    )

    grt_wl = get_value(
        grt,
        "globalroute__global_route__wirelength",
        "globalroute__wirelength"
    )

    if grt_wl is None and wl:
        grt_wl = float(wl[-1])

    grt_overflow = get_value(
        grt,
        "globalroute__route__overflow",
        "globalroute__global_route__overflow"
    )

    if grt_overflow is None and overflow:
        grt_overflow = int(overflow[-1])

    row = {
        "Run":run,
        "Worst_setup_slack_ns":get_value(
            finish,"finish__timing__setup__ws"
        ),
        "TNS_ns":get_value(
            finish,"finish__timing__setup__tns"
        ),
        "NVP":get_value(
            finish,"finish__timing__setup__violating_paths"
        ),
        "Setup_violation_count":get_value(
            finish,"finish__timing__drv__setup_violation_count"
        ),
        "Stdcell_area_um2":get_value(
            finish,"finish__design__instance__area__stdcell"
        ),
        "Routed_WL_um":get_value(
            route,"detailedroute__route__wirelength",
            "route__wirelength"
        ),
        "GRT_WL_um":grt_wl,
        "GRT_overflow":grt_overflow,
        "DRC":get_value(
            route,"detailedroute__route__drc_errors",
            "route__drc_errors"
        ),
        "Placement_ODB":(results/"3_3_place_gp.odb").is_file(),
        "Final_ODB":(results/"6_final.odb").is_file(),
        "DRC_report":(reports/"5_route_drc.rpt").is_file(),
        "Training_guidance_verified":False
    }

    rows.append(row)

    print("\n"+"="*55)
    print("ALU32 RUN:",run)
    print("="*55)

    for key,value in row.items():
        print(f"{key:30}: {value if value is not None else 'MISSING'}")

with open(output/"existing_orfs_results.csv","w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

(output/"existing_orfs_results.json").write_text(
    json.dumps(rows,indent=4)
)

print("\nACTUAL ORFS METRICS EXTRACTED")
print("Saved:",output/"existing_orfs_results.csv")
print("Saved:",output/"existing_orfs_results.json")
print("These runs require guidance verification before use as Ours.")
