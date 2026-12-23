import csv
import json
import re
from pathlib import Path

root = Path("experiments/real_data")
output = Path("project_results/table2")

output.mkdir(parents=True, exist_ok=True)

summary = []

def read_cells(path):

    with path.open() as f:
        return {
            row["instance"]: row
            for row in csv.DictReader(f,delimiter="\t")
        }

def parse_master(master):

    match = re.match(r"^(.+)_(\d+)$",master)

    if not match:
        return None,None

    return match.group(1),int(match.group(2))

for gp in sorted(root.glob("*/*/3_3_place_gp.tsv")):

    final = gp.parent/"6_final.tsv"

    if not final.exists():
        continue

    design = gp.parent.parent.name
    run = gp.parent.name

    before = read_cells(gp)
    after = read_cells(final)

    labels = []

    upsized = 0
    downsized = 0
    unchanged = 0
    excluded = 0

    for name in sorted(set(before) & set(after)):

        a = before[name]
        b = after[name]

        family_a,drive_a = parse_master(a["master"])
        family_b,drive_b = parse_master(b["master"])

        if family_a is None or family_a != family_b:
            excluded += 1
            continue

        if any(word in family_a.lower() for word in [
            "__fill",
            "__tap",
            "__decap",
            "__endcap"
        ]):
            excluded += 1
            continue

        if drive_b > drive_a:
            action = "UPSIZE"
            upsized += 1

        elif drive_b < drive_a:
            action = "DOWNSIZE"
            downsized += 1

        else:
            action = "KEEP"
            unchanged += 1

        labels.append({
            "design":design,
            "run":run,
            "instance":name,
            "family":family_a,
            "initial_master":a["master"],
            "final_master":b["master"],
            "initial_drive":drive_a,
            "target_drive":drive_b,
            "initial_x_um":a["x_um"],
            "initial_y_um":a["y_um"],
            "initial_area_um2":a["area_um2"],
            "final_area_um2":b["area_um2"],
            "action":action
        })

    added = sorted(set(after)-set(before))

    buffer_candidates = [
        name for name in added
        if re.search(
            r"__(?:buf|clkbuf|dlygate)",
            after[name]["master"],
            re.I
        )
    ]

    if labels:

        with (gp.parent/"real_sizing_labels.csv").open(
            "w",newline=""
        ) as f:

            writer = csv.DictWriter(
                f,fieldnames=labels[0].keys()
            )

            writer.writeheader()
            writer.writerows(labels)

    with (gp.parent/"added_buffer_candidates.csv").open(
        "w",newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow(["instance","master"])

        for name in buffer_candidates:

            writer.writerow([
                name,
                after[name]["master"]
            ])

    record = {
        "design":design,
        "run":run,
        "placement_cells":len(before),
        "final_cells":len(after),
        "matched_sizing_labels":len(labels),
        "upsized":upsized,
        "downsized":downsized,
        "unchanged":unchanged,
        "excluded":excluded,
        "added_buffer_candidates":len(buffer_candidates)
    }

    summary.append(record)

    print("\n"+"="*55)
    print(design,run)
    print("="*55)

    for key,value in record.items():
        print(f"{key:30} {value}")

(output/"real_label_summary.json").write_text(
    json.dumps(summary,indent=4)
)

if summary:

    with (output/"real_label_summary.csv").open(
        "w",newline=""
    ) as f:

        writer = csv.DictWriter(
            f,fieldnames=summary[0].keys()
        )

        writer.writeheader()
        writer.writerows(summary)

    print("\nTOTAL EXTRACTED RUNS:",len(summary))

    print(
        "TOTAL SIZING LABELS:",
        sum(x["matched_sizing_labels"] for x in summary)
    )

    print(
        "TOTAL UPSIZING:",
        sum(x["upsized"] for x in summary)
    )

    print(
        "TOTAL DOWNSIZING:",
        sum(x["downsized"] for x in summary)
    )

    print(
        "TOTAL BUFFER CANDIDATES:",
        sum(x["added_buffer_candidates"] for x in summary)
    )

else:

    raise SystemExit(
        "No paired databases extracted. Check extraction logs."
    )

print("\nREAL CELL LABEL EXTRACTION COMPLETED")
