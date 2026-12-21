"""Auto-populate [PENDING ORFS RUN] tables in paper/main.tex from real logs."""

import json
from pathlib import Path
import re
from typing import Dict, Optional


def parse_openroad_log(log_path: Path) -> Optional[Dict[str, str]]:
    if not log_path.exists():
        return None
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    wns_m = re.findall(r"wns\s+([-\d.]+)", txt, flags=re.IGNORECASE)
    tns_m = re.findall(r"tns\s+([-\d.]+)", txt, flags=re.IGNORECASE)
    area_m = re.findall(r"Design area\s+([\d.]+)\s+u\^2", txt, flags=re.IGNORECASE)
    drc_m = re.findall(r"Number of violations\s*=\s*(\d+)", txt, flags=re.IGNORECASE)
    return {
        "wns": wns_m[-1] if wns_m else "[PENDING]",
        "tns": tns_m[-1] if tns_m else "[PENDING]",
        "area": area_m[-1] if area_m else "[PENDING]",
        "drc": drc_m[-1] if drc_m else "[PENDING]",
    }


def main() -> None:
    eval_file = Path("weights/eval_metrics.json")
    paper_file = Path("paper/main.tex")
    if not paper_file.exists():
        print("paper/main.tex not found.")
        return

    tex = paper_file.read_text(encoding="utf-8")

    if eval_file.exists():
        ev = json.loads(eval_file.read_text(encoding="utf-8"))
        st = ev.get("seen_train", {})
        ut = ev.get("unseen_test", {})
        seen_row = (
            f"Ours (Seen Train, SKY130HD) & {st.get('sizing_f1', 0)*100:.2f}\\% & "
            f"{st.get('buffering_f1', 0)*100:.2f}\\% & {st.get('path_group_f1', 0)*100:.2f}\\% & "
            f"{st.get('pa_f1', 0)*100:.2f}\\% / {st.get('rc_f1', 0)*100:.2f}\\% \\\\"
        )
        unseen_row = (
            f"Ours (Unseen Test, SKY130HD) & {ut.get('sizing_f1', 0)*100:.2f}\\% & "
            f"{ut.get('buffering_f1', 0)*100:.2f}\\% & {ut.get('path_group_f1', 0)*100:.2f}\\% & "
            f"{ut.get('pa_f1', 0)*100:.2f}\\% / {ut.get('rc_f1', 0)*100:.2f}\\% \\\\"
        )
        mae_row = (
            f"Timing MAE (ns) & \\multicolumn{{4}}{{c}}{{Train: {st.get('timing_mae_ns', 0):.4f} / "
            f"Test: {ut.get('timing_mae_ns', 0):.4f}}} \\\\"
        )
        tex = tex.replace(r"Ours (Seen Train, SKY130HD) & \multicolumn{4}{c}{[PENDING ORFS RUN]} \\", seen_row)
        tex = tex.replace(r"Ours (Unseen Test, SKY130HD) & \multicolumn{4}{c}{[PENDING ORFS RUN]} \\", unseen_row)
        tex = tex.replace(r"Timing MAE (ns) & \multicolumn{4}{c}{[PENDING ORFS RUN]} \\", mae_row)

    summary_lines = [
        "| Mode | WNS (ns) | TNS (ns) | Area (um^2) | DRC | GNN (s) | BO (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mode in ("paper1", "paper2", "full", "no_flip", "no_area_rec", "no_steiner", "no_joint_bo", "uniform_rc"):
        rdir = Path(f"results/runs_{mode}")
        log_res = parse_openroad_log(rdir / "openroad_run.log")
        rt_file = rdir / "runtime_stats.json"
        rt = json.loads(rt_file.read_text(encoding="utf-8")) if rt_file.exists() else {}
        if log_res:
            summary_lines.append(
                f"| {mode} | {log_res['wns']} | {log_res['tns']} | {log_res['area']} | {log_res['drc']} | "
                f"{rt.get('gnn_infer_s', '-')} | {rt.get('bo_s', '-')} |"
            )

    out_md = Path("project_results/sta/final_comparison.md")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    paper_file.write_text(tex, encoding="utf-8")
    print(f"Updated {out_md} and {paper_file}")


if __name__ == "__main__":
    main()
