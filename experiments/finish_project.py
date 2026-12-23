#!/usr/bin/env python3
"""Prepare documentation, run distinct benchmark research, and build publication."""
import csv, hashlib, json, math, re, shutil, subprocess, sys
from pathlib import Path
from datetime import datetime
from run_distinct_designs import choose, clock, identity, ROOT
P=Path.cwd()
FLOW=P.parent/"flow"
ALU=P/"project_results/bayesian_optimization/bo_20261223T054432214795Z"
FINAL=P/"final_results/bo_20261223T054432214795Z"
WORK=P/"project_results/gnn_bo_distinct_v2"
PUB=P/"publication_distinct"
sys.path.insert(0,str(P/"experiments/gnn_bo_extension"))
import gnn_bo

def md_table(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join(["---"]*len(headers))+" |"]+["| "+" | ".join(map(str,r))+" |" for r in rows])
def f(x):return "N/A" if x is None or x=="" else f"{float(x):.5g}"
def load(p):return json.loads(p.read_text())
def verified_alu():
    rows,sel=gnn_bo.complete(ALU)
    return sel
def status():
    path=WORK/"report/summary.json"
    if not path.is_file():return None
    runs=load(WORK/"runs.json")
    for key in ["train","validation","test_bo","test_gnn_bo"]:
        gnn_bo.complete(Path(runs[key]))
    return load(path)

def write_readme():
    sel=verified_alu(); summary=status()
    b=sel["baseline"]["metrics"]; m=sel["routing"]["metrics"]
    names=["Baseline ORFS","Timing BO","Timing + routing BO"]
    headers=["Method","Worst setup slack (ns)","WNS (ns)","TNS (ns)","Area (µm²)","Routed WL (µm)","GRT WL (µm)","DRC"]
    keys=["worst_setup_slack_ns","wns_ns","tns_ns","stdcell_area_um2","routed_wl_um","grt_wl_um","drc"]
    tab=md_table(headers,[[n]+[f(sel[k]["metrics"][q]) for q in keys] for n,k in zip(names,["baseline","timing","routing"])])
    result_text="The design-disjoint GNN/BO experiment is pending. No held-out performance is claimed."
    if summary:
        result_text=f"Measured graph-level GNN/BO extension on held-out design `{summary['heldout_design']}`. See [prediction metrics](publication_distinct/Table_II_QoR.csv) and [held-out comparison](publication_distinct/Table_III.csv) after publication preparation."
    readme=f"""# PTD-GNN-OpenROAD

**Adaptive timing and routing optimization for ASIC physical design**

Research prototype built on OpenROAD Flow Scripts (ORFS), OpenSTA and SKY130HD. It studies learned circuit representations and measurement-driven Bayesian search for timing closure and routing quality.

## Research status

| Component | Evidence |
|---|---|
| ALU32 two-stage BO | 11 verified measured trials |
| Cell sizing and buffering GNN | Separate physical-feature pilot |
| Graph-level QoR GNN + BO | {'Measured extension available' if summary else 'Pending corrected benchmark experiment'} |
| Original multi-head GNN | Architecture implemented; complete labelled training and evaluation pending |

The measured BO results are separate from the original cell-level/spatial GNN design. Positive worst setup slack is reported separately from WNS. The current results do not establish foundry signoff.

## Architecture

```mermaid
flowchart TD
    A["RTL + SDC + SKY130HD"] --> B["ORFS baseline placement"]
    B --> C["OpenDB cell/net graph"]
    B --> D["ORFS measured baseline"]
    C --> E["Graph-level QoR GNN"]
    D --> E
    E --> F["GNN-ranked warm-start candidates"]
    D --> G["Timing BO"]
    F --> G
    G --> H["Routing BO under timing constraints"]
    H --> I["OpenROAD detailed routing + STA"]
    I --> J["Actual timing, wirelength, area and DRC"]
    J --> G
    J --> K["Verified reports, tables and figures"]
```

The original `ptd_gnn/` architecture contains edge-featured attention, sizing and buffering heads, spatial PA/RC predictors, and timing prediction. That research path remains separate until valid labels and full evaluation are available. The graph-level extension warms up the existing Gaussian-process BO with learned QoR rankings and retains measured feasibility checks.

## Verified ALU32 results

{tab}

- Worst setup slack gain: **{m[keys[0]]-b[keys[0]]:+.5f} ns**
- Routed wirelength reduction: **{100*(1-m[keys[4]]/b[keys[4]]):.2f}%**
- Global routing wirelength reduction: **{100*(1-m[keys[5]]/b[keys[5]]):.2f}%**
- Standard-cell area increase: **{100*(m[keys[3]]/b[keys[3]]-1):.2f}%**

![Timing comparison](final_results/bo_20261223T054432214795Z/graphs/worst_setup_slack_ns.png)
![Routing comparison](final_results/bo_20261223T054432214795Z/graphs/routed_wl_um.png)

Detailed results: [ALU32 measurements](final_results/bo_20261223T054432214795Z/README.md).

{result_text}

## Repository structure

| Directory | Purpose |
|---|---|
| [ptd_gnn/](ptd_gnn/) | Original GNN, timing, placement and routing modules |
| [openroad_flow/](openroad_flow/) | OpenROAD integration and Tcl hooks |
| [experiments/](experiments/) | BO, graph extraction, training and report scripts |
| [tests/](tests/) | Verification and regression tests |
| [project_results/](project_results/) | Raw measurement evidence and pilot data |
| [final_results/](final_results/) | Verified ALU32 tables and figures |
| [paper/](paper/) | Preserved original manuscript |
| `publication_distinct/` | Corrected extension publication, after generation |

## Reproduction

The project uses a local ORFS installation, Python with PyTorch, NumPy, SciPy and Matplotlib, and a Tcl-enabled OpenROAD executable. See `requirements.txt`.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD"
python tests/test_timing_routing_bo.py
```

For the design-disjoint extension, see `experiments/gnn_bo_extension/README.md` and run `experiments/finish_project.py run` from the repository root with the ORFS environment loaded. It reuses the verified ALU32 run, then trains and tests on distinct designs. Do not delete completed trial evidence while resuming.

## Research manuscript

The original design manuscript is preserved in [paper/main.tex](paper/main.tex). The corrected workflow generates root `main.tex` and `main.txt`, and publication figures and tables under `publication_distinct/`.

## Base research

- Cao et al., *A GNN-Based Placement Optimization Guidance Framework by Physical and Timing Prediction*, Electronics (2025).
- Kim et al., *Methodology of Resolving Design Rule Checking Violations Coupled with Fully Compatible Prediction Model*, ISPD (2024).

The present ORFS experiments are inspired by both works. Their published data were obtained under different settings and should not be presented as a controlled comparison.

## Limitations

Original sizing/buffering/path-group/PA/RC/timing-arc metrics require valid task supervision. The ALU32 pilot and BO results do not establish full-model performance. The graph-level extension is an independent approach with limited benchmark and seed coverage. Missing metrics are kept unavailable.
"""
    path=P/"README.md"
    backup=P/"docs"/"README_original_ptd.md"
    backup.parent.mkdir(exist_ok=True)
    if path.exists() and not backup.exists():shutil.copy2(path,backup)
    path.write_text(readme)
    print("Professional README written; original backed up:",backup)

def run():
    gnn_bo.bo.source_clock=clock
    if (WORK/"plan.json").exists():
        split=load(WORK/"plan.json")["split"]
        designs=[split["train"][1],split["validation"],split["test"]]
        entries=[identity(ROOT/d/"config.mk") for d in ["alu32"]+designs]
        assert len({e[0].lower() for e in entries})==4 and len({e[1] for e in entries})==4
        for d in designs:clock(ROOT/d/"config.mk")
    else:designs=choose()
    print("Verified distinct circuit top modules:",[identity(ROOT/d/"config.mk")[0] for d in ["alu32"]+designs],flush=True)
    executable=P.parent/"tools/install/OpenROAD/bin/openroad"
    sys.argv=[sys.argv[0],"--flow",str(FLOW),"--openroad",str(executable),"--work",str(WORK),"--alu-run",str(ALU),"--designs",*designs,"--cores","4","--epochs","100","--seed","42"]
    gnn_bo.main()

def tex_escape(s):
    tr={"#":r"\#","$":r"\$","%":r"\%","&":r"\&","_":r"\_","{":r"\{","}":r"\}","\\":r"\textbackslash{}"}
    return "".join(tr.get(c,c) for c in str(s))

def paper():
    sel=verified_alu()
    summary=status()
    if summary is None:raise SystemExit("Corrected independent experiments are not complete. Run the run command first.")
    source=WORK/"report"
    PUB.mkdir(exist_ok=True)
    for name in ["Table_II_QoR.csv","Table_III.csv","summary.json","split.json","measured_results.pdf"]:
        shutil.copy2(source/name,PUB/name)
    shutil.copytree(source/"figures",PUB/"figures",dirs_exist_ok=True)
    for name in ["heldout_bo","heldout_gnn_bo"]:
        shutil.copytree(source/name,PUB/name,dirs_exist_ok=True)
    shutil.copytree(FINAL/"graphs",PUB/"alu32_figures",dirs_exist_ok=True)
    for name in ["Table_II_BO.csv","Table_III.csv","Table_II_GNN_Pilot.md","GNN_Pilot_Results.json","improvements.json","validation.json"]:
        if (FINAL/name).exists():shutil.copy2(FINAL/name,PUB/("ALU32_"+name))
    for name in ["gnn_history.json","mlp_history.json","plan.json"]:
        shutil.copy2(WORK/name,PUB/name)
    # Save per-design training data provenance/labels; no circuit database or raw graph published automatically.
    for path in (WORK/"dataset").rglob("*.json"):
        target=PUB/"dataset_metadata"/path.relative_to(WORK/"dataset")
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    runs={"alu32_verified":str(ALU),**load(WORK/"runs.json")}
    for key,run in runs.items():
        run=Path(run)
        dst=PUB/"experimental_evidence"/key
        dst.mkdir(parents=True,exist_ok=True)
        for name in ["history.json","run_metadata.json","selection.json","improvements.json","trials.csv"]:
            if (run/name).is_file():shutil.copy2(run/name,dst/name)
        for row in load(run/"history.json"):
            folder=run/f'{row["trial"]:02d}_{row["phase"]}'
            out=dst/folder.name;out.mkdir(exist_ok=True)
            for name in ["result.json","command.json"]:
                if (folder/name).is_file():shutil.copy2(folder/name,out/name)
            # Only the recorded metric/log evidence, not generated layout databases.
            for name in row.get("sha256",{}):
                sourcefile=folder/"orfs_logs"/name
                if sourcefile.is_file():
                    target=out/"orfs_logs"/name
                    target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(sourcefile,target)
    t2=list(csv.DictReader((PUB/"Table_II_QoR.csv").open()))
    t3=list(csv.DictReader((PUB/"Table_III.csv").open()))
    t2keys=["worst_setup_slack_ns","routed_wl_um","grt_wl_um","stdcell_area_um2"]
    pkeys=["worst_setup_slack_ns","wns_ns","tns_ns","routed_wl_um","grt_wl_um","stdcell_area_um2","drc"]
    base=sel["baseline"]["metrics"]; final=sel["routing"]["metrics"]
    alu_rows=[[label,*[f(sel[k]["metrics"][q]) for q in pkeys]] for k,label in [("baseline","ALU32 ORFS"),("timing","ALU32 timing BO"),("routing","ALU32 timing + routing BO")]]
    pred_rows=[[r["Model"],r["Split"],r["Samples"],*[f(r[k]) for k in t2keys]] for r in t2]
    test=summary["heldout_design"]
    phys_rows=alu_rows+[[test+" "+r["Method"],*[f(r[k]) for k in pkeys]] for r in t3]
    split=summary["splits"]
    splitrows=[["Training",", ".join(split["train"])],["Validation",split["validation"]],["Test",split["test"]]]
    title="An Adaptive Framework for Improving Timing and Routing in ASIC Physical Design"
    abs_text=(f"We study measurement-driven timing and routing optimization using OpenROAD Flow Scripts and SKY130HD. "
        f"On ALU32, two-stage Bayesian optimization improved worst setup slack by {final[pkeys[0]]-base[pkeys[0]]:.5f} ns, reduced routed wirelength by {100*(1-final['routed_wl_um']/base['routed_wl_um']):.2f} percent, and increased standard-cell area by {100*(final['stdcell_area_um2']/base['stdcell_area_um2']-1):.2f} percent. "
        f"A graph-level quality-of-results (QoR) surrogate uses baseline circuit connectivity and candidate controls to guide initial BO candidates. On held-out {test}, graph-guided BO changed worst setup slack by {summary['baseline_to_gnn_bo_slack_gain_ns']:+.5f} ns and reduced routed wirelength by {summary['baseline_to_gnn_bo_routed_wl_reduction_percent']:+.2f} percent relative to the shared baseline. "
        "The original cell-level and spatial GNN remains a separate research path.")
    sections=[
        ("Introduction","Physical design requires trade-offs among timing, routability and area. This work investigates an open-source, two-stage optimization framework guided by real tool measurements and graph-level predictions."),
        ("Related Work","Cao et al. investigate GNN-guided sizing, buffering and timing prediction. Kim et al. investigate DRC prediction and placement/routing mitigation. These studies motivate the current approach, but use different experimental settings. Their reported scores are not directly comparable to these ORFS results."),
        ("Proposed Methodology","The baseline global-placement database is represented as a bipartite graph of cells and nets. A two-layer message-passing network pools circuit features and combines them with baseline QoR and candidate controls. It predicts baseline-normalized changes in setup slack, detailed and global wirelength, and area. The non-graph MLP is a comparator. A separate validation design determines the checkpoint. Graph-ranked candidates initialize each eligible search stage, and the existing Gaussian-process expected-improvement optimizer then selects further candidates. Measured timing, area and violation constraints determine final selection. If baseline timing remains the incumbent, routing uses ordinary BO when placement parameters are implicit."),
        ("Experimental Setup","All designs use SKY130HD. The original ALU32 run is reused. Each benchmark search has one baseline, six timing and four routing trial attempts. The held-out BO and GNN-BO methods share the baseline; completed measurements are verified against saved evidence hashes. Failed trials are not treated as numerical observations."),
        ("Results and Discussion","Table II reports graph-level QoR mean absolute errors (MAE). Table III reports measured physical-design metrics for ALU32 and the held-out circuit. The selected values are search outcomes; timing and routing improvement is not guaranteed for every design. Positive worst setup slack differs from WNS. A missing metric is unavailable."),
        ("Limitations","The graph-level regression task differs from the original sizing, buffer insertion, path-group, PA/RC hotspot and timing-arc tasks. Original task F1 and timing-arc MAE are unavailable unless independently supervised and evaluated. The separate sizing/buffering pilot is preliminary. A single independent test design and a single seed do not establish generalization or foundry signoff."),
        ("Conclusion","This experiment evaluates two-stage measurement-driven BO and a graph-conditioned warm-start extension. The measured results quantify timing and wirelength trade-offs within the tested benchmark settings. Future work should expand benchmark and seed coverage and validate the original multi-task GNN.")
    ]
    tables=[
        ("Design-disjoint benchmark assignment",["Split","Designs"],splitrows),
        ("Graph-level QoR prediction MAE (WS in ns; wirelength in micrometres; area in square micrometres)",["Model","Split","Samples","WS","Route WL","GRT WL","Area"],pred_rows),
        ("Measured physical design results (WS, WNS, TNS in ns; wirelength in micrometres; area in square micrometres)",["Method","WS","WNS","TNS","Route WL","GRT WL","Area","DRC"],phys_rows)
    ]
    tex=[r"\documentclass[conference]{IEEEtran}",r"\usepackage{graphicx}",r"\usepackage{booktabs}",r"\usepackage{cite}",r"\begin{document}",r"\title{"+tex_escape(title)+"}",r"\author{\IEEEauthorblockN{Author names to be completed}\IEEEauthorblockA{Affiliation to be completed}}",r"\maketitle",r"\begin{abstract}",tex_escape(abs_text),r"\end{abstract}",r"\begin{IEEEkeywords}OpenROAD, GNN, Bayesian optimization, timing, routing\end{IEEEkeywords}"]
    plain=[title,"","ABSTRACT",abs_text]
    def table(idx):
        caption,heads,rows=tables[idx]
        tex.extend([r"\begin{table*}[t]",r"\centering",r"\caption{"+tex_escape(caption)+"}",r"\resizebox{\textwidth}{!}{%",r"\begin{tabular}{"+ "l"+"r"*(len(heads)-1)+"}",r"\toprule"," & ".join(map(tex_escape,heads))+r" \\",r"\midrule"])
        for row in rows:tex.append(" & ".join(map(tex_escape,row))+r" \\")
        tex.extend([r"\bottomrule",r"\end{tabular}}",r"\end{table*}"])
        plain.extend(["",f"TABLE {idx+1}: "+caption,md_table(heads,rows)])
    for heading,body in sections:
        tex.extend([r"\section{"+heading+"}",tex_escape(body)])
        plain.extend(["",heading.upper(),body])
        if heading=="Related Work":tex.append(r"See \cite{cao,kim}.")
        if heading=="Experimental Setup":table(0)
        if heading=="Results and Discussion":
            table(1);table(2)
            for name,caption in [("worst_setup_slack_ns.pdf","Held-out setup slack"),("routed_wl_um.pdf","Held-out detailed routed wirelength"),("validation_loss.pdf","Validation loss for graph and non-graph models")]:
                if (PUB/"figures"/name).exists():
                    tex.extend([r"\begin{figure}[t]",r"\centering",r"\includegraphics[width=\columnwidth]{publication_distinct/figures/"+name+"}",r"\caption{"+caption+"}",r"\end{figure}"])
    tex.extend([r"\begin{thebibliography}{9}",r"\bibitem{cao} P. Cao, Z. Li, and W. Ding, A GNN-Based Placement Optimization Guidance Framework by Physical and Timing Prediction, Electronics, 2025.",r"\bibitem{kim} S. Kim et al., Methodology of Resolving Design Rule Checking Violations Coupled with Fully Compatible Prediction Model, ISPD, 2024.",r"\end{thebibliography}",r"\end{document}"])
    plain.extend(["","REFERENCES","Cao et al., Electronics, 2025.","Kim et al., ISPD, 2024."])
    backup=P/"docs"/("manuscript_backup_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    backup.mkdir(exist_ok=True)
    for name,data in [("main.tex","\n".join(tex)+"\n"),("main.txt","\n".join(plain)+"\n")]:
        path=P/name
        if path.exists():shutil.copy2(path,backup/name)
        path.write_text(data)
    build=PUB/"build"
    build.mkdir(exist_ok=True)
    if shutil.which("pdflatex") and shutil.which("kpsewhich") and subprocess.run(["kpsewhich","IEEEtran.cls"],capture_output=True).returncode==0:
        with (build/"compile.log").open("w") as log:
            ok=True
            for _ in range(2):
                if subprocess.run(["pdflatex","-interaction=nonstopmode","-halt-on-error","-output-directory="+str(build),"main.tex"],stdout=log,stderr=subprocess.STDOUT).returncode:
                    ok=False;break
            if ok:shutil.copy2(build/"main.pdf",PUB/"manuscript.pdf")
            else:print("LaTeX compilation failed; inspect",build/"compile.log")
    else:print("IEEEtran unavailable; main.tex is ready for Overleaf, measured_results.pdf is present.")
    write_readme()
    print("Publication prepared:",PUB)
    print("Review authors, references, tables, graphs and licenses before publishing.")

if __name__=="__main__":
    if len(sys.argv)!=2 or sys.argv[1] not in {"prepare","run","paper"}:raise SystemExit("Usage: finish_project.py prepare|run|paper")
    {"prepare":write_readme,"run":run,"paper":paper}[sys.argv[1]]()
