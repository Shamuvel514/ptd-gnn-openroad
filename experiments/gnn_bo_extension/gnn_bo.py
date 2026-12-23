#!/usr/bin/env python3
"""Graph-level QoR surrogate and GNN-warm-started two-stage BO."""
import argparse, csv, hashlib, itertools, json, math, os, random, re
import shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
REPO = Path.cwd()
sys.path.insert(0, str(REPO / "experiments"))
import run_timing_routing_bo as bo

KEYS = ["worst_setup_slack_ns", "routed_wl_um", "grt_wl_um", "stdcell_area_um2"]
ROUTE = "GLOBAL_ROUTE_CUGR_ADJUSTMENT_SCALE"

def load(p): return json.loads(Path(p).read_text())
def save(p, obj):
    p = Path(p)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)
def hashfile(p):
    with open(p, "rb") as f: return hashlib.file_digest(f, "sha256").hexdigest()

def evidence(run, row):
    folder = run / f"{row['trial']:02d}_{row['phase']}"
    logs = folder / "orfs_logs"
    hashes = row.get("sha256", {})
    if row["status"] != "ok" or not {"6_report.json","5_1_grt.json","5_2_route.json"} <= hashes.keys():
        raise ValueError("Missing successful evidence")
    for name, value in hashes.items():
        if hashfile(logs / name) != value: raise ValueError(f"Hash mismatch: {name}")
    if bo.read_metrics(logs) != row["metrics"]: raise ValueError("Metric mismatch")
    return folder

def complete(run):
    rows = load(run/"history.json")
    assert len(rows)==11 and [r["phase"] for r in rows]==["baseline"]+["timing"]*6+["routing"]*4
    for row in rows:
        if row["status"]=="ok": evidence(run,row)
    assert rows[0]["status"]=="ok"
    assert load(run/"run_metadata.json")["routing_knob"]==ROUTE
    selected=load(run/"selection.json")
    for key in ("baseline","timing","routing"):
        r=selected[key]
        assert rows[r["trial"]]["metrics"]==r["metrics"] and rows[r["trial"]]["status"]=="ok"
    return rows, selected

def graph_from_tsv(path):
    cells=[]; nets=[]; edges=[]
    for line in path.read_text().splitlines():
        a=line.split("\t")
        if a[0]=="C": cells.append((int(a[1]),*[float(v) for v in a[2:]]))
        elif a[0]=="N": nets.append(int(a[1]))
        elif a[0]=="E": edges.append((int(a[1]),int(a[2])))
    n=len(cells)+len(nets)
    assert len(cells)>0 and len(edges)>0 and [c[0] for c in cells]+nets==list(range(n))
    v=np.array([c[1:] for c in cells],dtype=np.float32)
    x=np.zeros((n,7),dtype=np.float32)
    x[:len(cells),:2]=(v[:,:2]-v[:,:2].min(0))/np.maximum(np.ptp(v[:,:2],axis=0),1)
    x[:len(cells),2:4]=np.log1p(v[:,2:4])
    x[:len(cells),4]=np.log1p(v[:,2]*v[:,3])
    x[len(cells):,5]=1
    e=np.array(edges,dtype=np.int64)
    e=np.concatenate([e,e[:,::-1]],axis=0)
    x[:,6]=np.log1p(np.bincount(e[:,0],minlength=n))
    if not np.isfinite(x).all(): raise ValueError("Non-finite graph feature")
    return torch.tensor(x),torch.tensor(e.T.copy()),len(cells)

def get_graph(run, nickname, output, flow, executable):
    rows,_=complete(run) if (run/"selection.json").exists() else (load(run/"history.json"),None)
    b=rows[0]
    evidence(run,b)
    odb=flow/"results"/"sky130hd"/nickname/b["variant"]/"3_3_place_gp.odb"
    if not odb.is_file(): raise FileNotFoundError(odb)
    output.mkdir(parents=True,exist_ok=True)
    p=output/"graph.tsv"
    env={**os.environ,"PTD_INPUT_ODB":str(odb),"PTD_GRAPH_TSV":str(p)}
    with (output/"extract.log").open("w") as log:
        subprocess.run([str(executable),"-exit",str(HERE/"extract_graph.tcl")],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    x,e,nc=graph_from_tsv(p)
    torch.save({"x":x,"edge_index":e,"cell_count":nc},output/"graph.pt")
    save(output/"provenance.json",{"baseline_variant":b["variant"],"odb_sha256":hashfile(odb),"cells":nc,"nodes":len(x),"edges":e.shape[1]})
    print("Graph",nickname,len(x),e.shape[1],flush=True)
    return x,e,nc

def context(base,clock,nc):
    return [base[KEYS[0]]/clock,math.log1p(base[KEYS[1]])/10,math.log1p(base[KEYS[2]])/10,math.log1p(base[KEYS[3]])/10,math.log1p(nc)/10]

def knobs(params,common,clock):
    a={**common,**params}
    return [float(a["CORE_UTILIZATION"])/100,float(a["PLACE_DENSITY"]),float(a["SETUP_SLACK_MARGIN"])/clock,float(a[ROUTE])]

def target(m,b,clock):
    return [(m[KEYS[0]]-b[KEYS[0]])/clock]+[m[k]/b[k]-1 for k in KEYS[1:]]

def make_data(run, nickname, output, flow, executable):
    rows,selected=complete(run)
    meta=load(run/"run_metadata.json")
    if meta["routing_knob"]!=ROUTE: raise ValueError("CUGR control required for comparable dataset")
    g=get_graph(run,nickname,output,flow,executable)
    base=rows[0]["metrics"]; clock=meta["clock_ns_for_normalization"]; c=context(base,clock,g[2])
    samples=[]
    for r in rows[1:]:
        if r["status"]!="ok": continue
        samples.append({"trial":r["trial"],"phase":r["phase"],"input":c+knobs(r["parameters"],r["make_arguments"],clock),"target":target(r["metrics"],base,clock)})
    if len(samples)<4: raise ValueError(f"Too few successful samples for {nickname}")
    save(output/"samples.json",samples)
    return {"name":nickname,"graph":g,"x":torch.tensor([s["input"] for s in samples]),"y":torch.tensor([s["target"] for s in samples]),"base":base,"clock":clock,"samples":samples}

class Model(nn.Module):
    def __init__(self, graph=True):
        super().__init__()
        self.graph=graph
        self.layers=nn.ModuleList([nn.Linear(14,32),nn.Linear(64,32)])
        self.head=nn.Sequential(nn.Linear(73 if graph else 9,64),nn.ReLU(),nn.Linear(64,4))
    def forward(self,g,params):
        if not self.graph: return self.head(params)
        h,e,_=g
        src,dst=e
        deg=torch.bincount(dst,minlength=h.shape[0]).float().clamp_min(1).unsqueeze(1)
        for layer in self.layers:
            agg=torch.zeros_like(h).index_add_(0,dst,h[src])/deg
            h=torch.relu(layer(torch.cat([h,agg],dim=1)))
        pooled=torch.cat([h.mean(0),h.amax(0)]).expand(len(params),-1)
        return self.head(torch.cat([pooled,params],dim=1))

def fit(train,val,out,graph,epochs):
    torch.manual_seed(42)
    model=Model(graph)
    # Scaling derived exclusively from training targets.
    y=torch.cat([d["y"] for d in train])
    mean=y.mean(0); std=y.std(0,unbiased=False).clamp_min(.005)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    trace=[]; best=float("inf"); stale=0
    ckpt=out/("gnn.pt" if graph else "mlp.pt")
    for epoch in range(1,epochs+1):
        model.train(); opt.zero_grad()
        loss=torch.stack([((model(d["graph"],d["x"])-(d["y"]-mean)/std)**2).mean() for d in train]).mean()
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),2); opt.step()
        model.eval()
        with torch.no_grad():
            v=float(((model(val["graph"],val["x"])-(val["y"]-mean)/std)**2).mean())
        trace.append({"epoch":epoch,"train_mse":float(loss.detach()),"val_mse":v})
        if not math.isfinite(v): raise ValueError("Non-finite validation")
        if v<best:
            best=v; stale=0
            torch.save({"state":model.state_dict(),"mean":mean,"std":std,"epoch":epoch,"graph":graph},ckpt)
        else: stale+=1
        if epoch%10==0: print("train",graph,epoch,v,flush=True)
        if stale>=20: break
    save(out/("gnn_history.json" if graph else "mlp_history.json"),trace)
    return restore(ckpt)

def restore(path):
    c=torch.load(path,map_location="cpu",weights_only=True)
    model=Model(c["graph"]); model.load_state_dict(c["state"]); model.eval()
    return model,c["mean"],c["std"]

@torch.no_grad()
def predict(model,g,x):
    net,mean,std=model
    return net(g,torch.as_tensor(x,dtype=torch.float32))*std+mean

def evaluate(model,d):
    pred=predict(model,d["graph"],d["x"])
    delta=(pred-d["y"])*torch.tensor([d["clock"]]+[d["base"][k] for k in KEYS[1:]])
    return {"samples":len(delta),"mae":dict(zip(KEYS,delta.abs().mean(0).tolist()))}

def run_flow(args, work, design, key, model=None, baseline_source=None):
    cfg=args.flow/"designs"/"sky130hd"/design/"config.mk"
    statepath=work/"runs.json"
    state=load(statepath) if statepath.exists() else {}
    previous=Path(state[key]) if key in state else None
    modelhash=None
    if model:
        h=hashlib.sha256()
        for value in list(model[0].state_dict().values())+[model[1],model[2]]: h.update(value.detach().cpu().numpy().tobytes())
        modelhash=h.hexdigest()
    if previous and (previous/"selection.json").is_file():
        complete(previous)
        meta=load(previous/"run_metadata.json")
        assert meta.get("model_sha256")==modelhash
        assert meta["config_sha256"]==hashfile(cfg)
        assert meta["constraint_sdc_sha256"]==hashfile(cfg.parent/"constraint.sdc")
        print("Completed run reused:",key, previous,flush=True)
        return previous
    orig=bo.Flow; origsearch=bo.search; origselect=bo.select_next
    holder={}
    class ManagedFlow(orig):
        def __init__(self,a,out,common):
            common["DESIGN_NICKNAME"]=design
            super().__init__(a,out,common)
            md=load(out/"run_metadata.json"); md["common_variables"]=common
            md["search_strategy"]="GNN warm start" if model else "standard BO"
            md["model_sha256"]=modelhash
            save(out/"run_metadata.json",md)
            if previous and load(previous/"run_metadata.json")!=md:
                raise RuntimeError("Run configuration changed; use a different --work path.")
            state[key]=str(out)
            save(statepath,state); holder["out"]=out
        def run(self,phase,params):
            i=len(self.rows)
            source=previous or (baseline_source if i==0 else None)
            if source:
                try:
                    r=load(source/f"{i:02d}_{phase}"/"result.json")
                    assert r["trial"]==i and r["phase"]==phase and r["parameters"]==params
                    assert r["make_arguments"]=={**self.common,**params}
                    folder=evidence(source,r)
                except (OSError,ValueError,KeyError,AssertionError):
                    r=None
                if r:
                    dst=self.out/folder.name
                    shutil.copytree(folder,dst); r["resumed_from"]=str(folder)
                    self.rows.append(r); save(dst/"result.json",r); save(self.out/"history.json",self.rows)
                    print("Restored",key,i,flush=True)
                    return r
            return super().run(phase,params)
    def guided_search(flow,phase,space,base_params,start_record,budget,rng,cost,accept,choose_cost):
        if model is None or (phase=="routing" and not {"CORE_UTILIZATION","PLACE_DENSITY","SETUP_SLACK_MARGIN"} <= base_params.keys()):
            return origsearch(flow,phase,space,base_params,start_record,budget,rng,cost,accept,choose_cost)
        names=list(space)
        configs=[dict(zip(names,vals)) for vals in itertools.product(*(space[k] for k in names))]
        configs=[c for c in configs if c.get("PLACE_DENSITY",1)>c.get("CORE_UTILIZATION",0)/100+.04]
        if "graph" not in holder:
            holder["graph"]=get_graph(flow.out,design,work/"guided_baseline_graph",args.flow,args.openroad)
        g=holder["graph"]
        b=flow.rows[0]["metrics"]; clock=load(flow.out/"run_metadata.json")["clock_ns_for_normalization"]
        features=[context(b,clock,g[2])+knobs({**base_params,**c},flow.common,clock) for c in configs]
        pred=predict(model,g,features).numpy()
        if phase=="timing": score=-pred[:,0]+.02*(1+pred[:,3])
        else: score=(1+pred[:,1])+.2*(1+pred[:,2])+.1*(1+pred[:,3])
        count=0
        def choose(gp,candidates,seen,rng):
            nonlocal count
            remaining=[i for i in range(len(configs)) if i not in seen]
            if not remaining: return None
            if count<2:
                count+=1
                idx=min(remaining,key=lambda i:(float(score[i]),i))
                print("GNN warm start",phase,configs[idx],flush=True)
                return idx
            return origselect(gp,candidates,seen,rng)
        bo.select_next=choose
        try: return origsearch(flow,phase,space,base_params,start_record,budget,rng,cost,accept,choose_cost)
        finally: bo.select_next=origselect
    bo.Flow=ManagedFlow; bo.search=guided_search
    oldargs=sys.argv
    sys.argv=["run_timing_routing_bo.py","--repo",str(REPO),"--flow",str(args.flow),"--config",str(cfg),"--openroad",str(args.openroad),"--nickname",design,"--platform","sky130hd","--route-control",ROUTE,"--timing-trials","6","--routing-trials","4","--cores",str(args.cores),"--seed",str(args.seed)]
    try: bo.main()
    finally: bo.Flow=orig; bo.search=origsearch; bo.select_next=origselect; sys.argv=oldargs
    result=holder["out"]; complete(result); return result

def report(work, test, vanilla, guided, metrics, splits):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output=work/"report"; output.mkdir(exist_ok=True)
    plots=output/"figures"; plots.mkdir(exist_ok=True)
    _,a=complete(vanilla); _,b=complete(guided)
    rows=[("ORFS baseline",a["baseline"]["metrics"]),("BO timing",a["timing"]["metrics"]),("BO timing+routing",a["routing"]["metrics"]),("GNN-BO timing",b["timing"]["metrics"]),("GNN-BO timing+routing",b["routing"]["metrics"])]
    if a["baseline"]["metrics"]!=b["baseline"]["metrics"]: raise ValueError("Shared baseline mismatch")
    allkeys=list(rows[0][1])
    with (output/"Table_III.csv").open("w",newline="") as f:
        w=csv.writer(f); w.writerow(["Method"]+allkeys)
        for name,m in rows: w.writerow([name]+[m[k] for k in allkeys])
    with (output/"Table_II_QoR.csv").open("w",newline="") as f:
        w=csv.writer(f); w.writerow(["Model","Split","Samples"]+KEYS)
        for model,sets in metrics.items():
            for split,m in sets.items(): w.writerow([model,split,m["samples"]]+[m["mae"][k] for k in KEYS])
    for key,label in zip(KEYS,["Worst setup slack (ns)","Routed wirelength (µm)","Global routing wirelength (µm)","Standard-cell area (µm²)"]):
        fig,ax=plt.subplots(figsize=(8,4)); bars=ax.bar([r[0] for r in rows],[r[1][key] for r in rows],color=["#777777","#60a5fa","#2563eb","#86efac","#15803d"])
        ax.set_ylabel(label); ax.tick_params(axis="x",rotation=18); ax.bar_label(bars,fmt="%.4g",padding=3); ax.margins(y=.2); fig.tight_layout()
        fig.savefig(plots/(key+".pdf")); fig.savefig(plots/(key+".png"),dpi=200); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4))
    for name in ["gnn","mlp"]:
        h=load(work/(name+"_history.json"))
        ax.plot([r["epoch"] for r in h],[r["val_mse"] for r in h],label=name.upper())
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation normalized MSE"); ax.legend(); fig.tight_layout(); fig.savefig(plots/"validation_loss.pdf"); fig.savefig(plots/"validation_loss.png",dpi=200); plt.close(fig)
    for key,label in [(KEYS[0],"Worst setup slack (ns)"),(KEYS[1],"Routed wirelength (µm)")]:
        fig,ax=plt.subplots(figsize=(7,4))
        for name,run in [("BO",vanilla),("GNN-BO",guided)]:
            h=load(run/"history.json"); ok=[r for r in h if r["status"]=="ok"]
            ax.plot([r["trial"] for r in ok],[r["metrics"][key] for r in ok],"o-",label=name)
        ax.axvline(6.5,ls="--",color="#999999"); ax.set_xlabel("Trial"); ax.set_ylabel(label); ax.legend(); fig.tight_layout(); fig.savefig(plots/("history_"+key+".pdf")); plt.close(fig)
    fmt=lambda x:"--" if x is None else f"{x:.4g}"
    bs=chr(92); endl=bs*2
    t2=[bs+"begin{tabular}{llrrrr}",bs+"hline","Model & Split & WS & Route WL & GRT WL & Area "+endl,bs+"hline"]
    for model,sets in metrics.items():
        for split,m in sets.items(): t2.append(" & ".join([model,split]+[fmt(m["mae"][k]) for k in KEYS])+" "+endl)
    t2.extend([bs+"hline",bs+"end{tabular}"])
    (output/"table2_qor.tex").write_text("\n".join(t2))
    keys=[KEYS[0],"tns_ns",KEYS[1],KEYS[2],KEYS[3],"drc"]
    t3=[bs+"begin{tabular}{lrrrrrr}",bs+"hline","Method & WS & TNS & Route WL & GRT WL & Area & DRC "+endl,bs+"hline"]
    for name,m in rows: t3.append(" & ".join([name]+[fmt(m[k]) for k in keys])+" "+endl)
    t3.extend([bs+"hline",bs+"end{tabular}"])
    (output/"table3_comparison.tex").write_text("\n".join(t3))
    base=rows[0][1]; final=rows[-1][1]
    delta=final[KEYS[0]]-base[KEYS[0]]; wl=100*(1-final[KEYS[1]]/base[KEYS[1]])
    summary={"splits":splits,"heldout_design":test,"prediction_metrics":metrics,"baseline_to_gnn_bo_slack_gain_ns":delta,"baseline_to_gnn_bo_routed_wl_reduction_percent":wl,"vanilla_trials":str(vanilla),"guided_trials":str(guided)}
    save(output/"summary.json",summary)
    doc=r"""\documentclass[10pt]{article}
\usepackage[margin=0.8in]{geometry}
\usepackage{graphicx}
\title{Graph-conditioned Bayesian Optimization for ASIC Timing and Routing}
\author{Author names and affiliation to be supplied}
\begin{document}
\maketitle
\begin{abstract}
We evaluate a graph-level quality-of-results (QoR) surrogate trained on measured OpenROAD flow outcomes. A two-layer message-passing network embeds the baseline placement connectivity graph, and a regression head conditions on baseline metrics and flow parameters. Its predictions select up to two initial search candidates per stage, followed by Gaussian-process expected improvement. Actual routed measurements enforce feasibility and determine final selection.
\end{abstract}
\section{Related work}
The design is motivated by GNN placement guidance and DRC prediction and resolution~\cite{cao,kim}. The present experiment predicts aggregate QoR and does not reproduce their cell-level and spatial prediction tasks.
\section{Experimental methodology}
The SKY130HD benchmark split is fixed before training. The surrogate uses baseline placement graphs and candidate parameter settings. Labels are measured post-route QoR differences relative to each design's baseline. Model selection uses a separate validation design. The held-out design uses its own measured baseline, which both optimizers share. If baseline timing remains selected, routing uses ordinary BO because the baseline placement parameters may be implicit. Each optimization has six timing and four routing trial attempts. Failed candidates are not treated as measurements.
\section{Prediction results}
\begin{table}[h]
\centering
\caption{Mean absolute errors in setup slack (ns), routing wirelength (micrometres), global wirelength (micrometres), and area (square micrometres).}
\input{table2_qor.tex}
\end{table}
\section{Physical-design results}
\begin{table}[h]
\centering
\caption{Held-out benchmark: measured physical-design outcomes. WS and TNS in ns; wirelengths in micrometres; area in square micrometres.}
\resizebox{\textwidth}{!}{\input{table3_comparison.tex}}
\end{table}
\begin{figure}[h]
\centering
\includegraphics[width=.48\linewidth]{figures/worst_setup_slack_ns.pdf}
\includegraphics[width=.48\linewidth]{figures/routed_wl_um.pdf}
\caption{Held-out timing and routing measurements.}
\end{figure}
\section{Limitations}
This is a compact design-disjoint feasibility experiment with a limited number of observed configurations. No claim is made that the cell-level GNN sizing, buffer, path-group, PA or RC heads have been fully evaluated. These results do not establish foundry signoff or generalize across all technologies.
\begin{thebibliography}{9}
\bibitem{cao} A GNN-Based Placement Optimization Guidance Framework by Physical and Timing Prediction, Electronics, 2025.
\bibitem{kim} Methodology of Resolving Design Rule Checking Violations Coupled with Fully Compatible Prediction Model, ISPD, 2024.
\end{thebibliography}
\end{document}
"""
    splittext=", ".join(f"{k}: {', '.join(v) if isinstance(v,list) else v}" for k,v in splits.items())
    doc=doc.replace(r"\section{Prediction results}",r"\paragraph{Design split} "+splittext.replace("_",r"\_")+ "\n"+r"\section{Prediction results}")
    (output/"main.tex").write_text(doc)
    if shutil.which("pdflatex"):
        with (output/"latex_build.log").open("w") as log:
            for _ in range(2):
                result=subprocess.run(["pdflatex","-interaction=nonstopmode","-halt-on-error","main.tex"],cwd=output,stdout=log,stderr=subprocess.STDOUT)
                if result.returncode: print("LaTeX compile failed; source retained.",flush=True); break
    # Portable results PDF independent of TeX installation.
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(output/"measured_results.pdf") as pdf:
        fig,ax=plt.subplots(figsize=(11.7,8.3))
        ax.axis("off")
        ax.set_title("Held-out benchmark: "+test,fontsize=17,pad=20)
        headers=["Method","WS (ns)","TNS (ns)","Route WL","GRT WL","Area","DRC"]
        cells=[[name]+[fmt(m[k]) for k in keys] for name,m in rows]
        tbl=ax.table(cellText=cells,colLabels=headers,cellLoc="center",loc="center",colWidths=[.29]+[.118]*6)
        tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1,2)
        ax.text(0,.14,"Wirelength in micrometres; area in square micrometres.\nMeasured graph-level GNN warm-start BO; original cell/spatial F1 metrics are outside this experiment.",transform=ax.transAxes,fontsize=10)
        pdf.savefig(fig,bbox_inches="tight"); plt.close(fig)
        fig,ax=plt.subplots(figsize=(11.7,8.3)); ax.axis("off"); ax.set_title("Table II: QoR prediction MAE",fontsize=17)
        cells=[]
        for name,sets in metrics.items():
            for split,m in sets.items(): cells.append([name,split]+[fmt(m["mae"][k]) for k in KEYS])
        tbl=ax.table(cellText=cells,colLabels=["Model","Split","WS (ns)","Route WL","GRT WL","Area"],cellLoc="center",loc="center")
        tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1,2)
        pdf.savefig(fig,bbox_inches="tight"); plt.close(fig)
        for image in sorted(plots.glob("*.png")):
            fig,ax=plt.subplots(figsize=(11.7,8.3)); ax.imshow(plt.imread(image)); ax.axis("off"); pdf.savefig(fig,bbox_inches="tight"); plt.close(fig)
    print(json.dumps(summary,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument("--flow",type=Path,required=True); p.add_argument("--openroad",type=Path,required=True)
    p.add_argument("--work",type=Path,default=REPO/"project_results"/"gnn_bo_extension")
    p.add_argument("--alu-run",type=Path,default=REPO/"project_results/bayesian_optimization/bo_20261223T054432214795Z")
    p.add_argument("--designs",nargs=3,metavar=("TRAIN","VAL","TEST"))
    p.add_argument("--seed",type=int,default=42); p.add_argument("--cores",type=int,default=4); p.add_argument("--epochs",type=int,default=100)
    a=p.parse_args(); a.flow=a.flow.resolve(); a.openroad=a.openroad.resolve(); work=a.work.resolve()
    torch.set_num_threads(min(a.cores,4)); torch.manual_seed(42); torch.use_deterministic_algorithms(True)
    assert a.openroad.is_file() and a.epochs>0 and a.cores>0
    complete(a.alu_run)
    if a.designs: designs=a.designs
    else:
        configs=a.flow/"designs/sky130hd"
        possible=[]
        for d in sorted(configs.iterdir(),key=lambda d:(d.name!="gcd",d.name not in ("aes","ibex"),d.name)):
            if d.name=="alu32" or not (d/"config.mk").is_file(): continue
            try: bo.source_clock(d/"config.mk",None)
            except (ValueError,OSError): continue
            possible.append(d.name)
        if len(possible)<3: raise SystemExit("Need 3 distinct additional configurations with literal clock constraints. Use --designs TRAIN VALIDATION TEST.")
        designs=possible[:3]
    if len(set(["alu32"]+designs))!=4: raise ValueError("Designs must be distinct")
    for d in designs:
        if not re.fullmatch(r"[A-Za-z0-9_-]+",d): raise ValueError("Invalid design name")
        bo.source_clock(a.flow/"designs"/"sky130hd"/d/"config.mk",None)
    splits={"train":["alu32",designs[0]],"validation":designs[1],"test":designs[2]}
    work.mkdir(parents=True,exist_ok=True)
    plan={"split":splits,"seed":a.seed,"cores":a.cores,"epochs":a.epochs,"alu_run":str(a.alu_run.resolve())}
    if (work/"plan.json").exists() and load(work/"plan.json")!=plan: raise ValueError("Existing plan differs; choose a new --work directory")
    save(work/"plan.json",plan)
    print("Design-disjoint split:",splits,flush=True)
    droot=work/"dataset"; droot.mkdir(exist_ok=True)
    train=[make_data(a.alu_run,"alu32",droot/"train"/"alu32",a.flow,a.openroad)]
    run=run_flow(a,work,designs[0],"train"); train.append(make_data(run,designs[0],droot/"train"/designs[0],a.flow,a.openroad))
    run=run_flow(a,work,designs[1],"validation"); val=make_data(run,designs[1],droot/"validation"/designs[1],a.flow,a.openroad)
    gnn=fit(train,val,work,True,a.epochs); mlp=fit(train,val,work,False,a.epochs)
    vanilla=run_flow(a,work,designs[2],"test_bo")
    test=make_data(vanilla,designs[2],droot/"test"/designs[2],a.flow,a.openroad)
    metrics={name:{"validation":evaluate(m,val),"test":evaluate(m,test)} for name,m in [("GNN",gnn),("MLP",mlp)]}
    guided=run_flow(a,work,designs[2],"test_gnn_bo",gnn,vanilla)
    report(work,designs[2],vanilla,guided,metrics,splits)
    prior=REPO/"final_results"/a.alu_run.name
    archived=work/"report"/"previous_alu32_results"
    archived.mkdir(exist_ok=True)
    for name in ["Table_II_BO.csv","Table_III.csv","Table_II_GNN_Pilot.md","GNN_Pilot_Results.json","improvements.json","validation.json"]:
        if (prior/name).is_file(): shutil.copy2(prior/name,archived/name)
    if (prior/"graphs").is_dir(): shutil.copytree(prior/"graphs",archived/"figures",dirs_exist_ok=True)
    for label,run in [("heldout_bo",vanilla),("heldout_gnn_bo",guided)]:
        dst=work/"report"/label
        dst.mkdir(exist_ok=True)
        for name in ["history.json","selection.json","run_metadata.json","trials.csv","improvements.json"]:
            if (run/name).is_file(): shutil.copy2(run/name,dst/name)
    save(work/"report"/"split.json",plan)
    print("FINISHED:",work/"report",flush=True)
if __name__=="__main__": main()
