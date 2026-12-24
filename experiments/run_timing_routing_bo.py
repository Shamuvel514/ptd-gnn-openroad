#!/usr/bin/env python3
"""Two-stage measured Bayesian optimization for the user's ORFS repository.

The existing PTD-GNN GaussianProcessBO (Matérn 5/2 + EI) selects finite candidates.
Each observation comes from a fresh ORFS make finish. This is BO-only, without
a trained GNN, and is not the original full GNN-guided Table III method.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import signal
import time
from datetime import datetime, timezone

import numpy as np
from ptd_gnn.drc_resolver import GaussianProcessBO

def number(data, key, count=False, positive=False):
    if key not in data or data[key] is None or isinstance(data[key], bool):
        raise ValueError(f"Missing/invalid metric {key}")
    v=float(data[key])
    if not math.isfinite(v) or (count and (v<0 or not v.is_integer())) or (positive and v<=0):
        raise ValueError(f"Invalid metric {key}={v}")
    return int(v) if count else v

def read_json(path):
    obj=json.loads(path.read_text())
    if not isinstance(obj,dict):
        raise ValueError(f"Invalid JSON object {path}")
    return obj

def read_metrics(directory):
    f=read_json(directory/"6_report.json")
    g=read_json(directory/"5_1_grt.json")
    d=read_json(directory/"5_2_route.json")
    def optional(source,key,count=False):
        return number(source,key,count=count) if source.get(key) is not None else None
    ws=number(f,"finish__timing__setup__ws")
    tns=number(f,"finish__timing__setup__tns")
    htns=number(f,"finish__timing__hold__tns")
    if tns>1e-8 or htns>1e-8: raise ValueError("Unexpected positive TNS")
    m={
        "worst_setup_slack_ns":ws,
        "wns_ns":min(0.0,ws),
        "tns_ns":tns,
        "setup_violation_count":number(f,"finish__timing__drv__setup_violation_count",count=True),
        "hold_tns_ns":htns,
        "hold_violation_count":number(f,"finish__timing__drv__hold_violation_count",count=True),
        "stdcell_area_um2":number(f,"finish__design__instance__area__stdcell",positive=True),
        "routed_wl_um":number(d,"detailedroute__route__wirelength",positive=True),
        "grt_wl_um":number(g,"globalroute__global_route__wirelength",positive=True),
        "drc":number(d,"detailedroute__route__drc_errors",count=True),
        "nvp":optional(f,"finish__timing__setup__violating_paths",True),
        "grt_overflow":optional(g,"globalroute__route__overflow",True),
        "cugr_total_congestion":None,
    }
    # Keep endpoint count, true NVP, overflow and CUGR congestion distinct.
    log=directory/"5_1_grt.log"
    if log.is_file():
        t=log.read_text(errors="replace")
        totals=re.findall(r"^\s*Total\s+\d+\s+\d+\s+[\d.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)\s*$",t,re.M)
        if m["grt_overflow"] is None and g.get("globalroute__global_route__overflow") is not None: m["grt_overflow"]=number(g,"globalroute__global_route__overflow",count=True)
        if m["grt_overflow"] is None and totals:m["grt_overflow"]=int(totals[-1])
        vals=re.findall(r"^\s*Total congestion:\s*([\d.]+)\s*$",t,re.M)
        if vals and "CUGR" in t:m["cugr_total_congestion"]=float(vals[-1])
    return m

def feasible(m,base,reference,area_limit,ws_tol):
    eps=1e-7
    return (m["drc"] <= min(base["drc"],reference["drc"])
            and m["setup_violation_count"] <= min(base["setup_violation_count"],reference["setup_violation_count"])
            and m["hold_violation_count"] <= min(base["hold_violation_count"],reference["hold_violation_count"])
            and m["tns_ns"]+eps >= max(base["tns_ns"],reference["tns_ns"])
            and m["hold_tns_ns"]+eps >= max(base["hold_tns_ns"],reference["hold_tns_ns"])
            and m["worst_setup_slack_ns"]+eps >= max(base["worst_setup_slack_ns"],reference["worst_setup_slack_ns"]-ws_tol)
            and m["stdcell_area_um2"] <= base["stdcell_area_um2"]*area_limit+eps)

def penalty(m,base,ref,area_limit,ws_tol,clock):
    # Continuous violation magnitude guides the GP while the final selector
    # separately enforces hard constraints.
    p=(max(0,m["drc"]-min(base["drc"],ref["drc"]))
       +max(0,m["setup_violation_count"]-min(base["setup_violation_count"],ref["setup_violation_count"]))
       +max(0,m["hold_violation_count"]-min(base["hold_violation_count"],ref["hold_violation_count"]))
       +max(0,max(base["tns_ns"],ref["tns_ns"])-m["tns_ns"])/clock
       +max(0,max(base["hold_tns_ns"],ref["hold_tns_ns"])-m["hold_tns_ns"])/clock
       +max(0,max(base["worst_setup_slack_ns"],ref["worst_setup_slack_ns"]-ws_tol)-m["worst_setup_slack_ns"])/clock
       +max(0,m["stdcell_area_um2"]/base["stdcell_area_um2"]-area_limit))
    return 100*(1+p) if not feasible(m,base,ref,area_limit,ws_tol) else 0.0

def timing_cost(m,b,clock,area_limit):
    return (-m["worst_setup_slack_ns"]/clock
            +2*max(0,-m["tns_ns"])/clock
            +0.02*m["stdcell_area_um2"]/b["stdcell_area_um2"]
            +penalty(m,b,b,area_limit,0,clock))

def route_cost(m,b,t,clock,area_limit,ws_tol):
    return (m["routed_wl_um"]/b["routed_wl_um"]
            +0.2*m["grt_wl_um"]/b["grt_wl_um"]
            +0.1*m["stdcell_area_um2"]/b["stdcell_area_um2"]
            +penalty(m,b,t,area_limit,ws_tol,clock))

def select_next(gp,candidates,seen,rng):
    remaining=[i for i in range(len(candidates)) if i not in seen]
    if not remaining: return None
    if len(gp.x_obs)<2:return rng.choice(remaining)
    return remaining[gp.suggest(candidates[remaining])]

def fmt(v):
    if v is None:return "--"
    if isinstance(v,int):return str(v)
    return f"{v:.4f}".rstrip("0").rstrip(".")

def save_json(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")

def file_hash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def script_mentions(flow,key):
    for p in (flow/"scripts").rglob("*.tcl"):
        if key in p.read_text(errors="replace"):return True
    return False

def source_clock(config,override):
    if override is not None: return override
    sdc=config.parent/"constraint.sdc"
    if not sdc.is_file():raise ValueError("Use --clock-ns for normalization only; SDC is never edited.")
    matches=re.findall(r"\bcreate_clock\b[^\n]*?-period\s+([0-9]+(?:\.[0-9]+)?)\b",sdc.read_text())
    if len(matches)!=1:raise ValueError("Cannot infer a single literal clock; pass --clock-ns manually.")
    return float(matches[0])

class Flow:
    def __init__(self,args,out,common):
        self.args=args;self.out=out;self.common=common
        self.rows=[]

    def run(self,phase,params):
        i=len(self.rows)
        variant=f"{self.out.name}_{i:02d}"
        folder=self.out/f"{i:02d}_{phase}"
        folder.mkdir()
        a=self.args
        dirs={kind:a.flow/kind/a.platform/a.nickname/variant for kind in ("logs","reports","results")}
        if any(p.exists() for p in dirs.values()):raise RuntimeError(f"Variant exists: {variant}")
        cfg={**self.common,**params}
        command=["make","-C",str(a.flow),f"DESIGN_CONFIG={a.config}",f"WORK_HOME={a.flow}",f"FLOW_VARIANT={variant}",*(f"{k}={v}" for k,v in cfg.items()),"finish"]
        result={"trial":i,"phase":phase,"variant":variant,"parameters":params,"make_arguments":cfg,"status":"failed","metrics":None}
        save_json(folder/"command.json",command)
        print(f"\n=== Trial {i} | {phase} | {params} ===",flush=True)
        start=time.monotonic()
        try:
            with (folder/"make_finish.log").open("w") as f:
                limit = int(os.environ.get("PTD_TRIAL_TIMEOUT", "7200"))
                with subprocess.Popen(
                    command,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True
                ) as proc:
                    try:
                        proc.wait(timeout=limit)
                    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait()
                        if isinstance(exc, KeyboardInterrupt):
                            raise
                        raise RuntimeError(
                            f"Trial exceeded {limit} seconds"
                        ) from exc
                    completed = proc
            result["returncode"]=completed.returncode
            if completed.returncode:raise RuntimeError(f"make finish exited {completed.returncode}")
            if not (dirs["results"]/"6_final.odb").is_file() or (dirs["results"]/"6_final.odb").stat().st_size==0:raise RuntimeError("Missing final ODB")
            logs=folder/"orfs_logs";logs.mkdir()
            for name in ("6_report.json","5_1_grt.json","5_2_route.json","5_1_grt.log","5_2_route.log","6_report.log"):
                p=dirs["logs"]/name
                if p.is_file():shutil.copy2(p,logs/name)
            result["metrics"]=read_metrics(logs)
            result["sha256"]={p.name:file_hash(p) for p in logs.iterdir()}
            # Optional evidence, useful for consistency checks. Signoff here
            # means completed ORFS reporting, not foundry signoff certification.
            if (dirs["results"]/"6_final.sdc").is_file():
                result["final_sdc_sha256"]=file_hash(dirs["results"]/"6_final.sdc")
            result["status"]="ok"
            print(json.dumps(result["metrics"]),flush=True)
        except (OSError,ValueError,RuntimeError) as ex:
            result["error"]=str(ex)
            print(f"Trial failed: {ex}; inspect {folder/'make_finish.log'}",flush=True)
        finally:
            result["runtime_s"]=round(time.monotonic()-start,2)
            self.rows.append(result)
            save_json(folder/"result.json",result)
            save_json(self.out/"history.json",self.rows)
        return result

def search(flow,phase,space,base_params,start_record,budget,rng,cost,accept,choose_cost):
    # The candidate space is normalized; use the repo's existing Matérn GP / EI.
    keys=list(space)
    raw=list(itertools.product(*(space[k] for k in keys)))
    configs=[dict(zip(keys,item)) for item in raw]
    configs=[c for c in configs if c.get("PLACE_DENSITY",1)>c.get("CORE_UTILIZATION",0)/100+0.04]
    if not configs:return start_record
    v=np.array([[float(c[k]) for k in keys] for c in configs],dtype=float)
    low=v.min(0);span=np.maximum(v.max(0)-low,1e-12);v=(v-low)/span
    gp=GaussianProcessBO(xi=0.01)
    seen=set()
    incumbent=start_record
    for i,c in enumerate(configs):
        if all(start_record.get("make_arguments",{}).get(k,start_record["parameters"].get(k,base_params.get(k)))==val for k,val in c.items()):
            gp.observe(v[i],cost(start_record["metrics"]));seen.add(i)
    for _ in range(budget):
        idx=select_next(gp,v,seen,rng)
        if idx is None:break
        seen.add(idx)
        params={**base_params,**configs[idx]}
        row=flow.run(phase,params)
        # An unsuccessful tool run is not a measured numeric observation.
        if row["status"]!="ok":
            row["feasible"]=False
        else:
            m=row["metrics"];row["objective"]=float(cost(m));row["feasible"]=bool(accept(m))
            gp.observe(v[idx],row["objective"])
            if row["feasible"] and choose_cost(m)<choose_cost(incumbent["metrics"]):
                incumbent=row
        save_json(flow.out/"history.json",flow.rows)
    return incumbent

def report(flow,baseline,timing,best,clock,route_variable,route_note):
    out=flow.out
    save_json(out/"selection.json",{"baseline":baseline,"timing":timing,"routing":best,
               "routing_variable":route_variable,"clock_ns_for_objective":clock,"scope":"BO-only, measured ORFS","routing_note":route_note})
    columns=["worst_setup_slack_ns","wns_ns","tns_ns","setup_violation_count","hold_violation_count","stdcell_area_um2","routed_wl_um","grt_wl_um","drc","grt_overflow","cugr_total_congestion","nvp"]
    headers=["Worst setup slack (ns)","WNS (ns)","TNS (ns)","Setup violations","Hold violations","Stdcell area (um²)","Routed WL (um)","GRT WL (um)","DRC","GRT overflow","CUGR congestion","NVP"]
    table=["# Measured BO-only ORFS comparison","","| Method | "+" | ".join(headers)+" |","| --- | "+" | ".join(["---:"]*len(columns))+" |"]
    pairs=[("Baseline (fresh ORFS)",baseline),("Stage 1 selected (timing BO)",timing),("Stage 2 selected (timing + routing BO)",best)]
    for label,row in pairs:table.append("| "+label+" | "+" | ".join(fmt(row["metrics"][k]) for k in columns)+" |")
    b=baseline["metrics"];m=best["metrics"]
    changes={"worst_setup_slack_gain_ns":m["worst_setup_slack_ns"]-b["worst_setup_slack_ns"],"routed_wirelength_reduction_pct":100*(b["routed_wl_um"]-m["routed_wl_um"])/b["routed_wl_um"],"stdcell_area_reduction_pct":100*(b["stdcell_area_um2"]-m["stdcell_area_um2"])/b["stdcell_area_um2"],"drc_reduction_count":b["drc"]-m["drc"],"tns_gain_ns":m["tns_ns"]-b["tns_ns"]}
    save_json(out/"improvements.json",changes)
    table+=["",f"Routing search: {route_note}","",f"Worst slack gain: {changes['worst_setup_slack_gain_ns']:+.4f} ns.",f"Routed wirelength reduction: {changes['routed_wirelength_reduction_pct']:+.2f}%.",f"Area reduction: {changes['stdcell_area_reduction_pct']:+.2f}%.","", "If a metric is absent it remains --. CUGR total congestion is not track overflow; setup violation count is not declared to be the number of paths. These are selected in-loop observations and require multi-design and seed validation for generalization. The original GNN paper Table II and Table III are unchanged."]
    (out/"table3_bo_comparison.md").write_text("\n".join(table)+"\n")
    # Alternative Table II for a BO-centered paper: actual trials, not F1 scores.
    head=["Trial","Phase","Status","Parameters","Worst setup slack (ns)","TNS (ns)","Area (um²)","Routed WL (um)","DRC","Feasible"]
    lines=["# BO trial evidence (alternative Table II)","","| "+" | ".join(head)+" |","| "+" | ".join(["---"]*len(head))+" |"]
    for r in flow.rows:
        x=r.get("metrics") or {}
        cells=[r["trial"],r["phase"],r["status"],", ".join(f"{k}={v}" for k,v in r["parameters"].items()),*(fmt(x.get(k)) for k in ["worst_setup_slack_ns","tns_ns","stdcell_area_um2","routed_wl_um","drc"]),r.get("feasible","--")]
        lines.append("| "+" | ".join(map(str,cells))+" |")
    (out/"table2_bo_trials.md").write_text("\n".join(lines)+"\n")
    with (out/"trials.csv").open("w",newline="") as f:
        fields=["trial","phase","status","variant","parameters","objective","feasible","runtime_s",*columns]
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in flow.rows:
            x={k:r.get(k) for k in fields};x["parameters"]=json.dumps(r["parameters"]);x.update({k:(r["metrics"] or {}).get(k) for k in columns});writer.writerow(x)
    # Standalone LaTeX snippets; use the manuscript's packages/booktabs.
    bs=chr(92)
    ending=" "+bs*2
    def esc(s):
        return str(s).replace("_",bs+"_").replace("%",bs+"%")
    table3keys=["worst_setup_slack_ns","tns_ns","setup_violation_count","stdcell_area_um2","routed_wl_um","grt_wl_um","grt_overflow","cugr_total_congestion","drc"]
    tex=[bs+"begin{table*}[t]",bs+"centering",bs+"caption{Measured two-stage Bayesian optimization in SKY130HD ORFS}",bs+"label{tab:bo_ppa}",bs+"begin{tabular}{lrrrrrrrrr}",bs+"toprule","Method & WS (ns) & TNS (ns) & Setup viol. & Area ($"+bs+"mu$m$^2$) & Route WL ($"+bs+"mu$m) & GRT WL ($"+bs+"mu$m) & GRT overflow & CUGR cong. & DRC"+ending,bs+"midrule"]
    for label,row in pairs:
        tex.append(esc(label)+" & "+" & ".join(fmt(row["metrics"][k]) for k in table3keys)+ending)
    tex += [bs+"bottomrule",bs+"end{tabular}",bs+"end{table*}"]
    (out/"table3_bo_comparison.tex").write_text("\n".join(tex)+"\n")
    tex2=[bs+"begin{table}[t]",bs+"centering",bs+"caption{Measured BO trial outcomes}",bs+"label{tab:bo_trials}",bs+"begin{tabular}{llrrr}",bs+"toprule","Trial & Phase & WS (ns) & WL ($"+bs+"mu$m) & DRC"+ending,bs+"midrule"]
    for r in flow.rows:
        x=r.get("metrics") or {}
        tex2.append(str(r["trial"])+" & "+esc(r["phase"] if r["status"]=="ok" else r["phase"]+" (failed)")+" & "+" & ".join(fmt(x.get(k)) for k in ["worst_setup_slack_ns","routed_wl_um","drc"])+ending)
    tex2 += [bs+"bottomrule",bs+"end{tabular}",bs+"end{table}"]
    (out/"table2_bo_trials.tex").write_text("\n".join(tex2)+"\n")
    print("\n"+"\n".join(table))
    print("\nOutput:",out)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--flow",type=Path,required=True)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--openroad",type=Path,required=True)
    p.add_argument("--platform",default="sky130hd")
    p.add_argument("--nickname",default="alu32")
    p.add_argument("--timing-trials",type=int,default=6)
    p.add_argument("--routing-trials",type=int,default=4)
    p.add_argument("--route-control",choices=["auto","GLOBAL_ROUTE_CUGR_ADJUSTMENT_SCALE","ROUTING_LAYER_ADJUSTMENT"],default="auto")
    p.add_argument("--cores",type=int,default=4)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--clock-ns",type=float)
    p.add_argument("--max-area-ratio",type=float,default=1.10)
    p.add_argument("--routing-ws-tolerance-ns",type=float,default=0.05)
    p.add_argument("--repo",type=Path,required=True)
    a=p.parse_args()
    a.flow=a.flow.resolve();a.config=a.config.resolve();a.openroad=a.openroad.resolve();a.repo=a.repo.resolve()
    if not (a.flow/"Makefile").is_file() or not a.config.is_file() or not os.access(a.openroad,os.X_OK):raise SystemExit("Missing ORFS config or executable")
    if a.timing_trials<0 or a.routing_trials<0 or a.cores<1 or a.max_area_ratio<1 or a.routing_ws_tolerance_ns<0:raise SystemExit("Invalid run parameters")
    clock=source_clock(a.config,a.clock_ns)
    if not math.isfinite(clock) or clock<=0:raise SystemExit("Invalid clock")
    route_options=["GLOBAL_ROUTE_CUGR_ADJUSTMENT_SCALE","ROUTING_LAYER_ADJUSTMENT"]
    if a.route_control!="auto":route_options=[a.route_control]
    route_variable=next((key for key in route_options if script_mentions(a.flow,key)),None)
    common={"OPENROAD_EXE":str(a.openroad),"NUM_CORES":a.cores}
    # Existing documented ORFS seeds, when referenced by this checkout.
    for key in ("GPL_RANDOM_SEED","GRT_SEED","OR_SEED"):
        if script_mentions(a.flow,key):common[key]=a.seed
    # CUGR is confirmed by the user's historical logs. Pin this routing
    # control explicitly for the fresh baseline and both BO stages.
    if route_variable:
        common[route_variable]=0.5
        if route_variable=="GLOBAL_ROUTE_CUGR_ADJUSTMENT_SCALE":
            common["GLOBAL_ROUTE_USE_CUGR"]=1
    if not script_mentions(a.flow,"SETUP_SLACK_MARGIN"):raise SystemExit("Installed ORFS does not expose SETUP_SLACK_MARGIN")
    out=a.repo/"project_results"/"bayesian_optimization"/f"bo_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    out.mkdir(parents=True,exist_ok=False)
    def gitrev(path):
        r=subprocess.run(["git","-C",str(path),"rev-parse","HEAD"],capture_output=True,text=True)
        return r.stdout.strip() if r.returncode==0 else None
    ver=subprocess.run([str(a.openroad),"-version"],capture_output=True,text=True,check=True)
    sdc=a.config.parent/"constraint.sdc"
    meta={"scope":"BO-only run; no GNN applied","config":str(a.config),"config_sha256":file_hash(a.config),"constraint_sdc_sha256":file_hash(sdc) if sdc.exists() else None,"clock_ns_for_normalization":clock,"common_variables":common,"tool_version":ver.stdout.strip() or ver.stderr.strip(),"orfs_commit":gitrev(a.flow),"project_commit":gitrev(a.repo),"routing_knob":route_variable,"constraints":{"max_area_ratio":a.max_area_ratio,"routing_ws_tolerance_ns":a.routing_ws_tolerance_ns}}
    save_json(out/"run_metadata.json",meta)
    print(f"Run directory {out}\nOriginal SDC unchanged\n",flush=True)
    flow=Flow(a,out,common)
    base_row=flow.run("baseline",{})
    if base_row["status"]!="ok":raise SystemExit("Baseline failed; no comparison claimed.")
    b=base_row["metrics"]
    # Small discrete, budgeted experiment. The existing user's six density
    # sweep runs inspired these ranges, but are not imported as GP evidence.
    space={"CORE_UTILIZATION":[30,40,50],"PLACE_DENSITY":[0.55,0.60,0.65,0.70],"SETUP_SLACK_MARGIN":[0.0,round(clock*0.05,3),round(clock*0.15,3),round(clock*0.25,3)]}
    # Original ALU32 config has 40% utilization, 0.60 density and default
    # setup margin. Do not seed inferred values into the GP for other designs.
    start=base_row
    rng=random.Random(a.seed)
    timing=search(flow,"timing",space,{},start,a.timing_trials,rng,
      lambda m:timing_cost(m,b,clock,a.max_area_ratio),
      lambda m:feasible(m,b,b,a.max_area_ratio,0),
      lambda m:(-m["worst_setup_slack_ns"],-m["tns_ns"],m["stdcell_area_um2"]))
    t=timing["metrics"]
    best=timing
    note="No supported routing knob found in installed Tcl scripts; routing trials skipped."
    if route_variable:
        routing_space={route_variable:[0.10,0.25,0.50,0.65,0.80,1.0]}
        best=search(flow,"routing",routing_space,timing["parameters"],timing,a.routing_trials,rng,
          lambda m:route_cost(m,b,t,clock,a.max_area_ratio,a.routing_ws_tolerance_ns),
          lambda m:feasible(m,b,t,a.max_area_ratio,a.routing_ws_tolerance_ns) and m["routed_wl_um"]<=t["routed_wl_um"],
          lambda m:(m["routed_wl_um"],route_cost(m,b,t,clock,a.max_area_ratio,a.routing_ws_tolerance_ns)))
        note=f"{route_variable} tested within the same timing configuration. Verify effective routing adjustments in the logs; a platform FASTROUTE_TCL may override generic routing adjustment. Selected run may remain the timing incumbent."
    report(flow,base_row,timing,best,clock,route_variable,note)
if __name__=="__main__":
    main()
