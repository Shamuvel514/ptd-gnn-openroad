from pathlib import Path
import sys,math,json,random,collections
from labels import read,family,connectivity,trace
import numpy as np
import torch
from torch import nn
from sklearn.metrics import f1_score
from ptd_gnn.config import ModelConfig
from ptd_gnn.models import PTDUnifiedModel

out=Path(sys.argv[1])
torch.manual_seed(42); random.seed(42); torch.set_num_threads(4)
cfg=ModelConfig()
def build(run):
    gp=run/"gp"; fin=run/"final"
    a={r["instance"]:r for r in read(gp/"cells.tsv")}; b={r["instance"]:r for r in read(fin/"cells.tsv")}
    catalog={r["master"]:float(r["area"]) for r in read(gp/"masters.tsv")}
    ladders=collections.defaultdict(list)
    for master,area in catalog.items():
        fam=family(master)
        if fam: ladders[fam].append((area,master))
    for l in ladders.values():l.sort()
    names=[n for n,c in a.items() if family(c["master"])]
    indices={n:i for i,n in enumerate(names)}
    x=np.zeros((len(names),16),dtype=np.float32)
    xmin,ymin,xmax,ymax=map(float,(gp/"core.tsv").read_text().split())
    xy=np.array([[float(a[n]["x"]),float(a[n]["y"])] for n in names],dtype=np.float32)
    x[:,5]=[float(a[n]["area"]) for n in names]
    x[:,6]=(xy[:,0]-xmin)/max(1,xmax-xmin);x[:,7]=(xy[:,1]-ymin)/max(1,ymax-ymin)
    x[:,8]=1
    # Unmeasured STA input channels remain zero in this physical-features-only pilot.
    labels=np.full(len(names),-1,dtype=np.int64)
    current=np.full(len(names),-1,dtype=np.int64)
    for i,n in enumerate(names):
        fam=family(a[n]["master"])
        ranks={m:j for j,(_,m) in enumerate(ladders[fam])}
        c=ranks.get(a[n]["master"],-1)
        t=ranks.get(b.get(n,{}).get("master"),-1)
        if 0<=c<cfg.num_drive_classes and 0<=t<cfg.num_drive_classes:
            current[i]=c;labels[i]=t
    nets,inst,_=connectivity(read(gp/"pins.tsv"))
    fn,fi,fp=connectivity(read(fin/"pins.tsv"))
    src=[];dst=[];attrs=[];buf=[]
    for n,v in nets.items():
        drivers=v["OUTPUT"]; sinks=v["INPUT"]
        if len(drivers)!=1:continue
        d=drivers[0]
        if d[0] not in indices:continue
        i=indices[d[0]]
        # Preserve original node feature semantics.
        x[i,11]+=max(0,len(drivers)+len(sinks)-1)
        for s in sinks:
            if s[0] not in indices:continue
            j=indices[s[0]]; x[j,10]+=1
            dx,dy=xy[j]-xy[i]; dist=abs(dx)+abs(dy)
            src.append(i);dst.append(j);attrs.append([dx,dy,dist,0.002*dist,0.0])
            p=trace(d,s,fn,fi,fp,a,b)
            buf.append([-1]*4 if p is None else p+[0]*(4-len(p)))
    batch={"node_x":torch.tensor(x),"edge_index":torch.tensor([src,dst],dtype=torch.long),"edge_attr":torch.tensor(attrs,dtype=torch.float32).reshape(-1,5),"size_labels":torch.tensor(labels),"current_labels":torch.tensor(current),"buf_labels":torch.tensor(buf,dtype=torch.long).reshape(-1,4)}
    if not src or not (labels>=0).any():raise ValueError(f"No usable graph: {run}")
    return batch
def stats(b):
    s=b["size_labels"];c=b["current_labels"];v=s>=0;t=b["buf_labels"]
    return {"nodes":len(s),"edges":b["edge_index"].shape[1],"sizing_labels":int(v.sum()),"changed_sizes":int(((s!=c)&v).sum()),"known_buffer_paths":int((t[:,0]>=0).sum()),"buffered_paths":int((t>0).any(-1).sum()),"unknown_buffer_paths":int((t[:,0]<0).sum())}
samples={}
for run in sorted((out/"raw").glob("*/*")):
    if not (run/"gp/pins.tsv").exists() or not (run/"final/pins.tsv").exists():continue
    b=build(run);d=run.parent.name
    samples.setdefault(d,[]).append(b)
    print(d,run.name,stats(b),flush=True)
    target=out/"graphs"/d;target.mkdir(parents=True,exist_ok=True)
    torch.save(dict(b,design_id=d),target/(run.name+".pt"))
# Fixed-epoch pilot: train on gcd; all alu32 runs are held out. No validation tuning.
if "gcd" not in samples or "alu32" not in samples:raise SystemExit("Need both GCD and ALU32 graphs")
train=samples["gcd"];test=samples["alu32"]
train_stats=[stats(b) for b in train]
if sum(m["changed_sizes"] for m in train_stats)==0:raise SystemExit("No observed resizing labels in training")
if sum(m["buffered_paths"] for m in train_stats)==0: print("No observed positive buffer chains: buffer F1 may be unavailable.")
model=PTDUnifiedModel(cfg)
# Train just the existing sizing and buffering heads, not unlabelled PA/RC/timing heads.
parts=nn.ModuleList([model.gat_s,model.sizing_head,model.gat_b,model.buf_gru,model.buf_head])
opt=torch.optim.AdamW(parts.parameters(),lr=1e-3,weight_decay=1e-4)
def forward(b):
    x,e,a=b["node_x"],b["edge_index"],b["edge_attr"]
    s=model.sizing_head(model.gat_s(x,e,a))
    h=model.gat_b(x,e,a)
    h=(h[e[0]]+h[e[1]])*0.5
    hidden=h
    prev=torch.zeros((len(h),cfg.buf_drive_classes))
    logits=[]
    for _ in range(cfg.buf_max_stages):
        hidden=model.buf_gru(torch.cat([h,prev],dim=-1),hidden)
        k=model.buf_head(hidden);logits.append(k);prev=k.softmax(-1)
    return s,torch.stack(logits,dim=1)
def loss_for(pred,y,weights):
    y=y.flatten();pred=pred.reshape(-1,pred.shape[-1]);mask=y>=0
    if mask.any():return nn.functional.cross_entropy(pred[mask],y[mask],weight=weights)
    return pred.sum()*0
def weights(key,n):
    vals=torch.cat([b[key].flatten() for b in train]);vals=vals[vals>=0]
    counts=torch.bincount(vals,minlength=n).float()
    w=torch.zeros_like(counts);mask=counts>0;w[mask]=counts[mask].rsqrt()
    return w
ws=weights("size_labels",cfg.num_drive_classes);wb=weights("buf_labels",cfg.buf_drive_classes)
for ep in range(1,61):
    parts.train();random.shuffle(train);ls=[]
    for b in train:
        opt.zero_grad();s,t=forward(b)
        loss=loss_for(s,b["size_labels"],ws)+loss_for(t,b["buf_labels"],wb)
        if not torch.isfinite(loss):raise ValueError("Nonfinite loss")
        loss.backward();torch.nn.utils.clip_grad_norm_(parts.parameters(),2.0);opt.step();ls.append(float(loss.detach()))
    if ep==1 or ep%10==0:print(f"epoch {ep}/60 loss={sum(ls)/len(ls):.6f}",flush=True)
@torch.no_grad()
def evaluate(data):
    parts.eval();sy=[];sp=[];by=[];bp=[];act_y=[];act_p=[]
    for b in data:
        s,t=forward(b);y=b["size_labels"];c=b["current_labels"];m=y>=0;p=s.argmax(-1)
        sy.extend(y[m].tolist());sp.extend(p[m].tolist())
        act_y.extend(torch.sign(y[m]-c[m]).tolist());act_p.extend(torch.sign(p[m]-c[m]).tolist())
        y=b["buf_labels"].flatten();p=t.argmax(-1).flatten();m=y>=0
        by.extend(y[m].tolist());bp.extend(p[m].tolist())
    def macro(y,p,labels):
        return float(f1_score(y,p,labels=labels,average="macro",zero_division=0)) if y and labels else None
    support={str(k):int(sy.count(k)) for k in sorted(set(sy))}
    buffer_support={str(k):int(by.count(k)) for k in sorted(set(by))}
    return {"target_drive_rank_macro_f1":macro(sy,sp,sorted(set(sy)|set(sp))),"resize_action_macro_f1":macro(act_y,act_p,[-1,0,1]) if any(act_y) else None,"positive_buffer_stage_macro_f1":macro(by,bp,sorted((set(by)|set(bp))-{0})) if any(by) else None,"sizing_class_support":support,"buffer_class_support":buffer_support,"size_changes_in_reference":sum(a!=0 for a in act_y),"buffered_stages_in_reference":sum(v>0 for v in by),"sizing_labeled_nodes":len(sy),"buffer_labeled_stages":len(by),"path_group_f1":None,"pa_f1":None,"rc_f1":None,"timing_mae_ns":None}
report={"experiment":"Physical-features-only two-head pilot; GCD train, ALU32 held out, fixed epochs, no validation; not full model","seen_gcd":evaluate(train),"unseen_alu32":evaluate(test),"run_counts":{"train":len(train),"test":len(test)}}
(out/"pilot_metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
torch.save({"kind":"sizing_buffer_pilot_only","state_dict":parts.state_dict()},out/"sizing_buffer_pilot.pt")
print(json.dumps(report,indent=2))
print("Original paper and full-model checkpoint unchanged.")
