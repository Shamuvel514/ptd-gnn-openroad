"""Select genuine different RTL configurations and reuse prior ALU32 BO."""
import math, re, sys, glob, hashlib
from pathlib import Path

P=Path.cwd()
FLOW=P.parent/"flow"
ROOT=FLOW/"designs"/"sky130hd"
def assignments(path):
    text=path.read_text().replace("\\\n"," ").replace("\\\r\n"," ")
    pairs=re.findall(r"(?m)^\s*(?:export\s+)?(\w+)\s*(:=|\?=|\+=|=)\s*([^\n#]+)",text)
    a={}
    for k,op,v in pairs:
        if op=="?=" and k in a:continue
        a[k]=(a.get(k,"")+" "+v if op=="+=" else v).strip()
    return a
def identity(cfg):
    a=assignments(cfg)
    top=a.get("DESIGN_NAME","")
    rtl=a.get("VERILOG_FILES","")
    if not re.fullmatch(r"[A-Za-z_][\w$]*",top) or not rtl:
        raise ValueError("No explicit top module / RTL source declaration")
    vals={"DESIGN_HOME":str(FLOW/"designs"),"PLATFORM":"sky130hd","DESIGN_NAME":top,"DESIGN_NICKNAME":cfg.parent.name}
    rtl=re.sub(r"\$\((\w+)\)|\$\{(\w+)\}",lambda m:vals.get(m[1] or m[2],m[0]),rtl)
    rtl=re.sub(r"\$\(wildcard\s+([^()]+)\)",lambda m:" ".join(sorted(p for term in m[1].split() for p in glob.glob(term))),rtl)
    rtl=re.sub(r"\$\(sort\s+([^()]+)\)",lambda m:" ".join(sorted(set(m[1].split()))),rtl)
    if "$" in rtl:raise ValueError("Unresolved RTL declaration")
    files=sorted({Path(f).resolve() for term in rtl.split() for f in glob.glob(term)})
    if not files or not all(p.is_file() for p in files):raise ValueError("RTL source files not found")
    fingerprint=tuple(sorted(hashlib.sha256(p.read_bytes()).hexdigest() for p in files))
    return top,fingerprint
def clock(cfg,override=None):
    if override is not None:return float(override)
    sdc=cfg.parent/"constraint.sdc"
    a=assignments(cfg)
    declared=a.get("SDC_FILE","")
    vals={"DESIGN_HOME":str(FLOW/"designs"),"PLATFORM":"sky130hd","DESIGN_NAME":a.get("DESIGN_NAME",""),"DESIGN_NICKNAME":cfg.parent.name}
    resolved=re.sub(r"\$\((\w+)\)|\$\{(\w+)\}",lambda m:vals.get(m[1] or m[2],m[0]),declared)
    if not declared or Path(resolved).resolve()!=sdc.resolve():
        raise ValueError("Cannot verify configured SDC path")
    text=sdc.read_text().replace("\\\n"," ")
    text="\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    commands = re.findall(
        r"(?m)^\s*create_clock\b[^\n;]*", text
    )

    if not commands:
        raise ValueError("No explicit create_clock command")

    names = {}

    for k, v in re.findall(
        r"(?m)^\s*set\s+(\w+)\s+([0-9]+(?:\.[0-9]+)?)\s*(?:;[^\n]*|#[^\n]*|$)",
        text
    ):
        if k in names and names[k] != v:
            raise ValueError("Ambiguous clock variable")

        names[k] = v

    periods = []

    for command in commands:

        m = re.search(r"\s-period\s+([^\s;]+)", command)

        if not m:
            raise ValueError("Clock period unavailable")

        value = m[1]

        if value.startswith("$::env(") and value.endswith(")"):
            value = a.get(value[7:-1], "")

        elif value.startswith("$"):
            value = names.get(value[1:].strip("{}"), "")

        else:
            value = value.strip('{}"')

        period = float(value)

        if not math.isfinite(period) or period <= 0:
            raise ValueError("Invalid clock period")

        periods.append(period)

    if len(set(periods)) != 1:
        raise ValueError("Different clock periods: " + str(periods))

    return periods[0]

def choose():
    used_top={identity(ROOT/"alu32"/"config.mk")[0].lower()}
    used_rtl={identity(ROOT/"alu32"/"config.mk")[1]}
    preferred=["gcd","aes","ibex","jpeg","riscv32i","sha256","uart","fir","spi"]
    order=preferred+[p.name for p in sorted(ROOT.iterdir()) if p.is_dir() and p.name not in preferred]
    good=[]
    for name in order:
        if name.lower().startswith("alu32") or not re.fullmatch(r"[A-Za-z0-9_-]+",name):continue
        cfg=ROOT/name/"config.mk"
        if not cfg.is_file():continue
        try:
            top,rtl=identity(cfg)
            if top.lower() in used_top or rtl in used_rtl:raise ValueError("Duplicate top or RTL declaration")
            period=clock(cfg)
        except (ValueError,OSError) as ex:
            print("Skip",name,ex,flush=True);continue
        used_top.add(top.lower());used_rtl.add(rtl);good.append(name)
        print("Eligible",name,"top",top,"clock",period,flush=True)
        if len(good)==3:break
    if len(good)!=3:raise SystemExit("Fewer than three verified distinct configurations. No experiment started.")
    return good
if __name__=="__main__":
    import gnn_bo
    gnn_bo.bo.source_clock=clock
    work=P/"project_results"/"gnn_bo_distinct_v2"
    import json
    if (work/"plan.json").exists():
        plan=json.loads((work/"plan.json").read_text())
        split=plan["split"]
        designs=[split["train"][1],split["validation"],split["test"]]
        entries=[identity(ROOT/d/"config.mk") for d in ["alu32"]+designs]
        assert len({e[0].lower() for e in entries})==4 and len({e[1] for e in entries})==4
        for d in designs:clock(ROOT/d/"config.mk")
    else:
        designs=choose()
    print("Distinct circuit split:",["alu32",*designs],flush=True)
    sys.argv.extend(["--designs",*designs,"--work",str(work)])
    gnn_bo.main()
