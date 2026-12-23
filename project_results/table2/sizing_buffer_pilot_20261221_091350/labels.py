import csv, re, collections
from pathlib import Path
def read(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f, delimiter="\t"))
def family(master):
    m=re.fullmatch(r"(sky130_fd_sc_hd__.+)_(\d+)",master)
    if not m or any(x in m[1] for x in ("__fill","__tap","__decap","__endcap","__probe")):
        return None
    return m[1]
BUF={"sky130_fd_sc_hd__buf_1":1,"sky130_fd_sc_hd__buf_2":2,"sky130_fd_sc_hd__buf_4":3}
def connectivity(rows):
    bynet=collections.defaultdict(lambda:{"INPUT":[],"OUTPUT":[]})
    byinst=collections.defaultdict(lambda:{"INPUT":[],"OUTPUT":[]})
    pin_net={}
    for r in rows:
        p=(r["instance"],r["pin"])
        n=r["net"]; d=r["direction"]
        bynet[n][d].append(p); byinst[p[0]][d].append(p)
        pin_net[p]=n
    return bynet,byinst,pin_net
def trace(driver,sink,final_nets,final_inst,final_pin_net,initial_cells,final_cells):
    # Walk backwards from original sink through newly inserted ordinary buffers.
    # An unmatched terminal, multiple drivers, unsupported cell or cycle is unknown.
    rev=[]; visited=set(); cur=sink
    while cur in final_pin_net:
        n=final_pin_net[cur]
        if n in visited: return None
        visited.add(n)
        drivers=final_nets[n]["OUTPUT"]
        if len(drivers)!=1:return None
        p=drivers[0]
        if p==driver: return list(reversed(rev))
        name=p[0]
        if name in initial_cells or name not in final_cells: return None
        c=BUF.get(final_cells[name]["master"])
        if c is None or len(rev)>=4:return None
        ins=final_inst[name]["INPUT"]
        outs=final_inst[name]["OUTPUT"]
        if len(ins)!=1 or len(outs)!=1:return None
        rev.append(c);cur=ins[0]
    return None
