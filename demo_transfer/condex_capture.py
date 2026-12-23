"""Regenerate selected full-state traces and check them against the frozen aggregate run."""
import argparse, json
from .condex_mujoco import ROOT, read, reduce_result, single
from .common import digest

def capture(name="free",adaptive=False,keys=(7,27,29),methods=("original","tro"),kind="leg",clear_surface=False):
    if adaptive and clear_surface:raise ValueError("Incompatible surface conditions")
    surf="clear" if clear_surface else "adaptive" if adaptive else "fixed"
    dest=ROOT/surf/name
    cfg=json.loads((dest/"config.json").read_text())
    path=dest/"results.jsonl"
    if digest(path)!=json.loads((dest/"summary.json").read_text())["sha256"]:
        raise ValueError("Stale or partial batch")
    if digest(dest.parent/(cfg["source"]+".jsonl"))!=cfg["source_sha256"]:
        raise ValueError("Frozen predictions changed")
    with path.open() as f:
        old={(r["id"],r["profile"],r["method"]):r for r in map(json.loads,f)}
    n=0
    for row in read(dest.parent,cfg["source"]):
        if row["k"] not in keys or row["kind"]!=kind:continue
        for m in methods:
            rec=old[(row["id"],row["profile"],m)]
            if not rec["attempted"]:continue
            sim=single(row,m,surf+"_"+name,cfg["load"],cfg["push_n"],cfg["tip_norm"],True,dt=cfg["dt"],axis=cfg.get("axis",(1,0,0)))
            new=reduce_result(row,m,sim)
            differing=[k for k,v in new.items() if rec[k]!=v]
            if differing:raise ValueError((rec["id"],m,differing))
            print(row["id"],row["profile"],m,rec["strict"],round(rec["max_mm"],3))
            n+=1
    if not n:raise ValueError("No attempts matched")
    print("Exact agreement",n)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adaptive",action="store_true")
    p.add_argument("--clear-surface",action="store_true")
    p.add_argument("--name",default="free")
    p.add_argument("--keys",type=int,nargs="+",default=[7,27,29])
    p.add_argument("--methods",nargs="+",default=["original","tro"])
    p.add_argument("--kind",choices=["top","leg"],default="leg")
    capture(**vars(p.parse_args()))
