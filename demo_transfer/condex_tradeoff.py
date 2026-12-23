"""Distance-constrained static margins over each method's already-verified shortlist."""
import json
from collections import defaultdict
from statistics import fmean
from .tables import write_csv
from .condex_tables import BASE,read
from .common import save_json

CUTS=(2,3,5,7.5,10,15,20,30,40,50,75,100,150,200,None)

def constrained(candidates,limit):
    usable=[c for c in candidates if limit is None or c["max_distance_mm"]<=limit]
    supported=[c for c in usable if c["rho"] is not None]
    best=max(supported,key=lambda c:c["rho"]) if supported else None
    return bool(usable),best is not None,best["rho"] if best else 0.

def records():
    for s in ("fixed","clear","adaptive"):
        for name in ("verified","runtime","matched"):
            folder=BASE/s
            path=folder/(name+".jsonl")
            if not path.exists() or not path.with_suffix(".json").exists():continue
            result=json.loads(path.with_suffix(".json").read_text())
            for r in read(path,result):
                for label in (("greedy","beam") if name=="verified" else (name,)):
                    a,b=[r["results"][m+("_beam" if label=="beam" else "")]["checked"] for m in ("original","tro")]
                    if len(a)!=len(b) or len(a)>8:raise ValueError("LP count mismatch")
                    yield s,label,r,a,b
def main():
    vals=defaultdict(list)
    for s,label,r,a,b in records():
        for cut in CUTS:
            pair=constrained(a,cut),constrained(b,cut)
            for k in ("all",r["kind"]):
                for profile in ("all",r["profile"]):
                    vals[s,label,k,profile,cut].append(pair)
    table=[]
    for (s,name,kind,profile,cut),trials in vals.items():
        old,new=zip(*trials)
        def metrics(label,g):
            return {label+"_inside":sum(v[0] for v in g),label+"_feasible":sum(v[1] for v in g),
                    label+"_rho":fmean(v[2] for v in g)}
        table.append(dict(surface=s,selection=name,kind=kind,profile=profile,limit_mm=cut,n=len(trials),
                          **metrics("original",old),**metrics("current",new),
                          delta=fmean(b[2]-a[2] for a,b in trials)))
    write_csv(BASE/"distance-thresholds.csv",table)
    mainrows=[r for r in table if r["kind"]==r["profile"]=="all"]
    save_json(BASE/"distance-thresholds.json",mainrows)
    for r in mainrows:
        if r["surface"]=="fixed" and r["limit_mm"] in [10,20,50,None]:
            print(r["selection"],r["limit_mm"],r["original_feasible"],r["current_feasible"],
                  round(r["original_rho"],3),round(r["current_rho"],3))
if __name__=="__main__":main()
