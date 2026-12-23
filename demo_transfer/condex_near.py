"""Keep a fixed number of LP checks, reserving some for nearby proposals.

Only the inference stage can see the scorer.  It freezes indices before reading
any of the exhaustive physical scores, which are used only for the audit.
"""
import argparse
import json
from collections import defaultdict
from statistics import fmean
import torch

from contactnet.decoding import geometry, estimate, select
from contactnet.teacher import condition, score
from .common import digest, save_json
from .condex_original import compatible
from .condex_predict import eligible_cases
from .condex_tables import BASE, read
from .infer import model, PATHS, solution
from .gravity import x1_task
from .scenes import key_name
from .tables import write_csv

RESERVE = (0, 2, 8)
LIMIT = 10.
BUDGET = 8

def choose(pool, reserve):
    chosen = select(pool, BUDGET, 4., deduplicate=True, reserve_near=reserve, distance_limit_mm=LIMIT)
    if len(chosen) != BUDGET or len({tuple(sorted(c["anchors"])) for c in chosen}) != BUDGET:
        raise ValueError("Expected eight distinct tuples")
    return [c["draw"] for c in chosen]

@torch.inference_mode()
def predict(folder):
    meta = json.loads((folder/"matched-blind.json").read_text())
    cfg = json.loads((folder/"config.json").read_text())
    by = {(r["id"],r["profile"]):r for r in read(folder/"matched-blind.jsonl",meta)}
    torch.use_deterministic_algorithms(True)
    _, scorer, task = model("round","cpu")
    if meta["quality_sha256"] != digest(PATHS["round"][1]) or task != cfg["tro"]["task"] or meta["selection_penalty"] != 4.:
        raise ValueError("Scoring policy changed")
    output=folder/"near-blind.jsonl"
    n=0
    with output.with_suffix(".tmp").open("w") as f:
        for e,name,ts,obs in eligible_cases(False,folder.name=="clear"):
            tag=key_name(e,name)
            for p in ("PPP","PPPP"):
                if compatible(ts[0],p)!="eligible": continue
                a=by.pop((tag,p))
                if a["budget"]!=BUDGET:raise ValueError("Unexpected budget")
                q=condition(obs,task,p)
                policies={}
                for m,item in a["blind"].items():
                    part=item["ranked"][0]["part"]
                    pool=[dict(anchors=ids,part=part,draw=j) for j,ids in enumerate(item["samples"])]
                    if len(pool)!=128 or any(len(c["anchors"])!=len(p) for c in pool):raise ValueError("Invalid proposal")
                    geometry(q,pool)
                    estimate(q,pool,task,scorer)
                    # The matched sampler discards repeated anchor indices before
                    # ranking. Keep the original draw numbers without resampling.
                    valid=[c for c in pool if len(set(c["anchors"]))==len(p)]
                    selected={str(r):choose(valid,r) for r in RESERVE}
                    if selected["0"]!=[c["draw"] for c in item["ranked"]]:raise ValueError(("Order changed",tag,p,m))
                    policies[m]=dict(indices=selected,within=[c["draw"] for c in valid if c["max_distance_mm"]<=LIMIT])
                f.write(json.dumps(dict(id=tag,profile=p,methods=policies),separators=(",",":"))+"\n")
                n+=1
                if n==1 or n%100==0:print("preselected",n,flush=True)
    if by or n!=meta["n"]:raise ValueError("Missing conditions")
    output.with_suffix(".tmp").replace(output)
    save_json(output.with_suffix(".json"),dict(sha256=digest(output),n=n,source=meta["sha256"],budget=BUDGET,limit=LIMIT,
        reserve=RESERVE,quality_sha256=meta["quality_sha256"]))

def outcome(rho,active,indices):
    valid=[j for j in indices if rho[j] is not None]
    near=[j for j in valid if j in active]
    a=max(valid,key=rho.__getitem__,default=None)
    b=max(near,key=rho.__getitem__,default=None)
    def value(i):return rho[i] if i is not None else 0.
    return dict(feasible=a is not None,avg_rho=value(a),best_is_near=a in active,near_feasible=b is not None,
                avg_near_rho=value(b),fallback_rho=value(a if b is None else b),best_draw=a,near_draw=b)

def evaluate(folder):
    meta=json.loads((folder/"near-blind.json").read_text())
    trial=json.loads((folder/"matched.json").read_text())
    audit=json.loads((folder/"pool.json").read_text())
    if trial["source"]!=meta["source"] or audit["verified"]!=trial["sha256"] or meta["limit"]!=LIMIT:
        raise ValueError("Mismatched audit")
    blind=read(folder/"near-blind.jsonl",meta)
    pool=read(folder/"pool.jsonl",audit)
    rows=[]
    groups=defaultdict(list)
    for r,u in zip(blind,pool,strict=True):
        p=u["profile"]
        if (r["id"],r["profile"])!=(u["id"],p):raise ValueError("Order mismatch")
        for m,choice in r["methods"].items():
            auditvalues=u["results"][m]
            invalid={c["draw"] for c in audit.get("repeated_indices",[]) if (c["id"],c["profile"],c["method"])==(r["id"],p,m)}
            active={j for j,v in enumerate(auditvalues["max_mm"]) if v<=LIMIT and j not in invalid}
            if active!=set(choice["within"]) or choice["indices"]["0"]!=auditvalues["rank"]:raise ValueError("Geometry or baseline changed")
            for reserve,indices in choice["indices"].items():
                if len(set(indices))!=BUDGET or min(indices)<0 or max(indices)>=128:raise ValueError("Unfair selection")
                out=outcome(auditvalues["rho"],active,indices)
                rows.append(dict(id=u["id"],session=u["session"],kind=u["kind"],profile=p,method=m,reserve=reserve,
                                 within=len(active),checked_within=len(active.intersection(indices)),**out))
                for k in ("all",u["kind"]):
                    for g in ("all",p):
                        groups[k,g,m,reserve].append(out)
    records=[]
    for (k,g,m,reserve),out in groups.items():
        record=dict(kind=k,profile=g,method=m,reserve=reserve,checks=BUDGET,n=len(out))
        for field in ("feasible","avg_rho","best_is_near","near_feasible","avg_near_rho","fallback_rho"):
            record[field]=(sum if field in ("feasible","best_is_near","near_feasible") else fmean)(a[field] for a in out)
        records.append(record)
        if k==g=="all":print(m,reserve,*[round(a,4) for a in list(record.values())[6:]])
    write_csv(folder/"near-trials.csv",rows)
    write_csv(folder/"near-summary.csv",records)

def export(folder):
    """Recompute only the eight chosen LPs in each branch for the simulator.

    The export process has no dependency on the exhaustive pool file. When a
    feasible near solution is unavailable, use the unconstrained winner, then
    the scorer's first proposal if even the unconstrained LP fails.
    """
    meta=json.loads((folder/"near-blind.json").read_text())
    blind=json.loads((folder/"matched-blind.json").read_text())
    cfg=json.loads((folder/"config.json").read_text())
    reference=json.loads((folder/"blind.json").read_text())
    if meta["source"]!=blind["sha256"] or meta["limit"]!=LIMIT:raise ValueError("Wrong proposals")
    def indexed(name,details):return {(r["id"],r["profile"]):r for r in read(folder/name,details)}
    source=indexed("matched-blind.jsonl",blind)
    chosen=indexed("near-blind.jsonl",meta)
    rows=indexed("blind.jsonl",reference)
    dest=folder/"near.jsonl"
    pilot=cfg["tro"]["task"]
    n=0
    with dest.with_suffix(".tmp").open("w") as fp:
        for e,name,ts,obs in eligible_cases(False,folder.name=="clear"):
            tag=key_name(e,name)
            gravity=x1_task(e,name,obs["pose"])[0] if e["session"]=="261209_S1A2" else None
            for p in ("PPP","PPPP"):
                if compatible(ts[0],p)!="eligible":continue
                r=rows.pop((tag,p))
                part=r.pop("methods")["original"][0]["part"]
                if r["surface"]!=obs["meta"]["surface"]:raise ValueError("Changed CAD")
                q=condition(obs,pilot,p)
                a=source.pop((tag,p))["blind"]
                sel=chosen.pop((tag,p))["methods"]
                results={}
                memo={}
                for method in ("original","tro"):
                    for reserve,label in [("0",method),("2",method+"_lp")]:
                        ids=sel[method]["indices"][reserve]
                        candidates=[dict(anchors=a[method]["samples"][j],part=part,draw=j) for j in ids]
                        if len(candidates)!=BUDGET:raise ValueError("Unexpected LP budget")
                        geometry(q,candidates)
                        for c in candidates:
                            key=tuple(c["anchors"])
                            if key not in memo:memo[key]=score(q,key,pilot,part)
                            c["rho"]=memo[key]
                        y=outcome([c["rho"] for c in candidates],{i for i,c in enumerate(candidates) if c["max_distance_mm"]<=LIMIT},range(BUDGET))
                        selected=next((i for i in [y["near_draw"],y["best_draw"]] if i is not None),0)
                        c=candidates[selected]
                        physical=score(q,c["anchors"],gravity,part) if gravity else None
                        results[label]=dict(rho=c["rho"],index=selected,draw=c["draw"],selected=solution(e,ts,q,c,False),
                            unique=True,x1_rho=physical,reserve=int(reserve),near_supported=y["near_feasible"],checked=candidates)
                fp.write(json.dumps(dict(r,results=results),separators=(",",":"),allow_nan=False)+"\n")
                n+=1
                if n==1 or n%100==0:print("selected",n,flush=True)
    if source or chosen or rows or n!=meta["n"]:raise ValueError("Unpaired condition")
    dest.with_suffix(".tmp").replace(dest)
    save_json(dest.with_suffix(".json"),dict(sha256=digest(dest),source=meta["sha256"],n=n,limit=LIMIT,
       definition={"original":"ConDexScale, reserve 0","tro":"T-RO, reserve 0",
                   "original_lp":"ConDexScale, reserve 2","tro_lp":"T-RO, reserve 2"}))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface",choices=("fixed","clear"),default="fixed")
    parser.add_argument("--reuse",action="store_true")
    parser.add_argument("--only-predict",action="store_true")
    parser.add_argument("--export",action="store_true")
    opts=parser.parse_args()
    root=BASE/opts.surface
    if not opts.reuse:predict(root)
    if opts.export:export(root)
    if not opts.only_predict:evaluate(root)
