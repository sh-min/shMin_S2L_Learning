"""Does scoring the same beam under real mass and gravity improve push trials?

Candidate generation is frozen. The decision uses the isotropic force-box
margin with actual gravity. The known evaluation impulse is never used to rank.
"""
import json,argparse
from collections import Counter
from statistics import fmean
from contactnet.teacher import condition,score
from .condex_predict import OUT,eligible_cases
from .condex_tables import read
from .condex_eval import distinct
from .common import digest,save_json
from .gravity import x1_task
from .infer import solution
from .scenes import key_name
from .tables import write_csv

def pick(rhos,fallback):
    available=[idx for idx,v in enumerate(rhos) if v is not None]
    if not available:return fallback
    return max(available,key=lambda j:(rhos[j],j==fallback))

def run(clear):
    folder=OUT/("clear" if clear else "fixed")
    path=folder/"verified.jsonl"
    meta=json.loads(path.with_suffix(".json").read_text())
    cases={(r["id"],r["profile"]):r for r in read(path,meta) if r["session"]=="261209_S1A2"}
    if len(cases)!=108:raise ValueError("Need the 108 reference conditions")
    pilot=json.loads((folder/"config.json").read_text())["tro"]["task"]
    dest=folder/"x1rank.jsonl"
    rows=[];counts=Counter()
    with dest.with_suffix(".tmp").open("w") as out:
        for e,name,ts,obs in eligible_cases(False,clear):
            if e["session"]!="261209_S1A2":continue
            tag=key_name(e,name)
            load,mass,com=x1_task(e,name,obs["pose"])
            stress=x1_task(e,name,obs["pose"],5.)[0]
            for p in ("PPP","PPPP"):
                rec=cases.pop((tag,p),None)
                if rec is None:continue
                if rec["surface"]!=obs["meta"]["surface"]:raise ValueError("Surface drift")
                old=rec.pop("results")
                new={}
                q=condition(obs,pilot,p)
                n=rec["matched_beam"]
                counts[n]+=1
                for method in ("original","tro"):
                    cs=old[method+"_beam"]["checked"]
                    if len(cs)!=n:raise ValueError("Unequal trial budgets")
                    def solve(c,task):return score(q,c["anchors"],task,c["part"]) if distinct(c) else None
                    values=[solve(c,load) for c in cs]
                    first=old[method+"_lp"]["index"]
                    if old[method+"_lp"]["x1_rho"]!=values[first]:raise ValueError("Reference load score drift")
                    best=pick(values,first)
                    for policy,idx in (("pilot",first),("gravity",best)):
                        c=cs[idx]
                        selected=solution(e,ts,q,c,False)
                        val=values[idx]
                        if policy=="gravity":
                            new[method]=dict(selected=selected,rho=c["rho"],x1_rho=val,index=idx,
                                   unique=distinct(c),gravity_candidates=values,baseline_index=first)
                        lateral=solve(c,stress)
                        rows.append(dict(method=method,selection=policy,id=tag,profile=p,kind=rec["kind"],
                               mass_kg=mass,checks=n,index=idx,changed=idx!=first,feasible=val is not None,
                               margin=val,feasible_at_5n=lateral is not None,margin_at_5n=lateral,
                               pilot=c["rho"],within10=selected["within10"]))
                out.write(json.dumps(dict(rec,results=new),separators=(",",":"),allow_nan=False)+"\n")
        if cases:raise ValueError("Missing conditions")
    dest.with_suffix(".tmp").replace(dest)
    summary=[]
    for kind in ("all","leg","top"):
        for model in ("original","tro"):
            for policy in ("pilot","gravity"):
                for profile in ("all","PPP","PPPP"):
                    x=[r for r in rows if r["selection"]==policy and r["method"]==model and kind in ("all",r["kind"]) and profile in ("all",r["profile"])]
                    row=dict(kind=kind,method=model,selection=policy,profile=profile,n=len(x),changed=sum(r["changed"] for r in x),
                             support=sum(r["feasible"] for r in x),avg_rho=fmean(r["margin"] or 0. for r in x),
                             push_support=sum(r["feasible_at_5n"] for r in x),
                             both_loads=sum(r["feasible_at_5n"] and r["feasible"] for r in x),
                             near=sum(r["within10"] for r in x))
                    summary.append(row)
                    if profile=="all":print(kind,model,policy,row["changed"],row["support"],round(row["avg_rho"],4),row["both_loads"])
    write_csv(folder/"x1rank-summary.csv",summary)
    write_csv(folder/"x1rank-trials.csv",rows)
    save_json(dest.with_suffix(".json"),dict(sha256=digest(dest),source=meta["sha256"],budget=counts,
                choice="maximum gravity margin, tie or no feasible solution keeps pilot winner when possible"))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clear-surface",action="store_true")
    run(p.parse_args().clear_surface)
