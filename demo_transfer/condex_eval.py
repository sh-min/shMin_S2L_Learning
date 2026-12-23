"""Post-decode scoring on exactly the same contact-set task for both point-only systems."""
import argparse,json,time
from statistics import fmean,median
import numpy as np
from collections import Counter,defaultdict
from contactnet.teacher import condition,score
from .common import RUN,DATA,digest,save_json
from .condex_original import compatible
from .condex_predict import OUT,eligible_cases,surface_name
from .scenes import key_name
from .infer import solution
from .gravity import x1_task
from .tables import write_csv

def checked_source(folder):
    s=json.loads((folder/"blind.json").read_text())
    source=folder/"blind.jsonl"
    cfgfile=folder/"config.json"
    if digest(source)!=s["sha256"] or digest(cfgfile)!=s["config_sha256"]:raise ValueError("Changed prediction files")
    cfg=json.loads(cfgfile.read_text())
    if cfg["contact_signature"]!=digest(DATA/"condex_inputs.json"):raise ValueError("Changed inputs")
    with source.open() as f:
        inputs={(r["id"],r["profile"]):r for r in map(json.loads,f)}
    if len(inputs)!=s["n"]:raise ValueError("Repeated query")
    return cfg,inputs,s["sha256"]

def distinct(c):
    return len(c["anchors"])==len(set(c["anchors"]))

def aggregate(rows):
    table=[]
    for name in sorted(set(r["method"] for r in rows)):
        methods=[r for r in rows if r["method"]==name]
        for session in ["all"]+sorted(set(r["session"] for r in rows)):
            for kind in ["all","top","leg"]:
                for p in ["all","PPP","PPPP"]:
                    a=[r for r in methods if (kind=="all" or r["kind"]==kind) and (p=="all" or r["profile"]==p) and
                       (session=="all" or r["session"]==session)]
                    if not a:continue
                    g=[r for r in a if r["x1_applicable"]]
                    table.append(dict(method=name,session=session,kind=kind,profile=p,n=len(a),
                        distinct_times=len(set((s["session"],s["st"],s["target"]) for s in a)),
                        unique_anchors=sum(r["unique"] for r in a),feasible=sum(r["rho"] is not None for r in a),
                        positive=sum((r["rho"] or 0)>1.e-6 for r in a),
                        near=sum(r["within10"] for r in a),near_feasible=sum(r["within10"] and r["rho"] is not None for r in a),
                        avg_rho=fmean(r["rho"] or 0. for r in a),median_rho=median(r["rho"] or 0. for r in a),
                        mean_distance_mm=fmean(r["mean_mm"] for r in a),median_max_mm=median(r["max_mm"] for r in a),
                        x1_n=len(g),x1_possible=sum(r["x1_rho"] is not None for r in g),
                        x1_avg_rho=fmean(r["x1_rho"] or 0. for r in g) if g else None))
    return table

def compare(rows):
    table=[]
    for base,treatment in [("original","tro"),("original","tro_net2"),("original_beam","tro_beam"),("original_lp","tro_lp")]:
        b={(r["id"],r["profile"]):r for r in rows if r["method"]==base}
        t={(r["id"],r["profile"]):r for r in rows if r["method"]==treatment}
        if not b.keys()==t.keys():raise ValueError("Unpaired trial")
        for p in ("all","PPP","PPPP"):
            for kind in ("all","top","leg"):
                for subset in ["all","no_zero_force","unique_object_time","261209_S1A2"]:
                    keys=[k for k in b if (kind=="all" or b[k]["kind"]==kind) and (p=="all" or k[1]==p)]
                    if subset=="unique_object_time":
                        by_time={}
                        for k in keys:
                            s=b[k];by_time.setdefault((s["session"],s["target"],s["st"],k[1]),k)
                        keys=list(by_time.values())
                    elif subset=="no_zero_force":keys=[k for k in keys if b[k]["zero_force_count"]==0]
                    elif subset!="all":keys=[k for k in keys if b[k]["session"]==subset]
                    if not keys:continue
                    diff=np.array([(t[k]["rho"] or 0)-(b[k]["rho"] or 0) for k in keys])
                    d=np.array([t[k]["max_mm"]-b[k]["max_mm"] for k in keys])
                    row=dict(before=base,after=treatment,profile=p,kind=kind,subset=subset,n=len(keys),
                      baseline=fmean(b[k]["rho"] or 0 for k in keys),proposed=fmean(t[k]["rho"] or 0 for k in keys),
                      delta=diff.mean(),up=int((diff>1.e-6).sum()),down=int((diff< -1.e-6).sum()),tie=int((np.abs(diff)<=1.e-6).sum()),
                      distance_improved=int((d< -1.e-3).sum()),distance_worse=int((d>1.e-3).sum()),
                      near_before=sum(b[k]["within10"] for k in keys),near_after=sum(t[k]["within10"] for k in keys))
                    table.append(row)
    return table

def evaluate(adaptive=False,clear_surface=False):
    folder=OUT/surface_name(adaptive,clear_surface)
    cfg,by,signature=checked_source(folder)
    task=cfg["tro"]["task"]
    trials=[];output=[];count=0;solves=0
    start=time.monotonic()
    matched=Counter()
    dst=folder/"verified.jsonl"
    with dst.with_suffix(".tmp").open("w") as stream:
        for e,n,ts,obs in eligible_cases(adaptive,clear_surface):
            tag=key_name(e,n)
            gravity=x1_task(e,n,obs["pose"])[0] if e["session"]=="261209_S1A2" else None
            for p in ("PPP","PPPP"):
                if compatible(ts[0],p)!="eligible":continue
                r=by.pop((tag,p))
                if r["surface"]!=obs["meta"]["surface"]:raise ValueError("Wrong surface")
                q=condition(obs,task,p)
                methods=r.pop("methods")
                if methods["tro_net2"][0]["part"]!=methods["original"][0]["part"]:raise ValueError("Different Net1")
                budget=min(len(methods[k]) for k in ("original_beam","tro_beam"))
                if not 1<=budget<=8:raise ValueError("Invalid budget")
                matched[budget]+=1
                evaluated={};memo={}
                def evaluate_c(c,load,t):
                    key=(load,tuple(c["anchors"]))
                    if key not in memo:
                        memo[key]=score(q,c["anchors"],t,c["part"]) if distinct(c) else None
                    return memo[key]
                for name,seq in methods.items():
                    candidates=seq[:budget] if name.endswith("_beam") else seq
                    checked=[]
                    for c in candidates:
                        ownership=np.array(c["part"])[q["slot"]]
                        if set(ownership)!=set(range(len(p))):raise ValueError("Region mismatch")
                        checked.append(dict(c,rho=evaluate_c(c,"pilot",task)))
                    evaluate=[(name,0)]
                    if name.endswith("_beam"):
                        i=max(range(len(checked)),key=lambda i:checked[i]["rho"] if checked[i]["rho"] is not None else -1.)
                        evaluate.append((name.replace("_beam","_lp"),i))
                    for k,index in evaluate:
                        c=checked[index]
                        res=solution(e,ts,q,c,False)
                        np.testing.assert_allclose(max(g["distance_mm"] for g in res["groups"]),c["max_distance_mm"],atol=.0003)
                        x1=evaluate_c(c,"x1",gravity) if gravity else None
                        evaluated[k]=dict(selected=res,index=index,rho=c["rho"],x1_rho=x1,unique=distinct(c))
                        if not k.endswith("_lp"):evaluated[k]["checked"]=checked
                        trials.append({**{l:r[l] for l in ("id","session","st","phase","target","kind","profile","side","zero_force_count")},
                            "method":k,"tested":len(checked) if k.endswith("_lp") else 1,"winner":index,
                            "anchors":" ".join(map(str,c["anchors"])),"unique":distinct(c),"rho":c["rho"],"within10":res["within10"],
                            "mean_mm":res["mean_mm"],"max_mm":res["max_mm"],"x1_applicable":gravity is not None,"x1_rho":x1})
                row=dict(r,results=evaluated,matched_beam=budget)
                stream.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
                count+=1;solves+=len(memo)
                if count==1 or count%30==0:print(count,tag,p,solves,round(time.monotonic()-start,1),flush=True)
            stream.flush()
    if by:raise ValueError("Missing cases")
    dst.with_suffix(".tmp").replace(dst)
    write_csv(folder/"trial-metrics.csv",trials)
    summary=aggregate(trials)
    write_csv(folder/"point-summary.csv",summary)
    write_csv(folder/"paired.csv",compare(trials))
    for r in summary:
        if r["kind"]==r["profile"]==r["session"]=="all":
            print(r["method"],r["n"],r["feasible"],r["near"],r["near_feasible"],round(r["avg_rho"],4),round(r["median_max_mm"],2),r["x1_possible"])
    save_json(folder/"verified.json",dict(source=signature,n=count,sha256=digest(dst),num_score_keys=solves,
             trials_sha256=digest(folder/"trial-metrics.csv"),matched_budget=matched,elapsed_s=time.monotonic()-start))
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adaptive",action="store_true")
    parser.add_argument("--clear-surface",action="store_true")
    evaluate(**vars(parser.parse_args()))
