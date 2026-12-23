"""Paired audit on frozen predictions. Each unit is a (session, frame, object, group count)."""
import json
from functools import lru_cache
from statistics import fmean,median
from collections import defaultdict
import numpy as np
from .common import RUN,DATA,save_json,digest
from .tables import write_csv
BASE=RUN/"condex"
AXES={"px":[1,0,0],"nx":[-1,0,0],"py":[0,1,0],"ny":[0,-1,0],"pz":[0,0,1],"nz":[0,0,-1]}

def read(path,manifest):
    if digest(path)!=manifest["sha256"]:raise ValueError("Changed input "+str(path))
    with path.open() as fp:yield from map(json.loads,fp)

@lru_cache(None)
def trials(surface,experiment):
    root=BASE/surface/experiment
    s=json.loads((root/"summary.json").read_text())
    cfg=s["config"]
    if cfg["source_sha256"]!=digest(root.parent/(cfg["source"]+".jsonl")):
        raise ValueError("Wrong source")
    out=defaultdict(dict)
    for r in read(root/"results.jsonl",s):
        a=r.pop("report")
        if a:
            if a["axis"]!=cfg.get("axis",[1.,0.,0.]) or a["command_push_n"]!=cfg["push_n"]:raise ValueError("Wrong load")
            g=2 if a["gripper_part"] else 0
            force=a["peak_normal_force_n"]
            ok=(a["time_s"]>=2.-.5*cfg["dt"] and a["max_mm"]<=10 and a["max_deg"]<=10 and
                a["all_contacts_fraction"]>=.8 and a["last_all_contacts_fraction"]>=.8 and not a["unexpected"] and
                not a["interference"] and a["clear_start_ok"] and a["initial_penetration_mm"]<.01 and
                max(force[:g],default=0)<=60 and sum(force[:g])<=80 and max(force[g:],default=0)<=10)
            if ok!=r["strict"]:raise ValueError("Wrong verdict "+str(r))
        key=r["id"],r["profile"]
        dst=out[r["method"]]
        if key in dst:raise ValueError("Repeated dynamic trial")
        dst[key]=r
    if set(out)!=set(cfg["methods"]) or not out:raise ValueError("Missing methods")
    reference=next(iter(out.values()))
    if any(set(g)!=set(reference) for g in out.values()):raise ValueError("Unpaired cases")
    return cfg,out

def paired(aa,bb,condition=lambda a,b:True):
    if set(aa)!=set(bb):raise ValueError("Different sample sets")
    pairs=[(aa[k],bb[k]) for k in aa if condition(aa[k],bb[k])]
    keep=lambda g:sum(g(a,b) for a,b in pairs)
    return dict(n=len(pairs),clean_original=keep(lambda a,b:a["clean"]),clean_current=keep(lambda a,b:b["clean"]),
        original=keep(lambda a,b:a["strict"]),current=keep(lambda a,b:b["strict"]),
        both=keep(lambda a,b:a["strict"] and b["strict"]),
        only_original=keep(lambda a,b:a["strict"] and not b["strict"]),
        only_current=keep(lambda a,b:b["strict"] and not a["strict"]),
        neither=keep(lambda a,b:not a["strict"] and not b["strict"]),
        near_original=keep(lambda a,b:a["near_strict"]),near_current=keep(lambda a,b:b["near_strict"]))

def dynamics(surfaces):
    table=[]
    for s in surfaces:
        for name in ["free","gripper","gravity","half","runtime","matched","near","x1rank"]:
            if not (BASE/s/name/"summary.json").exists():continue
            cfg,by=trials(s,name)
            for old,new in [("original","tro"),("original","tro_net2"),("original_lp","tro_lp"),("original_beam","tro_beam")]:
                if new not in by:continue
                for k in ["all","leg","top"]:
                    for p in ["all"]+sorted({r[1] for r in by[old]}):
                        for subset in ["all","both_clean"]:
                            def cond(a,b):
                                return (k=="all" or a["kind"]==k) and (p=="all" or a["profile"]==p) and (
                                     subset=="all" or (a["clean"] and b["clean"]))
                            stats=paired(by[old],by[new],cond)
                            if not stats["n"]:continue
                            table.append(dict(surface=s,experiment=name,old=old,new=new,kind=k,profile=p,subset=subset,
                                    push_n=cfg["push_n"],dt=cfg["dt"],**stats))
    write_csv(BASE/"mujoco-pairs.csv",table)
    return table

def directional(surfaces):
    table=[];cases=[]
    for surface,force in [(s,f) for s in surfaces for f in (1,2,5)]:
        dirs={}
        for axis,vec in AXES.items():
            name=("free" if axis=="px" else axis) if force==5 else f"amp{force}_{axis}"
            if not (BASE/surface/name/"summary.json").exists():continue
            cfg,by=trials(surface,name)
            if cfg["push_n"]!=force or cfg.get("axis",[1,0,0])!=vec:raise ValueError("Applied forces")
            dirs[axis]=[{k:r for k,r in by[m].items() if r["kind"]=="leg"}for m in ("original","tro")]
        if set(dirs)!=set(AXES):continue
        for a,v in dirs.items():
            for i,d in enumerate(v):
                for key,r in d.items():
                    if r["prepush"]!=dirs["px"][i][key]["prepush"]:raise ValueError("Prepush inconsistency")
                    cases.append(dict(surface=surface,force=force,axis=a,method=r["method"],id=r["id"],profile=r["profile"],passed=r["strict"]))
        strict=[]
        for i,d in enumerate(dirs["px"]):
            strict.append({k:dict(r,strict=all(v[i][k]["strict"] for v in dirs.values()),
                        near_strict=all(v[i][k]["near_strict"] for v in dirs.values())) for k,r in d.items()})
        for a,v in [*dirs.items(),("all_six",strict)]:
            for p in ("all","PPP","PPPP"):
                for sub in ["all","both_clean"]:
                    z=paired(*v,lambda x,y: (p=="all" or x["profile"]==p) and
                           (sub=="all" or (x["clean"] and y["clean"])))
                    table.append(dict(surface=surface,force=force,direction=a,profile=p,subset=sub,**z))
    if table:
        write_csv(BASE/"directions.csv",table)
        write_csv(BASE/"directions-long.csv",cases)
    return table
def descriptive(surfaces):
    clear=DATA/"tip_clear"
    probe=json.loads((clear/"index.json").read_text())["objects"]
    lookup={}
    for name in ("leg","top"):
        p=clear/(name+"_probe.npz")
        if digest(p)!=probe[name]["probes"]:raise ValueError("Changed probes")
        with np.load(p) as z:lookup[name]=z["code"].copy()
    summary=[]
    access=[];paired_rows=[]
    for s in surfaces:
        root=BASE/s
        records=read(root/"verified.jsonl",json.loads((root/"verified.json").read_text()))
        all_rows=defaultdict(list)
        for q in records:
            row={k:q[k] for k in ("id","session","st","kind","profile","zero_force_count")}
            by={}
            for m,r in q["results"].items():
                sol=r["selected"]
                bad=[]
                if s=="fixed":
                    for g in sol["groups"]:
                        code=int(lookup[q["kind"]][g["anchor"]])
                        if code:
                            bad.append(g["anchor"])
                            access.append(dict(**row,method=m,anchor=g["anchor"],reason=code,
                                mesh_height_mm=1000*g["mesh_xyz_m"][2]))
                valid=(not bad) if s=="fixed" else None
                metrics=dict(rho=r["rho"] or 0.,feasible=r["rho"] is not None,near=sol["within10"],
                        mean=sol["mean_mm"],worst=sol["max_mm"],eligible=valid)
                by[m]=metrics
                all_rows[m].append(dict(**row,**metrics))
            old=by["original"];new=by["tro"]
            paired_rows.append(dict(surface=s,**row,
                **{prefix+"_"+name:value for prefix,it in [("original",old),("current",new)] for name,value in it.items()},
                delta_rho=new["rho"]-old["rho"],delta_worst_mm=new["worst"]-old["worst"]))
        for m,rows in all_rows.items():
            for kind in ("all","top","leg"):
                for p in ("all","PPP","PPPP"):
                    g=[r for r in rows if kind in ("all",r["kind"]) and p in ("all",r["profile"])]
                    if not g:continue
                    margin=lambda key:fmean(x["rho"] if x[key] else 0. for x in g)
                    valid=s=="fixed"
                    summary.append(dict(surface=s,method=m,kind=kind,profile=p,n=len(g),
                        unique_times=len({(x["session"],x["st"]) for x in g}),
                        available=sum(x["feasible"]for x in g),near=sum(x["near"]for x in g),
                        both=sum(x["near"] and x["feasible"]for x in g),
                        avg_rho=fmean(x["rho"]for x in g),median_rho=median(x["rho"]for x in g),
                        median_max_mm=median(x["worst"]for x in g),mean_mm=fmean(x["mean"] for x in g),
                        rho_near_zero_else=margin("near"),
                        valid_tip_sites=sum(x["eligible"] for x in g) if valid else None,
                        rho_sites_zero_else=margin("eligible") if valid else None))
    write_csv(BASE/"comparison.csv",summary)
    write_csv(BASE/"matched-cases.csv",paired_rows)
    write_csv(BASE/"excluded-points.csv",access)
    return summary

def main():
    surfaces=[s for s in ["fixed","adaptive","clear"] if (BASE/s/"verified.json").exists()]
    summary=descriptive(surfaces);table=dynamics(surfaces);directions=directional(surfaces)
    for k in table:
        if k["new"]=="tro" and k["profile"]==k["kind"]==k["subset"]=="all":
            print(k["surface"],k["experiment"],k["n"],k["original"],k["current"])
    for k in directions:
        if k["profile"]==k["subset"]=="all":
            print(k["surface"],k["force"],k["direction"],k["original"],k["current"])
    save_json(BASE/"tables.json",dict(surfaces=surfaces,summary=summary,dynamics=table,directions=directions))
if __name__=="__main__":main()
