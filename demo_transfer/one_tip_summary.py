"""Verify all 504 independent trials and align the two examples with the full cohort."""
import json
import numpy as np
from .common import digest,save_json
from .tables import write_csv
from .one_tip import DIR,MOV,SOURCE,KEYS,SYSTEM,DT,LEVELS,cases,changed,planar
from .condex_tables import trials, paired

def compare():
    first,baseline=trials("clear","free")
    second,stages=trials("clear","stage5")
    for cfg in [first,second]:
        if not (cfg["load"]=="gravity" and cfg["push_n"]==5 and cfg["dt"]==DT and cfg.get("axis",[1,0,0])==[1,0,0]
                and cfg["tip_norm"] is None and cfg["clear"] and cfg["force_servo"]):
            raise ValueError("Invalid arm")
    pool={**baseline,**stages}
    rows=[]
    records=[]
    for suffix in ("","_lp"):
        keys=[s+suffix for s in SYSTEM.values()]
        for m in keys:
            cohort=pool[m]
            if len(cohort)!=108 or set(cohort)!=set(pool["original"]):raise ValueError("Wrong cohort")
            for kind in ["all","leg","top"]:
                for profile in ["all","PPP","PPPP"]:
                    subset=[r for r in cohort.values() if (kind=="all" or r["kind"]==kind) and (profile=="all" or r["profile"]==profile)]
                    rows.append(dict(method=m,kind=kind,profile=profile,n=len(subset),
                                    **{s:sum(r[s] for r in subset) for s in ["clean","prepush","pose_hold","strict","near_strict"]}))
            for a in keys:
                if a==m:continue
                for kind in ["all","leg","top"]:
                    records.append(dict(method_a=a,method_b=m,kind=kind,
                            **paired(pool[a],cohort,lambda x,y:kind=="all" or x["kind"]==kind)))
    write_csv(DIR/"scorecard.csv",rows)
    write_csv(DIR/"pairs.csv",records)
    write_csv(DIR/"cases.csv",[dict(id=key[0],profile=key[1],kind=pool["original"][key]["kind"],
            **{m+"_"+col:pool[m][key][col] for m in SYSTEM.values() for col in ("strict","near_strict","rho","gravity_rho","first_exit","max_mm","max_deg","on","max_distance_mm")})
            for key in sorted(pool["original"])])
    return pool,rows,records

def verify(k,r,pool):
    folder=DIR/f"K{k:02d}"
    info=json.loads((folder/"report.json").read_text())
    cfg=info["config"]
    j,u,v=changed(r)
    if (j,u,v)!=(cfg["index"],cfg["start"],cfg["end"]) or cfg["source"]!=digest(SOURCE/"steps.jsonl"):
        raise ValueError("Targets changed")
    planar(np.linspace(u["mesh_xyz_m"],v["mesh_xyz_m"],11))
    if digest(folder/"grid.jsonl")!=info["grid"]:raise ValueError("Grid changed")
    with (folder/"grid.jsonl").open() as fp: rows=list(map(json.loads,fp))
    by={(x["location"],x["command_n"]):x for x in rows}
    if len(rows)!=252 or set(by)!={(i,f) for i in range(-1,11) for f in LEVELS}:raise ValueError("Missing or duplicate trials")
    for (i,f),x in by.items():
        if x["dt"]!=DT or not x["clean"] or x["id"]!=KEYS[k] or x["method"]!=SYSTEM.get(i,"intervention"):
            raise ValueError("Invalid trial")
        path=DIR/x["trace"]
        if digest(path)!=x["sha256"]:raise ValueError("Trace changed")
        with np.load(path) as z:t=z["states"]
        if (t.shape!=(x["frames"],30) or not np.isfinite(t).all() or np.any(np.diff(t[:,0])<=0) or
            not np.isclose(t[-1,0],x["end_s"]) or t[:,3].max()>f+.001 or
            not np.allclose(np.linalg.norm(t[:,11:15],axis=1),1,atol=1.e-5)):
            raise ValueError(("Trace mismatch",path))
        if (f in {float(a) for a in info["levels"][i+1]["passing_forces"].split()})!=x["strict"]:
            raise ValueError("Verdict mismatch")
    half={x["location"]:x for x in info["half"]}
    matched=[]
    for i,m in SYSTEM.items():
        x=by[i,5.]
        src=pool[m][KEYS[k],"PPPP"]
        if any(x[c]!=src[c] for c in ["strict","near_strict","max_mm","max_deg","first_exit","on","end_on","max_tip_n"]):raise ValueError("Primary reproduction mismatch")
        target=MOV/f"K{k:02d}"/m
        replay=json.loads((target/"recheck.json").read_text())
        result=json.loads((target/"result.json").read_text())
        if not replay["close"] or digest(target/"scene.xml")!=result["xml_sha256"] or digest(target/"trace.npz")!=result["trace_sha256"]:raise ValueError("Reintegration failed")
        if half[i]["dt"]!=DT/2 or half[i]["command_n"]!=5.:raise ValueError("Half-step mismatched")
        matched.append(dict(k=k,method=m,full=x["strict"],half=half[i]["strict"],max_qpos_error=replay["max_qpos_difference"],
             first_exit=x["first_exit"],half_first_exit=half[i]["first_exit"],max_mm=x["max_mm"],half_max_mm=half[i]["max_mm"]))
    return info,by,matched

def collect():
    pool,rows,records=compare()
    data={k:verify(k,r,pool) for k,r in cases().items()}
    checks=[x for info,by,lst in data.values() for x in lst]
    write_csv(DIR/"checks.csv",checks)
    selected=[r for r in rows if r["profile"]=="all" and r["kind"]=="all"]
    pairs=[r for r in records if r["kind"]=="leg" and r["method_b"]=="tro"]
    info=dict(sessions=["261209_S1A2"],cases=list(KEYS.values()),n=sum(len(v[1]) for v in data.values()),
              grid_hashes=[v[0]["grid"] for v in data.values()],trials=selected,leg_pairs=pairs,
              matched_5N=len(checks),half_step_same=sum(x["full"]==x["half"] for x in checks),
              max_qpos_replay_error=max(x["max_qpos_error"] for x in checks))
    save_json(DIR/"audit.json",info)
    return data,info
if __name__=="__main__":
    data,info=collect()
    print(json.dumps(info,indent=2))
