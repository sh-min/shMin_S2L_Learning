"""Re-rank the already verified network shortlist by the full-scale static task.

The prior ranking, network predictions and check budgets are immutable. Do not
report the changed load as a new result for the pilot.
"""
from collections import Counter
import json
import argparse
import numpy as np
from .common import RUN,digest,save_json
from .scenes import cases,key_name,observation_pair,load_sites
from .gravity import x1_task
from .infer import solution
from contactnet.pinch import query
from contactnet.teacher import score

def recheck(mode="enriched",session="261209_S1A2",dest=None):
    folder=RUN/mode
    path=folder/"predictions.jsonl"
    source=digest(path)
    margin=RUN/"mujoco/loads"/mode/session/"margin.json"
    results=json.loads(margin.read_text())
    if results["source"]!=source or source!=json.loads((folder/"summary.json").read_text())["sha256"]:
        raise ValueError("Stale shortlist")
    config=json.loads((folder/"config.json").read_text())
    if config["profiles"]!=["GPP","GPPP"]:raise ValueError("Expected mixed sites")
    old={(r["id"],r["profile"]):r for r in map(json.loads,path.open()) if r["session"]==session}
    by_key={(t["id"],t["profile"]):t for t in results["rows"]}
    target=RUN/(dest or ("gravity_"+mode))
    target.mkdir(exist_ok=True,parents=True)
    final=target/"predictions.jsonl"
    meta=dict(config,session=session,source=source,margin=digest(margin),task="x1_COM_gravity",mode=mode,
        search="reuse_fixed_shortlist",first_raw_task="pilot_object_fixed_1N")
    if (target/"config.json").exists() and json.loads((target/"config.json").read_text())!=meta:
        raise ValueError("Choose another target")
    sites=load_sites()
    counts=Counter()
    seen=set()
    with final.with_suffix(".tmp").open("w") as f:
        for e,n,ts in cases():
            if e["session"]!=session or n=="box":continue
            obs,pair=observation_pair(e,n,ts,sites,True,"adaptive_top" in config)
            for p in config["profiles"]:
                k=(key_name(e,n),p)
                r=old[k].copy()
                if "checked" in r:
                    seen.add(k)
                    g=by_key[k]
                    task,mass,com=x1_task(e,n,obs["pose"])
                    if g["task"]!=task or g["source"]!=r["winner"]:raise ValueError(k)
                    q=query(obs,task,p,pair)
                    checked=[dict(c, pilot_rho=c["rho"],rho=v) for c,v in zip(r["checked"],g["scores"],strict=True)]
                    best=max((i for i,c in enumerate(checked) if c["rho"] is not None),key=lambda i:checked[i]["rho"],default=None)
                    if best!=g["best"]:raise ValueError(k)
                    selected=solution(e,ts,q,checked[best if best is not None else 0],True)
                    if best is not None:
                        c=checked[best]
                        np.testing.assert_allclose(score(q,c["anchors"],task,c["part"]),c["rho"],atol=1.e-6)
                    r.update(status="supported" if best is not None else "no_equilibrium",selected=selected,
                        pilot_winner=r["winner"],pilot_rho=r["rho"],winner=best,checked=checked,
                        near_supported=best is not None and selected["within10"],
                        rho=None if best is None else checked[best]["rho"],mass_kg=mass,com_m=com.tolist(),task=task)
                counts[r["kind"]+"_"+p+"_"+r["status"]]+=1
                f.write(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n")
    if seen!=set(by_key):raise ValueError("Mismatch in rechecked keys")
    final.with_suffix(".tmp").replace(final)
    save_json(target/"config.json",meta)
    save_json(target/"summary.json",dict(predictions=len(seen),counts=counts,sha256=digest(final)))
    print(target,counts)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",default="enriched")
    p.add_argument("--session",default="261209_S1A2")
    p.add_argument("--dest")
    recheck(**vars(p.parse_args()))
