"""Evaluate full-size gravity and world-axis disturbances about the actual x1 COM."""
from functools import lru_cache
from pathlib import Path
import json,zipfile,xml.etree.ElementTree as ET
from copy import deepcopy
import argparse
import numpy as np
from contactnet.pinch import task_for,query
from contactnet.teacher import score,validate,condition
from .common import RUN,SOURCE,digest,save_json
from .scenes import observation_pair,load_sites,key_name,cases
from .tables import write_csv

@lru_cache(maxsize=1)
def s1_inertia():
    with zipfile.ZipFile(SOURCE/"demo_share_261209.zip") as z:
        root=ET.fromstring(z.read("demo_share_261209/assets/mujoco/scene_real_x1.xml"))
    bodies={}
    for n in ["top","leg1","leg2","leg3","leg4"]:
        elem=root.find(".//body[@name='"+n+"']/inertial")
        bodies[n]=(float(elem.get("mass")),np.fromstring(elem.get("pos"),sep=" "))
    return bodies

def x1_task(e,n,T,push=0.):
    """Transform world forces and their COM moments to the surface-origin object frame."""
    mass,local=s1_inertia()[n]
    obj_from_mesh=np.linalg.inv(T)@np.array(e["world_from_mesh"][n])
    com=obj_from_mesh[:3,:3]@local+obj_from_mesh[:3,3]
    F=T[:3,:3].T
    mapping=np.vstack([np.cross(com,F.T).T,F])
    base=task_for("hot3d")
    base.update(name="full_size_gravity_world_force_box",w_ext=(mapping@np.array([push,0.,-9.81*mass])).tolist(),
                ED=mapping.tolist())
    validate(base)
    return base,mass,com

def evaluate(mode,session):
    path=RUN/mode/"predictions.jsonl"
    if digest(path)!=json.loads((path.parent/"summary.json").read_text())["sha256"]:raise ValueError("Stale output")
    config=json.loads((path.parent/"config.json").read_text())
    mixed="G" in config["profiles"][0]
    sites=load_sites() if mixed else None
    raw={(r["id"],r["profile"]):r for r in map(json.loads,path.open()) if r["session"]==session}
    output=[]
    control=[]
    for e,n,ts in cases():
        if e["session"]!=session or n=="box":continue
        obs,pair=observation_pair(e,n,ts,sites,mixed,"adaptive_top" in config)
        if obs is None:continue
        task,mass,com=x1_task(e,n,obs["pose"])
        lateral,_,_=x1_task(e,n,obs["pose"],5.)
        tag=key_name(e,n)
        for p in config["profiles"]:
            r=raw[tag,p]
            if not "checked" in r:continue
            q=query(obs,task,p,pair) if mixed else condition(obs,task,p)
            scores=[score(q,c["anchors"],task,c["part"]) for c in r["checked"]]
            best=max((i for i,x in enumerate(scores) if x is not None),key=scores.__getitem__,default=None)
            original=r["winner"]
            def at_push(idx):
                if idx is None:return None
                c=r["checked"][idx]
                return score(q,c["anchors"],lateral,c["part"])
            chosen=scores[original] if original is not None else None
            cp=at_push(original) if chosen is not None else None
            bp=at_push(best) if best!=original else cp
            output.append(dict(mode=mode,id=tag,kind=r["kind"],profile=p,st=r["st"],mass_kg=mass,
                           original_rho=r["rho"],original_index=original,gravity_rho=chosen,
                           chosen_gravity_feasible=chosen is not None,chosen_with_push=cp is not None,
                           best_index=best,best_gravity_rho=scores[best] if best is not None else None,
                           any_gravity_feasible=best is not None,best_with_push=bp is not None,
                           checked=len(scores),weight_n=9.81*mass,com_x=com[0],com_y=com[1],com_z=com[2]))
            control.append(dict(id=tag,profile=p,task=task,scores=scores,source=original,best=best))
    folder=RUN/"mujoco/loads"/mode/session
    folder.mkdir(exist_ok=True,parents=True)
    write_csv(folder/"gravity.csv",output)
    save_json(folder/"margin.json",dict(source=digest(path),rows=control))
    for t in ("top","leg"):
        for p in config["profiles"]:
            a=[x for x in output if x["profile"]==p and x["kind"]==t]
            print(mode,t,p,len(a),*[sum(x[k] for x in a) for k in
                 ("chosen_gravity_feasible","any_gravity_feasible","chosen_with_push","best_with_push")],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("modes",nargs="+")
    p.add_argument("--session",default="261209_S1A2")
    a=p.parse_args()
    for mode in a.modes:evaluate(mode,a.session)
