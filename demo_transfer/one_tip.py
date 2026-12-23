"""Matched single-site perturbation in two observed leg poses.

Each trial starts from scratch. Only one tip translates along the same planar
face. The interpolation is a diagnostic intervention and never an input to a
network. The ConDexScale reference is always evaluated at its own four sites.
"""
import argparse,json,time
from copy import deepcopy
from pathlib import Path
import numpy as np
import mujoco as mj
from .common import RUN,DATA,digest,save_json,save_npz
from .condex_tables import BASE,read
from .condex_mujoco import query,reduce_result
from .mj_run import run
from .mj_scene import build,clear_start
from .mj_replay import replay
from .tables import write_csv

DIR=BASE/"one-tip"
MOV=RUN/"mujoco/one-tip"
SOURCE=BASE/"clear"
KEYS={6:"261209_S1A2_K06_leg4",31:"261209_S1A2_K31_leg2"}
SYSTEM={-1:"original",0:"focused",10:"tro"}
LEVELS=[float(i)/2 for i in range(21)]
DT=.0005

def cases():
    cfg=json.loads((SOURCE/"steps.json").read_text())
    by={r["id"]:r for r in read(SOURCE/"steps.jsonl",cfg) if r["id"] in KEYS.values() and r["profile"]=="PPPP"}
    if set(by)!=set(KEYS.values()):raise ValueError("Missing condition")
    return {k:by[key] for k,key in KEYS.items()}

def changed(r):
    u,v=[r["results"][m]["selected"]["groups"] for m in ("focused","tro")]
    delta=[i for i,(a,b) in enumerate(zip(u,v,strict=True)) if a["anchor"]!=b["anchor"]]
    if len(delta)!=1:raise ValueError("Expected only one changed tip")
    j=delta[0]
    for i,(a,b) in enumerate(zip(u,v)):
        if a["world_normal"]!=b["world_normal"] or (i!=j and a["world_xyz_m"]!=b["world_xyz_m"]):
            raise ValueError("Changed normal or additional site")
    return j,u[j],v[j]

def planar(points):
    """Check all slider positions against actual mesh triangles, not just a box."""
    with np.load(DATA/"draw/leg.npz") as z:tri=z["v"][z["f"].astype(int)].astype(float)
    tri=tri.reshape(-1,3,3)
    for q in points:
        for a,b,c in tri:
            x=np.stack((b-a,c-a),axis=1)
            w=np.linalg.lstsq(x,q-a,rcond=None)[0]
            if w.min()>=-1.e-6 and w.sum()<=1.000001 and np.linalg.norm(x@w-(q-a))<2e-7:break
        else:raise ValueError(("Position outside mesh face",q))

def move(r,i):
    if i in SYSTEM:return query(r,SYSTEM[i])
    if not 0<i<10:raise ValueError("Bad interpolation")
    j,a,b=changed(r)
    new=deepcopy(query(r,"focused"))
    g=new["selected"]["groups"][j]
    for k in ["world_xyz_m","mesh_xyz_m","session_ue_cm"]:
        g[k]=((1-i/10)*np.array(a[k])+(i/10)*np.array(b[k])).tolist()
    for k in ("anchor","regions","source_slots","distance_mm","index_in_mesh_samples"):g.pop(k,None)
    new["selected"].update(within10=None,max_mm=None,mean_mm=None)
    new.update(rho=None,x1_rho=None)
    return new

def trace_pack(m,d,values,tips,body):
    n=len(values["time"])
    ids=np.unique(np.r_[np.arange(0,n,20),n-1])
    poses=[]
    for k in ids:
        d.qpos[:]=values["qpos"][k]
        d.qvel[:]=values["qvel"][k]
        d.ctrl[:]=values["ctrl"][k]
        mj.mj_forward(m,d)
        obj=d.body(body)
        if np.linalg.norm(obj.xipos-values["com"][k,0])>1.e-7:raise ValueError("Inconsistent trajectory")
        poses.append(np.r_[values["time"][k],values["mm"][k,0],values["deg"][k,0],values["push_n"][k],
            values["force"][k],obj.xpos,obj.xquat,obj.xipos,*[d.body(tip).xpos for tip in tips]])
    return np.array(poses,dtype=np.float32)

def trial(r,i,force,dt=DT,model=None):
    item=move(r,i)
    desc=f"K{r['k']:02d}"
    method=SYSTEM.get(i,"intervention")
    p=MOV/desc/method if force==5 and i in SYSTEM and dt==DT else None
    sim,v=run("one-tip/"+method,r["id"],r["profile"],row=item,control="all",load="gravity",
              push=force,clear=True,exact=True,dt=dt,folder=p)
    result=reduce_result(dict(r,results={method:item}),method,sim)
    if not result["clean"] or sim["object_driven"]:raise ValueError("Invalid start")
    if p:
        rr=replay(p)
        if not rr["close"]:raise ValueError("Recorded motion not reproducible")
        save_json(p/"recheck.json",rr)
    out=dict(k=r["k"],location=i,command_n=force,dt=dt,**result)
    if model is not None:
        m,d,meta=model
        states=trace_pack(m,d,v,meta["tips"],meta["bodies"][0])
        out["frames"]=len(states)
        path=DIR/("K%02d"%r["k"])/(f"{i+1:02d}_{int(force*2):02d}.npz")
        save_npz(path,states=states)
        out.update(trace=str(path.relative_to(DIR)),sha256=digest(path))
    return out

def model_for(r,i):
    m,d,xml,meta=build(move(r,i))
    clear_start(m,d,xml,meta)
    return m,d,meta

def grid(k):
    r=cases()[k];j,a,b=changed(r)
    delta=np.subtract(b["world_xyz_m"],a["world_xyz_m"])
    planar(np.linspace(a["mesh_xyz_m"],b["mesh_xyz_m"],11))
    dist=float(np.linalg.norm(delta)*1000)
    folder=DIR/f"K{k:02d}"
    folder.mkdir(exist_ok=True,parents=True)
    config=dict(k=k,id=r["id"],index=j,distance_mm=dist,delta=delta.tolist(),levels=LEVELS,dt=DT,positions=11,
           start=a,end=b,source=digest(SOURCE/"steps.jsonl"),world_normals={str(i):[g["world_normal"] for g in move(r,i)["selected"]["groups"]] for i in SYSTEM})
    if (folder/"settings.json").exists() and config!=json.loads((folder/"settings.json").read_text()):raise ValueError("Mismatched grid")
    save_json(folder/"settings.json",config)
    path=folder/"grid.jsonl"
    done={}
    if path.exists():
        with path.open() as f:
            for z in map(json.loads,f):
                if digest(DIR/z["trace"])!=z["sha256"]:raise ValueError("Grid trace changed")
                done[z["location"],z["command_n"]]=z
    start=time.monotonic()
    print(k,j,dist,len(done),"cached",flush=True)
    with path.open("a") as fp:
        # Save predictions first, then each counterfactual. Same grid in both cases.
        order=[-1,0,10,*range(1,10)]
        for i in order:
            model=model_for(r,i)
            for force in [5.,*[f for f in LEVELS if f!=5.]]:
                if (i,force) in done:continue
                z=trial(r,i,force,model=model)
                done[i,force]=z
                fp.write(json.dumps(z,separators=(",",":"),allow_nan=False)+"\n")
                fp.flush()
                if force==5:print(k,i,force,z["strict"],round(z["max_mm"],2),round(z["max_deg"],2),flush=True)
            print(k,i,len(done),[f for f in LEVELS if done[i,f]["strict"]],round(time.monotonic()-start,1),flush=True)
    if len(done)!=len(LEVELS)*12:raise ValueError("Incomplete grid")
    rows=[done[i,f] for i in range(-1,11) for f in LEVELS]
    half=[trial(r,i,5.,DT/2) for i in SYSTEM]
    write_csv(folder/"grid.csv",rows)
    write_csv(folder/"half-step.csv",half)
    levels=[]
    for i in range(-1,11):
        passed=[f for f in LEVELS if done[i,f]["strict"]]
        streak=[]
        for f in LEVELS:
            if f not in passed:break
            streak.append(f)
        levels.append(dict(index=i,method=SYSTEM.get(i,"intervention"),mm=None if i<0 else i*dist/10,
            passed_at_five=done[i,5.]["strict"],n_pass=len(passed),highest_consecutive_n=max(streak,default=None),
            monotone=passed==streak,passing_forces=" ".join(str(s) for s in passed)))
    write_csv(folder/"levels.csv",levels)
    save_json(folder/"report.json",dict(config=config,grid=digest(path),n=len(rows),half=half,levels=levels))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("k",type=int,choices=list(KEYS))
    grid(parser.parse_args().k)
