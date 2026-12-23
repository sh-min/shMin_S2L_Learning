"""Out-of-domain comparison check on the already designated HOT3D validation split.

At most one eligible observation per clip. No data here enters gradient updates.
The object and person intersections exclude all train and test IDs.
"""
import json,argparse,tarfile,time
from collections import Counter
import numpy as np
from .common import ROOT,RUN,LABELS,digest,save_json
from contactnet.data import split_paths,select_rows,clip,observation
from .tables import write_csv
BASE=RUN/"condex/hot3d_val"
HOT=ROOT/"processed/hot3d"
DATA=ROOT/"datasets/hot3d"

def config():
    with (ROOT/"runs/hot3d_study/mined/val.jsonl").open() as f:return json.loads(next(f))

def assignments(path,indices,which):
    """Subdivide each UmeTrack anatomical unit by its dominant skin weight."""
    from hot3d_preprocess.geometry import unit_ids
    with tarfile.open(path,"r:") as tar:
        for member in tar:
            if member.name=="__hand_shapes.json__":
                weights=np.asarray(json.load(tar.extractfile(member))["umetrack"]["dense_bone_weights"])
                break
        else:raise ValueError("No UmeTrack weights")
    if weights.shape[1]!=17:raise ValueError("Unexpected UmeTrack model")
    np.testing.assert_array_equal(unit_ids(weights)[indices],which)
    bones=weights[indices,2:].reshape(-1,5,3)
    codes=[]
    for label,b in zip(which,bones,strict=True):
        i=int(label)
        codes.append("palm" if i==5 else LABELS[i]+"_0"+str(1+int(b[i].argmax())))
    return codes

def prepare():
    from hot3d_preprocess.geometry import load_mesh
    cfg=config()
    split=cfg["split"]
    paths=split_paths(HOT,split["val_people"],split["test_people"])["val"]
    rows=[];counts=Counter()
    rng=np.random.default_rng(17)
    for rel in paths:
        path=HOT/rel
        data=clip(path)
        eligible=select_rows(data,True,split["val_objects"],"single-per-object",5,3)
        slots=data["active_mask"]
        ids=eligible[slots[eligible][:,[0,6]].any(1)]
        counts["val_clips"]+=1
        counts["single_rows"]+=len(eligible)
        counts["thumb_rows"]+=len(ids)
        if not len(ids):continue
        index=int(rng.choice(ids))
        oid=int(data["object_id"][index])
        who=str(data["participant_id"])
        if who not in split["val_people"] or oid not in split["val_objects"]:raise ValueError("Selection drift")
        if who in split["test_people"] or oid in split["test_objects"]:raise ValueError("Test leakage")
        sl=slice(*data["offsets"][index:index+2])
        with np.load(path) as z:
            segments=assignments((DATA/rel).with_suffix(".tar"),z["vertex_id"][sl],z["unit_id"][sl])
        active=np.flatnonzero(slots[index]).tolist()
        rows.append(dict(clip=rel,row=index,participant=who,sequence=str(data["sequence_id"]),object_id=oid,
            frame=int(data["frame_id"][data["frame_index"][index]]),active=active,segments=segments,sha=digest(path)))
        counts["PPP"]+=1
        counts["PPPP"]+=int(len(active)>=4)
        if len(rows)==1 or len(rows)%25==0:print("clips",len(rows),rel,flush=True)
    shapes={}
    for oid in sorted({r["object_id"] for r in rows}):
        path=DATA/"object_models"/f"obj_{oid:06d}.glb"
        m=load_mesh(path)
        com=m.center_mass
        if not np.isfinite(com).all() or np.any(com<m.bounds[0]) or np.any(com>m.bounds[1]):raise ValueError("Invalid CAD center")
        radius=np.linalg.norm(m.vertices-com,axis=1).max()
        surf=HOT/"objects"/f"obj_{oid:06d}.npz"
        with np.load(surf) as sq:
            if sq["object_xyz"].shape!=(2048,3) or np.max(np.linalg.norm(sq["object_xyz"]-com,axis=1))>radius+.00001:
                raise ValueError("Surface frame mismatch")
        shapes[str(oid)]=dict(radius_m=float(radius),center=com.tolist(),cad=digest(path),surface=digest(surf))
    BASE.mkdir(exist_ok=True,parents=True)
    save_json(BASE/"observations.json",dict(split=split,counts=dict(counts),seed=17,mode="single-per-object",
             stride=5,thumb=True,min_units=3,per_clip=1,shapes=shapes,observations=rows))
    print(counts,len({r["sequence"] for r in rows}),sorted(shapes),flush=True)

def examples():
    src=json.loads((BASE/"observations.json").read_text())
    if src["split"]!=config()["split"]:raise ValueError("Split drift")
    for oid,info in src["shapes"].items():
        if info["surface"]!=digest(HOT/"objects"/f"obj_{int(oid):06d}.npz"):
            raise ValueError("Surface changed")
    for z in src["observations"]:
        rel,row=z["clip"],z["row"]
        if z["sha"]!=digest(HOT/rel):raise ValueError("Updated observation")
        d=clip(HOT/rel)
        obs=observation(HOT,(rel,row))
        shape=src["shapes"][str(z["object_id"])]
        cad=dict(cad_center_mass=shape["center"],surface_centroid=[0.,0.,0.],radius_m=shape["radius_m"])
        xyz=d["contact_xyz"][slice(*d["offsets"][row:row+2])]
        t=dict(name="object_"+str(z["object_id"]),active=z["active"],surface_mesh_m=xyz.tolist())
        e=dict(world_from_mesh={t["name"]:obs["pose"].tolist()})
        yield z,e,t,obs,cad
def generate():
    import torch
    from contactnet.teacher import condition,proposals
    from contactnet.decoding import geometry
    from .condex_original import Original,compatible
    from .infer import model,PATHS
    torch.manual_seed(17)
    torch.use_deterministic_algorithms(True)
    settings=config()
    original=Original("cpu")
    net,_,task=model("round","cpu")
    checkpoint=torch.load(PATHS["round"][0],map_location="cpu",weights_only=True)
    if settings["task"]!=task or settings["split"]!=checkpoint["split"]:raise ValueError("Invalid model split")
    out=BASE/"blind.jsonl"
    runs=Counter()
    start=time.monotonic()
    with out.with_suffix(".tmp").open("w") as fp,torch.inference_mode():
        for z,e,t,obs,cad in examples():
            x=original.inputs(e,t,obs,segments=z["segments"],cad=cad)
            for p in ("PPP","PPPP"):
                if compatible(t,p)!="eligible":continue
                q=condition(obs,task,p)
                parts=proposals(q,8,3)
                rating=original.partitions(x,len(p))
                greedy=original.decode(x,*rating[0])[0]
                nohist=dict(q,inputs=dict(q["inputs"],history=np.zeros_like(q["inputs"]["history"])))
                methods=dict(original=greedy,tro=net.predict(q,parts,1,1)[0],
                       tro_net2=net.predict(q,[greedy["part"]],1,1)[0],
                       tro_nohistory=net.predict(nohist,parts,1,1)[0],
                       tro_net2_nohistory=net.predict(nohist,[greedy["part"]],1,1)[0])
                a=[];b=[]
                for cid,lp in rating[:2]:a.extend(original.decode(x,cid,lp,beam=4))
                a.sort(key=lambda c:-c["log_probability"])
                b=net.predict(q,parts,4,2)
                cap=min(len(a),len(b))
                if not 1<=cap<=8:raise ValueError("Invalid beam")
                geometry(q,list(methods.values())+a+b)
                pack=dict(meta=obs["meta"],profile=p,candidates={k:[v] for k,v in methods.items()},
                          active=len(t["active"]),side=x["side"])
                pack["candidates"].update(original_beam=a[:cap],tro_beam=b[:cap])
                fp.write(json.dumps(pack,separators=(",",":"),allow_nan=False)+"\n")
                runs[p]+=1
                if sum(runs.values())==1 or sum(runs.values())%20==0:print(runs,round(time.monotonic()-start,1),flush=True)
    out.with_suffix(".tmp").replace(out)
    save_json(BASE/"blind.json",dict(n=sum(runs.values()),profiles=runs,sha256=digest(out),input=digest(BASE/"observations.json"),
        original=original.meta,tro=digest(PATHS["round"][0]),seed=17,prn_seed=3,prn_proposals=8,beam=4,top=2))

def evaluate():
    from statistics import fmean,median
    from contactnet.teacher import condition,score
    from .condex_eval import distinct
    settings=config()
    out=BASE/"blind.jsonl"
    info=json.loads((BASE/"blind.json").read_text())
    if digest(out)!=info["sha256"] or digest(BASE/"observations.json")!=info["input"]:raise ValueError("Frozen inputs changed")
    rows=[]
    with out.open() as f:
        for r in map(json.loads,f):
            m=r["meta"]
            obs=observation(HOT,(m["clip"],m["row"]))
            if obs["meta"]!=m:raise ValueError("Observation mismatch")
            task=settings["task"]
            q=condition(obs,task,r["profile"])
            memo={}
            for name,cands in r["candidates"].items():
                checked=[]
                for c in cands:
                    key=tuple(c["anchors"])
                    if key not in memo:memo[key]=score(q,c["anchors"],task,c["part"]) if distinct(c) else None
                    checked.append(dict(c,rho=memo[key]))
                plans=[(name,0)]
                if name.endswith("_beam"):
                    best=max(range(len(checked)),key=lambda j:checked[j]["rho"] if checked[j]["rho"] is not None else -1.)
                    plans.append((name.replace("_beam","_lp"),best))
                for k,i in plans:
                    a=checked[i]
                    rows.append(dict(clip=m["clip"],row=m["row"],participant=m["participant"],sequence=m["sequence"],
                        object_id=m["object_id"],frame=m["frame"],active=r["active"],side=r["side"],profile=r["profile"],
                        method=k,valid=distinct(a),feasible=a["rho"] is not None,rho=a["rho"],
                        near=bool(a["max_distance_mm"]<=10),max_mm=a["max_distance_mm"],mean_mm=a["distance_mm"],
                        anchors=" ".join(str(x) for x in a["anchors"]),n_lp=len(checked) if k.endswith("_lp") else 1))
    stats=[]
    for method in sorted({r["method"] for r in rows}):
        for oid in ["all"]+sorted({r["object_id"] for r in rows}):
            for profile in ("all","PPP","PPPP"):
                g=[r for r in rows if r["method"]==method and oid in ("all",r["object_id"]) and profile in ("all",r["profile"])]
                if not g:continue
                stats.append(dict(method=method,object_id=oid,profile=profile,n=len(g),clips=len({r["clip"] for r in g}),
                    sequences=len({r["sequence"] for r in g}),valid=sum(r["valid"]for r in g),feasible=sum(r["feasible"] for r in g),
                    near=sum(r["near"] for r in g),both=sum(r["near"] and r["feasible"] for r in g),
                    avg_rho=fmean(r["rho"] or 0. for r in g),median_max_mm=median(r["max_mm"] for r in g)))
                if oid==profile=="all":
                    z=stats[-1]
                    if z["n"]!=info["n"]:raise ValueError("Profile mismatch")
                    print(method,z["n"],z["feasible"],z["both"],round(z["avg_rho"],4),round(z["median_max_mm"],2))
    write_csv(BASE/"trials.csv",rows);write_csv(BASE/"summary.csv",stats)
    save_json(BASE/"verified.json",dict(source=info["sha256"],stats=digest(BASE/"summary.csv"),trials=digest(BASE/"trials.csv")))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluate",action="store_true")
    p.add_argument("--reuse",action="store_true")
    a=p.parse_args()
    if not a.evaluate:prepare()
    else:
        if not a.reuse:generate()
        evaluate()
