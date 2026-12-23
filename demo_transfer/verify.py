"""Replay saved candidates from the frozen input geometry, including held-out raw predictions."""
import argparse,json,time
from collections import Counter
import numpy as np
from contactnet.teacher import score,condition,proposals,eligible
from contactnet.pinch import native,task_for,query,canonical_profile
from .common import ROOT,DATA,RUN,digest,save_json
from .scenes import observation_pair,load_sites,key_name,cases,slot_names
from .tables import write_csv

def require(ok,info):
    if not ok:raise ValueError(info)

def close(a,b,eps=2.e-6):
    x=np.asarray(a)
    y=np.asarray(b)
    if x.shape!=y.shape or not np.allclose(x,y,rtol=1.e-6,atol=eps):
        raise ValueError(f"Mismatch {x} vs {y}")

def transform(T,x):
    return np.asarray(x)@T[:3,:3].T+T[:3,3]

def check_part(q,c,parts):
    ids=c["anchors"]
    part=c["part"]
    require(part in parts,"unproposed partition")
    require(len(ids)==len(q["profile"])==len(set(ids)),"bad anchors")
    for i,j in enumerate(ids):
        require(eligible(q,i,ids[:i],part)[j],"blocked or invalid choice")
    xyz=q["surf"]["xyz"][ids]
    demo=q["x"]*q["surf"]["radius"]+q["surf"]["origin"]
    ownership=np.asarray(part)[q["slot"]]
    distances=[float(np.linalg.norm(demo[ownership==i]-v,axis=1).min()*1000.) for i,v in enumerate(xyz)]
    close(max(distances),c["max_distance_mm"],2.e-4)
    close(np.mean(distances),c["distance_mm"],2.e-4)
    return distances

def verify_g(h,q,W,anchor):
    d=native()
    pair=q["pinch"]
    ix=q["sites"][anchor]
    k=int(pair["index"][ix])
    close(h["qpos_rad"],d["q"][k])
    close(h["width_at_contact_m"],d["aperture"][k])
    close(h["nominal_pad_center_width_m"],d["width"][k])
    require(int(pair["catalog_id"][ix])==h["pose_index"],"pose id")
    require(list(d["joint_names"])==h["joint_names"],"joint order")
    w=q["pose"]
    tcp=np.array(h["T_object_from_tcp"])
    R=tcp[:3,:3]
    close(R.T@R,np.eye(3))
    close(np.linalg.det(R),1.)
    close(R,pair["rotation"][ix])
    close(h["pair_xyz_m"],pair["xyz"][ix])
    close(h["pair_normal"],pair["normal"][ix])
    close(tcp[:3,3],pair["xyz"][ix].mean(0))
    close(transform(w,h["pair_xyz_m"]),h["world_pair_m"])
    close(transform(W,h["mesh_pair_m"]),h["world_pair_m"])
    close(w@tcp,h["T_world_from_tcp"])
    close(w@h["T_object_from_native"],h["T_world_from_native"])
    close(np.array(h["T_world_from_native"])@d["native_from_tcp"][k],h["T_world_from_tcp"])
    pad=np.array(h["pair_xyz_m"])
    err=abs(np.linalg.norm(pad[0]-pad[1])-h["width_at_contact_m"])*1000.
    require(err<1.01,("native discretization",err))
    return err

def verify_solution(sol,q,e,ts,parts,c=None):
    profile=q["profile"]
    groups=sol["groups"]
    require(profile=="".join(g["tool"] for g in groups),"tool count")
    names=slot_names(ts)
    labels=[-1]*len(names)
    ids=[]
    err=0.
    for i,g in enumerate(groups):
        v=g["anchor"]
        ids.append(v)
        idx=v//2048
        t=ts[idx]
        require(g["index_in_mesh_samples"]==v%2048 and g["part"]==t["name"],"wrong mesh")
        require(g["regions"]==[names[z] for z in g["source_slots"]],"wrong group")
        for z in g["source_slots"]:
            require(z//12==idx and labels[z]<0,"reused or wrong slot")
            labels[z]=i
        W=np.array(e["world_from_mesh"][t["name"]])
        w=q["pose"]
        close(transform(W,g["mesh_xyz_m"]),g["world_xyz_m"])
        close(transform(w,q["surf"]["xyz"][v]),g["world_xyz_m"])
        close(W[:3,:3]@g["mesh_normal"],g["world_normal"])
        close(w[:3,:3]@q["surf"]["normal"][v],g["world_normal"])
        close(np.linalg.norm(g["world_normal"]),1.)
        close(np.asarray(g["world_xyz_m"])*[100,-100,100]*e["scale"],g["session_ue_cm"])
        pts=np.array(t["surface_mesh_m"])
        mask=np.isin(t["slot_ids"],[z%12 for z in g["source_slots"]])
        close(np.linalg.norm(pts[mask]-g["mesh_xyz_m"],axis=1).min()*1000.,g["distance_mm"],2.e-4)
        if g["tool"]=="G":
            h=sol["gripper"]
            require(h["part"]==g["part"],"pad part")
            close(h["world_pair_m"][0],g["world_xyz_m"])
            err=verify_g(h,q,W,v)
    require(("pinch" in q)==bool(sol["gripper"]),"missing gripper")
    require(sol["assignment"]==(canonical_profile(labels) if "pinch" in q else profile),"assignment")
    if c is not None:
        require(c["anchors"]==ids and c["part"]==labels,"winner differs")
    c=dict(anchors=ids,part=labels,distance_mm=sol["mean_mm"],max_distance_mm=sol["max_mm"])
    d=check_part(q,c,parts)
    close(d,[g["distance_mm"] for g in groups],2.e-4)
    require((sol["max_mm"]<=10)==sol["within10"],"bad band")
    return c,err

def compare_score(x,y):
    if x is None or y is None:require(x==y,("support",x,y))
    else:close(x,y,1.e-5)

def verify(name):
    folder=RUN/name
    config=json.loads((folder/"config.json").read_text())
    stats=json.loads((folder/"summary.json").read_text())
    path=folder/"predictions.jsonl"
    require(digest(path)==stats["sha256"] and digest(DATA/"index.json")==config["index"],"hash")
    for paths in config["models"].values():
        for src in paths:require(digest(ROOT/src["path"])==src["sha256"],"model changed")
    mixed=config["profiles"][0][0]=="G"
    adaptive=bool(config.get("adaptive_top"))
    if mixed:require(digest(DATA/"poses.json")==config["catalog"],"sites")
    if adaptive:require(digest(DATA/"adaptive/index.json")==config["adaptive_top"],"adaptive")
    sites=load_sites() if mixed else None
    rows=[]
    counts=Counter()
    nc=0
    err=0.
    with path.open() as stream:
        for e,n,ts in cases():
            obs,pair=observation_pair(e,n,ts,sites,mixed,adaptive)
            active=sum(len(t["active"]) for t in ts)
            for p in config["profiles"]:
                r=json.loads(next(stream))
                require(r["id"]==key_name(e,n) and p==r["profile"],"wrong input order")
                require(e["contact_st"]==r["st"] and active==r["active_slots"],"hand contact time")
                counts[p+"_"+r["status"]]+=1
                if active<len(p) or (mixed and pair is None):
                    require(r["status"]==("not_enough_regions" if active<len(p) else "no_gripper_site"),"wrong skip")
                    continue
                kind="arctic" if "joint" in obs else "hot3d"
                task=task_for(kind) if mixed else json.loads((ROOT/"contactnet"/("arctic_pilot.json" if kind=="arctic" else "pilot.json")).read_text())
                q=query(obs,task,p,pair) if mixed else condition(obs,task,p)
                close(r["T_world_from_object"],q["pose"])
                parts=proposals(q,8,3)
                checked=r["checked"]
                require(0<len(checked)<=config["max_lp"]<=8,"bad LP budget")
                nc+=len(checked)
                values=[]
                for c in checked:
                    check_part(q,c,parts)
                    val=score(q,c["anchors"],task,c["part"])
                    compare_score(c["rho"],val)
                    values.append(val)
                winner=max((i for i,x in enumerate(values) if x is not None),key=values.__getitem__,default=None)
                require(r["winner"]==winner,"winner mismatch")
                require(r["status"]==("supported" if winner is not None else "no_equilibrium"),"status")
                compare_score(r["rho"],values[winner] if winner is not None else None)
                require(r["near_supported"]==(winner is not None and r["selected"]["within10"]),"near flag")
                _,e1=verify_solution(r["selected"],q,e,ts,parts,checked[winner or 0])
                raw,e2=verify_solution(r["first_raw"],q,e,ts,parts)
                raw_rho=score(q,raw["anchors"],task,raw["part"])
                err=max(err,e1,e2)
                rows.append(dict(id=r["id"],profile=p,kind=r["kind"],raw_rho=raw_rho,raw_supported=raw_rho is not None,
                                 raw_within10=r["first_raw"]["within10"],selected_rho=r["rho"],
                                 selected_supported=r["rho"] is not None,selected_within10=r["selected"]["within10"]))
        require(not stream.read(),"trailing predictions")
    require(stats["counts"]==counts and stats["predictions"]==len(rows),"totals")
    write_csv(folder/"raw-eval.csv",rows)
    summary=dict(prediction_sha256=stats["sha256"],queries=len(rows),verified_lp=nc,
                 max_aperture_discrepancy_mm=float(err),raw_supported=sum(x["raw_supported"] for x in rows),
                 raw_supported_near=sum(x["raw_supported"] and x["raw_within10"] for x in rows),
                 raw_mean_rho=float(np.mean([x["raw_rho"] or 0 for x in rows])),
                 selected_mean_rho=float(np.mean([x["selected_rho"] or 0 for x in rows])),
                 first_raw_extra_evaluations=len(rows),raw_eval_sha256=digest(folder/"raw-eval.csv"))
    save_json(folder/"verified.json",summary)
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("modes",nargs="+")
    a=p.parse_args()
    for name in a.modes:
        start=time.monotonic()
        print(name,verify(name),round(time.monotonic()-start,2),flush=True)
