"""Score both frozen first proposals with the unmodified ConDexScale reference LP."""
import json,sys,tempfile,argparse
from pathlib import Path
from statistics import fmean,median
from collections import defaultdict
import numpy as np
import torch
from .condex_original import snapshot,pack
from .common import RUN,digest,save_json
from .gravity import s1_inertia
from .tables import write_csv

# ConDexScale contraction_dyn/anchors.py and rho_eval.py use MU_T=0.6,
# PAD_REL=0.10, Hertz fraction=0.5, with normal force cap 30 N by default.
SETTINGS={
 "pilot_hard":(False,10.,False,True),
 "pilot_soft":(False,10.,True,True),
 "x1_hard":(True,10.,False,True),
 "x1_soft_30":(True,30.,True,False),
}
def geometry(row,res,gravity):
    groups=res["selected"]["groups"]
    mesh=pack()["geometry"][row["kind"]]
    radius=mesh["radius_m"]
    if gravity:
        T=np.array(row["T_world_from_object"])
        mass,com=s1_inertia()[row["target"]]
        center=T[:3,:3]@(com-np.array(mesh["surface_centroid"]))+T[:3,3]
        xyz=np.array([g["world_xyz_m"] for g in groups])-center
        inward=-np.array([g["world_normal"] for g in groups])
        weight=mass*9.81
    else:
        xyz=np.array([g["mesh_xyz_m"] for g in groups])-np.array(mesh["surface_centroid"])
        inward=-np.array([g["mesh_normal"] for g in groups])
        weight=1.
    return xyz,inward,radius,weight

def solve(batch,setting,compute):
    gravity,cap,soft,force_only=SETTINGS[setting]
    points,normals,radii,weights=zip(*(geometry(r,v,gravity) for r,v,_ in batch))
    radius=radii[0]
    if not np.allclose(radii,radius):raise ValueError("Mixed object radius")
    tensor=lambda x:torch.as_tensor(np.stack(x),dtype=torch.float64)
    wrench=torch.zeros((len(points),6),dtype=torch.float64)
    wrench[:,2]=tensor(weights)
    torsion=2/3*.6*.5*.1*radius if soft else 0.
    d=1./cap if force_only else 1.
    result=compute(tensor(points),tensor(normals),wrench,com=None,r_obj=radius,f_cap=cap,mu_t=.6,
                   mu_tor=torsion,d_diag=[d]*6,force_only=force_only,backend="reference")
    feasible=result["feasible"].numpy()
    rho=result["rho"].numpy()
    if not np.isfinite(rho).all():raise ValueError("LP status error")
    for (r,_,method),ok,value in zip(batch,feasible,rho,strict=True):
        yield dict(id=r["id"],session=r["session"],st=r["st"],kind=r["kind"],profile=r["profile"],method=method,setting=setting,
            feasible=bool(ok),rho_raw=float(value),rho_nonnegative=max(0.,float(value)) if ok else 0.,
            force_scale_n=d*cap,cap_n=cap,torsion_m=torsion,vertices=8 if force_only else 64)

@torch.inference_mode()
def main(surface="fixed"):
    base=RUN/"condex"/surface
    config=json.loads((base/"config.json").read_text())
    path=base/"verified.jsonl"
    if digest(path)!=json.loads((base/"verified.json").read_text())["sha256"]:raise ValueError("Invalid source")
    with path.open() as f:rows=list(map(json.loads,f))
    results=[]
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        hashes=snapshot(root)
        if hashes!=config["original"]["source"]:raise ValueError("Changed upstream")
        sys.path.insert(0,str(root))
        from contraction_gt import metric
        if not Path(metric.__file__).resolve().is_relative_to(root):raise ValueError("Incorrect metric module")
        for setting,(gravity,*_) in SETTINGS.items():
            buckets=defaultdict(list)
            for r in rows:
                if gravity and r["session"]!="261209_S1A2":continue
                for method in ("original","tro","tro_net2"):
                    buckets[r["kind"],r["profile"]].append((r,r["results"][method],method))
            for k,batch in buckets.items():
                results.extend(solve(batch,setting,metric.compute_rho))
                print(setting,k,len(batch),flush=True)
    stats=[]
    for setting in SETTINGS:
        for method in ("original","tro","tro_net2"):
            for kind in ("all","top","leg"):
                for profile in ("all","PPP","PPPP"):
                    group=[r for r in results if r["method"]==method and r["setting"]==setting and
                           kind in ("all",r["kind"]) and profile in ("all",r["profile"])]
                    if not group:continue
                    a=dict(setting=setting,method=method,kind=kind,profile=profile,n=len(group),
                        feasible=sum(r["feasible"] for r in group),
                        avg_rho=fmean(r["rho_nonnegative"] for r in group),
                        signed_mean=fmean(r["rho_raw"] for r in group),
                        median=median(r["rho_nonnegative"] for r in group))
                    if kind==profile=="all":print(a)
                    stats.append(a)
    dest=base/"upstream"
    dest.mkdir(exist_ok=True)
    write_csv(dest/"trials.csv",results)
    write_csv(dest/"summary.csv",stats)
    save_json(dest/"config.json",dict(revision=config["original"]["revision"],metric=hashes["contraction_gt/metric.py"],source=digest(path),
             results=digest(dest/"trials.csv"),solver="reference",settings=SETTINGS,
             columns=["full_gravity","cap_n","pad_relative_torsion","force_only"]))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--surface",choices=["fixed","adaptive","clear"],default="fixed")
    main(**vars(p.parse_args()))
