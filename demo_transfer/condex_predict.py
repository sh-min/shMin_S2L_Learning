"""Blind ConDexScale and T-RO generation on matched, single-hand object observations."""
import argparse,json,time,os
from collections import Counter
import numpy as np
import torch
from contactnet.teacher import condition,proposals
from contactnet.decoding import geometry
from .condex_original import Original,pack,compatible
from .common import ROOT,DATA,RUN,PARTS,digest,save_json
from .scenes import cases,key_name,scene,adaptive_top
from .infer import model,PATHS

OUT=RUN/"condex"

def surface_name(adaptive=False,clear_surface=False):
    if adaptive and clear_surface:raise ValueError("Surface conditions are mutually exclusive")
    return "clear" if clear_surface else "adaptive" if adaptive else "fixed"

def eligible_cases(adaptive=False,clear_surface=False):
    surface_name(adaptive,clear_surface)
    if clear_surface:
        clear=DATA/"tip_clear"
        cfg=json.loads((clear/"index.json").read_text())["objects"]
        surfaces={kind:clear/f"obj_{PARTS[kind]:06d}.npz" for kind in ("leg","top")}
        for kind,path in surfaces.items():
            if cfg[kind]["surface"]!=digest(path):raise ValueError("Changed clearance surface")
    for e,n,ts in cases():
        if n=="box":continue
        t=ts[0]
        if compatible(t,"PPP")!="eligible":continue
        if clear_surface:obs=scene(e,ts,surface_path=surfaces[t["shape"]])
        elif adaptive and n=="top":obs,_=adaptive_top(e,ts,False)
        else:obs=scene(e,ts)
        yield e,n,ts,obs

def info(e,n,ts,obs,p):
    t=ts[0]
    tag=key_name(e,n)
    return dict(id=tag,event=e["id"],session=e["session"],k=e["keyframe"],phase=e["phase"],
                st=e["contact_st"],target=n,kind=t["shape"],profile=p,active_slots=len(t["active"]),
                contacts=t["n"],side="left" if min(t["active"])<6 else "right",
                T_world_from_object=obs["pose"].tolist(),surface=obs["meta"]["surface"])

@torch.inference_mode()
def generate(device="cpu",adaptive=False,clear_surface=False):
    start=time.monotonic()
    torch.manual_seed(17)
    torch.use_deterministic_algorithms(True)
    original=Original(device)
    net,_,task=model("round",device)
    config=dict(original=original.meta,tro=dict(model="round",file=str(PATHS["round"][0].relative_to(ROOT)),
       sha256=digest(PATHS["round"][0]),task=task),device=device,beam=4,top_partitions=2,prn_proposals=8,
       prn_seed=3,seed=17,adaptive=adaptive,contact_signature=digest(DATA/"condex_inputs.json"),
       adaptive_index=digest(DATA/"adaptive/index.json") if adaptive else None)
    folder=OUT/surface_name(adaptive,clear_surface)
    if clear_surface:config["clear_index"]=digest(DATA/"tip_clear/index.json")
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"config.json").is_file() and json.loads((folder/"config.json").read_text())!=config:
        raise ValueError("Comparison protocol changed")
    save_json(folder/"config.json",config)
    path=folder/"blind.jsonl"
    counts=Counter()
    skipped=Counter()
    for e,n,ts in cases():
        for p in ["PPP","PPPP"]:
            reason="joint" if n=="box" else compatible(ts[0],p)
            if reason!="eligible":skipped[p+"_"+reason]+=1
    total=0
    with path.with_suffix(".tmp").open("w") as f:
        for e,n,ts,obs in eligible_cases(adaptive,clear_surface):
            t=ts[0]
            x=original.inputs(e,t,obs)
            for p in ["PPP","PPPP"]:
                if compatible(t,p)!="eligible":continue
                r=info(e,n,ts,obs,p)
                ranking=original.partitions(x,len(p))
                greedy=original.decode(x,*ranking[0],beam=1)
                b=[]
                for cid,lp in ranking[:2]:b.extend(original.decode(x,cid,lp,beam=4))
                b.sort(key=lambda c:-c["log_probability"])
                q=condition(obs,task,p)
                parts=proposals(q,8,3)
                raw=net.predict(q,parts,1,1)
                beam=net.predict(q,parts,4,2)
                shared=net.predict(q,[greedy[0]["part"]],1,1)
                methods=dict(original=greedy,tro=raw,tro_net2=shared,original_beam=b,tro_beam=beam)
                for k,items in methods.items():
                    geometry(q,items)
                    if not all(len(c["anchors"])==len(p) and np.isfinite(c["log_probability"]) for c in items):
                        raise ValueError("Invalid proposal")
                r.update(methods=methods,n_original_parts=len(ranking),n_tro_parts=len(parts),
                         zero_force_count=pack()["zero_force"][r["id"]])
                f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
                counts[t["shape"]+"_"+p]+=1
                total+=1
                if total==1 or total%15==0:
                    print(total,r["id"],p,[round(methods[k][0]["max_distance_mm"],2) for k in methods],
                          round(time.monotonic()-start,2),flush=True)
            f.flush()
    if total+sum(skipped.values())!=572:raise ValueError("Changed demonstration count")
    path.with_suffix(".tmp").replace(path)
    save_json(folder/"blind.json",dict(n=total,counts=counts,skipped=skipped,sha256=digest(path),
              config_sha256=digest(folder/"config.json"),seconds=time.monotonic()-start))
    print(total,counts,skipped,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu")
    p.add_argument("--adaptive",action="store_true")
    p.add_argument("--clear-surface",action="store_true")
    generate(**vars(p.parse_args()))
