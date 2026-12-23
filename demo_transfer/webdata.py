"""Pack measured contacts, predictions and native pose meshes into a local viewer."""
import base64
import csv
import gzip
import html
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from .common import DATA,RUN,ROOT,shape,SLOTS,digest
from .scenes import cases,key_name

SOURCE=Path(__file__).parent
CT=Path(os.environ.get("CONTACT_TRANSFER",ROOT.parent/"scale-aware-contact-transfer"))
NODE=CT/"web/node_modules"
DRAW=DATA/"draw"
def vertices(name):
    with np.load(DRAW/(name+".npz")) as d:
        v,f=d["v"],d["f"]
    assert np.isfinite(v).all() and f.max()<len(v) and f.min()>=0
    if name=="base":assert len(f)==106
    return dict(v=np.rint(v*1.e6).astype(int).ravel().tolist(),f=f.ravel().tolist())

def pack(compare=False):
    with np.load(DRAW/"arm.npz") as d:
        parts,poses,qpos,width=(d[k] for k in ("parts","poses","q","width"))
    poses_used={}
    geom={s:vertices(s) for s in sorted(set(parts)|{"top","leg","base","lid","socket","stand"})}
    frames={}
    def mat(x):return np.asarray(x)[:3].round(7).ravel().tolist()
    def project(T,x):
        return (np.asarray(x).reshape(-1,3)@T[:3,:3].T+T[:3,3]).round(7).tolist()
    for e,name,ts in cases():
        n=key_name(e,name)
        W=e["world_from_mesh"]
        T=np.linalg.inv(W[ts[0]["name"]])
        meshes=[[shape(p),mat(T@w),any(t["name"]==p for t in ts),p] for p,w in W.items() if shape(p) in geom]
        contacts=[]
        for t in ts:
            if not t["n"]:continue
            pts=project(T@W[t["name"]],t["surface_mesh_m"])
            contacts.extend([[t["name"]+":"+SLOTS[s],x] for s,x in zip(t["slot_ids"],pts,strict=True)])
        frames[n]=dict(id=n,session=e["session"],target=name,key=e["keyframe"],phase=e["phase"],
                       rawTime=e["contact_st"],active=sum(len(t["active"]) for t in ts),meshes=meshes,
                       pts=contacts,preds={},T=T)
    def compact(a,T):
        groups=[dict(tool=g["tool"],regions=g["regions"],x=project(T,g["world_xyz_m"])[0],
                     distance=round(g["distance_mm"],3)) for g in a["groups"]]
        pair=None
        h=a["gripper"]
        if h:
            j=int(np.linalg.norm(qpos-np.array(h["qpos_rad"]),axis=1).argmin())
            assert np.allclose(qpos[j],h["qpos_rad"]) and abs(width[j]-h["width_at_contact_m"])<1.e-6
            poses_used[str(j)]=[mat(x) for x in poses[j]]
            pair=dict(index=j,M=mat(T@h["T_world_from_native"]),x=project(T,h["world_pair_m"])[1],
                      width=round(1000*h["width_at_contact_m"],3))
        return dict(groups=groups,pair=pair,max=round(a["max_mm"],3),mean=round(a["mean_mm"],3),near=a["within10"])
    if compare:
        from .condex_web import pack_comparison
        targets=pack_comparison(frames,compact)
        return dict(geo=geom,poses=poses_used,parts=parts.tolist(),frames=targets,modes=[],compare=True)
    included=[]
    for mode in ("mixed","enriched","round_base","round","local_enriched","local_round","axis8","local_axis8","focus8","local_focus8","round_near","local_round_near"):
        folder=RUN/mode
        path=folder/"predictions.jsonl"
        if not path.exists():continue
        assert digest(path)==json.loads((folder/"summary.json").read_text())["sha256"]
        offline={}
        if (folder/"verified.json").exists():
            checked=json.loads((folder/"verified.json").read_text())
            assert digest(path)==checked["prediction_sha256"]
            assert digest(folder/"raw-eval.csv")==checked["raw_eval_sha256"]
            with (folder/"raw-eval.csv").open(encoding="utf-8-sig") as fp:
                for it in csv.DictReader(fp):
                    offline[it["id"],it["profile"]]=float(it["raw_rho"]) if it["raw_rho"] else None
        included.append(mode)
        for r in map(json.loads,path.open()):
            f=frames[r["id"]]
            k=str(len(r["profile"]))
            dest=f["preds"].setdefault(mode,{})
            assert k not in dest and f["active"]==r["active_slots"]
            val=dict(status=r["status"],profile=r["profile"])
            if "selected" in r:
                val.update(dict(rho=r["rho"],net=r["model"],count=len(r["checked"]),
                                sel=compact(r["selected"],f["T"]),raw=compact(r["first_raw"],f["T"])))
                if offline:val["rawRho"]=offline[r["id"],r["profile"]]
            dest[k]=val
    for f in frames.values():
        del f["T"]
        for s in ("mixed","enriched","round_base","round"):assert set(f["preds"][s])=={"3","4"}
    print(len(frames),"targets",len(poses_used),"native gripper widths",included,flush=True)
    return dict(geo=geom,poses=poses_used,parts=parts.tolist(),frames=list(frames.values()),modes=included)

def build(compare=False):
    p=RUN/("condex" if compare else "figures")/"contact-viewer.html"
    p.parent.mkdir(exist_ok=True,parents=True)
    data=base64.b64encode(gzip.compress(json.dumps(pack(compare),separators=(",",":"),allow_nan=False).encode(),6,mtime=0)).decode()
    code=subprocess.check_output(["node","-e",
        "process.stdout.write(require('esbuild').buildSync({entryPoints:['demo_transfer/viewer.js'],bundle:true,minify:true,format:'iife',write:false,nodePaths:[process.env.NODE_PATH]}).outputFiles[0].text)"],
        cwd=ROOT,env={**os.environ,"NODE_PATH":str(NODE)}).decode()
    licenses="\n\n".join(html.escape(x.read_text()) for x in (NODE/"three/LICENSE",CT/".cache/robotiq_2f85/LICENSE"))
    page=(SOURCE/"viewer.html").read_text()
    if compare:
        from .condex_web import template
        page=template(page)
    source=page.replace("@@CREDITS@@",licenses).replace("@@BLOB@@",data).replace("@@JS@@",code.replace("</script","<\\/script"))
    p.with_suffix(".tmp").write_text(source)
    p.with_suffix(".tmp").replace(p)
    print(p,p.stat().st_size,flush=True)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--compare",action="store_true")
    build(**vars(p.parse_args()))
