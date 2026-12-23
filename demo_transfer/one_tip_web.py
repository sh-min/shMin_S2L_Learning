"""Build an offline 3D comparison of the 504 verified free-body experiments."""
import base64,html,json,gzip,subprocess,os
import numpy as np
from .one_tip import DIR,LEVELS,SYSTEM
from .one_tip_summary import collect
from .common import ROOT,digest,save_json
from .webdata import NODE,SOURCE,vertices

def pack():
    grid,audit=collect()
    scenes={}
    scales=np.array([1e5,1e3,1e3,1e4]+[1e4]*4+[1e6]*22)
    for k,(info,by,_) in grid.items():
        cfg=info["config"]
        trials=[]
        for i in range(-1,11):
            bundle=[]
            for f in LEVELS:
                z=by[i,f]
                with np.load(DIR/z["trace"]) as src:t=src["states"].astype(float)
                w=np.rint(t*scales).astype(np.int32)
                if np.max(np.abs(t-w/scales)*scales)>.50001:raise ValueError("Packing error")
                contacts=(t[:,4:8]>.1).sum(axis=1).tolist()
                passed=z["strict"]
                reasons=[]
                if not z["pose_hold"]:reasons.append("자세 이탈")
                if min(z["on"],z["end_on"])<.8 and z["end_s"]>=1.999:reasons.append("동시 접촉 부족")
                if z["max_tip_n"]>10:reasons.append("수직력 초과")
                if z["bad_collision"]:reasons.append("예상 밖 충돌")
                if bool(reasons)==passed:raise ValueError(("Invalid outcome",z))
                m=dict(passed=passed,exit=z["first_exit"],peak=z["max_mm"],deg=z["max_deg"],peak_n=z["max_tip_n"],
                    fraction=z["on"],last=z["end_on"],why=reasons,contacts=contacts,
                    force=f,location=i,active=((t[:,4:8]>.1)@np.array([1,2,4,8])).tolist(),frames=w.tolist())
                bundle.append(m)
            trials.append(bundle)
        scenes[k]=dict(index=cfg["index"],delta=cfg["distance_mm"],id=cfg["id"],trials=trials,
                     normals=cfg["world_normals"],offset=cfg["delta"])
    return dict(audit=audit,scales=scales.tolist(),mesh=vertices("leg"),scenes=scenes)

def render():
    d=pack()
    src=DIR.parent/"one-tip.html"
    data=base64.b64encode(gzip.compress(json.dumps(d,separators=(",",":"),allow_nan=False).encode(),6,mtime=0)).decode()
    code=subprocess.check_output(["node","-e",
       "process.stdout.write(require('esbuild').buildSync({entryPoints:['demo_transfer/one_tip.js'],bundle:true,minify:true,format:'iife',write:false,nodePaths:[process.env.NODE_PATH]}).outputFiles[0].text)"],
        cwd=ROOT,env={**os.environ,"NODE_PATH":str(NODE)}).decode()
    credits=html.escape((NODE/"three/LICENSE").read_text())
    doc=(SOURCE/"one_tip.html").read_text().replace("@@DATA@@",data).replace("@@CODE@@",code.replace("</script","<\\/script")).replace("@@CREDITS@@",credits)
    src.with_suffix(".tmp").write_text(doc)
    src.with_suffix(".tmp").replace(src)
    save_json(DIR/"viewer.json",dict(sha256=digest(src),grids=d["audit"]["grid_hashes"],n=d["audit"]["n"],scales=d["scales"]))
    print(src,src.stat().st_size,flush=True)
if __name__=="__main__":render()
