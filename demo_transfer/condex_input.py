"""Join phalanx names to the existing projected demonstration contacts in original row order."""
import gzip,json,zipfile
from collections import Counter
import numpy as np
from .common import SOURCE,DATA,ROOT,PARTS,point_slot,obj,save_json,digest
from .meshes import mesh

def make():
    index=json.loads((DATA/"index.json").read_text())
    result=dict(index=digest(DATA/"index.json"),sequences={},geometry={},segments={},zero_force={})
    for kind in ("top","leg","base","lid"):
        m,sig=mesh(kind)
        cg=m.center_mass
        src=obj(PARTS[kind])
        assert sig==str(src["mesh_sha256"])
        np.testing.assert_allclose(m.centroid,src["mesh_centroid"],rtol=0.,atol=1.e-9)
        radius=np.linalg.norm(m.vertices-cg,axis=1).max()
        result["geometry"][kind]=dict(sha256=sig,cad_center_mass=cg.tolist(),radius_m=float(radius),
                                       surface_centroid=m.centroid.tolist())
    for s in index["sequences"]:
        session=s["name"]
        path=DATA/(session+".json")
        frames=json.loads(path.read_text())["frames"]
        times={e["contact_st"] for e in frames}
        with zipfile.ZipFile(SOURCE/("demo_share_"+session[:6]+".zip")) as z:
            name=next(k for k in z.namelist() if k.startswith(s["source"]+"/") and k.endswith(".contacts.jsonl.gz") and "/segments/" not in k)
            with z.open(name) as stream,gzip.GzipFile(fileobj=stream) as f:
                header=json.loads(next(f))
                if header["fields"][5:8]!=["plx","ply","plz"] or header["fields"][14]!="fn":raise ValueError("Unexpected contact log")
                rows={line["st"]:line["c"] for line in map(json.loads,f) if line.get("st") in times and "c" in line}
        counts=Counter()
        for e in frames:
            data=rows.get(e["contact_st"],[])
            for t in e["targets"]:
                raw=[a for a in data if a[0]==t["name"] and a[1].startswith("hand:")]
                if len(raw)!=t["n"]:raise ValueError("Hand reading count changed")
                tag=e["id"]+"_"+t["name"]
                segments=[]
                for j,c in enumerate(raw):
                    _,hand,label=c[1].split(":")
                    assert point_slot(hand,label)==t["slot_ids"][j]
                    np.testing.assert_allclose(np.asarray(c[5:8])*.01,t["raw_mesh_m"][j],atol=1.e-12,rtol=0.)
                    counts["contacts"]+=1
                    if c[14]<=0:counts["nonpositive"]+=1
                    segments.append(label)
                result["segments"][tag]=segments
                result["zero_force"][tag]=sum(c[14]<=0 for c in raw)
        print(session,counts,flush=True)
        result["sequences"][session]=dict(sha256=digest(path),counts=counts)
    save_json(DATA/"condex_inputs.json",result)
if __name__=="__main__":make()
