"""Held-out Dexonomy (Shadow) cross-domain check, without search targets.

One observed grasp per hash-validation object, selected without candidate quality.
The native encoder uses the original patch incidence and measured link areas.
The second original encoder uses exactly the link points sent to T-RO.
"""
import argparse, hashlib, json, os, tempfile, time, zipfile
from pathlib import Path
from collections import Counter,defaultdict
from statistics import fmean,median
import numpy as np
from .common import ROOT,RUN,LABELS,digest,save_json
from .tables import write_csv
from contactnet.data import observation

BASE=RUN/"condex/dexonomy_val"
SOURCE=Path(os.getenv("CONDEX_ROOT",str(ROOT.parent/"ConDexScale")))
DATA=SOURCE/"data"
CONTACT=DATA/"dexonomy/contact_cache"
PATCH=DATA/"contraction_net"
OBJ=DATA/"contraction_gt_pilot/object_cache"
MANIFEST=DATA/"contraction_gt_300k/pilot_manifest.tsv"
HAND=json.loads((CONTACT/"meta.json").read_text()) if (CONTACT/"meta.json").is_file() else None
SEED=17

def is_val(oid):
    """Exactly Stage1Dataset's default object-only fold, independent of model RNG."""
    return int(hashlib.md5(f"0:{oid}".encode(),usedforsecurity=False).hexdigest()[:8],16)%10000<500

def patch_lookup(eligible):
    """Stream the 600 MB string column in small batches. Retain observed contacts only."""
    patches=defaultdict(list)
    signatures={}
    for path in sorted((PATCH/"patch_contacts").glob("part_*.npz")):
        signatures[path.name]=digest(path)
        with np.load(path,allow_pickle=False) as z:
            u,pa=z["unit"],z["patch"]
        with zipfile.ZipFile(path) as z,z.open("grasp_id.npy") as src:
            version=np.lib.format.read_magic(src)
            if version!=(1,0):raise ValueError("Unexpected NPY version")
            shape,fortran,dt=np.lib.format.read_array_header_1_0(src)
            if fortran or dt.kind!="U" or shape!=u.shape or u.shape!=pa.shape:raise ValueError("Patch index changed")
            n=shape[0]
            for i in range(0,n,8192):
                j=min(n,i+8192)
                ids=np.frombuffer(src.read((j-i)*dt.itemsize),dtype=dt,count=j-i)
                for k,gid in enumerate(ids.tolist(),i):
                    if gid in eligible:patches[gid].append([int(u[k]),int(pa[k])])
            if src.read(1):raise ValueError("Unexpected NPY data")
    return patches,signatures

def paths(r):
    key=r["ds"]+"/"+r["oid"]+".npz"
    return {"surface":OBJ/key,"patch":PATCH/"patch_cache"/key,
            "contact":CONTACT/Path(r["rel"]).with_suffix(".npz"),
            "interp":PATCH/"patch_interp3"/key}

def prepare():
    if not HAND or HAND["finger_names"]!=["index","middle","ring","little","thumb","palm"]:raise ValueError("Check hand")
    eligible={}
    people=defaultdict(list)
    source_counts=Counter()
    with MANIFEST.open() as f:
        next(f)
        for line in f:
            kind,ds,oid,rel,ridx,_,_=line.strip().split("\t")
            source_counts["manifest"]+=1
            if is_val(oid):
                gid=rel+"#"+ridx
                if gid in eligible:raise ValueError("Duplicate observation")
                eligible[gid]=dict(gid=gid,kind=kind,ds=ds,oid=oid,rel=rel,idx=int(ridx))
                people[oid].append(gid)
    source_counts["val_rows"]=len(eligible)
    source_counts["objects"]=len(people)
    print(dict(source_counts),flush=True)
    patches,signatures=patch_lookup(eligible)
    source_counts["with_observed_patches"]=len(patches)
    print(dict(source_counts),flush=True)
    rows=[]
    for oid in sorted(people):
        def rank(gid):return hashlib.sha256(f"{SEED}:{gid}".encode()).digest()
        for gid in sorted(people[oid],key=rank):
            if gid not in patches:continue
            r=eligible[gid]; files=paths(r)
            if not all(files[k].is_file() for k in ["surface","patch","contact"]):
                source_counts["missing_inputs"]+=1
                continue
            with np.load(files["contact"]) as z:
                j=r["idx"]
                mask=z["finger_contact"][j]
                units=np.flatnonzero(mask).tolist()
                links=np.flatnonzero(z["link_contact"][j])
                if len(units)<3 or 4 not in units:
                    source_counts["skipped_active"]+=1
                    continue
                if {HAND["link_finger_id"][a] for a in links}!=set(units):
                    source_counts["skipped_inconsistent"]+=1
                    continue
                for key in ("link_contact_point","link_contact_normal","link_contact_area"):
                    if not np.isfinite(z[key][j,links]).all():raise ValueError("Nonfinite contact")
                if np.any(z["link_contact_area"][j,links]<=0):raise ValueError("Empty area")
                scale=float(z["total_scale"][j])
            if not (0<scale<100):raise ValueError("Invalid scale")
            r.update(units=units,scale=scale,patches=patches[gid],sha={k:digest(p) for k,p in files.items() if p.exists()})
            rows.append(r)
            source_counts["PPP"]+=1
            source_counts["PPPP"]+=int(len(units)>=4)
            source_counts[ r["ds"] ]+=1
            if len(rows)==1 or len(rows)%50==0:print(len(rows),r["ds"],len(units),flush=True)
            break
    if len(set(r["oid"] for r in rows))!=len(rows) or not rows:raise ValueError("Invalid samples")
    BASE.mkdir(parents=True,exist_ok=True)
    save_json(BASE/"observations.json",dict(seed=SEED,fold="Stage1Dataset hash seed 0, val_fraction 0.05",
            manifest=digest(MANIFEST),patches=signatures,hand=digest(CONTACT/"meta.json"),counts=source_counts,rows=rows))
    print(dict(source_counts),flush=True)
def observed(r,serial,temp):
    files=paths(r)
    if any(digest(files[k])!=sha for k,sha in r["sha"].items()):raise ValueError("Changed observation")
    if not is_val(r["oid"]):raise ValueError("Wrong fold")
    j=r["idx"]
    with np.load(files["contact"],allow_pickle=False) as z:
        con={k:z[k][j:j+1].copy() for k in ("link_contact_area","link_contact","link_contact_point",
             "link_contact_normal","finger_patch_centroid","finger_contact")}
        if float(z["total_scale"][j])!=r["scale"]:raise ValueError("Scale drift")
    con["link_area"]=con["link_contact_area"]
    links=np.flatnonzero(con["link_contact"][0])
    slot=np.array([6+LABELS.index(HAND["finger_names"][HAND["link_finger_id"][a]]) for a in links])
    active=np.zeros((1,12),bool)
    active[0,slot]=True
    contact=con["link_contact_point"][0,links]
    normal=con["link_contact_normal"][0,links]
    if not np.allclose(np.linalg.norm(normal,axis=-1),1,atol=1e-4):raise ValueError("Invalid normal")
    with np.load(files["surface"]) as z:
        pts=z["points"].astype("f")*np.float32(r["scale"])
        n=z["normals"].astype("f")
        radius=float(z["r_obj"])*r["scale"]
        com=z["com"].astype("f")*np.float32(r["scale"])
    if pts.shape!=(2048,3) or not 0<radius<2:raise ValueError(("Object geometry",r["gid"],radius))
    mesh=temp/f"s{serial}.npz"
    frame=temp/f"o{serial}.npz"
    # The existing T-RO data path expects outward normals, in contrast with the
    # native object cache. The observed Shadow contact normals are already outward.
    np.savez(mesh,object_xyz=pts-com,object_normal=-n)
    np.savez(frame,participant_id="Shadow",sequence_id=r["kind"],timestamp_ns=[0],frame_id=[0],
             frame_index=[0],object_id=[serial],object_uid=[r["oid"]],hand_present=[[False,True]],
             offsets=[0,len(links)],active_mask=active,slot_id=slot,contact_xyz=contact-com,contact_normal=normal,
             T_world_from_object=np.eye(4)[None],signature=r["sha"]["contact"])
    obs=observation(temp,(frame.name,0),surface_path=mesh)
    mesh.unlink();frame.unlink()
    obs["meta"]["clip"]=r["rel"]
    obs["meta"]["row"]=j
    if obs["inputs"]["history"].any():raise ValueError("Use a single observed pose")
    return obs,dict(con=con,points=pts,normals=n,com=com,radius=radius,links=links,contact=contact)

def original_inputs(net,r,src):
    """Use exact upstream Stage1 and Stage2 observation encoders on non-target data.

    Supply empty training-only outputs to __getitem__. Whitelist the network keys
    and derive all partition masks from observed contacts without a teacher.
    """
    import torch
    from contraction_net.stage1_dataset import Stage1Dataset
    from contraction_net.stage2_dataset import Stage2Dataset,patch_interp_weights
    cfg=json.loads((PATCH/"feat_stats.json").read_text())
    stats={k:(np.array(v["mean"],"f"),np.array(v["std"],"f")) for k,v in cfg.items()}
    ds=Stage2Dataset.__new__(Stage2Dataset)
    ds.n_patch=128;ds.n_node=135;ds.contact_geom=False;ds.vocab=net.vocab
    ds.augment=False;ds.seed=0;ds.com_feat=False;ds.fstats=None
    ds.hm_target="onehot";ds.patch_interp=True
    key=(r["ds"],r["oid"])
    files=paths(r)
    obj=Stage1Dataset._load_object(ds,OBJ,PATCH/"patch_cache",key)
    with np.load(files["patch"]) as z:obj["pid"]=z["point_patch_id"]
    if "interp" in r["sha"]:
        with np.load(files["interp"]) as z:obj["interp3"]=(z["idx"].astype(np.int64),z["w"])
    else:obj["interp3"]=patch_interp_weights(obj["pts"],obj["centers"])
    np.testing.assert_array_equal(obj["nrm"],src["normals"])
    np.testing.assert_allclose(obj["pts"]*r["scale"],src["points"],atol=1e-7)
    # A one-observation view of each source array keeps the working set bounded.
    gid=r["rel"]+"#0"
    ds.obj_of={gid:key};ds._objects={key:obj};ds._contacts={r["rel"]:src["con"]}
    ds.patch_con={gid:tuple(np.asarray(r["patches"]).T)}
    ds.samples=[(gid,dict(r_obj=src["radius"],total_scale=r["scale"],reg=np.zeros(3,"f"),
                         reg_mask=np.zeros(3,bool),ids3=[],ids4=[]))]
    ds.hm_tasks={gid:[(np.full(6,-1),0,np.zeros((0,3),"f"))]}
    keys=["patch_feat","patch_local","patch_local_mask","unit_feat","rel_type","log_robj"]
    first=Stage1Dataset.__getitem__(ds,0)
    a={k:first[k][None] for k in keys}
    ds.com_feat=True;ds.fstats=stats
    second=Stage2Dataset.__getitem__(ds,0)
    if second["hm_mask"].any() or second["hm_n_groups"].item()!=0:raise ValueError("Invalid mask")
    b={k:second[k][None] for k in keys+["point_feat","point_patch","point_patch3","point_patch3_w"]}
    b["cond_pos"]=torch.from_numpy(((obj["pts"]-obj["com"])*(r["scale"]/src["radius"])).astype("f"))[None]
    b["cond_nrm"]=torch.from_numpy(obj["nrm"])[None]
    np.testing.assert_array_equal(np.flatnonzero(first["unit_feat"][:,9].numpy()),r["units"])
    info=dict(points_m=src["points"],radius_m=src["radius"],link_contacts=src["con"],
              active_units=[net.units[i] for i in r["units"]])
    def package(one,two,info):
        for v in [*one.values(),*two.values()]:
            if not torch.isfinite(v).all():raise ValueError("Nonfinite network feature")
        return dict(logits=net.one(one)[0][0],features=two,net1=one,info=info,side=1)
    native=package(a,b,info)
    rec=[dict(link=int(link),position_part_m=pos) for link,pos in zip(src["links"],src["contact"],strict=True)]
    def adapt(norm):
        features,ctx=net.featurize(r["oid"],"right",dict(contacts=rec),np.eye(4),src["points"],
                     src["normals"],src["com"],src["radius"],feat_norm=norm,com_feat=norm,contact_geom=False,seed=SEED)
        return {k:v[None] for k,v in features.items()},ctx
    first,ctx=adapt(False);second,ctx2=adapt(True)
    if not ctx["active_units"]==ctx2["active_units"]==info["active_units"]:raise ValueError("Different active units")
    return native,package(first,second,ctx)
def generate():
    import torch
    from .condex_original import Original
    from .infer import model,PATHS
    from contactnet.teacher import condition,proposals
    from contactnet.decoding import geometry
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    net=Original("cpu")
    tro,_,task=model("round","cpu")
    source=BASE/"observations.json"
    checkpoint=json.loads(source.read_text())
    records=checkpoint["rows"]
    out=BASE/"blind.jsonl"
    start=time.monotonic()
    counts=Counter()
    with torch.inference_mode(),tempfile.TemporaryDirectory() as tmp,out.with_suffix(".tmp").open("w") as f:
        for i,r in enumerate(records,1):
            obs,src=observed(r,i,Path(tmp))
            x,common=original_inputs(net,r,src)
            for p in ("PPP","PPPP"):
                if len(r["units"])<len(p):continue
                if not net.enumerate(x["info"]["active_units"],"thumb",len(p)):
                    counts["no_valid_partition_"+p]+=1
                    continue
                rank=net.partitions(x,len(p))
                q=condition(obs,task,p)
                parts=proposals(q,8,3)
                a=net.decode(x,*rank[0])[0]
                b=net.decode(common,*net.partitions(common,len(p))[0])[0]
                methods=dict(original=[a],original_links=[b],tro=tro.predict(q,parts,1,1),
                       tro_net2=tro.predict(q,[a["part"]],1,1))
                beam=[]
                for c,lp in rank[:2]:beam.extend(net.decode(x,c,lp,beam=4))
                beam.sort(key=lambda c:-c["log_probability"])
                other=tro.predict(q,parts,4,2)
                budget=min(len(beam),len(other))
                if not 1<=budget<=8:raise ValueError("Invalid LP count")
                methods.update(original_beam=beam[:budget],tro_beam=other[:budget])
                geometry(q,[c for v in methods.values() for c in v])
                outrow=dict(serial=i,gid=r["gid"],oid=r["oid"],ds=r["ds"],profile=p,
                            surface=obs["meta"]["surface"],methods=methods)
                f.write(json.dumps(outrow,separators=(",",":"),allow_nan=False)+"\n")
                counts[p]+=1
            if i==1 or i%25==0:
                f.flush()
                print(i,dict(counts),round(time.monotonic()-start,1),flush=True)
    out.with_suffix(".tmp").replace(out)
    save_json(out.with_suffix(".json"),dict(sha256=digest(out),observations=digest(source),
        counts=counts,reference=net.meta,tro=digest(PATHS["round"][0]),task=task,
        task_origin="cached center of mass",tro_proposals=8,tro_seed=3,beam=4,top=2))
    print("blind",dict(counts))

def aggregate(table):
    stats=[]
    for method in sorted({r["method"] for r in table}):
        for ds in ("all","objaverse_5k","DGN_5k"):
            for p in ("all","PPP","PPPP"):
                g=[r for r in table if r["method"]==method and ds in ("all",r["ds"]) and p in ("all",r["profile"])]
                if not g:continue
                v=dict(method=method,source=ds,profile=p,n=len(g),objects=len({r["oid"] for r in g}),
                   valid=sum(r["valid"] for r in g),feasible=sum(r["feasible"] for r in g),
                   near=sum(r["near"] for r in g),both=sum(r["near"] and r["feasible"] for r in g),
                   avg_rho=fmean(r["rho"] or 0. for r in g),median_max_mm=median(r["max_mm"] for r in g))
                stats.append(v)
                if ds==p=="all":print(method,len(g),v["feasible"],v["both"],round(v["avg_rho"],5),round(v["median_max_mm"],2))
    return stats

def evaluate():
    from contactnet.teacher import condition,score
    from contactnet.decoding import geometry
    from .condex_eval import distinct
    src=BASE/"observations.json"
    path=BASE/"blind.jsonl"
    manifest=json.loads(path.with_suffix(".json").read_text())
    if digest(path)!=manifest["sha256"] or digest(src)!=manifest["observations"]:raise ValueError("Data mismatch")
    records=json.loads(src.read_text())["rows"]
    task=manifest["task"]
    checked=set();rows=[]
    with tempfile.TemporaryDirectory() as tmp,path.open() as f:
        last=None
        for row in map(json.loads,f):
            i=row["serial"];p=row["profile"]
            if (i,p) in checked:raise ValueError("Duplicated profile")
            checked.add((i,p))
            rec=records[i-1]
            if last!=i:
                obs,raw=observed(rec,i,Path(tmp))
                last=i
            if rec["gid"]!=row["gid"] or rec["oid"]!=row["oid"] or obs["meta"]["surface"]!=row["surface"]:
                raise ValueError("Changed observation")
            q=condition(obs,task,p)
            memo={}
            m=row["methods"]
            if m["original"][0]["part"]!=m["tro_net2"][0]["part"]:raise ValueError("Changed grouping")
            if len(m["original_beam"])!=len(m["tro_beam"]):raise ValueError("Unequal LP counts")
            for name,candidates in m.items():
                if any("rho" in c for c in candidates):raise ValueError("Already scored")
                values=[]
                for c in candidates:
                    ids=tuple(c["anchors"]); old=c["max_distance_mm"]
                    geometry(q,[c])
                    if not np.isclose(c["max_distance_mm"],old,atol=1e-5):raise ValueError("Wrong distances")
                    if ids not in memo:memo[ids]=score(q,ids,task,c["part"]) if distinct(c) else None
                    values.append(memo[ids])
                choices=[(name,0)]
                if name.endswith("_beam"):
                    best=max(range(len(values)),key=lambda j:values[j] if values[j] is not None else -1.)
                    choices.append((name.replace("_beam","_lp"),best))
                for method,idx in choices:
                    c=candidates[idx]
                    rows.append(dict(method=method,gid=rec["gid"],oid=rec["oid"],ds=rec["ds"],family=rec["kind"],
                        profile=p,active=len(rec["units"]),links=len(raw["links"]),radius_m=raw["radius"],
                        valid=distinct(c),feasible=values[idx] is not None,rho=values[idx],max_mm=c["max_distance_mm"],
                        mean_mm=c["distance_mm"],near=c["max_distance_mm"]<=10,anchors=" ".join(map(str,c["anchors"])),
                        n_lp=len(candidates) if method.endswith("_lp") else 1))
            if len(checked)%100==0:print(len(checked),flush=True)
    if Counter(p for i,p in checked)!={k:manifest["counts"][k] for k in ("PPP","PPPP")}:raise ValueError("Missing rows")
    write_csv(BASE/"trials.csv",rows)
    write_csv(BASE/"summary.csv",aggregate(rows))
    save_json(BASE/"verified.json",dict(source=manifest["sha256"],stats=digest(BASE/"summary.csv"),trials=digest(BASE/"trials.csv")))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    flags=p.add_mutually_exclusive_group(required=True)
    for opt in ("prepare","generate","evaluate"):flags.add_argument("--"+opt,action="store_true")
    a=p.parse_args()
    if a.prepare:prepare()
    elif a.generate:generate()
    else:evaluate()
