"""Pack the supplied keyframes for inference at original size. No model labels or training."""
import argparse
from bisect import bisect_left
from collections import Counter
import gzip, json, zipfile
from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .common import DATA,SOURCE,PARTS,SLOTS,shape,point_slot,world_matrix,save_npz,save_json
from .meshes import mesh,closest

TARGETS={"S1-A-2":"S1A2","S1-B-2":"S1B2","S1-C-2":"S1C2","S2":"S2"}
SIDES=["left","right"]

def records(z,path):
    with z.open(path) as stream, gzip.GzipFile(fileobj=stream) as f:
        for line in f: yield json.loads(line)

def bracket(t,times):
    i=max(0,min(len(times)-2,bisect_left(times,t)-1))
    dt=times[i+1]-times[i]
    return i,float(np.clip((t-times[i])/dt,0,1))

def at(a,b,u,scale):
    T=world_matrix(a,scale)
    U=world_matrix(b,scale)
    T[:3,3]=(1-u)*T[:3,3]+u*U[:3,3]
    T[:3,:3]=Slerp([0.,1.],Rotation.from_matrix([T[:3,:3],U[:3,:3]]))(u).as_matrix()
    return T

def norm_stats(x):
    if not x:return {}
    return dict(zip(["median","p95","max"],np.quantile(x,[.5,.95,1]).tolist()))

def prepare(z,folder,tag):
    paths=sorted(k for k in z.namelist() if k.startswith(folder+"/") and "/segments/" not in k)
    match=lambda tail: next(k for k in paths if k.endswith(tail))
    summary=json.loads(z.read(match(".summary.json")))
    scenario=summary["scenario"]
    box=scenario=="S2"
    name=tag+"_"+TARGETS[scenario]
    frames_path=match(".frames.jsonl.gz")
    g=records(z,frames_path)
    head=next(g)
    scales={p["scale"] for p in head["parts"]}
    if len(scales)!=1 or summary["twin_scale"] not in scales: raise ValueError("Unexpected scene scale")
    scale=scales.pop()
    # Use unique physics times, retaining poses and the two previous hand activity samples.
    fr={}
    for f in g:
        if "st" not in f or "parts" not in f:continue
        fr[f["st"]]=dict(parts=f["parts"], joints=f.get("joints",{}),
                          tracked=[bool(f["hands"][s].get("tracked")) for s in SIDES],
                          contacts=[(c["part"],point_slot(*c["with"].split(":")[1:])) for c in f.get("contacts",[]) if c["with"].startswith("hand:")],
                          snapped=f.get("snapped",[]))
    times=sorted(fr)
    phases=[]
    for path in paths:
        if not path.endswith(".keyframes.json"):continue
        for e in json.loads(z.read(path))["keyframes"]:
            if e["type"]!="phase":continue
            phases.append((path,e))
    want={e["hands"]["st"] for _,e in phases}
    steps={}
    ct=records(z,match(".contacts.jsonl.gz"))
    ch=next(ct)
    if ch["fields"][5:8] != ["plx","ply","plz"]:raise ValueError("Changed contact format")
    for r in ct:
        if r.get("st") in want and "c" in r:
            steps[r["st"]]=[c for c in r["c"] if c[1].startswith("hand:")]
    packed=dict(sequence_id=name,participant_id="unseen_demo",frame_id=[],timestamp_ns=[],
            frame_index=[],hand_present=[],object_id=[],object_uid=[],T_world_from_object=[],
            offsets=[0],active_mask=[],contact_xyz=[],contact_normal=[],slot_id=[])
    reprojection=[];projection=[];agreement=[];offsets=[];missing=[];gaps=[];inputs=[]
    for k,(path,e) in enumerate(phases,1):
        snap=e["hands"]
        t=snap["st"]
        if not times[0]<=t<=times[-1]:raise ValueError(f"{name} time outside clip: {t}")
        i,u=bracket(t,times)
        a,b=[fr[times[i+j]] for j in (0,1)]
        gaps.append((times[i+1]-times[i])*1000)
        offsets.append(abs(t-e["st"])*1000)
        poses={p:at(v,b["parts"][p],u,scale) for p,v in a["parts"].items()}
        actual=steps.get(t,[])
        def ident(part,side,seg,xyz):return (part,side,seg.split("_")[0],*xyz)
        present=Counter(ident(c[0],*c[1].split(":")[1:],c[5:8]) for c in actual)
        expected=Counter(ident(c["part"],side,c["seg"],c["pl"]) for side in SIDES for c in snap[side])
        if present != expected:
            raise ValueError(f"{name} {k} raw and annotated hand contacts differ, {present-expected} {expected-present}")
        if t not in steps: missing.append(k)
        item=dict(id=f"{name}_K{k:02d}",session=name,scenario=scenario,segment=Path(path).parent.name,
                    keyframe=k,source_index=e["k"],phase=e["phase"],leg=e.get("leg"),socket=e.get("socket"),
                    source_keyframes=path, event_t=e["t"],event_st=e["st"],contact_st=t,
                    interpolation_st=times[i:i+2],snap_to_event_ms=(t-e["st"])*1000,
                    scale=scale,source_contacts=len(actual),snapped=a["snapped"],
                    world_from_mesh={p:T.tolist() for p,T in poses.items()},targets=[])
        if box:
            item.update(hinge=head["joints"][0],angle_rad=(1-u)*a["joints"]["lid"]+u*b["joints"]["lid"])
        used={"top"} if not box else {"base","lid"}
        used.update(c[0] for c in actual)
        if e.get("leg"):used.add(e["leg"])
        if any(shape(v,box) not in ("leg","top","base","lid") for v in used):raise ValueError(used)
        used=sorted(used,key=lambda p:(p not in ("top","base"),p))
        for past in [2,1,0]:
            tt=t-past/30
            j=max(0,bisect_left(times,tt+1.e-8)-1)
            state=fr[times[j]]
            f=len(packed["frame_id"])
            packed["hand_present"].append(state["tracked"])
            packed["timestamp_ns"].append(round(tt*1.e9))
            packed["frame_id"].append(k if past==0 else -f-1)
            for pid in used:
                kind=shape(pid,box)
                obj=mesh(kind)[0]
                T=poses[pid] if not past else world_matrix(state["parts"][pid],scale)
                center=T.copy()
                center[:3,3]+=T[:3,:3]@obj.centroid
                row=len(packed["object_id"])
                for field,value in dict(frame_index=f,object_id=PARTS[kind],object_uid=pid,T_world_from_object=center).items():
                    packed[field].append(value)
                if past:
                    # History is an activity mask, never an invented prior cloud.
                    prior=[slot for part,slot in state["contacts"] if part==pid]
                    packed["active_mask"].append(np.isin(np.arange(12),prior))
                    packed["offsets"].append(len(packed["slot_id"]))
                    continue
                cs=[c for c in actual if c[0]==pid]
                slots=[point_slot(*c[1].split(":")[1:]) for c in cs]
                trace=dict(name=pid,shape=kind,row=row,slot_ids=slots,active=sorted(set(slots)),n=len(cs))
                if cs:
                    raw=np.array([c[5:8] for c in cs],float)/100
                    local,normal,d,tri=closest(kind,raw)
                    point=np.array([c[2:5] for c in cs])*[.01,-.01,.01]
                    wn=np.array([c[8:11] for c in cs])*[1,-1,1]
                    errors=np.linalg.norm((raw@T[:3,:3].T+T[:3,3])*scale-point,axis=1)*1000
                    dot=(normal*(wn@T[:3,:3])).sum(1)
                    reprojection.extend(errors);projection.extend(d*1000);agreement.extend(dot)
                    packed["contact_xyz"].extend(local-obj.centroid)
                    packed["contact_normal"].extend(normal)
                    packed["slot_id"].extend(slots)
                    trace.update(raw_mesh_m=raw.tolist(),surface_mesh_m=local.tolist(),
                                triangle=tri.tolist(),normal=normal.tolist(),projection_mm=(d*1000).tolist(),
                                normal_match=dot.tolist(),world_replay_error_mm=errors.tolist())
                packed["active_mask"].append(np.isin(np.arange(12),slots))
                packed["offsets"].append(len(packed["slot_id"]))
                item["targets"].append(trace)
        inputs.append(item)
    for key in ("contact_xyz","contact_normal"):
        packed[key]=np.array(packed[key],dtype=np.float32).reshape(-1,3)
    # Only the explicitly indexed target rows are inference inputs.
    packed["signature"]=sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()
    save_npz(DATA/f"{name}.npz",**packed)
    stats=dict(name=name,source=folder,scale=scale,events=len(phases),unique_snapshots=len(want),
        n_contacts=len(packed["slot_id"]),signature=packed["signature"],unrecorded_empty_steps=missing,
        world_error_session_mm=norm_stats(reprojection),nearest_mesh_mm=norm_stats(projection),
        opposed_normals=sum(int(v<0) for v in agreement),normal_median=float(np.median(agreement)),
        event_offset_ms=norm_stats(offsets),pose_gap_ms=norm_stats(gaps))
    save_json(DATA/f"{name}.json",dict(info=stats,frames=inputs))
    print(name,stats,flush=True)
    return stats

def run():
    stats=[]
    for tag in ("261209","261127"):
        with zipfile.ZipFile(SOURCE/f"demo_share_{tag}.zip") as z:
            folders=sorted({str(Path(k).parent) for k in z.namelist() if k.endswith(".summary.json") and "/segments/" not in k})
            for folder in folders:
                stats.append(prepare(z,folder,tag))
    save_json(DATA/"index.json",dict(sequences=stats,units=SLOTS))

if __name__=="__main__":
    run()
