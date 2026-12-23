"""Construct a free object, one native tendon-driven 2F-85, and force-limited slide tips."""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from hashlib import sha256
import xml.etree.ElementTree as ET
import json,zipfile,os,shutil
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from contact_transfer.robotiq import grip_geometry,settings
from .common import ROOT,DATA,RUN,SOURCE,shape,digest

CT=Path(os.environ.get("CONTACT_TRANSFER",ROOT.parent/"scale-aware-contact-transfer"))
ASSET=(CT/".cache/robotiq_2f85").resolve()
OUT=RUN/"mujoco"
S1_XML="demo_share_261209/assets/mujoco/scene_real_x1.xml"
TIP_RADIUS=.003
DT=.0005

def portable(path,xml,initial,ctrl,load):
    # Keep paths relative to the model for local playback after moving the project.
    root=ET.fromstring(xml)
    if root.find("tendon") is not None:
        dest=(OUT if OUT in path.resolve().parents else path)/"assets"
        dest.mkdir(exist_ok=True,parents=True)
        prov=json.loads((ASSET/"provenance.json").read_text())
        for key,meta in prov["files"].items():
            if not (key.startswith("assets/") or key=="LICENSE"):continue
            f=dest/Path(key).name
            if not f.is_file():shutil.copy2(ASSET/key,f)
            if digest(f)!=meta["sha256"]:raise ValueError("Unexpected 2F-85 asset "+key)
        shutil.copy2(ASSET/"provenance.json",dest/"provenance.json")
        root.find("compiler").set("meshdir",os.path.relpath(dest,path))
    k=root.find("keyframe")
    if k is not None:root.remove(k)
    if load=="pilot":root.find("option").set("gravity","0 0 0")
    key=ET.SubElement(ET.SubElement(root,"keyframe"),"key",name="predicted",qpos=full_precision(initial))
    if len(ctrl):key.set("ctrl",full_precision(ctrl))
    ET.indent(root)
    file=path/"scene.xml"
    file.write_bytes(ET.tostring(root,encoding="utf-8",xml_declaration=True))
    return file

def vals(p):return " ".join(f"{v:.14g}" for v in np.asarray(p).reshape(-1))
def full_precision(p):
    """Exact binary64 round trip for values changed after XML compilation."""
    return " ".join(format(float(v),".17g") for v in np.asarray(p).ravel())
def pose(T):
    return dict(pos=vals(T[:3,3]),quat=vals(Rotation.from_matrix(T[:3,:3]).as_quat()[[3,0,1,2]]))

@lru_cache(maxsize=1)
def source_scene():
    with zipfile.ZipFile(SOURCE/"demo_share_261209.zip") as z:
        raw=z.read(S1_XML)
    src=ET.fromstring(raw)
    assert src.get("model")=="S1A2_mj_real"
    return src,sha256(raw).hexdigest()

@lru_cache(maxsize=14)
def events(session):
    return {e["id"]:e for e in json.loads((DATA/(session+".json")).read_text())["frames"]}

def locate(mode,tag,profile):
    path=RUN/mode/"predictions.jsonl"
    ref=json.loads((RUN/mode/"summary.json").read_text())
    if digest(path)!=ref["sha256"]:raise ValueError("Stale prediction table")
    with path.open() as f:
        for r in map(json.loads,f):
            if (r["id"],r["profile"])==(tag,profile):
                if "selected" not in r:raise ValueError("Not enough active contact regions")
                return r
    raise ValueError(f"Unknown input {mode} {tag} {profile}")

def initial_scene(h,shift,dt):
    if h:
        root=ET.parse(ASSET/"2f85.xml").getroot()
        root.find("compiler").set("meshdir",str(ASSET/"assets"))
        # The native XML root includes a nonzero mount offset.
        mount=root.find("worldbody/body")
        W=np.array(h["T_world_from_native"])
        W[:3,3]+=W[:3,:3]@np.fromstring(mount.get("pos"),sep=" ")-shift
        if mount.get("quat"):raise ValueError("Changed mounting frame")
        mount.attrib.update(pose(W))
        for k in (1,2):
            geo=root.find(".//default[@class='pad_box"+str(k)+"']/geom")
            geo.set("friction",".6 .005 .0001")
            geo.set("group","3")
    else:
        root=ET.fromstring('<mujoco><compiler angle="radian" autolimits="true"/><option cone="elliptic" impratio="10"/><asset/><worldbody/><actuator/></mujoco>')
    root.set("model","demo_free_hold")
    root.find("compiler").set("balanceinertia","true")
    root.find("option").attrib.update(timestep=str(dt),gravity="0 0 -9.81",integrator="implicitfast",iterations="100",tolerance="1e-9")
    return root

def s1_part(root,target,shift,W,sockets):
    src,_=source_scene()
    part=deepcopy(src.find(".//body[@name='"+target+"']"))
    if part is None or part.find("freejoint") is None:raise ValueError("Expected a free body in the user's x1 scene")
    T=np.array(W)
    T[:3,3]-=shift
    part.attrib.update(pose(T))
    mesh_names=set()
    for g in part.findall("geom"):
        for key in ["class"]:g.attrib.pop(key,None)
        # The source hand uses bit 2. Native robot collision shapes and
        # slides use bit 1. The 188 socket hulls otherwise ignore both.
        if sockets and g.get("name","").startswith("sock"):
            g.set("conaffinity",str(int(g.get("conaffinity","1"))|1))
        g.attrib.update(group="3",solref=".004 1",friction=".6 .005 .0001")
        if g.get("mesh"):mesh_names.add(g.get("mesh"))
    for mesh in src.findall("asset/mesh"):
        if mesh.get("name") in mesh_names:root.find("asset").append(deepcopy(mesh))
    root.find("worldbody").append(part)
    return [target]

def add_tip(root,i,group,shift,radius):
    # Three translational coordinates, one normal and two tangent drives. Gravity of
    # the small slide carriage alone is compensated. The object has no actuator.
    n=np.array(group["world_normal"])
    n/=np.linalg.norm(n)
    u=np.cross(n,np.eye(3)[int(np.abs(n).argmin())])
    u/=np.linalg.norm(u)
    W=np.eye(4);W[:3,:3]=np.stack([u,np.cross(-n,u),-n],axis=1)
    W[:3,3]=np.array(group["world_xyz_m"])+radius*n-shift
    name=f"P{i+1}"
    b=ET.SubElement(root.find("worldbody"),"body",name=name,gravcomp="1",**pose(W))
    for a,axis in enumerate(np.eye(3)):
        joint=f"{name}_drive{a}"
        ET.SubElement(b,"joint",type="slide",name=joint,axis=vals(axis))
        ET.SubElement(root.find("actuator"),"motor",name=joint,joint=joint,
                forcerange="-6 6" if a<2 else "0 10",ctrllimited="true",ctrlrange="-6 6" if a<2 else "0 10")
    ET.SubElement(b,"geom",name=name,type="sphere",size=str(radius),mass=".035",group="0",
            friction=".6 .005 .0001",condim="3",solimp=".95 .99 .001",solref=".004 1",rgba=".12 .44 .9 1")
    return name

def build(r,stage="selected",control="all",dt=DT,radius=TIP_RADIUS,sockets=True):
    e=events(r["session"])[r["event"]]
    if control not in ("all","gripper","none","tips"):raise ValueError(control)
    sol=r[stage]
    h=sol["gripper"] if control in ("all","gripper") else None
    tips=[g for g in sol["groups"] if g["tool"]=="P" and control in ("all","tips")]
    shift=np.array(r["T_world_from_object"])[:3,3]
    root=initial_scene(h,shift,dt)
    if r["kind"]=="box":
        from .mj_box import s2_parts
        bodies=s2_parts(root,e,shift)
    else:bodies=s1_part(root,r["target"],shift,e["world_from_mesh"][r["target"]],sockets)
    names=[add_tip(root,i,g,shift,radius) for i,g in enumerate(tips)]
    xml=ET.tostring(root,encoding="unicode")
    model=mj.MjModel.from_xml_string(xml)
    data=mj.MjData(model)
    data.qpos[:]=model.qpos0
    if h:
        for name,val in zip(h["joint_names"],h["qpos_rad"],strict=True):data.joint(name).qpos[:]=val
        data.ctrl[0]=np.mean([data.joint(side+"_driver_joint").qpos[0] for side in ("left","right")])*255/.8
    mj.mj_forward(model,data)
    if model.neq!=(3 if h else 0):raise ValueError("Unexpected constraint")
    if model.nu!=(1 if h else 0)+len(names)*3:raise ValueError("Unexpected actuator count")
    for b in bodies:
        T=np.array(e["world_from_mesh"][b])
        np.testing.assert_allclose(data.body(b).xpos,T[:3,3]-shift,atol=1.e-7)
        np.testing.assert_allclose(data.body(b).xmat.reshape(3,3),T[:3,:3],atol=1.e-7)
        if model.body_gravcomp[model.body(b).id]!=0:raise ValueError("Unexpected object gravity compensation")
    if model.body_dofnum[model.body(bodies[0]).id]!=6:raise ValueError("A floating target is required")
    check={}
    if h:
        grip=grip_geometry(model,data)
        p=np.array([x+.010*data.geom_xmat[ix[0]].reshape(3,3)[:,2] for x,ix in zip(grip["points"],grip["pad_geoms"])])
        check["pad_errors_mm"]=(1000*np.linalg.norm(p+shift-h["world_pair_m"],axis=1)).tolist()
        if max(check["pad_errors_mm"])>.51:raise ValueError(check)
    for name,g in zip(names,tips,strict=True):
        contact=data.body(name).xpos-radius*np.asarray(g["world_normal"])+shift
        np.testing.assert_allclose(contact,g["world_xyz_m"],atol=1.e-7)
    check["world_shift_m"]=shift.tolist()
    check["bodies"]=bodies
    if r["kind"]=="top" and sockets:
        socket_ids=[i for i in range(model.ngeom) if model.geom(i).name.startswith("sock")]
        if not socket_ids or not all(model.geom_conaffinity[i]&1 for i in socket_ids):raise ValueError("Disabled socket")
        check["socket_collisions"]=len(socket_ids)
    check["tips"]=names
    check["tip_targets"]=[g["part"] for g in tips]
    check["gripper_part"]=h["part"] if h else None
    check["mass_kg"]={b:float(model.body(b).mass[0]) for b in bodies}
    check["source_xml_sha256"]=source_scene()[1] if r["kind"]!="box" else None
    check["n_internal_equalities"]=int(model.neq)
    check["mujoco"]=mj.__version__
    return model,data,xml,check
@lru_cache(maxsize=1)
def native_table():
    with np.load(DATA.parent/"robotiq/native.npz") as z:return dict(z)

def clear_start(m,d,xml,meta,max_adjust=.010):
    """Open the initial pad posture and retract tip mounts along their original normals.

    There is no position correction, reference motion or object actuation after t=0.
    """
    root=ET.fromstring(xml)
    bodies={m.body(b).id for b in meta["bodies"]}
    tips={m.geom(b).id for b in meta["tips"]}
    def depth(tool):
        out=0.
        for c in d.contact:
            a,b=int(c.geom1),int(c.geom2)
            if m.geom_bodyid[a] in bodies:a,b=b,a
            if m.geom_bodyid[b] not in bodies or m.geom_bodyid[a] in bodies:continue
            if (tool is None and a not in tips) or a==tool:out=max(out,-float(c.dist))
        return out
    changes=[]
    success=True
    for n in meta["tips"]:
        idx=m.body(n).id
        g=m.geom(n).id
        init=m.body_pos[idx].copy()
        direction=-d.xmat[idx].reshape(3,3)[:,2].copy()
        def set_offset(t):
            m.body_pos[idx]=init+direction*t
            mj.mj_forward(m,d)
            return depth(g)
        hi=0.
        if depth(g)>1.e-8:
            hi=max_adjust
            if set_offset(hi)>1.e-8:
                hi=0.
                success=False
            else:
                lo=0.
                for _ in range(15):
                    mid=(lo+hi)/2
                    if set_offset(mid)>1.e-8:lo=mid
                    else:hi=mid
                hi=min(hi+.00001,max_adjust)
            set_offset(hi)
            root.find(".//body[@name='"+n+"']").set("pos",full_precision(m.body_pos[idx]))
        changes.append(round(hi*1000,6))
    delta=0.
    if meta["gripper_part"] and depth(None)>1.e-8:
        table=native_table()
        ids=[m.jnt_qposadr[m.joint(n).id] for n in table["joint_names"]]
        init=d.qpos[ids].copy()
        k=np.linalg.norm(table["q"]-init,axis=1).argmin()
        if not np.allclose(table["q"][k],init):raise ValueError("Incorrect native state")
        for j in range(k+1,len(table["q"])):
            width=table["aperture"][j]-table["aperture"][k]
            if width>max_adjust:break
            d.qpos[ids]=table["q"][j]
            mj.mj_forward(m,d)
            if depth(None)<=1.e-8:
                delta=float(width*1000)
                break
        if not delta:
            d.qpos[ids]=init
            success=False
        theta=np.mean([d.joint(s+"_driver_joint").qpos.item() for s in ("left","right")])
        d.ctrl[0]=theta*255/.8
        mj.mj_forward(m,d)
    meta.update(clear_start_ok=success,tip_retraction_mm=changes,extra_opening_mm=delta)
    return ET.tostring(root,encoding="unicode")
