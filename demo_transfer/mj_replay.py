"""Standalone MuJoCo replay of a saved scene. Requires only mujoco and numpy.

The validation integrates motor commands and the declared load without resetting
the object after t=0. Interactive viewing displays the actual recorded frames.
"""
from pathlib import Path
import argparse,json,hashlib,time
import numpy as np
import mujoco as mj

def load(path):
    path=Path(path)
    report=json.loads((path/"result.json").read_text())
    for filename,key in [("trace.npz","trace_sha256"),("scene.xml","xml_sha256")]:
        if hashlib.sha256((path/filename).read_bytes()).hexdigest()!=report[key]:
            raise ValueError("Changed export "+filename)
    m=mj.MjModel.from_xml_path(str(path/"scene.xml"))
    d=mj.MjData(m)
    with np.load(path/"trace.npz",allow_pickle=False) as f:a=dict(f)
    mj.mj_resetDataKeyframe(m,d,m.key("predicted").id)
    np.testing.assert_allclose(d.qpos,a["qpos"][0],atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(d.ctrl,a["ctrl"][0],atol=1.e-12,rtol=5.1e-14)
    np.testing.assert_allclose(d.qvel,a["qvel"][0],atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(m.opt.timestep,report["dt"],atol=1.e-12)
    np.testing.assert_allclose(m.opt.gravity,[0,0,-9.81 if report["nominal_load"]=="gravity" else 0.])
    ids=[m.body(b).id for b in report["bodies"]]
    if m.body_dofnum[ids[0]]!=6 or any(m.body_gravcomp[i] for i in ids):raise ValueError("Object is constrained")
    # Preserve full floating-point precision for the initial state.
    d.qpos[:]=a["qpos"][0]
    d.ctrl[:]=0
    if report["gripper_part"]:d.ctrl[0]=np.mean([d.joint(x+"_driver_joint").qpos.item() for x in ["left","right"]])*255/.8
    mj.mj_forward(m,d)
    return report,m,d,ids,a

def replay(path):
    r,m,d,ids,a=load(path)
    start=d.xpos[ids[0]].copy()
    rot=d.xmat[ids[0]].reshape(3,3).copy()
    p=r["nominal_load"]=="pilot"
    force=-rot[:,2] if p else np.zeros(3)
    axis=np.array(r["axis"])
    com=np.zeros_like(a["com"])
    qpos=np.zeros_like(a["qpos"])
    degree=np.zeros_like(a["deg"])
    initial=d.xmat[ids].copy()
    dt=m.opt.timestep
    n=len(qpos)
    times=np.arange(n)*dt
    np.testing.assert_allclose(a["time"],times,atol=1.e-10,rtol=0.)
    phase=np.clip(np.minimum(times-.75,1.35-times)/.1,0.,1.)
    pushes=np.sin(.5*np.pi*phase)**2*r["command_push_n"]
    np.testing.assert_allclose(a["push_n"],pushes,atol=1.e-12)
    for i,t in enumerate(times):
        d.xfrc_applied[:]=0.
        d.xfrc_applied[ids[0],:3]=force+axis*a["push_n"][i]
        if p:
            center=d.xpos[ids[0]]-d.xmat[ids[0]].reshape(3,3)@rot.T@start
            d.xfrc_applied[ids[0],3:]=np.cross(center-d.xipos[ids[0]],force)
        mj.mj_forward(m,d)
        com[i]=d.xipos[ids]
        degree[i]=np.degrees(np.arccos(np.clip(((d.xmat[ids]*initial).sum(1)-1)*.5,-1,1)))
        qpos[i]=d.qpos
        if i<n-1:
            d.ctrl[:]=a["ctrl"][i]
            mj.mj_step(m,d)
        if d.warning.number.any():raise ValueError("Integration warning")
    err=float(np.linalg.norm(com-a["com"],axis=2).max()*1.e3)
    qe=float(np.max(np.abs(qpos-a["qpos"])))
    de=float(np.max(np.abs(degree-a["deg"])))
    held=bool(np.max(np.linalg.norm(com-com[0],axis=2))*1.e3<=10 and degree.max()<=10 and times[-1]>=r["duration"]-.5*dt)
    return dict(scene=str(Path(path).relative_to(Path(path).parents[1])),model=r["mode"],frames=n,mujoco=mj.__version__,
                max_qpos_difference=qe,max_com_difference_mm=err,max_angle_difference_deg=de,
                pose_hold=held,original_pose_hold=r["pose_hold"],same_pose_verdict=held==r["pose_hold"],
                close=err<=.1 and de<=.1 and held==r["pose_hold"])

def view(path,speed=.25):
    import mujoco.viewer as viewer
    r,m,d,ids,a=load(path)
    if speed<=0:raise ValueError("Use a positive speed")
    with viewer.launch_passive(m,d) as v:
        v.cam.lookat[:]=np.mean(a["com"][0],axis=0)
        v.cam.distance={"top":1.4,"base":1.5}.get(r["bodies"][0],.64)
        v.cam.azimuth=-115
        v.cam.elevation=-18
        t0=time.monotonic()
        while v.is_running():
            t=((time.monotonic()-t0)*speed)%(r["duration"]+.45)
            i=min(len(a["time"])-1,int(round(t/r["dt"])))
            with v.lock():
                d.qpos[:]=a["qpos"][i]
                d.qvel[:]=a["qvel"][i]
                d.ctrl[:]=a["ctrl"][i]
                d.time=a["time"][i]
                mj.mj_forward(m,d)
            v.sync()
            time.sleep(.004)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders",nargs="+",type=Path)
    p.add_argument("--view",action="store_true")
    p.add_argument("--speed",type=float,default=.25)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if args.view:
        if len(args.folders)!=1:p.error("Choose one scene in --view mode")
        view(args.folders[0],args.speed)
    else:
        rows=[]
        for path in args.folders:
            row=replay(path)
            rows.append(row)
            print(row["scene"],row["close"],row["same_pose_verdict"],"mm,deg",row["max_com_difference_mm"],row["max_angle_difference_deg"],flush=True)
        if args.out:args.out.write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
        if any(not r["close"] for r in rows):raise SystemExit(1)
