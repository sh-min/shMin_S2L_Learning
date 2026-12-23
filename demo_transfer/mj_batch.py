"""Repeat the free-object test over every eligible keyframe in a specified session."""
import argparse,json,time
from collections import Counter
from statistics import median,mean
from .common import RUN,digest,save_json
from .mj_scene import OUT
from .mj_run import run
from .tables import write_csv

def batch(mode,session,name=None,stage="selected",control="all",load="gravity",push=5.,clear=True,exact=True,dt=.0005,kind=None,sockets=True,tip_cap=10.,preload=2.,tip_norm=None):
    source=RUN/mode/"predictions.jsonl"
    sig=digest(source)
    if sig!=json.loads((source.parent/"summary.json").read_text())["sha256"]:raise ValueError("Inconsistent inputs")
    start=time.monotonic()
    group=OUT/"bench"/(name or mode)
    group.mkdir(parents=True,exist_ok=True)
    config=dict(source_sha256=sig,model=mode,stage=stage,control=control,session=session,
                load=load,push=push,clear=clear,exact=exact,dt=dt)
    if kind is not None:config["kind"]=kind
    if tip_cap!=10. or preload!=2.:config.update(tip_cmd_cap_n=tip_cap,preload_n=preload)
    if tip_norm is not None:config["tip_norm_cap_n"]=tip_norm
    if sockets and kind!="leg" and session!="261127_S2":config["robot_socket_collisions"]=True
    cfg=group/"config.json"
    if cfg.exists() and json.loads(cfg.read_text())!=config:raise ValueError("Choose another output")
    save_json(cfg,config)
    path=group/"outcomes.jsonl"
    prior={}
    if path.is_file():
        for r in map(json.loads,path.open()):prior[r["id"],r["profile"]]=r
    stats=[]
    skips=Counter()
    with path.open("a") as fp,source.open() as ip:
        for r in map(json.loads,ip):
            if session!="all" and r["session"]!=session:continue
            if kind and r["kind"]!=kind:continue
            if "selected" not in r or (stage=="selected" and r["rho"] is None):
                skips[r["status"]]+=1
                continue
            k=(r["id"],r["profile"])
            if k in prior:out=prior[k]
            else:
                out,_=run(mode,*k,stage=stage,control=control,load=load,push=push,clear=clear,
                          exact=exact,dt=dt,row=r,sockets=sockets,tip_cap=tip_cap,preload=preload,tip_norm=tip_norm)
                fp.write(json.dumps(out,separators=(",",":"),allow_nan=False)+"\n")
                fp.flush()
            s=out
            g=2 if s["gripper_part"] else 0
            f=s["peak_normal_force_n"]
            strict=bool(s["pass_full"] and max(f[:g],default=0)<=60 and max(f[g:],default=0)<=10 and
                      s["initial_penetration_mm"]<.01 and (not g or sum(f[:g])<=80))
            stats.append(dict(id=s["id"],session=r["session"],k=r["k"],phase=r["phase"],kind=r["kind"],
                        profile=s["profile"],st=r["st"],nominal_rho=s["rho"],within10=s["near"],
                        corrected=s.get("clear_start_ok"),initial_penetration_mm=s["initial_penetration_mm"],
                        gravity_hold=s["gravity_hold"] if load=="gravity" else None,pose_hold=s["pose_hold"],
                        all_contacts_fraction=s["all_contacts_fraction"],current_contacts_end=s["last_all_contacts_fraction"],
                        unexpected=bool(s["unexpected"] or s["interference"]),max_mm=s["max_mm"],max_deg=s["max_deg"],
                        reached_s=s["time_s"],first_limit_s=s["first_limit_s"],applied_push_n=s["actual_peak_push_n"],
                        pass_full=s["pass_full"],pass_conservative_force_screen=strict,max_G_N=max(f[:g],default=0),
                        max_P_N=max(f[g:],default=0)))
            if len(stats)==1 or len(stats)%10==0:print(len(stats),k,round(time.monotonic()-start,2),flush=True)
    if not stats:raise ValueError("No simulations")
    write_csv(group/"trials.csv",stats)
    summary=[]
    for t in sorted({s["kind"] for s in stats})+["all"]:
        for p in sorted({s["profile"] for s in stats})+["both"]:
            rows=[s for s in stats if (p=="both" or s["profile"]==p) and (t=="all" or s["kind"]==t)]
            if not rows:continue
            r=dict(kind=t,profile=p,n=len(rows),distinct_object_times=len(set((s["session"],s["st"],s["id"].split("_")[-1]) for s in rows)),
                   init_free=sum(s["initial_penetration_mm"]<.01 for s in rows),pre_push_pose=sum((s["first_limit_s"] or 10.)>=.75 for s in rows),
                   full_force=sum(s["applied_push_n"]==push for s in rows),pose=sum(s["pose_hold"] for s in rows),
                   contacts_and_pose=sum(s["pass_full"] for s in rows),clean_init_and_pass=sum(s["pass_full"] and s["initial_penetration_mm"]<.01 for s in rows),
                   conservative=sum(s["pass_conservative_force_screen"] for s in rows),interference=sum(s["unexpected"] for s in rows),
                   median_max_mm=median(s["max_mm"] for s in rows),median_max_deg=median(s["max_deg"] for s in rows))
            summary.append(r)
            print(t,p,r["n"],r["init_free"],r["pre_push_pose"],r["pose"],r["contacts_and_pose"],r["conservative"],flush=True)
    write_csv(group/"summary.csv",summary)
    save_json(group/"summary.json",dict(config=config,summary=summary,skipped=skips,elapsed=time.monotonic()-start,
                                         sha256=digest(path),csv_sha256=digest(group/"trials.csv")))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode")
    p.add_argument("--session",default="261209_S1A2")
    p.add_argument("--kind",choices=["leg","top","box"])
    p.add_argument("--name")
    p.add_argument("--stage",choices=["selected","first_raw"],default="selected")
    p.add_argument("--control",choices=["none","all","tips","gripper"],default="all")
    p.add_argument("--load",choices=["pilot","gravity"],default="gravity")
    p.add_argument("--push",type=float,default=5.)
    p.add_argument("--as-predicted",dest="clear",action="store_false")
    p.add_argument("--lookup",dest="exact",action="store_false")
    p.add_argument("--legacy-native-masks",dest="sockets",action="store_false")
    p.add_argument("--dt",type=float,default=.0005)
    p.add_argument("--tip-cap",type=float,default=10.)
    p.add_argument("--tip-norm",type=float)
    p.add_argument("--preload",type=float,default=2.)
    batch(**vars(p.parse_args()))
