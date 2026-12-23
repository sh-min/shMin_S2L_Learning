"""Run the same free-body experiment for every frozen output, without an LP gate."""
import argparse,json,time
from statistics import median
from .common import RUN,digest,save_json
from .mj_run import run
from .mj_scene import OUT as MOV
from .tables import write_csv
ROOT=RUN/"condex"
POINTS=["original","tro","tro_net2","original_beam","tro_beam","original_lp","tro_lp"]

def read(folder,source="verified"):
    path=folder/(source+".jsonl")
    if digest(path)!=json.loads((folder/(source+".json")).read_text())["sha256"]:
        raise ValueError("Stale evaluation")
    with path.open() as f:
        for r in map(json.loads,f):
            if r["session"]=="261209_S1A2":yield r

def query(r,method):
    result=r["results"][method]
    row={k:v for k,v in r.items() if k!="results"}
    row.update(result)
    return row

def single(r,method,version,load,push,norm,save=False,dt=.0005,axis=(1.,0.,0.)):
    row=query(r,method)
    if not row.get("unique",True) or not row.get("selected"):raise ValueError("Invalid prediction")
    path=MOV/"condex"/version/(row["id"].split("_",2)[-1]+"_"+row["profile"]+"_"+method) if save else None
    return run("condex/"+version+"/"+method,row["id"],row["profile"],row=row,
            control="all",clear=True,exact=True,dt=dt,tip_norm=norm,push=push,load=load,axis=axis,folder=path)[0]

def reduce_result(r,method,x):
    res=r["results"][method]
    sol=res.get("selected")
    meta=dict(id=r["id"],session=r["session"],st=r["st"],kind=r["kind"],profile=r["profile"],method=method,
         near=bool(sol and sol["within10"]),max_distance_mm=sol["max_mm"] if sol else None,
         rho=res.get("rho"),gravity_rho=res.get("x1_rho"),attempted=x is not None)
    def item(k):return x[k] if x else None
    f=item("peak_normal_force_n") or []
    g=2 if x and x["gripper_part"] else 0
    clean=bool(x and x["clear_start_ok"] and x["initial_penetration_mm"]<.01)
    strict=bool(x and x["pass_full"] and clean and max(f[:g],default=0)<=60 and max(f[g:],default=0)<=10 and sum(f[:g])<=80)
    return dict(meta,clean=clean,prepush=bool(clean and item("gravity_hold")),
         full_force=bool(x and x["actual_peak_push_n"]==x["command_push_n"]),pose_hold=bool(clean and item("pose_hold")),
         contact_pass=bool(clean and item("pass_full")),strict=strict,near_strict=strict and meta["near"],
         max_mm=item("max_mm"),max_deg=item("max_deg"),first_exit=item("first_limit_s"),end_s=item("time_s"),
         actual_peak_push_n=item("actual_peak_push_n"),on=item("all_contacts_fraction"),end_on=item("last_all_contacts_fraction"),
         max_pad_n=max(f[:g],default=None),max_tip_n=max(f[g:],default=None),
         bad_collision=bool(x and (x["unexpected"] or x["interference"])))

def summarize(rows):
    stats=[]
    for k in sorted(set(x["method"] for x in rows)):
        plans=[r for r in rows if r["method"]==k]
        for kind in ["all","leg","top"]:
            for p in ["all"]+sorted(set(r["profile"] for r in plans)):
                s=[r for r in plans if (p=="all" or r["profile"]==p) and (kind=="all" or r["kind"]==kind)]
                if not s:continue
                counts={key:sum(x[key] for x in s) for key in ["attempted","clean","prepush","full_force","pose_hold",
                           "contact_pass","strict","near","near_strict","bad_collision"]}
                stats.append(dict(method=k,kind=kind,profile=p,n=len(s),**counts))
    return stats

def main(adaptive=False,source="verified",methods=None,load="gravity",push=5.,tip_norm=None,name="free",capture=(6,),kind="all",axis=(1.,0.,0.),dt=.0005,clear_surface=False):
    start=time.monotonic()
    if adaptive and clear_surface:raise ValueError("Incompatible surface conditions")
    surface="clear" if clear_surface else "adaptive" if adaptive else "fixed"
    folder=ROOT/surface
    methods=methods or POINTS
    sig=digest(folder/(source+".jsonl"))
    spec=dict(source=source,source_sha256=sig,load=load,push_n=push,tip_norm=tip_norm,methods=methods,kind=kind,capture=list(capture),
              session="261209_S1A2",dt=dt,clear=True,sockets=True,force_servo=True)
    if dt<=0 or not any(axis):raise ValueError("Invalid experiment")
    if list(axis)!=[1.,0.,0.]:spec["axis"]=list(axis)
    dest=folder/name
    dest.mkdir(exist_ok=True,parents=True)
    cfg=dest/"config.json"
    if cfg.exists() and json.loads(cfg.read_text())!=spec:raise ValueError("Change output name")
    save_json(cfg,spec)
    path=dest/"results.jsonl"
    results=[]
    previous={}
    if path.exists():
        with path.open() as f:
            for row in map(json.loads,f):previous[row["id"],row["profile"],row["method"]]=row
    with path.open("a") as f:
        for r in read(folder,source):
            if kind!="all" and r["kind"]!=kind:continue
            for method in methods:
                key=(r["id"],r["profile"],method)
                if key in previous:out=previous[key]
                else:
                    x=r["results"][method]
                    valid=x.get("unique",True) and x.get("selected")
                    sim=single(r,method,surface+"_"+name,load,push,tip_norm,r["k"] in capture,dt=dt,axis=axis) if valid else None
                    record=reduce_result(r,method,sim)
                    out=dict(record,report=sim)
                    f.write(json.dumps(out,separators=(",",":"),allow_nan=False)+"\n")
                    f.flush()
                results.append({k:v for k,v in out.items() if k!="report"})
            if len(results)==len(methods) or len(results)%(len(methods)*10)==0:
                print(len(results),r["id"],r["profile"],round(time.monotonic()-start,1),flush=True)
    stats=summarize(results)
    write_csv(dest/"trials.csv",results)
    write_csv(dest/"summary.csv",stats)
    save_json(dest/"summary.json",dict(config=spec,summary=stats,sha256=digest(path),elapsed=time.monotonic()-start))
    for row in stats:
        if row["profile"]=="all":print(row["method"],row["kind"],*[row[k] for k in ["n","attempted","clean","prepush","pose_hold","contact_pass","strict","near_strict"]])

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adaptive",action="store_true")
    p.add_argument("--clear-surface",action="store_true")
    p.add_argument("--name",default="free")
    p.add_argument("--methods",nargs="+")
    p.add_argument("--source",default="verified")
    p.add_argument("--load",choices=["gravity","pilot"],default="gravity")
    p.add_argument("--push",type=float,default=5.)
    p.add_argument("--dt",type=float,default=.0005)
    p.add_argument("--axis",type=float,nargs=3,default=[1.,0.,0.])
    p.add_argument("--tip-norm",type=float)
    p.add_argument("--capture",nargs="*",type=int,default=[6])
    p.add_argument("--kind",choices=["all","leg","top"],default="all")
    main(**vars(p.parse_args()))
