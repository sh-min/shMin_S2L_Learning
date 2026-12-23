"""Paired differences without treating repeated contact counts as independent trials."""
import csv,json
from collections import defaultdict
import numpy as np
from .common import RUN,digest,save_json
from .condex_tables import read
from .tables import write_csv

BASE=RUN/"condex"
BOOT=10000
SEED=2026

def cases(group):
    if group in ("hot3d_val","dexonomy_val"):
        b=BASE/group
        info=json.loads((b/"verified.json").read_text())
        if digest(b/"trials.csv")!=info["trials"]:raise ValueError("Wrong public scores")
        with (b/"trials.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                k=(r.get("clip",r.get("gid")),r.get("row"),r["profile"])
                yield r["method"],k,r.get("sequence",r.get("oid")),r["rho"]!="",float(r["rho"] or 0.),float(r["max_mm"])
    else:
        s,file=group.split("/")
        folder=BASE/s
        info=json.loads((folder/(file+".json")).read_text())
        for r in read(folder/(file+".jsonl"),info):
            for name,a in r["results"].items():
                yield name,(r["id"],r["profile"]),r["session"],a["rho"] is not None,a["rho"] or 0.,a["selected"]["max_mm"]

def bootstrap(sums,reps=BOOT):
    # Each cluster carries its original number of rows. Resample clusters
    # together with all their paired 3- and 4-point evaluations.
    if len(sums)<2 or (sums[:,0]<=0).any():raise ValueError("Need at least two observed clusters")
    rng=np.random.default_rng(SEED)
    totals=[]
    for start in range(0,reps,128):
        idx=rng.integers(len(sums),size=(min(128,reps-start),len(sums)))
        block=sums[idx].sum(1)
        totals.append(block[:,1:]/block[:,:1])
    return np.quantile(np.concatenate(totals),[.025,.975],axis=0)

def paired_change(rows,name,old,new):
    a,b=rows[old],rows[new]
    if not a or set(a)!=set(b):raise ValueError("Methods must cover the same conditions")
    numbers=[];blocks=defaultdict(list)
    for k in sorted(a):
        sides=[]
        if a[k][0]!=b[k][0]:raise ValueError("Cluster mismatch")
        for block,feasible,rho,distance in (a[k],b[k]):
            sides.append([rho,float(feasible),float(feasible and distance<=10),distance])
        numbers.append(sides);blocks[block].append(len(numbers)-1)
    vals=np.array(numbers)
    delta=vals[:,1,:]-vals[:,0,:]
    labels=["avg_rho","feasible","near_and_feasible","mean_max_mm"]
    sums=np.stack([np.r_[len(ids),delta[ids].sum(0)] for _,ids in sorted(blocks.items())])
    others=sums.sum(0)-sums
    omit=others[:,1:]/others[:,:1]
    public=name.endswith("_val")
    bounds=bootstrap(sums) if public else None
    cluster={"hot3d_val":"sequence","dexonomy_val":"object"}.get(name,"session")
    for j,metric in enumerate(labels):
        changes=delta[:,j]
        yield dict(experiment=name,old=old,new=new,metric=metric,n=len(a),cluster=cluster,n_clusters=len(blocks),
                original=vals[:,0,j].mean(),current=vals[:,1,j].mean(),delta=changes.mean(),
                higher=int((changes>1.e-8).sum()),tied=int((abs(changes)<=1.e-8).sum()),lower=int((changes< -1.e-8).sum()),
                leave_one_out_min=omit[:,j].min(),leave_one_out_max=omit[:,j].max(),
                cluster_p025=None if bounds is None else bounds[0,j],cluster_p975=None if bounds is None else bounds[1,j])

def main():
    sources=[s+"/"+n for s in ("fixed","clear","adaptive") for n in ("verified","runtime","matched","near")
        if (BASE/s/(n+".json")).is_file()]
    sources+=[n for n in ("hot3d_val","dexonomy_val") if (BASE/n/"verified.json").is_file()]
    saved=[]
    for name in sources:
        table=defaultdict(dict)
        for method,key,*data in cases(name):
            if key in table[method]:raise ValueError("Duplicate key")
            table[method][key]=data
        for old,new in (("original","tro"),("original","tro_net2"),("original_links","tro"),
                        ("original_lp","tro_lp"),("original_random","tro_random")):
            if old not in table or new not in table:continue
            rows=list(paired_change(table,name,old,new))
            saved.extend(rows)
            if new=="tro":
                b=rows[0];print(name,old,round(b["delta"],4),b["cluster_p025"],b["cluster_p975"],
                    round(b["leave_one_out_min"],4),round(b["leave_one_out_max"],4))
    write_csv(BASE/"paired-deltas.csv",saved)
    save_json(BASE/"paired-deltas.json",dict(seed=SEED,repetitions=BOOT,rows=saved))

if __name__=="__main__":main()
