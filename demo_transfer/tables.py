"""Summaries and point tables for fixed inputs. Repeated frames are descriptive only."""
from pathlib import Path
import argparse,csv,hashlib,json,statistics as stats
RUN=Path(__file__).resolve().parents[1]/"runs/demo_middle"
MODES=("round_base","round","mixed","enriched","local_round","local_enriched","round_near","local_round_near","focus8","local_focus8","axis8","local_axis8")
def write_csv(path,rows):
    if not rows:raise ValueError("Empty table")
    tmp=path.with_suffix(".csv.tmp")
    with tmp.open("w",newline="",encoding="utf-8-sig") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
def reduce(rows):
    n=len(rows)
    if not n:raise ValueError("No predictions")
    mean=lambda k:stats.fmean(r[k] or 0 for r in rows)
    return dict(queries=n,supported=sum(r["supported"] for r in rows),positive=sum((r["rho"] or 0)>1e-6 for r in rows),
              near_supported=sum(r["near_supported"] for r in rows),
              mean_rho_zero_failure=mean("rho"),mean_distance_mm=mean("mean_mm"),
              median_worst_mm=stats.median(r["max_mm"] for r in rows),
              mean_worst_mm=mean("max_mm"),mean_first_worst_mm=mean("first_max_mm"))
def tables(mode):
    folder=RUN/mode
    doc=json.loads((folder/"summary.json").read_text())
    path=folder/"predictions.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=doc["sha256"]:raise ValueError("Stale results")
    rows=[]
    coords=[]
    raw={}
    if (folder/"verified.json").exists():
        manifest=json.loads((folder/"verified.json").read_text())
        ref=folder/"raw-eval.csv"
        if manifest["prediction_sha256"]!=doc["sha256"] or hashlib.sha256(ref.read_bytes()).hexdigest()!=manifest["raw_eval_sha256"]:
            raise ValueError("Stale raw candidate evaluation")
        with ref.open(encoding="utf-8-sig") as source:
            for it in csv.DictReader(source):raw[it["id"],it["profile"]]=it["raw_rho"]
    for r in map(json.loads,path.open()):
        fixed=dict(method=mode,**{k:r[k] for k in ("id","session","k","phase","st","target","kind","profile","active_slots","status")})
        if "selected" not in r:continue
        s=r["selected"]
        rows.append(dict(**fixed,model=r["model"],n_lp=len(r["checked"]),rho=r["rho"],supported=r["rho"] is not None,
            near_supported=r["near_supported"],mean_mm=s["mean_mm"],max_mm=s["max_mm"],
            first_mean_mm=r["first_raw"]["mean_mm"],first_max_mm=r["first_raw"]["max_mm"]))
        for stage in ("selected","first_raw"):
            sol=r[stage]
            status=fixed["status"]
            rho=r["rho"]
            if stage=="first_raw":
                rho=raw.get((r["id"],r["profile"]))
                status="unchecked" if rho is None else "supported" if rho else "no_equilibrium"
            stage_meta=dict(fixed,status=status,rho=rho,within10=sol["within10"])
            p=0
            for g in sol["groups"]:
                if g["tool"]=="P":p+=1
                grip=g["tool"]=="G"
                h=sol["gripper"] if grip else None
                xyz=g["mesh_xyz_m"]
                world=g["world_xyz_m"]
                coords.append(dict(**stage_meta,stage=stage,point="G" if grip else "P"+str(p),part=g["part"],
                                  mesh_x_m=xyz[0],mesh_y_m=xyz[1],mesh_z_m=xyz[2],
                                  world_x_m=world[0],world_y_m=world[1],world_z_m=world[2],
                                  distance_mm=g["distance_mm"],regions=",".join(g["regions"]),
                                  gripper_aperture_m=h["width_at_contact_m"] if h else None))
                if h:
                    other=h["mesh_pair_m"][1];wx=h["world_pair_m"][1]
                    coords.append(dict(coords[-1],point="G2",mesh_x_m=other[0],mesh_y_m=other[1],mesh_z_m=other[2],
                                      world_x_m=wx[0],world_y_m=wx[1],world_z_m=wx[2],distance_mm=None,regions=""))
    write_csv(folder/"predicted-points.csv",coords)
    write_csv(folder/"metrics.csv",rows)
    return rows
def report(modes):
    summary=[]
    paired=[]
    by_model={}
    for mode in modes:
        if not (RUN/mode/"summary.json").exists():continue
        rows=tables(mode)
        by_model[mode]={(r["id"],r["profile"]):r for r in rows}
        assert len(rows)==len(by_model[mode])==417
        for target in ("all","top","leg","box"):
            eligible=[r for r in rows if target=="all" or r["kind"]==target]
            ids={r["id"] for r in eligible if len(r["profile"])==4}
            for profile in ("both",*sorted(set(r["profile"] for r in eligible))):
                part=[r for r in eligible if profile=="both" or r["profile"]==profile]
                summary.append(dict(method=mode,target=target,profile=profile,**reduce(part)))
                if profile=="both":continue
                subset=[r for r in part if r["id"] in ids]
                if len(subset)!=len(ids):raise ValueError("Unpaired input")
                paired.append(dict(method=mode,target=target,profile=profile,**reduce(subset)))
            if target=="all":
                print(mode,[(z["profile"],z["queries"],z["near_supported"],round(z["mean_rho_zero_failure"],3)) for z in paired[-2:]])
    changes=[]
    for a,b in (("mixed","enriched"),("round_base","round"),("enriched","local_enriched"),("round","local_round"),
                ("round","round_near"),("local_round","local_round_near"),("enriched","axis8"),("local_enriched","local_axis8"),
                ("axis8","local_axis8"),("focus8","local_focus8"),("focus8","axis8"),("local_focus8","local_axis8")):
        if not {a,b}<=set(by_model):continue
        before,after=by_model[a],by_model[b]
        assert before.keys()==after.keys()
        for target in ("all","top","leg","box"):
            x=[k for k,r in before.items() if target=="all" or r["kind"]==target]
            if b.startswith("local_") and not a.startswith("local_") and target in ("leg","box"):
                for k in x:
                    for name in ("rho","mean_mm","max_mm"):
                        assert abs((before[k][name] or 0)-(after[k][name] or 0))<=1.e-5,(a,b,k,name)
            for profile in ("both",*sorted({k[1] for k in x})):
                ids=[k for k in x if profile=="both" or k[1]==profile]
                A,B=[reduce([r[k] for k in ids]) for r in (before,after)]
                changes.append(dict(before=a,after=b,target=target,profile=profile,n=len(ids),
                    near_before=A["near_supported"],near_after=B["near_supported"],
                    supported_before=A["supported"],supported_after=B["supported"],
                    rho_zero_before=A["mean_rho_zero_failure"],rho_zero_after=B["mean_rho_zero_failure"],
                    distance_before_mm=A["mean_distance_mm"],distance_after_mm=B["mean_distance_mm"]))
    write_csv(RUN/"overview.csv",summary)
    write_csv(RUN/"paired-3-vs-4.csv",paired)
    if changes:write_csv(RUN/"changes.csv",changes)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("models",nargs="*",default=MODES)
    report(p.parse_args().models)
