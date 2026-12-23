"""Comparison integrity checks. No private observations are used for training."""
import csv,json
from collections import Counter
import unittest
import numpy as np
from .common import DATA,PARTS,RUN,digest
from .condex_original import compatible,shadow_link
from .condex_predict import surface_name
from .condex_eval import distinct,checked_source
from .condex_tables import read,paired,trials

BASE=RUN/"condex"
class Comparison(unittest.TestCase):
    def test_single_observed_hand(self):
        for slots,correct in [([0,1,2],"eligible"),([6,8,9],"eligible"),([0,7,9],"two_hands_on_same_part"),
                              ([7,9,10],"missing_thumb"),([6,9],"not_enough_regions")]:
            self.assertEqual(compatible(dict(active=slots),"PPP"),correct)
        self.assertEqual(compatible(dict(active=[6,7,9]),"PPPP"),"not_enough_regions")
        self.assertEqual(shadow_link("thumb_02"),"rh_thmiddle")
        self.assertEqual(shadow_link("pinky_03"),"rh_lfdistal")
        self.assertEqual(shadow_link("palm"),"rh_palm")
        with self.assertRaises(ValueError):surface_name(True,True)
        self.assertFalse(distinct(dict(anchors=[1,2,1])))

    def test_both_clean_subset(self):
        def row(ok,clean=True):return dict(strict=ok,near_strict=False,clean=clean)
        a=dict(x=row(True),y=row(False,False),z=row(False))
        b=dict(x=row(True),y=row(True),z=row(True))
        self.assertEqual(paired(a,b)["current"],3)
        self.assertEqual(paired(a,b,lambda x,y:x["clean"] and y["clean"])["current"],2)
        with self.assertRaises(ValueError):paired(a,dict(q=row(False)))

    @unittest.skipUnless((DATA/"tip_clear/index.json").is_file(),"No geometry probes")
    def test_surface_replacement(self):
        folder=DATA/"tip_clear"
        meta=json.loads((folder/"index.json").read_text())
        for name,cfg in meta["objects"].items():
            p=folder/f"obj_{PARTS[name]:06d}.npz"
            self.assertEqual(digest(p),cfg["surface"])
            raw=DATA/"objects"/p.name
            self.assertEqual(digest(raw),cfg["original"])
            with np.load(p) as sample,np.load(folder/(name+"_pool.npz")) as pool,np.load(folder/(name+"_probe.npz")) as z,np.load(raw) as old:
                a=sample["pool_indices"]
                self.assertEqual(len(set(a)),2048)
                self.assertFalse(z["code"][a].any())
                np.testing.assert_array_equal(a>=2048,z["code"][:2048]!=0)
                for key in ("object_xyz","object_normal","face"):
                    np.testing.assert_array_equal(pool[key][:2048],old[key])
                    np.testing.assert_array_equal(sample[key],pool[key][a])
                np.testing.assert_array_equal(old["mesh_centroid"],sample["mesh_centroid"])

    @unittest.skipUnless((BASE/"fixed/verified.json").is_file(),"No prediction packs")
    def test_matched_predictions(self):
        keys=None
        for name in ("fixed","clear","adaptive"):
            folder=BASE/name
            if not (folder/"verified.json").exists():continue
            cfg,blind,sign=checked_source(folder)
            self.assertEqual(cfg["seed"],17)
            self.assertEqual(cfg["original"]["checkpoints"]["stage1_v11"]["epoch"],12)
            self.assertEqual(cfg["original"]["checkpoints"]["stage2_cond_v1"]["epoch"],46)
            counts=Counter(k[1]for k in blind)
            self.assertEqual(counts,dict(PPP=213,PPPP=186))
            if keys is None:keys=set(blind)
            self.assertEqual(keys,set(blind))
            verify=json.loads((folder/"verified.json").read_text())
            self.assertEqual(sign,verify["source"])
            for r in read(folder/"verified.jsonl",verify):
                b=blind.pop((r["id"],r["profile"]))
                methods=b["methods"]
                self.assertEqual(methods["original"][0]["part"],methods["tro_net2"][0]["part"])
                for key in ["original","tro","tro_net2","original_beam","tro_beam"]:
                    raw=methods[key][0]["anchors"]
                    result=r["results"][key]
                    self.assertEqual(result["index"],0)
                    self.assertEqual([g["anchor"]for g in result["selected"]["groups"]],raw)
                for m in ["tro","original"]:
                    cand=r["results"][m+"_beam"]["checked"]
                    self.assertEqual(r["matched_beam"],len(cand))
                    optimum=max(cand,key=lambda c:c["rho"] if c["rho"] is not None else -1.)
                    chosen=r["results"][m+"_lp"]
                    self.assertEqual(chosen["rho"],optimum["rho"])
                    self.assertEqual([g["anchor"]for g in chosen["selected"]["groups"]],optimum["anchors"])
            self.assertEqual(blind,{})

    @unittest.skipUnless((BASE/"fixed/reference-beam.json").exists(),"Bridge replay not installed")
    def test_distributed_decoder(self):
        b=BASE/"fixed"
        _,raw,source=checked_source(b)
        cfg=json.loads((b/"reference-beam.json").read_text())
        self.assertEqual(cfg["source"],source)
        self.assertEqual(cfg["greedy_agree"],len(raw))
        self.assertLess(cfg["max_logprob_error"],2.e-5)
        for r in read(b/"reference-beam.jsonl",cfg):
            record=raw.pop((r["id"],r["profile"]))
            for k in ("partition_id","part","anchors"):
                self.assertEqual(r["greedy"][k],record["methods"]["original"][0][k])
            self.assertEqual(r["eligible"],record["n_original_parts"])
        self.assertFalse(raw)

    @unittest.skipUnless((BASE/"fixed/free/summary.json").is_file(),"No dynamic data")
    def test_dynamics_and_time_step(self):
        for surface in ("fixed","clear"):
            if not (BASE/surface/"free/summary.json").exists():continue
            cfg,by=trials(surface,"free")
            self.assertEqual(len(by["original"]),108)
            self.assertTrue(all(r["attempted"] for m in by for r in by[m].values()))
            if (BASE/surface/"half/summary.json").exists():
                cfg2,half=trials(surface,"half")
                self.assertEqual(cfg["dt"],2*cfg2["dt"])
                for m in ("original","tro"):
                    self.assertEqual(len(half[m]),42)
                    self.assertEqual(sum(r["strict"]for r in half[m].values()),sum(r["strict"]for r in by[m].values() if r["kind"]=="leg"))
    def test_distance_constraint_is_applied_before_optimization(self):
        from .condex_tradeoff import constrained
        pool=[dict(max_distance_mm=10.001,rho=4.0),dict(max_distance_mm=10.,rho=1.0),
              dict(max_distance_mm=5.,rho=None),dict(max_distance_mm=8.,rho=0.)]
        self.assertEqual(constrained(pool,None),(True,True,4.0))
        self.assertEqual(constrained(pool,10.),(True,True,1.0))
        self.assertEqual(constrained(pool,8.),(True,True,0.0))
        self.assertEqual(constrained(pool,5.),(True,False,0.0))
        self.assertEqual(constrained(pool,3.),(False,False,0.0))

    @unittest.skipUnless((BASE/"hot3d_val/verified.json").is_file(),"No HOT3D comparison")
    def test_public_held_out_inputs(self):
        b=BASE/"hot3d_val"
        info=json.loads((b/"blind.json").read_text())
        manifest=json.loads((b/"observations.json").read_text())
        self.assertEqual(info["input"],digest(b/"observations.json"))
        self.assertEqual(info["profiles"],dict(PPP=169,PPPP=152))
        split=manifest["split"]
        self.assertEqual(split["val_people"],["P0002","P0009"])
        self.assertEqual(split["val_objects"],[4,9,14,19,24,29])
        seen=set()
        for z in manifest["observations"]:
            self.assertNotIn(z["clip"],seen)
            seen.add(z["clip"])
            for key,field in [("participant","people"),("object_id","objects")]:
                self.assertIn(z[key],split["val_"+field])
                self.assertNotIn(z[key],split["test_"+field])
            self.assertTrue(set(z["active"])&{0,6})
            self.assertEqual(len({s//6 for s in z["active"]}),1)
        self.assertEqual(len(seen),169)
        for r in read(b/"blind.jsonl",info):
            c=r["candidates"]
            self.assertIn(r["meta"]["clip"],seen)
            self.assertEqual(len(c["original_beam"]),len(c["tro_beam"]))
            for key in ("tro_net2","tro_net2_nohistory"):self.assertEqual(c[key][0]["part"],c["original"][0]["part"])
            self.assertTrue(all("rho" not in v for g in c.values() for v in g))

    @unittest.skipUnless((BASE/"dexonomy_val/verified.json").is_file(),"No Dexonomy comparison")
    def test_shadow_reference_inputs(self):
        from .condex_dexonomy import is_val
        b=BASE/"dexonomy_val"
        info=json.loads((b/"blind.json").read_text())
        manifest=json.loads((b/"observations.json").read_text())
        self.assertEqual(info["observations"],digest(b/"observations.json"))
        self.assertEqual(len({z["oid"] for z in manifest["rows"]}),506)
        self.assertEqual(len(manifest["rows"]),506)
        for z in manifest["rows"]:
            self.assertTrue(is_val(z["oid"]))
            self.assertIn(4,z["units"])
            self.assertTrue(z["patches"])
            self.assertFalse({"anchor_pos","rho","min_alpha","verdict"}&set(z))
        groups=Counter()
        for r in read(b/"blind.jsonl",info):
            c=r["methods"]
            self.assertEqual(len(c["original_beam"]),len(c["tro_beam"]))
            self.assertEqual(c["tro_net2"][0]["part"],c["original"][0]["part"])
            self.assertTrue(all("rho" not in v for g in c.values() for v in g))
            groups[r["profile"]]+=1
        self.assertEqual(groups,dict(PPP=506,PPPP=419))

    @unittest.skipUnless((BASE/"fixed/matched.json").is_file(),"No common-sampling comparison")
    def test_common_sampling_and_budget(self):
        for name in ("fixed","clear"):
            b=BASE/name
            if not (b/"matched.json").is_file():continue
            _,raw,signature=checked_source(b)
            meta=json.loads((b/"matched-blind.json").read_text())
            self.assertEqual(meta["condition"],signature)
            self.assertEqual(meta["args"]["draws"],128)
            v=json.loads((b/"matched.json").read_text())
            self.assertEqual(v["source"],meta["sha256"])
            scored={(r["id"],r["profile"]):r for r in read(b/"matched.jsonl",v)}
            for z in read(b/"matched-blind.jsonl",meta):
                k=z["id"],z["profile"]
                expected=raw.pop(k)["methods"]["original"][0]
                self.assertEqual(z["partition"],expected["partition_id"])
                actual=scored.pop(k)["results"]
                limit=z["budget"]
                self.assertEqual(limit,min(len(c["ranked"])for c in z["blind"].values()))
                for key,items in z["blind"].items():
                    self.assertEqual(len(items["samples"]),128)
                    ids=set()
                    for candidate in items["ranked"]:
                        self.assertNotIn("rho",candidate)
                        self.assertEqual(candidate["part"],expected["part"])
                        self.assertEqual(candidate["anchors"],items["samples"][candidate["draw"]])
                        ids.add(tuple(sorted(candidate["anchors"])))
                    self.assertEqual(len(ids),len(items["ranked"]))
                    checked=actual[key]["checked"]
                    self.assertEqual(len(checked),limit)
                    self.assertEqual([c["anchors"] for c in checked],[c["anchors"] for c in items["ranked"][:limit]])
                    optimum=max((c["rho"] for c in checked if c["rho"] is not None),default=None)
                    self.assertEqual(actual[key+"_lp"]["rho"],optimum)
            self.assertEqual(raw,{})
            self.assertEqual(scored,{})

    def test_cluster_bootstrap_keeps_paired_counts(self):
        from .condex_pairs import bootstrap,paired_change
        sums=np.asarray([[2,4,-2],[1,2,-1],[10,20,-10]])
        bounds=bootstrap(sums,257)
        np.testing.assert_allclose(bounds,[[2,-1],[2,-1]])
        with self.assertRaises(ValueError):bootstrap(sums[:1])
        with self.assertRaises(ValueError):list(paired_change({"a":{1:0},"b":{2:0}},"S1","a","b"))

    def test_near_and_load_are_both_required(self):
        from .condex_near import outcome
        s=outcome([None,0.,1.,2.],{0,1,2},[0,1,2,3])
        self.assertEqual((s["near_draw"],s["best_draw"]),(2,3))
        self.assertEqual(s["fallback_rho"],1.)
        s=outcome([None,0.,1.,2.],{0,1},[0,1,2,3])
        self.assertTrue(s["near_feasible"])
        self.assertEqual(s["fallback_rho"],0.)
        s=outcome([None,0.,1.,2.],{0},[0,1,2,3])
        self.assertFalse(s["near_feasible"])
        self.assertEqual(s["fallback_rho"],2.)
        self.assertIsNone(outcome([None],{0},[0])["best_draw"])

    @unittest.skipUnless((BASE/"fixed/near.json").is_file(),"No reserved shortlist")
    def test_reserved_policy_uses_only_selected_indices(self):
        for name in ("fixed","clear"):
            b=BASE/name
            if not all((b/(k+".json")).is_file() for k in ("near","pool")):continue
            def src(k):return read(b/(k+".jsonl"),json.loads((b/(k+".json")).read_text()))
            n=0
            for a,q,p,r in zip(src("matched-blind"),src("near-blind"),src("pool"),src("near"),strict=True):
                self.assertEqual(len({(x["id"],x["profile"]) for x in (a,q,p,r)}),1)
                for m in ("original","tro"):
                    draws=a["blind"][m]["samples"]
                    rho=p["results"][m]["rho"]
                    near=set(q["methods"][m]["within"])
                    for k,indices in q["methods"][m]["indices"].items():
                        unique={tuple(sorted(draws[j])) for j in indices}
                        self.assertEqual(len(unique),8)
                        self.assertEqual(len(indices),8)
                        self.assertGreaterEqual(len(near.intersection(indices)),min(int(k),len({tuple(sorted(draws[j])) for j in near})))
                        if k=="8":continue
                        choice=r["results"][m+("_lp" if k=="2" else "")]
                        self.assertEqual([c["draw"] for c in choice["checked"]],indices)
                        for c in choice["checked"]:
                            self.assertEqual(c["rho"],rho[c["draw"]])
                            self.assertEqual(c["anchors"],draws[c["draw"]])
                        valid=[j for j in indices if rho[j] is not None]
                        local=[j for j in valid if j in near]
                        winner=max(local or valid,key=rho.__getitem__,default=indices[0])
                        self.assertEqual(choice["draw"],winner)
                        self.assertEqual(choice["rho"],rho[winner])
                        self.assertEqual(choice["selected"]["within10"],winner in near)
                n+=1
            self.assertEqual(n,399)

    def test_region_assignment(self):
        from .condex_oracle import distinct_regions
        options={0:{1,2},1:{1},2:{2},3:{2,3}}
        self.assertFalse(distinct_regions(options,[0,1,2]))
        self.assertTrue(distinct_regions(options,[0,1,3]))
        self.assertTrue(distinct_regions(options,[3,0,1]))

    @unittest.skipUnless((BASE/"gravity-support.csv").is_file(),"Gravity check missing")
    def test_dense_support(self):
        def read_csv(name):
            with (BASE/name).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
        summary=read_csv("gravity-support.csv")
        witness=read_csv("gravity-witnesses.csv")
        keys=set()
        for r in witness:
            pair=r["id"],r["profile"]
            self.assertNotIn(pair,keys)
            keys.add(pair)
            self.assertLessEqual(float(r["max_mm"]),10.0001)
            self.assertGreaterEqual(float(r["rho"]),0.)
            for k in ("indices","slots"):self.assertEqual(len(set(r[k].split())),len(r["profile"]))
        for r in summary:
            self.assertEqual(int(r["unresolved"]),0)
            self.assertEqual(sum(int(r[k]) for k in ("witness","upper_excluded","no_matching","mip_infeasible")),int(r["n"]))
            expected=sum(1 for _,p in keys if r["profile"] in ("all",p)) if r["surface"]=="adaptive" else 0
            self.assertEqual(expected,int(r["witness"]))

if __name__=="__main__":unittest.main()
