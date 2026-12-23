"""Use the exact upstream batch model definitions and original Shadow checkpoints.

Temporary source imports avoid any writes to the source repositories. The
project's existing observation adapter provides features for private contacts.
"""
from pathlib import Path
import json,os,sys,subprocess,tempfile
from functools import lru_cache
import torch
import numpy as np
from .common import ROOT,DATA,LABELS,digest
from .scenes import key_name

REV="570a90999d29e53417b231e90699d203770130c2"
SOURCE=Path(os.getenv("CONDEX_ROOT",str(ROOT.parent/"ConDexScale")))
BRIDGE=Path(os.getenv("CONDEX_BRIDGE",str(ROOT.parent/"RobotExperiments/learning")))
EXPECTED={
"stage1_v11":"a6f96d987e3af5ff23f589c67e10215b33bec58df35a94aedd65c780e893f62c",
"stage2_cond_v1":"cfdf95b524ea2e6e063c99fe8b243278109ae9c1b2968327ffd4e02f92201c43",
"features.py":"8d68da5475d7de1630c253e8fd45ed77b69ff6767cad52e4dfff0ba2d691c195",
"models/observations.py":"548e88a830d44c8539d5164855dc88167f47008b23fe564201ce80619abd24a8",
"data/hand_links.json":"a6ea31b51e79bb012b13038508b1274c41283ee7561612b9d21f240f0a87e504",
"data/feat_stats.json":"55fe9893066053897ed1528afdf40cab4d5c82558b36ac59f3c008169d36daf4",
"data/partition_vocab.json":"a621db53040ca17d3f9648c07ab5428ea64665be41ac2ce4fb3f7b1803ea8885",
}
def verified(p,key):
    if digest(p)!=EXPECTED[key]:raise ValueError("ConDexScale file changed "+str(p))
    return p

def snapshot(folder):
    relpaths=["contraction_net/"+n+".py" for n in
       ["__init__","dataset","stage1_dataset","stage1_model","stage2_model","stage2_cond_model",
        "stage2_dataset","stage2_cond_dataset","partition_vocab"]]
    relpaths+=["contraction_gt/"+n+".py" for n in ["__init__","units","metric"]]
    hashes={}
    for name in relpaths:
        data=subprocess.check_output(["git","-C",str(SOURCE),"show",REV+":"+name])
        path=folder/name
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_bytes(data)
        hashes[name]=digest(path)
    path=folder/"data/dexonomy/contact_cache/meta.json"
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_bytes((SOURCE/"data/dexonomy/contact_cache/meta.json").read_bytes())
    meta=json.loads(path.read_text())
    original=json.loads((BRIDGE/"data/hand_links.json").read_text())
    if any(meta[k]!=v for k,v in original.items()):raise ValueError("Different hand metadata")
    return hashes

@lru_cache(maxsize=1)
def pack():
    record=json.loads((DATA/"condex_inputs.json").read_text())
    if record["index"]!=digest(DATA/"index.json"):raise ValueError("Stale contact join")
    for k,v in record["sequences"].items():
        if digest(DATA/(k+".json"))!=v["sha256"]:raise ValueError(k)
    return record

def shadow_link(segment):
    finger,_,bone=segment.partition("_")
    if finger=="palm":return "rh_palm"
    return "rh_"+{"index":"ff","middle":"mf","ring":"rf","pinky":"lf","little":"lf","thumb":"th"}[finger]+{
      "01":"proximal","02":"middle","03":"distal"}[bone]

def compatible(t,p):
    active=t["active"]
    if len(active)<len(p):return "not_enough_regions"
    if len({a//6 for a in active})>1:return "two_hands_on_same_part"
    if 0 not in active and 6 not in active:return "missing_thumb"
    return "eligible"

class Original:
    def __init__(self,device="cpu"):
        for k in EXPECTED:
            if "/" in k or k.endswith(".py"):verified(BRIDGE/k,k)
        self.folder=tempfile.TemporaryDirectory(prefix="tro-condex-")
        root=Path(self.folder.name)
        hashes=snapshot(root)
        if "contraction_net" in sys.modules:raise RuntimeError("Use a clean interpreter")
        sys.path[:0]=[str(root),str(BRIDGE)]
        from contraction_net.stage1_model import Stage1Net
        from contraction_net.stage2_cond_model import Stage2CondNet
        from contraction_net.stage2_cond_dataset import canonical_order,Stage2CondDataset
        from contraction_net.partition_vocab import PartitionVocab,enumerate_valid
        from models.observations import observed_group_masks,UNITS,_LINK_NAMES
        import features
        for key,mod in list(sys.modules.items()):
            if key.startswith("contraction_net") or key.startswith("contraction_gt"):
                if not Path(mod.__file__).resolve().is_relative_to(root):raise ValueError("Wrong network source")
        if Path(features.__file__).resolve()!=BRIDGE/"features.py":raise ValueError("Wrong feature code")
        self.canonical=canonical_order
        self.featurize=features.build_observed_inputs
        self.mask=observed_group_masks
        self.check_mask=Stage2CondDataset._group_masks
        self.enumerate=enumerate_valid
        self.links=_LINK_NAMES
        self.units=UNITS
        self.device=device
        self.vocab=PartitionVocab.load(verified(SOURCE/"data/contraction_net/partition_vocab.json","data/partition_vocab.json"))
        verified(SOURCE/"data/contraction_net/feat_stats.json","data/feat_stats.json")
        self.one=Stage1Net(len(self.vocab))
        self.two=Stage2CondNet(self.vocab,d_pf=11,d_ptf=10)
        self.meta=dict(revision=REV,repo="IlkwonHong/ConDexScale",source=hashes,inputs=EXPECTED,
                     device=device,training="Dexonomy Shadow",checkpoints={},adapter=str(BRIDGE),
                     counts_by_arity={str(n):int((self.vocab.n_of==n).sum()) for n in (2,3,4)})
        for key,net in (("stage1_v11",self.one),("stage2_cond_v1",self.two)):
            file=verified(SOURCE/"checkpoints"/key/"best.pt",key)
            saved=torch.load(file,map_location="cpu",weights_only=True)
            net.load_state_dict(saved["model"],strict=True)
            net.to(device).eval()
            self.meta["checkpoints"][key]=dict(sha256=EXPECTED[key],epoch=saved["epoch"],args=saved["args"],
                            parameters=sum(x.numel() for x in net.parameters()),strict=True)
        self.meta["torch"]=str(torch.__version__)

    def inputs(self,e,t,obs,*,segments=None,cad=None):
        if (segments is None)!=(cad is None):raise ValueError("Provide contact links and the matching object geometry together")
        seg=pack()["segments"][key_name(e,t["name"])] if segments is None else segments
        s=obs["surf"]
        shape=pack()["geometry"][t["shape"]] if cad is None else cad
        shift=np.array(shape["surface_centroid"])
        points=(s["xyz"]+shift).astype("f")
        normals=-s["normal"].astype("f")
        com=np.array(shape["cad_center_mass"],dtype="f")
        radius=shape["radius_m"]
        if points.shape!=(2048,3):raise ValueError("Unexpected point count")
        side=t["active"][0]//6
        records=[dict(link=self.links.index(shadow_link(label)),position_part_m=pos)
               for label,pos in zip(seg,t["surface_mesh_m"],strict=True)]
        np.testing.assert_allclose(np.array(t["surface_mesh_m"])-shift,
                       obs["x"]*s["radius"]+s["origin"],atol=2.e-7,rtol=0.)
        common=(t["name"],["left","right"][side],dict(contacts=records),e["world_from_mesh"][t["name"]],
                 points,normals,com,radius)
        def make(norm):
            values,info=self.featurize(*common,feat_norm=norm,com_feat=norm,contact_geom=False,seed=17)
            if any(not torch.isfinite(v).all() for v in values.values()):raise ValueError("Nonfinite feature")
            return {k:v[None].to(self.device) for k,v in values.items()},info
        a,info=make(False)
        b,other=make(True)
        assert set(info["active_units"])==set(other["active_units"])=={LABELS[u%6] for u in t["active"]}
        logits,_,_=self.one(a)
        return dict(logits=logits[0],features=b,net1=a,info=info,side=side)

    def partitions(self,x,n):
        valid=self.enumerate(x["info"]["active_units"],"thumb",n)
        ids=sorted(self.vocab.id_of(v) for v in valid)
        if not ids:raise ValueError("No observed class")
        prob=x["logits"][ids].log_softmax(0).tolist()
        return sorted(zip(ids,prob),key=lambda kv:(-kv[1],kv[0]))

    def encoded(self,x,cid):
        info=x["info"]
        groups=self.vocab.classes[cid]
        groups=[list(groups[j]) for j in self.canonical(groups)]
        n=len(groups)
        if groups[0]!=["thumb"]:raise ValueError("Expected thumb first")
        assign=np.full(6,-1,dtype=np.int64)
        part=[-1]*12
        for j,group in enumerate(groups):
            for u in group:
                assign[self.units.index(u)]=j
                part[6*x["side"]+LABELS.index(u)]=j
        con=info["link_contacts"]
        pts,r=info["points_m"],info["radius_m"]
        mask,missing=self.mask(con,0,assign,n,pts,r)
        if missing:raise ValueError("Missing hand group")
        ref=self.check_mask(None,con,0,assign,n,pts,r,None)[:n]
        if ref.any(1).all():np.testing.assert_array_equal(mask,ref)
        run=dict(x["features"],cond_ug=torch.from_numpy(assign)[None].to(self.device),
                 cond_mask=torch.from_numpy(mask)[None].to(self.device),cond_n=torch.tensor([n],device=self.device))
        _,_,z,h=self.two.embed(run)
        return run,z,h,part,mask,ref,len(pts)

    def logprobs(self,run,z,h,prefix,k):
        b=len(prefix)
        batch={key:run[key].expand(b,*run[key].shape[1:]) for key in ("cond_n","cond_pos","cond_nrm","cond_mask")}
        _,_,logpost=next(self.two.chain_logits(z.expand(b,-1,-1),h.expand(b,-1,-1),
                                            batch,prefix,k_from=k,k_to=k+1))
        return logpost

    def decode(self,x,cid,lp=0.,beam=1):
        run,z,h,part,mask,ref,n_points=self.encoded(x,cid)
        n=len(mask)
        prefix=torch.empty((1,0),device=self.device,dtype=torch.long)
        scores=torch.tensor([lp],device=self.device)
        for k in range(n):
            logpost=self.logprobs(run,z,h,prefix,k)
            combined=(scores[:,None]+logpost).flatten()
            if beam==1:
                ind=combined.argmax().reshape(1)
                scores=combined[ind]
            else:
                scores,ind=combined.topk(beam)
                ok=scores.isfinite();scores,ind=scores[ok],ind[ok]
            if not scores.isfinite().all() or not len(scores):raise ValueError("Empty Net2 support")
            prefix=torch.cat([prefix[ind//n_points],(ind%n_points)[:,None]],1)
        return [dict(anchors=ids,part=part,log_probability=float(sc),partition_id=int(cid),
                     n_mask=mask.sum(1).tolist(),empty_mask_fallback=int((~ref.any(1)).sum()))
                for ids,sc in zip(prefix.tolist(),scores.tolist(),strict=True)]
