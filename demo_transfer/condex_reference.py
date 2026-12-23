"""Independent parity check with the distributed single-hand inference adapter."""
import json,torch
import numpy as np
from .condex_original import Original,BRIDGE,verified
from .condex_predict import OUT,eligible_cases
from .common import digest,save_json

@torch.inference_mode()
def check():
    orig=Original("cpu")
    import predict as baseline
    if str(BRIDGE) not in str(baseline.__file__):raise ValueError("Wrong reference")
    net1=baseline.Stage1Net(len(orig.vocab))
    net2=baseline.Stage2CondNet(orig.vocab,d_pf=11,d_ptf=10)
    for key,network in [("stage1_v11",net1),("stage2_cond_v1",net2)]:
        path=verified(BRIDGE/"checkpoints"/key/"best.pt",key)
        baseline.load_weights(path,network)
    records=[]
    def compare(x,label,n):
        features=x["features"]
        for cid,lp in orig.partitions(x,n)[:2]:
            groups,counts,_,beams,(greedy,terms)=baseline.decode_partition(
                net2,features,x["info"],orig.vocab.classes[cid],np.zeros(2048,bool))
            r=orig.decode(x,cid,lp,beam=1)[0]
            if r["anchors"]!=list(greedy) or counts!=r["n_mask"]:raise ValueError((label,cid))
            np.testing.assert_allclose(r["log_probability"],lp+sum(terms),atol=2.e-5)
            records.append(dict(id=label,partition=cid,n=n,anchors=list(greedy),
                score_error=abs(r["log_probability"]-lp-sum(terms))))
    for name in ["base","lid"]:
        a,_=baseline.batch_for(name,1)
        b,info=baseline.batch_for(name,2)
        logits=orig.one(a)[0][0]
        torch.testing.assert_close(logits,net1(a)[0][0])
        x=dict(features=b,info=info,logits=logits,side=0)
        for n in (3,4):
            if len(info["active_units"])>=n:compare(x,name,n)
    for e,n,ts,obs in eligible_cases():
        if e["session"]!="261209_S1A2":break
        if e["keyframe"] not in (4,6,14,30):continue
        x=orig.inputs(e,ts[0],obs)
        for ng in [3,4]:
            if len(ts[0]["active"])>=ng:compare(x,e["id"]+"_"+n,ng)
    save_json(OUT/"original-replay.json",dict(n=len(records),script=digest(BRIDGE/"predict.py"),results=records))
    print(len(records),"matched reference greedy outputs, max logp error",max(x["score_error"] for x in records))
if __name__=="__main__":check()
