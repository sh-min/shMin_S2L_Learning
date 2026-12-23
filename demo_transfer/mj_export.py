"""Refresh portable scene XML from validated recorded inputs, preserving all traces."""
import json,argparse
from pathlib import Path
import numpy as np
from .common import digest,save_json
from .mj_scene import locate,build,clear_start,portable

def export(path):
    out=path/"result.json"
    r=json.loads(out.read_text())
    if r["trace_sha256"]!=digest(path/"trace.npz") or r["xml_sha256"]!=digest(path/"scene.xml"):
        raise ValueError("Archive changed")
    row=locate(r["mode"],r["id"],r["profile"])
    m,d,xml,meta=build(row,r["stage"],r["control"],r["dt"],sockets=bool(r.get("socket_collisions")))
    if r.get("clear_start",False):xml=clear_start(m,d,xml,meta)
    if not all(r[k]==v for k,v in meta.items()):raise ValueError("Scene does not match original run")
    with np.load(path/"trace.npz") as z:
        np.testing.assert_array_equal(d.qpos,z["qpos"][0])
        xml_file=portable(path,xml,d.qpos,z["ctrl"][0],r["nominal_load"])
    r["xml_sha256"]=digest(xml_file)
    save_json(out,r)
    print(path,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders",nargs="+",type=Path)
    for folder in p.parse_args().folders:export(folder)
