"""Compare the exact original XML masks with the matching robotic tool masks."""
from pathlib import Path
import json
import numpy as np
from .common import save_json
from .mj_run import OUT,run
from .tables import write_csv

def test():
    output=[]
    folders=sorted([p for group in ["clear","controls","reselect"] for p in (OUT/group).iterdir()
                    if p.is_dir() and (p.name.startswith("top_") or group=="reselect")])
    for path in folders:
        r=json.loads((path/"result.json").read_text())
        dest=OUT/("sockets_"+path.parent.name)/path.name
        a,d=run(r["mode"],r["id"],r["profile"],stage=r["stage"],control=r["control"],load=r["nominal_load"],
             dt=r["dt"],exact=r["exact_servo"],clear=r.get("clear_start",False),push=r["command_push_n"],
             axis=r["axis"],preload=r["preload_n"],duration=r["duration"],folder=dest,sockets=True)
        with np.load(path/"trace.npz") as z:
            count=min(len(d["time"]),len(z["time"]))
            same=len(d["time"])==len(z["time"]) and all(np.array_equal(d[k],z[k]) for k in d)
            mm=float(np.linalg.norm(d["com"][:count]-z["com"][:count],axis=-1).max()*1000.)
        output.append(dict(group=path.parent.name,scene=path.name,identical=same,
                     original_pass=r["pass_full"],updated_pass=a["pass_full"],original_mm=r["max_mm"],
                     updated_mm=a["max_mm"],max_com_difference_mm=mm,
                     unexpected=a["unexpected"],socket_hulls=a["socket_collisions"]))
        print(path.name,same,r["pass_full"],a["pass_full"],mm,a["unexpected"],flush=True)
    write_csv(OUT/"socket-check.csv",output)
if __name__=="__main__":test()
