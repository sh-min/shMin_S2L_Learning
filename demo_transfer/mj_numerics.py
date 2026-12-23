"""Sanity tests on archived scenes and smaller time steps."""
import numpy as np
from .mj_run import run,OUT,schedule
from .common import save_json

def numerics():
    rows=[]
    for part in ("leg4","top"):
        tag="261209_S1A2_K06_"+part
        for step in (.0005,.00025):
            free,d=run("enriched",tag,"GPP",control="none",duration=.1,dt=step,push=0.)
            n=np.arange(len(d["time"]))
            expected=np.zeros((len(n),3))
            expected[:,2]=-.5*9.81*step**2*n*(n+1)
            disp=d["com"][:,0,:]-d["com"][0,0,:]
            error=float(np.max(np.abs(disp-expected)))
            np.testing.assert_allclose(disp,expected,atol=1.e-10,rtol=0.)
            assert free["n_internal_equalities"]==0 and d["ctrl"].shape[1]==0
            print(part,"free fall",step,disp[-1,2],error,flush=True)
            rows.append(dict(part=part,free_fall=True,dt=step,max_error_m=error,delta_z_m=disp[-1,2]))
        for p in ("GPP","GPPP"):
            r,d=run("enriched",tag,p,exact=True,clear=True,dt=.00025)
            import json
            baseline=json.loads((OUT/"clear"/(part+"_"+p+"_gravity_5")/"result.json").read_text())
            assert r["clear_start_ok"] and r["initial_penetration_mm"]<.01
            assert r["pass_full"]==baseline["pass_full"] and r["pose_hold"]==baseline["pose_hold"]
            assert r["max_motor_torque_nm"]<=5.00001 and r["max_tip_cmd_n"]<=10.
            impulse=float(d["push_n"].sum()*r["dt"])
            assert abs(impulse-2.5)<1.e-6
            stats=["max_mm","max_deg","pass_full","pose_hold","first_limit_s","peak_normal_force_n","dt"]
            rows.append(dict(part=part,profile=p,impulse_ns=impulse,free_fall=False,
                             baseline={k:baseline[k] for k in stats},half_dt={k:r[k] for k in stats}))
            print(part,p,baseline["max_mm"],r["max_mm"],r["max_deg"],r["pass_full"],flush=True)
    save_json(OUT/"numerics.json",rows)
if __name__=="__main__":numerics()
