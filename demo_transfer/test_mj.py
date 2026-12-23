"""Boundary tests for the free-body trials. Run with the MuJoCo interpreter."""
import json,unittest
import numpy as np
from .common import RUN
from .mj_run import schedule,classify
from .condex_mujoco import reduce_result
from .mj_replay import replay,load

class ContactHold(unittest.TestCase):
    def test_force_envelope(self):
        t=np.arange(4001)*.0005
        f=np.array([schedule(x) for x in t])
        np.testing.assert_allclose(f,np.sin(np.pi/2*np.clip(np.minimum(t-.75,1.35-t)/.1,0,1))**2,atol=2.e-14)
        self.assertAlmostEqual(f.sum()*.0005,.5)
        self.assertEqual(f.max(),1.)
    def test_pose_and_contact_are_separate(self):
        t=np.arange(4001)*.0005
        data=dict(time=t,mm=np.ones((len(t),1))*10.,deg=np.ones((len(t),1))*10.,
                  force=np.ones((len(t),3)),unexpected=np.zeros(len(t)))
        def stat():return classify(data,{},"finished",.0005,2.)
        self.assertTrue(stat()["pass_full"])
        data["force"][t>1.93,0]=.1
        self.assertTrue(stat()["pose_hold"])
        self.assertFalse(stat()["pass_full"])
        self.assertGreater(stat()["all_contacts_fraction"],.8)
        self.assertLess(stat()["last_all_contacts_fraction"],.8)
        data["force"][:]=1.
        data["unexpected"][400]=1.
        self.assertFalse(stat()["pass_full"])
        data["unexpected"][:]=0.
        data["deg"][1705]=10.01
        self.assertFalse(stat()["pose_hold"])
        self.assertTrue(stat()["gravity_hold"])
        self.assertAlmostEqual(stat()["first_limit_s"],1705*.0005)
        data["mm"][500]=10.0001
        self.assertFalse(stat()["gravity_hold"])
    def test_limits_and_initial_penetration(self):
        r=dict(id="case",session="test",st=0.,kind="leg",profile="GPP",
               results={"tro":dict(selected=dict(within10=True,max_mm=2.))})
        def verdict(values,penetration=0.):
            x={k:True for k in ("clear_start_ok","pose_hold","pass_full","gravity_hold")}
            x.update({k:0. for k in ("max_mm","max_deg","first_limit_s","time_s","actual_peak_push_n","command_push_n",
                 "all_contacts_fraction","last_all_contacts_fraction")})
            x.update(peak_normal_force_n=values,gripper_part="leg1",initial_penetration_mm=penetration,unexpected=[],interference=[])
            return reduce_result(r,"tro",x)["strict"]
        self.assertTrue(verdict([40,40,10,10]))
        self.assertFalse(verdict([41,40,10,10]))
        self.assertFalse(verdict([61,10,10,10]))
        self.assertFalse(verdict([40,40,10.01,10]))
        self.assertFalse(verdict([40,40,10,10],.01))
    @unittest.skipUnless((RUN/"mujoco/condex/fixed_free").exists(),"No archive")
    def test_reference_records(self):
        for path in ("fixed_free/K06_leg4_PPP_original","fixed_free/K06_leg4_PPP_tro","clear_free/K31_leg2_PPPP_original","fixed_gripper/K06_leg4_GPP_original"):
            p=RUN/"mujoco/condex"/path
            result=replay(p)
            self.assertTrue(result["close"])
            self.assertLess(result["max_com_difference_mm"],1.e-6)
            r,m,d,ids,trace=load(p)
            self.assertEqual(r["axis"],[1.,0.,0.])
            self.assertTrue(r["exact_servo"] and r["clear_start"])
            self.assertTrue(np.all(trace["force"]>=0.))
            self.assertAlmostEqual(float(trace["push_n"].max()),r["actual_peak_push_n"])
            self.assertFalse(r["object_driven"])

if __name__=="__main__":unittest.main()
