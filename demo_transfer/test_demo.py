"""Private input checks and label-independent selection invariants."""
import unittest
import numpy as np
from .scenes import cases,key_name,observation_pair,load_sites
from .common import DATA,world_matrix,shape
from .infer import point_near
from contactnet.pinch import query,task_for
from contactnet.teacher import proposals,eligible

class DemoTests(unittest.TestCase):
    def test_orientation_and_scale(self):
        T=world_matrix([30,60,90,0.,0.,0.,1.],.3)
        np.testing.assert_allclose(T[:3,3],[1.,-2.,3.])
        T=world_matrix([0.,0.,0.,0.,0.,.70710678,.70710678],.4)
        np.testing.assert_allclose(T[:3,0],[0.,-1.,0.],atol=1.e-6)

    def test_blind_band(self):
        def c(d,u,a):return dict(anchors=a,distance=.01,log_probability=-1,max_distance_mm=d,predicted_utility=u)
        near=c(9.,.7,[1,2,3])
        far=c(18.,20.,[1,2,4])
        copy=c(9.4,.3,[1,3,2])
        self.assertEqual(point_near([far,copy,near],8),[near])
        self.assertEqual(point_near([far,c(19.5,40.,[2,3,4])],8),[far])
        with self.assertRaises(ValueError):point_near([dict(near,rho=.1)],8)

    @unittest.skipUnless((DATA/"adaptive/index.json").is_file(),"Private demo packs unavailable")
    def test_adaptive_vs_fixed(self):
        e,n,ts=next((e,n,ts) for e,n,ts in cases() if key_name(e,n)=="261209_S1A2_K06_top")
        fixed,orig=observation_pair(e,n,ts,load_sites(),True)
        alt,new=observation_pair(e,n,ts,load_sites(),True,True)
        self.assertNotEqual(fixed["meta"]["surface"],alt["meta"]["surface"])
        np.testing.assert_array_equal(fixed["surf"]["xyz"][:1536],alt["surf"]["xyz"][:1536])
        self.assertEqual(alt["surf"]["xyz"].shape,(2048,3))
        self.assertGreater(len(new["anchor"]),len(orig["anchor"]))
        for field in ["active","history"]:
            np.testing.assert_array_equal(fixed["inputs"][field],alt["inputs"][field])
        for obs in (fixed,alt):
            xyz=obs["x"]*obs["surf"]["radius"]+obs["surf"]["origin"]
            xyz=xyz@obs["pose"][:3,:3].T+obs["pose"][:3,3]
            W=np.asarray(e["world_from_mesh"]["top"])
            expected=np.array(ts[0]["surface_mesh_m"])@W[:3,:3].T+W[:3,3]
            np.testing.assert_allclose(xyz,expected,atol=1.e-6)

    @unittest.skipUnless((DATA/"index.json").is_file(),"Private demo packs unavailable")
    def test_private_pack(self):
        data=list(cases())
        self.assertEqual(len(set(e["id"] for e,_,_ in data)),154)
        self.assertEqual(len(set(key_name(e,n) for e,n,ts in data)),286)
        total=sum(sum(t["n"] for t in ts) for e,n,ts in data)
        self.assertEqual(total,1920)
        self.assertEqual([sum(sum(len(t["active"]) for t in ts)>=k for _,_,ts in data) for k in (3,4)],[222,195])
        e,n,ts=next((e,n,ts) for e,n,ts in data if key_name(e,n)=="261127_S2_K05_box")
        obs,pair=observation_pair(e,n,ts,load_sites(),True)
        q=query(obs,task_for("arctic"),"GPPP",pair)
        part=proposals(q,8,3)[0]
        valid=eligible(q,0,[],part)
        self.assertTrue(valid.any())
        self.assertEqual(len(set(q["point_link"][valid])),1)
        self.assertAlmostEqual(np.linalg.norm(obs["joint"]["axis"]),1.)
