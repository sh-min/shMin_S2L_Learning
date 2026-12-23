"""Integration checks for the private single-site intervention, run under the MuJoCo venv."""
from copy import deepcopy
import unittest
import numpy as np
from .one_tip import DIR,KEYS,SYSTEM,cases,changed,move,planar
from .one_tip_summary import collect

@unittest.skipUnless((DIR/"K31/report.json").is_file(),"Requires the two private one-tip experiments")
class Interventions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid,cls.audit=collect()
        cls.inputs=cases()

    def test_held_fixed(self):
        for k,q in self.inputs.items():
            index,u,v=changed(q)
            self.assertEqual(index,3 if k==6 else 0)
            for i in range(11):
                groups=move(q,i)["selected"]["groups"]
                for j,(g,a) in enumerate(zip(groups,move(q,0)["selected"]["groups"])):
                    self.assertEqual(a["world_normal"],g["world_normal"])
                    if j!=index:self.assertEqual(a["world_xyz_m"],g["world_xyz_m"])
                np.testing.assert_allclose(groups[index]["mesh_xyz_m"],
                    np.linspace(u["mesh_xyz_m"],v["mesh_xyz_m"],11)[i])
            bad=deepcopy(q)
            bad["results"]["tro"]["selected"]["groups"][0]["world_normal"][2]+=1
            with self.assertRaises(ValueError):changed(bad)
        with self.assertRaises(ValueError):planar([[1.,1.,1.]])

    def test_replication(self):
        self.assertEqual(self.audit["n"],504)
        self.assertEqual(self.audit["matched_5N"],6)
        self.assertEqual(self.audit["half_step_same"],6)
        self.assertLess(self.audit["max_qpos_replay_error"],1e-7)
        for k,(_,grid,_) in self.grid.items():
            self.assertEqual([grid[i,5.]["strict"] for i in SYSTEM],[k==31,k==31,k==6])
            self.assertEqual(len(grid),252)
        self.assertFalse(self.grid[31][0]["levels"][1]["monotone"])
        self.assertEqual(self.grid[6][0]["levels"][11]["highest_consecutive_n"],7.5)

    def test_cohort(self):
        scores=self.audit["trials"]
        self.assertEqual([(r["n"],r["strict"],r["near_strict"]) for r in scores[:3]],
                        [(108,14,3),(108,14,14),(108,13,13)])
        for p in self.audit["leg_pairs"]:
            self.assertEqual(p["n"],p["both"]+p["only_original"]+p["only_current"]+p["neither"])
            self.assertEqual(p["original"],p["both"]+p["only_original"])
            self.assertEqual(p["current"],p["both"]+p["only_current"])

if __name__=="__main__":unittest.main()
