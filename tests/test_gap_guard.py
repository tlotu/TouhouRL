"""Check clearance sampling and one-sided ridge fits."""
import unittest

import numpy as np

from scripts.check_fixed_pair_labels import fit_fold
from scripts.distill_gap_guard import GAP, ridge
from scripts.label_gap_candidates import bin_name, sample


class GapGuardTests(unittest.TestCase):
    def test_sampling_retains_triggers_and_spreads_new_pairs(self):
        gaps = [-8, -5, -4, -3, -1, 0, 0, 0, 1, 2, 7]
        pool = {i:dict(bucket=bin_name(g), x=[0,0,0,g,0],frame=i) for i,g in enumerate(gaps)}
        chosen = sample(pool,{2:None,5:None})
        self.assertEqual(chosen,[2,5,0,4,6,7,8,10])

    def test_refits_only_infeasible_delays_and_excludes_held_episode(self):
        v = np.arange(-4.,5.)
        x = np.column_stack([v+v**2/10, v**2, v%2, v, v*0])
        y = np.column_stack([-v, v])
        groups = np.arange(len(v))//3
        test = groups==2
        free,bias = fit_fold(x,y,groups,test)
        self.assertLess(free[GAP,0],0)
        self.assertGreater(free[GAP,1],0)
        reduced,offset = fit_fold(np.delete(x,GAP,axis=1),y,groups,test)
        model = ridge(x,y,groups,test,True)
        coef = np.array(model['coef'])
        np.testing.assert_allclose(coef[:,0],np.insert(reduced[:,0],GAP,0.))
        np.testing.assert_allclose(coef[:,1],free[:,1])
        np.testing.assert_allclose(model['intercept'],[offset[0],bias[1]])
        y[test] = 500
        self.assertEqual(model,ridge(x,y,groups,test,True))
