import unittest
import numpy as np
import pandas as pd
from src.neuroflow import (Config, TAU, forward, fit_rate, calibrate_phantoms,
    simulate, extract, train_models, predict, conformal_subject, add_intervals,
    causal_filter, fisher_grid, calibration_challenge, grouped_ids, coverage, FEATURES)

class TestPhysics(unittest.TestCase):
    def test_exact_fit(self):
        rates=np.array([.4,.9,1.6,2.3])
        y=forward(rates,.04,.5)
        est,sd,rmse,*_=fit_rate(y,.04,.5)
        np.testing.assert_allclose(est,rates,atol=1e-7)
        self.assertTrue((sd>0).all())
        self.assertTrue((rmse<1e-8).all())

    def test_missing_abstention(self):
        y=np.full((1,len(TAU)),np.nan)
        self.assertTrue(np.isnan(fit_rate(y,.04,.5)[0][0]))

    def test_fisher_monotonic_and_nuisance(self):
        a=fisher_grid()
        g=a[(a.rate==1)&(a.beta==.4)].sort_values("noise_scale")
        self.assertTrue((np.diff(g.conditional_sd)>0).all())
        self.assertTrue((g.joint_sd>=g.conditional_sd).all())

    def test_calibration_improves_device_c(self):
        p=calibrate_phantoms(7)
        c=calibration_challenge(p).query("device == 'C'").set_index("calibration")
        self.assertLess(c.loc["device_specific","rmse"],c.loc["universal_A","rmse"])

    def test_causal_filter_no_lookahead(self):
        a=np.array([1.,1.2,np.nan,1.,1.])
        b=a.copy();b[3:]=100
        x,_=causal_filter(a,np.ones(5)*.1)
        y,_=causal_filter(b,np.ones(5)*.1)
        np.testing.assert_allclose(x[:3],y[:3])
        z,_=causal_filter([1]+[np.nan]*8,[.1]*9,max_gap=3)
        self.assertTrue(np.isnan(z[-1]))

class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=Config(n_train=6,n_cal=10,n_test=4,seconds=100)
        cls.p=calibrate_phantoms(33)
        d,a,b=simulate(cls.cfg)
        cls.frame=extract(d,a,b,cls.p,cls.cfg)

    def test_subject_isolation_and_unseen_device(self):
        ids=grouped_ids(self.frame)
        self.assertFalse(ids["train"]&ids["calibration"])
        self.assertFalse(ids["train"]&ids["test"])
        self.assertFalse(ids["test"]&ids["calibration"])
        self.assertNotIn("C",self.frame[self.frame.split=="train"].device.unique())
        self.assertIn("C",self.frame[self.frame.split=="test"].device.unique())

    def test_determinism(self):
        d,a,b=simulate(self.cfg);e,c,f=simulate(self.cfg)
        pd.testing.assert_frame_equal(d,e)
        np.testing.assert_allclose(a,c,equal_nan=True)
        np.testing.assert_allclose(b,f,equal_nan=True)

    def test_quality_rejection(self):
        self.assertFalse(self.frame.loc[self.frame.missing,"qc_pass"].any())
        self.assertFalse(self.frame.loc[self.frame.motion>=1,"qc_pass"].any())

    def test_features_no_truth(self):
        banned={"flow_true","scalp_true","icp_sim_mmHg","map_mmHg","noise_scale","burst","subject","split"}
        self.assertFalse(banned.intersection(FEATURES))

    def test_prediction_and_conformal(self):
        f=predict(self.frame,train_models(self.frame))
        self.assertTrue(f.loc[~f.qc_pass,"flow_hybrid"].isna().all())
        q=conformal_subject(f,.1)
        self.assertGreater(q,0)
        z=add_intervals(f,q)
        self.assertTrue((z.loc[z.qc_pass,"upper"]>z.loc[z.qc_pass,"lower"]).all())
        c=coverage(z[z.split=="test"])
        self.assertGreaterEqual(c["frame_coverage"],0)
        self.assertLessEqual(c["frame_coverage"],1)

    def test_small_calibration_rejected(self):
        f=self.frame.copy();f["flow_hybrid"]=f.flow_physics
        with self.assertRaises(ValueError): conformal_subject(f,.01)

if __name__=="__main__": unittest.main()
