import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from independent_validation.config import DEFAULTS
from independent_validation.demo import generate
from independent_validation.data import audit,split_data
from independent_validation.metrics import performance,psi_numeric,stress_ecl,check_probabilities
from independent_validation.run import developer_scores
from independent_validation.review import record
from independent_validation.developer_bridge import write_developer_export

class ValidatorTests(unittest.TestCase):
    def setUp(self):
        self.df=generate(600)
        self.df["_validation_row_id"]=self.df.loan_id
        self.cfg=copy.deepcopy(DEFAULTS)
        self.cfg.update(target="default",features=["fico","dti"],segments=["loan_grade"],date_column="origination_month",split_strategy="chronological")
    def test_perfect_auc(self):
        m=performance([0,0,1,1],[.1,.2,.8,.9],bootstrap=30)
        self.assertAlmostEqual(m["auc"],1)
        self.assertAlmostEqual(m["gini"],1)
        self.assertAlmostEqual(m["ks"],1)
    def test_single_class(self):
        self.assertIsNone(performance([0,0],[.1,.2])["auc"])
    def test_bad_probabilities(self):
        for p in ([1.1],[np.nan],[-.1],[]):
            with self.assertRaises(ValueError):check_probabilities(p)
    def test_psi_identity(self):
        self.assertAlmostEqual(psi_numeric(np.arange(50),np.arange(50)),0)
    def test_psi_shift(self):
        self.assertGreater(psi_numeric(np.arange(50),np.arange(50)+50),0)
    def test_leakage(self):
        self.df["copied"]=self.df.default
        self.cfg["features"].append("copied")
        _,flags,_=audit(self.df,self.cfg)
        self.assertTrue(flags.blocking.any())
    def test_inverse_leakage(self):
        self.df["inverse"]=1-self.df.default
        self.cfg["features"].append("inverse")
        _,flags,_=audit(self.df,self.cfg)
        self.assertTrue(flags.blocking.any())
    def test_post_origination(self):
        self.cfg["known_post_origination_features"]=["fico"]
        _,flags,_=audit(self.df,self.cfg)
        self.assertTrue(flags.blocking.any())
    def test_chronological_split(self):
        tr,va,te=split_data(self.df,self.cfg)
        dates=pd.to_datetime(self.df.origination_month)
        self.assertLess(dates.iloc[tr].max(),dates.iloc[va].min())
        self.assertLess(dates.iloc[va].max(),dates.iloc[te].min())
        self.assertEqual(len(set(tr)|set(va)|set(te)),len(self.df))
    def test_random_split(self):
        self.cfg["split_strategy"]="random"
        tr,va,te=split_data(self.df,self.cfg)
        self.assertFalse(set(tr)&set(te));self.assertFalse(set(va)&set(te))
    def test_stress_monotonic(self):
        df=stress_ecl([.1,.2],100,.4,self.cfg["scenarios"])
        self.assertTrue(df.ecl.is_monotonic_increasing)
        self.assertAlmostEqual(df.ecl.iloc[0],12)
    def test_weight_validation(self):
        self.cfg["scenarios"][0]["weight"]=.9
        with self.assertRaises(ValueError):stress_ecl([.1],100,.4,self.cfg["scenarios"])
    def test_lgd_validation(self):
        with self.assertRaises(ValueError):stress_ecl([.1],100,1.4,self.cfg["scenarios"])
    def test_developer_alignment(self):
        _,_,test=split_data(self.df,self.cfg)
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"pred.csv"
            frame=pd.DataFrame({"row_id":self.df.iloc[test]._validation_row_id,
                                "target":self.df.iloc[test].default,"champion_pd":.2})
            frame.sample(frac=1,random_state=1).to_csv(path,index=False)
            self.cfg.update(developer_predictions=str(path),developer_provenance={
                "model_version":"fixture","upstream_commit":"fixture","label_definition":"default","prediction_horizon":"fixture",
                "data_sha256":"d","split_manifest_sha256":"s","holdout_not_used_for_fit_or_tuning":True,"same_target_horizon":True})
            self.assertEqual(len(developer_scores(self.cfg,self.df,test,"d","s")["developer_champion"]),len(test))
            frame.iloc[:-1].to_csv(path,index=False)
            with self.assertRaises(ValueError):developer_scores(self.cfg,self.df,test,"d","s")
    def test_bridge_export(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);manifest=p/"manifest.csv";result=p/"developer.csv"
            pd.DataFrame({"row_id":["0001","0002"],"split":["test","test"],"target":[0,1]}).to_csv(manifest,index=False)
            write_developer_export(manifest=manifest,row_ids=["0002","0001"],targets=[1,0],
                                   champion_pd=[.8,.1],destination=result)
            self.assertEqual(pd.read_csv(result,dtype={"row_id":"string"}).row_id.tolist(),["0002","0001"])
            with self.assertRaises(FileExistsError):
                write_developer_export(manifest=manifest,row_ids=["0002","0001"],targets=[1,0],
                                       champion_pd=[.8,.1],destination=result)
    def test_review_event(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/"summary.json").write_text(json.dumps({"run_id":"r1"}))
            pd.DataFrame({"finding_id":["F001"]}).to_csv(p/"findings.csv",index=False)
            event=record(p,"F001","reviewer","owner","In review","test evidence")
            self.assertEqual(event["run_id"],"r1")
            self.assertEqual(len((p/"review_log.jsonl").read_text().splitlines()),1)

if __name__=="__main__":unittest.main()
