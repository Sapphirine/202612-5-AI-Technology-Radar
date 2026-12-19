"""Small protocol/factory checks. No forecasting models are fitted."""
import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from estimator_factory import build_estimator
import complex_benchmark as runner

ROOT=Path(__file__).resolve().parent

class ProtocolTests(unittest.TestCase):
    def setUp(self):self.p=json.loads((ROOT/'protocol_frozen.json').read_text())
    def test_view_sets_are_nested_and_no_targets(self):
        self.assertEqual([len(x) for x in self.p['views'].values()],[17,35,69])
        self.assertTrue(set(self.p['views']['history'])<set(self.p['views']['mix'])<set(self.p['views']['context']))
        for cols in self.p['views'].values():
            self.assertEqual(cols,sorted(cols))
            self.assertFalse(any(any(t in c for t in ['target','future','eligible','quality']) for c in cols))
    def test_imputation_fits_train_only(self):
        pipe=build_estimator('huber','mix',self.p)
        cols=self.p['views']['mix'];train=pd.DataFrame(0.0,index=range(3),columns=cols)
        c='dim__dl_country_entropy';train[c]=[2,4,np.nan]
        imputer=pipe.named_steps['imputer'];imputer.fit(train)
        fields=[c for c in cols if c not in set(self.p['primary_indicator_columns'])]
        index=fields.index(c)
        self.assertEqual(imputer.named_transformers_['extra'].statistics_[index],3)
        future=train.iloc[[0]].copy();future[c]=10000;imputer.transform(future)
        self.assertEqual(imputer.named_transformers_['extra'].statistics_[index],3)
    def test_primary_missing_indicator_policy_and_factory_parity(self):
        ms=runner.module('ms_fixture',ROOT/'frozen_code/model_study.py')
        helper=runner.module('helper_fixture',ROOT/'frozen_code/deeper_models.py')
        cols=self.p['views']['mix'];old=helper.pipeline(ms,cols,set(self.p['primary_indicator_columns']))
        old.set_params(model__loss='absolute_error')
        new=build_estimator('reference_histgb','mix',self.p)
        self.assertEqual(old.named_steps['model'].get_params(),new.named_steps['model'].get_params())
        for a,b in zip(old.named_steps['imputer'].transformers,new.named_steps['imputer'].transformers):
            self.assertEqual(a[0],b[0]);self.assertEqual(a[2],b[2]);self.assertEqual(a[1].get_params(),b[1].get_params())
    def test_no_random_mlp_validation_or_tuning(self):
        self.assertFalse(self.p['families']['mlp_small']['early_stopping'])
        self.assertFalse(self.p['families']['mlp_small']['shuffle'])
        self.assertFalse(self.p['settings_search'])
        self.assertEqual(self.p['resources']['threads'],1)
        self.assertEqual(self.p['resources']['max_fits'],8*3*20)

if __name__=='__main__':unittest.main()
