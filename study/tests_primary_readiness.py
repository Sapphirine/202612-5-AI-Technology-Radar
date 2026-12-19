"""Required-source readiness and honest bounded endpoints; no network or fits."""
from pathlib import Path
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

spec=importlib.util.spec_from_file_location('readiness_publisher',Path(__file__).with_name('publish_study.py'))
pub=importlib.util.module_from_spec(spec);spec.loader.exec_module(pub)


class FakeCursor:
    description=[(c,) for c in ['job_id','plan_sha','source','tool_id','start_date','end_date','updated_at']]
    def __init__(self,jobs):self.jobs=jobs
    def execute(self,sql):
        assert "state='done'" in sql and "source='pypi'" in sql
        return self
    def fetchall(self):return self.jobs
    def __enter__(self):return self
    def __exit__(self,*args):pass


class PrimaryReadiness(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.registry={'tools':[{'tool_id':f't{i}','pypi_package':f'pkg{i}'} for i in range(30)]}
        self.asof=pub.utc('2026-11-13T10:00:00Z')
        self.status={'plan_sha256':'plan','tool_count':30,'history_end_exclusive':'2026-11-13',
            'states':[{'source':'pypi','state':'done','jobs':220},{'source':'pypi','state':'blocked','jobs':4},
                      {'source':'gharchive','state':'blocked','jobs':3}]}
        r=self.root/'raw/backfill/registries/plan';r.mkdir(parents=True)
        (r/'tools.json').write_text(json.dumps(self.registry))

    def proof(self,end='2026-11-12',registry=None):
        jobs=[('done','plan','pypi','__all__',pd.Timestamp('2023-01-01').date(),
            pd.Timestamp(end).date(),pd.Timestamp('2026-11-12T00:01:00Z'))]
        class B:
            def connect(self,**kwargs):
                assert kwargs['read_only'] is True
                return FakeCursor(jobs)
        with patch.object(pub,'load_backfill',return_value=B()):
            return pub.completed_primary_coverage(self.root,registry or self.registry,self.asof)

    def test_excluded_gh_never_blocks_complete_primary(self):
        self.status['states']=[{'source':'pypi','state':'done','jobs':220}]
        self.assertTrue(pub.core_ready(self.status,'plan',self.asof)[0])
        self.status['states'].append({'source':'gharchive','state':'blocked','jobs':900})
        self.assertTrue(pub.core_ready(self.status,'plan',self.asof)[0])

    def test_pending_primary_without_completed_coverage_remains_blocked(self):
        self.assertFalse(pub.core_ready(self.status,'plan',self.asof)[0])
        proof=self.proof()
        self.assertFalse(proof['complete'])
        self.assertEqual(proof['contiguous_end_exclusive'],'2026-11-12')
        self.assertEqual(set(proof['missing_days_by_tool'].values()),{1})
        self.assertFalse(pub.core_ready(self.status,'plan',self.asof,proof)[0])

    def test_done_windows_can_cover_redundant_pending_refreshes(self):
        proof=self.proof(end='2026-11-13')
        self.assertTrue(proof['complete'])
        self.assertTrue(pub.core_ready(self.status,'plan',self.asof,proof)[0])
        wrong=dict(proof,requested_end_exclusive='2026-11-12')
        self.assertFalse(pub.core_ready(self.status,'plan',self.asof,wrong)[0])

    def test_mapping_change_does_not_inherit_coverage(self):
        changed=json.loads(json.dumps(self.registry));changed['tools'][0]['pypi_package']='different'
        proof=self.proof(end='2026-11-13',registry=changed)
        self.assertFalse(proof['complete'])
        self.assertEqual(proof['first_missing_day_by_tool']['t0'],'2023-01-01')

    def test_plan_cohort_and_endpoint_checks_remain_strict(self):
        proof=self.proof(end='2026-11-13')
        for field,value in [('plan_sha256','wrong'),('tool_count',29),('history_end_exclusive','2026-11-01')]:
            status=dict(self.status,**{field:value})
            self.assertFalse(pub.core_ready(status,'plan',self.asof,proof)[0])


class CoverageValidation(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.asof=pub.utc('2023-01-03')
        self.registry={'tools':[{'tool_id':f't{i}'} for i in range(30)]}
        self.daily=pd.DataFrame([{'tool_id':tool['tool_id'],'date':day,'dl_downloads':3.,
            'observed_gh_event_count':np.nan,'gh_event_count':np.nan,'release_count':0.}
            for tool in self.registry['tools'] for day in ['2023-01-01','2023-01-02']])
        self.coverage=[{'tool_id':tool['tool_id'],'expected_days':2,'download_days':2,'github_days':0,
            'first_visible_artifact':'2020-01-01'} for tool in self.registry['tools']]

    def save(self):
        path=self.root/'daily_normalized.parquet';self.daily.to_parquet(path,index=False)
        (self.root/'study_status.json').write_text(json.dumps({'cohort_size':30,'raw_source_coverage':self.coverage,
            'files':{'daily_normalized.parquet':pub.sha256(path)}}))

    def test_excluded_gh_nulls_do_not_block_complete_primary_counts(self):
        self.save();self.assertEqual(pub.validate_coverage(self.root,self.registry,self.asof)['cohort_size'],30)

    def test_missing_primary_download_or_release_is_still_fatal(self):
        for column in ['dl_downloads','release_count']:
            old=self.daily[column].copy();self.daily.loc[0,column]=np.nan;self.save()
            with self.assertRaises(pub.NotReady):pub.validate_coverage(self.root,self.registry,self.asof)
            self.daily[column]=old

    def test_excluded_gh_coverage_accounting_and_counts_stay_checked(self):
        self.coverage[0]['github_days']=2;self.save()
        with self.assertRaisesRegex(ValueError,'accounting'):pub.validate_coverage(self.root,self.registry,self.asof)
        self.coverage[0]['github_days']=1;self.daily.loc[0,'observed_gh_event_count']=-1;self.save()
        with self.assertRaisesRegex(ValueError,'invalid'):pub.validate_coverage(self.root,self.registry,self.asof)


if __name__=='__main__':unittest.main()
