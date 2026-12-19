"""Offline refresh tests. No producer fitting, provider access or real project."""
from datetime import datetime,timedelta,timezone
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from radar import lab_refresh as worker

UTC=timezone.utc
NOW=datetime(2026,11,15,20,tzinfo=UTC)

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,allow_nan=False)+'\n')

class RefreshTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.project=Path(self.temp.name).resolve();self.primary=self.project/'data/study/runs/frozen'
        self.primary.mkdir(parents=True);(self.project/'radar').mkdir()
        (self.project/'radar/worker.py').write_text('frozen offline code\n')
        write(self.project/'config/tools.study.json',{'tools':[{'tool_id':t} for t in ['a','b']]})
        self.raw=[];end=datetime(2026,11,2,tzinfo=UTC)
        for t in ['a','b']:
            for k in range(15,-1,-1):
                week=end-timedelta(weeks=k)
                self.raw.append({'tool_id':t,'week_start':week.date().isoformat(),'feature_cutoff':(week+timedelta(days=9)).isoformat(),
                    'downloads':100 if k>=8 else 120,'coverage_days':7})
        self.save_primary()
        static=self.project/'data/research_lab/static';static.mkdir(parents=True)
        gap={'week_start':'2025-10-20','feature_cutoff':'2025-10-29T00:00:00+00:00','gap':None,'attention_z':None,'demand_z':None,
             'complete_for_descriptive_calculation':False,'unknown_reasons':['flat_attention'],
             'download_source_as_of':'2025-11-03T00:00:00+00:00','corpus_observed_as_of':'2025-11-10T00:00:00+00:00'}
        latest=[]
        for t in ['a','b']:
            demand=worker.observed_state(t,'2026-11-02',self.raw,datetime(2026,11,12,tzinfo=UTC))
            latest.append({'tool_id':t,'observed_demand':demand,'demand_state':demand['state'],'demand_week_start':demand['week_start'],
                'attention_demand_gap':gap.copy(),'aag_value':None,'aag_week_start':gap['week_start']})
        values={'evidence_catalog.json':{'tools':[{'tool_id':t,'evidence':[]} for t in ['a','b']],
                    'reserved_blind_paper_ids':['reserved'+str(i) for i in range(20)]},
            'latest_evidence.json':{'generated_at':'2025-11-15T00:00:00+00:00','tools':latest},
            'attention_gap_weekly.json':{'generated_at':'2025-11-15T00:00:00+00:00','rows':[dict(gap,tool_id=t) for t in ['a','b']]},
            'benchmark.json':{'summary':{'frozen':True}},'secondary_study.json':{'frozen':True}}
        for name,value in values.items():write(static/name,value)
        self.calls=0
        self.disk=patch('radar.lab_refresh.shutil.disk_usage',return_value=SimpleNamespace(free=20*1024**3))
        self.disk.start();self.addCleanup(self.disk.stop)

    def save_primary(self):
        import csv
        path=self.primary/'weekly_features.csv'
        with path.open('w') as stream:
            w=csv.DictWriter(stream,fieldnames=['tool_id','week_start','feature_cutoff','dl_downloads','dl_coverage_days']);w.writeheader()
            for r in self.raw:w.writerow({'tool_id':r['tool_id'],'week_start':r['week_start'],'feature_cutoff':r['feature_cutoff'],
                'dl_downloads':r['downloads'],'dl_coverage_days':r['coverage_days']})
        write(self.primary/'study_status.json',{'as_of':'2026-11-12T00:00:00+00:00'})
        write(self.primary/'study_manifest.json',{'files':{'weekly_features.csv':worker.sha(path),
            'study_status.json':worker.sha(self.primary/'study_status.json')}})

    def pin(self,project):
        self.assertEqual(Path(project),self.project)
        return {'primary':self.primary,'bindings':{'primary':{'path':str(self.primary),'manifest_sha256':worker.sha(self.primary/'study_manifest.json')},
            'downloads':{'path':None,'manifest_sha256':None,'error':'retained rich source unavailable'},'spine':{'manifest_sha256':'frozen'}}}

    def native(self,project,output,log):
        self.calls+=1;output.mkdir(parents=True)
        write(output/'native_quality.json',{'profile':'captured_requests_preview_v1','status':'provisional'})
        quality_hash=worker.sha(output/'native_quality.json')
        write(output/'native_forecast.json',{'profile':'captured_requests_preview_v1','generated_at':'2026-11-15T19:00:00+00:00',
            'forecasts':[{'tool_id':t,'prediction_log_growth':.1,'target_log_growth':None} for t in ['a','b']],
            'quality_sha256':quality_hash})
        log.write_text('bounded offline fake producer\n')

    def execute(self,**kwargs):return worker.refresh(self.project,True,NOW,pin=self.pin,native=kwargs.pop('native',self.native),**kwargs)

    def test_plan_is_read_only_and_does_not_fit(self):
        before={str(p):p.read_bytes() for p in self.project.rglob('*') if p.is_file()}
        result=worker.refresh(self.project,False,NOW,pin=self.pin,native=lambda *a:self.fail('producer called in plan'))
        self.assertEqual(result['status'],'plan');self.assertEqual(result['fits'],0)
        self.assertEqual(before,{str(p):p.read_bytes() for p in self.project.rglob('*') if p.is_file()})

    def test_unchanged_valid_publication_has_no_new_fit(self):
        self.assertEqual(self.execute()['status'],'published');self.assertEqual(self.calls,1)
        self.assertEqual(self.execute()['status'],'unchanged');self.assertEqual(self.calls,1)

    def test_exact_six_of_eight_and_other_fixed_states(self):
        for values,expected in [([111]*6+[90]*2,'Sustained growth'),([80]*8,'Declining'),([105]*8,'Emerging demand'),([100]*8,'Stable')]:
            raw=[dict(r) for r in self.raw if r['tool_id']=='a']
            for r,v in zip(raw[8:],values):r['downloads']=v
            with self.subTest(expected=expected):
                state=worker.observed_state('a','2026-11-02',raw,datetime(2026,11,12,tzinfo=UTC))
                self.assertEqual(state['state'],expected);self.assertTrue(state['complete'])

    def test_missing_week_stays_unknown_without_zero_fill(self):
        state=worker.observed_state('a','2026-11-02',self.raw[1:],datetime(2026,11,12,tzinfo=UTC))
        self.assertEqual(state['state'],'Unknown');self.assertIsNone(state['recent_8w_median_requests'])
        self.assertNotIn('weekly_requests',state);self.assertTrue(state['unknown_reasons'])

    def test_failed_producer_retains_original_preview_bytes_and_dates(self):
        self.execute();root=self.project/'data/research_lab';old=(root/'latest/native_forecast.json').read_bytes()
        old_quality=(root/'latest/native_quality.json').read_bytes()
        self.raw[-1]['downloads']=121;self.save_primary()
        def fail(*args):raise RuntimeError('offline producer failure')
        result=self.execute(native=fail)
        self.assertEqual(result['native_status'],'retained_previous_preview')
        self.assertEqual((root/'latest/native_forecast.json').read_bytes(),old)
        self.assertEqual((root/'latest/native_quality.json').read_bytes(),old_quality)
        state=worker.status(self.project,NOW);self.assertIn('offline producer failure',state['native_error'])
        self.assertEqual(state['native_generated_at'],'2026-11-15T19:00:00+00:00')

    def test_failed_publication_keeps_last_good_pointer(self):
        self.execute();root=self.project/'data/research_lab';old=(root/'latest').resolve();old_success=worker.status(self.project,NOW)['last_success']
        self.raw[-1]['downloads']=122;self.save_primary()
        def fail(*args):raise ValueError('publication rejected')
        result=self.execute(publisher=fail)
        self.assertEqual(result['status'],'error');self.assertEqual((root/'latest').resolve(),old)
        self.assertEqual(worker.status(self.project,NOW)['last_success'],old_success)

    def test_frozen_attention_and_evidence_dates_are_not_freshened(self):
        root=self.project/'data/research_lab';static=json.loads((root/'static/latest_evidence.json').read_text())
        self.execute();current=json.loads((root/'latest/latest_evidence.json').read_text())
        self.assertEqual(current['generated_at'],static['generated_at'])
        for a,b in zip(static['tools'],current['tools']):self.assertEqual(a['attention_demand_gap'],b['attention_demand_gap'])
        self.assertFalse(current['demand_refresh']['research_source_refreshed'])
        for name in ['evidence_catalog.json','attention_gap_weekly.json','benchmark.json','secondary_study.json']:
            self.assertEqual(json.loads((root/'static'/name).read_text()),json.loads((root/'latest'/name).read_text()))

    def test_two_hour_worker_staleness_is_read_only(self):
        self.execute();self.assertFalse(worker.status(self.project,NOW)['stale'])
        self.assertTrue(worker.status(self.project,NOW+timedelta(hours=2,seconds=1))['stale'])

    def test_transient_native_failure_retries_after_backoff_and_clears_it(self):
        self.execute();root=self.project/'data/research_lab'
        original=(root/'latest/native_forecast.json').read_bytes()
        self.raw[-1]['downloads']=125;self.save_primary()
        failed_calls=[]
        def fail(*args):failed_calls.append(True);raise RuntimeError('transient producer failure')
        first=worker.refresh(self.project,True,NOW,pin=self.pin,native=fail)
        self.assertEqual(first['native_status'],'retained_previous_preview')
        self.assertEqual((root/'latest/native_forecast.json').read_bytes(),original)
        state=worker.status(self.project,NOW)
        self.assertEqual(state['native_failures'],1)
        self.assertEqual(worker.stamp(state['native_retry_at']),NOW+timedelta(minutes=15))
        inside=worker.refresh(self.project,True,NOW+timedelta(minutes=14),pin=self.pin,native=fail)
        self.assertEqual(inside['status'],'unchanged');self.assertEqual(len(failed_calls),1)
        recovered=worker.refresh(self.project,True,NOW+timedelta(minutes=15),pin=self.pin,native=self.native)
        self.assertEqual(recovered['native_status'],'fresh_preview');self.assertEqual(self.calls,2)
        state=worker.status(self.project,NOW+timedelta(minutes=15))
        self.assertEqual(state['native_failures'],0);self.assertIsNone(state['native_retry_at']);self.assertIsNone(state['native_error'])

    def test_changed_source_retries_immediately_inside_backoff(self):
        def fail(*args):raise RuntimeError('transient producer failure')
        self.execute(native=fail)
        self.raw[-1]['downloads']=126;self.save_primary()
        result=worker.refresh(self.project,True,NOW+timedelta(minutes=1),pin=self.pin,native=self.native)
        self.assertEqual(result['native_status'],'fresh_preview');self.assertEqual(self.calls,1)

    def test_native_retry_exponential_delay_is_capped_at_six_hours(self):
        def fail(*args):raise RuntimeError('producer unavailable')
        now=NOW
        for count,seconds in enumerate([900,1800,3600,7200,14400,21600,21600],1):
            worker.refresh(self.project,True,now,pin=self.pin,native=fail)
            state=worker.status(self.project,now)
            self.assertEqual(state['native_failures'],count)
            self.assertEqual(worker.stamp(state['native_retry_at'])-now,timedelta(seconds=seconds))
            now=worker.stamp(state['native_retry_at'])

if __name__=='__main__':unittest.main()
