"""Offline dispatcher recovery checks. All executor calls are mocked."""
from copy import deepcopy
from datetime import date, datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_metadata_backfill as m
import dependency_sources as ds


def clock(day):
    class Fixed(datetime):
        @classmethod
        def now(cls,tz=None):
            return datetime.fromisoformat(day+'T12:00:00+00:00')
    return Fixed


class MetadataRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.data=self.root/'data'
        self.config=self.root/'config/full_scope';self.config.mkdir(parents=True)
        self.archive=self.data/'raw/full_scope/bigquery';self.archive.mkdir(parents=True)
        self.registry=self.root/'config/tools.study.json'
        self.write(self.registry,{'tools':[{'tool_id':'alpha','pypi_package':'alpha'}]})
        self.plan=ds.build_metadata_query(json.loads(self.registry.read_text()),'2026-12-07')
        self.path=self.config/'metadata-2026-12-07.json';self.write(self.path,self.plan)
        self.folder=self.archive/'metadata-2026-12-07';self.folder.mkdir()
        self.definition={'project':'radar6893-free2-20261103','query':self.plan['query'],
                         'parameters':self.plan['query_parameters']}
        self.identifier='fullscope_'+hashlib.sha256(json.dumps(self.definition,sort_keys=True,
            ensure_ascii=False,allow_nan=False,default=str).encode()).hexdigest()[:40]
        self.manifest={'status':'cloud_job_failed','error':{'reason':'bytesBilledLimitExceeded'},
            'definition':self.definition,'source_plan':self.plan,'query_sha256':self.plan['query_sha256'],
            'job_id':self.identifier,'ledger_job_id':self.identifier,'maximum_bytes_billed':100000000,
            'rows_fetched':0,'pages':[],'job_complete':False,'all_pages_fetched':False,
            'execution_route':{'execution_project':self.definition['project'],'job_id':self.identifier,
                               'route_kind':'unbilled_sandbox'}}
        self.job={'jobReference':{'projectId':self.definition['project'],'jobId':self.identifier,'location':'US'},
            'configuration':{'query':{'query':self.plan['query'],'queryParameters':self.plan['query_parameters'],
                                      'useLegacySql':False,'maximumBytesBilled':'100000000'}},
            'status':{'state':'DONE','errorResult':{'reason':'bytesBilledLimitExceeded'}},
            'statistics':{'query':{'statementType':'SELECT'}}}
        self.write(self.folder/'manifest.json',self.manifest)
        self.write(self.folder/'cloud_job.json',self.job)
        initial=ds.build_metadata_query(json.loads(self.registry.read_text()),'2026-11-03')
        self.write(self.config/'metadata_history.json',initial)
        (self.archive/'metadata-history').mkdir()
        self.write(self.archive/'metadata-history/manifest.json',{'status':'complete'})
        (self.archive/'.metadata-dispatch.lock').touch()
        (self.data/'.full-scope-materialize.lock').touch()
        self.write(self.data/'full_scope_metadata_status.json',{'status':'cloud_job_failed','sentinel':'unchanged'})
        self.write(self.data/'ledger-test.json',{'retained_reservation':100000000})
        disk=patch.object(m.shutil,'disk_usage',return_value=type('Usage',(),{'free':40*1024**3})())
        disk.start();self.addCleanup(disk.stop)

    def write(self,path,value):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value,indent=2)+'\n')

    def snapshot(self):
        return {str(p.relative_to(self.root)):p.read_bytes() for p in self.root.rglob('*') if p.is_file()}

    def choose(self,today=date(2026,12,11)):
        return m.recovery_plan(self.path,self.folder,self.registry,today)

    def alter_manifest(self,mutate):
        value=deepcopy(self.manifest);mutate(value);self.write(self.folder/'manifest.json',value)

    def alter_job(self,mutate):
        value=deepcopy(self.job);mutate(value);self.write(self.folder/'cloud_job.json',value)

    def run_main(self,day='2026-12-11',effect=None):
        with patch.object(m,'ROOT',self.root),patch.object(m,'datetime',clock(day)), \
                patch.object(ds,'datetime',clock(day)),patch.object(sys,'argv',['run_metadata_backfill.py']), \
                patch.object(m.subprocess,'run',side_effect=effect) as execute:
            result=m.main()
        return result,execute

    def fetching_executor(self,command):
        folder=Path(command[command.index('--output')+1])
        self.write(folder/'manifest.json',{'status':'fetching','rows_fetched':10,'total_rows':100})
        return type('Result',(),{'returncode':0})()

    def complete_child(self,built=False):
        path,folder=self.choose()
        self.write(folder/'manifest.json',{'status':'complete'})
        receipt={'job_complete':True,'all_pages_fetched':True,'query_sha256':'a'*64,'output_sha256':'b'*64}
        self.write(folder/'completion_receipt.json',receipt)
        output=m.feature_output(path,receipt,self.data)
        if built:
            self.write(output/'dependency_quality.json',{'quality_status':'needs_review',
                'collection_complete':True,'input_query_complete':True,'weekly_rows':6150})
        return path,folder,output

    def test_real_normal_factory_produces_one_fresher_query(self):
        child,folder=self.choose()
        self.assertEqual(child,self.config/'metadata-2026-12-11.json')
        self.assertEqual(folder,self.archive/'metadata-2026-12-11')
        plan=json.loads(child.read_text())
        self.assertEqual(plan,ds.build_metadata_query(json.loads(self.registry.read_text()),'2026-12-11'))
        self.assertNotEqual(plan['query_sha256'],self.plan['query_sha256'])

    def test_failed_source_job_and_ledger_bytes_unchanged(self):
        before=self.snapshot();self.choose()
        for name,raw in before.items():self.assertEqual((self.root/name).read_bytes(),raw)

    def test_recovery_end_is_frozen_across_later_days(self):
        first=self.choose();before=self.snapshot()
        self.assertEqual(self.choose(date(2026,12,12)),first)
        self.assertEqual(self.snapshot(),before)
        self.assertEqual(len(list(self.folder.glob('metadata_recovery.json'))),1)

    def test_same_day_failure_waits_without_fresh_plan(self):
        before=self.snapshot()
        self.assertIsNone(self.choose(date(2026,12,7)))
        self.assertEqual(self.snapshot(),before)

    def test_future_parent_and_non_date_clock_fail_closed(self):
        for today in [date(2026,12,6),datetime(2026,12,11,tzinfo=timezone.utc)]:
            with self.subTest(today=today),self.assertRaises(ValueError):self.choose(today)
        self.assertFalse((self.folder/'metadata_recovery.json').exists())

    def test_frozen_end_cannot_move_to_future(self):
        self.choose();sidecar=self.folder/'metadata_recovery.json';record=json.loads(sidecar.read_text())
        record['recovery_end_exclusive']='2026-12-12';self.write(sidecar,record)
        with self.assertRaisesRegex(ValueError,'out of bounds'):self.choose()

    def test_recovery_cannot_extend_past_study_year_bound(self):
        self.choose();sidecar=self.folder/'metadata_recovery.json';record=json.loads(sidecar.read_text())
        record['recovery_end_exclusive']='2027-01-02';self.write(sidecar,record)
        with self.assertRaisesRegex(ValueError,'out of bounds'):self.choose(date(2027,1,3))

    def test_other_provider_errors_do_not_reroute(self):
        for reason in ['accessDenied','invalidQuery','notFound','backendError']:
            self.alter_manifest(lambda v:v['error'].update(reason=reason));before=self.snapshot()
            self.assertEqual(self.choose(),(self.path,self.folder))
            self.assertEqual(self.snapshot(),before)

    def test_complete_export_is_never_rebought(self):
        self.alter_manifest(lambda v:v.update(status='complete'));before=self.snapshot()
        self.assertEqual(self.choose(),(self.path,self.folder))
        self.assertEqual(self.snapshot(),before)

    def test_unstarted_normal_week_is_unchanged(self):
        new=self.config/'metadata-2026-12-14.json';folder=self.archive/'metadata-2026-12-14'
        before=self.snapshot()
        self.assertEqual(m.recovery_plan(new,folder,self.registry,date(2026,12,14)),(new,folder))
        self.assertEqual(self.snapshot(),before)

    def test_failed_job_identity_mismatch_rejected(self):
        self.alter_job(lambda v:v['jobReference'].update(jobId='different'))
        with self.assertRaisesRegex(ValueError,'identity'):self.choose()
        self.assertFalse((self.folder/'metadata_recovery.json').exists())

    def test_failed_job_query_mismatch_rejected(self):
        self.alter_job(lambda v:v['configuration']['query'].update(query='SELECT 1'))
        with self.assertRaisesRegex(ValueError,'identity'):self.choose()

    def test_failed_job_cap_mismatch_rejected(self):
        self.alter_job(lambda v:v['configuration']['query'].update(maximumBytesBilled='200000000'))
        with self.assertRaisesRegex(ValueError,'identity'):self.choose()

    def test_non_sandbox_route_or_invalid_cap_does_not_create_recovery(self):
        for mutate in [lambda v:v['execution_route'].update(route_kind='paid_legacy'),
                       lambda v:v.update(maximum_bytes_billed=True)]:
            self.alter_manifest(mutate)
            with self.assertRaisesRegex(ValueError,'identity'):self.choose()
        self.assertFalse((self.folder/'metadata_recovery.json').exists())

    def test_nonterminal_failed_job_cannot_create_recovery(self):
        self.alter_job(lambda v:v['status'].update(state='RUNNING'))
        with self.assertRaisesRegex(ValueError,'identity'):self.choose()

    def test_non_select_provider_evidence_rejected(self):
        self.alter_job(lambda v:v['statistics']['query'].update(statementType='SCRIPT'))
        with self.assertRaisesRegex(ValueError,'identity'):self.choose()

    def test_any_exported_rows_or_pages_prevent_reroute(self):
        for field,value in [('rows_fetched',1),('pages',[{'raw_path':'one'}]),('rows_fetched',False)]:
            self.alter_manifest(lambda v:v.update({field:value}))
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,'zero-export'):self.choose()

    def test_retained_output_or_receipt_prevents_reroute(self):
        for name in ['completion_receipt.json','decoded_records.jsonl.gz']:
            p=self.folder/name;p.touch()
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,'zero-export'):self.choose()
            p.unlink()

    def test_parent_changed_after_freezing_fails_closed(self):
        self.choose();self.alter_manifest(lambda v:v.update(updated_at='later'))
        with self.assertRaisesRegex(ValueError,'parent differs'):self.choose()

    def test_child_plan_tampering_is_not_overwritten(self):
        child,_=self.choose();raw=b'{"tampered":true}\n';child.write_bytes(raw)
        with self.assertRaisesRegex(ValueError,'plan changed'):self.choose()
        self.assertEqual(child.read_bytes(),raw)

    def test_busy_materializer_skips_without_changed_plans_status_or_executor(self):
        with (self.data/'.full-scope-materialize.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);before=self.snapshot()
            result,execute=self.run_main()
            self.assertEqual(result,0);execute.assert_not_called();self.assertEqual(self.snapshot(),before)

    def test_busy_metadata_dispatch_skips_without_changed_files_or_executor(self):
        with (self.archive/'.metadata-dispatch.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);before=self.snapshot()
            result,execute=self.run_main()
            self.assertEqual(result,0);execute.assert_not_called();self.assertEqual(self.snapshot(),before)

    def test_normal_dispatch_uses_unchanged_guarded_executor_for_frozen_child(self):
        result,execute=self.run_main(effect=self.fetching_executor)
        self.assertEqual(result,0);self.assertEqual(execute.call_count,1)
        command=execute.call_args.args[0]
        self.assertTrue(command[1].endswith('full_scope_bq.py'))
        self.assertIn('--execute',command)
        self.assertEqual(command[command.index('--plan')+1],str(self.config/'metadata-2026-12-11.json'))
        self.assertEqual(command[command.index('--output')+1],str(self.archive/'metadata-2026-12-11'))
        self.assertEqual(json.loads((self.folder/'manifest.json').read_text()),self.manifest)

    def test_next_week_uses_normal_weekly_plan_not_previous_recovery(self):
        self.choose()
        result,execute=self.run_main(day='2026-12-14',effect=self.fetching_executor)
        self.assertEqual(result,0)
        self.assertEqual(execute.call_args.args[0][execute.call_args.args[0].index('--plan')+1],
                         str(self.config/'metadata-2026-12-14.json'))

    def test_completed_child_preserves_review_quality_and_submits_no_query(self):
        _,folder=self.choose();self.write(folder/'manifest.json',{'status':'complete'})
        published=self.data/'full_scope/dependency_history_runs/test'
        self.write(published/'dependency_quality.json',{'quality_status':'needs_review',
            'collection_complete':True,'input_query_complete':True,'weekly_rows':6150})
        with patch.object(m,'finalize_latest',return_value=published) as finalize:
            result,execute=self.run_main()
        self.assertEqual(result,0);execute.assert_not_called();finalize.assert_called_once()
        status=json.loads((self.data/'full_scope_metadata_status.json').read_text())
        self.assertEqual(status['end_exclusive'],'2026-12-11')
        self.assertEqual(status['quality_status'],'needs_review')
        self.assertFalse(status['query_submitted'])

    def test_insufficient_capacity_defers_before_recovery_plan_or_provider_call(self):
        before={p:p.read_bytes() for p in [self.path,self.folder/'manifest.json',self.folder/'cloud_job.json',self.data/'ledger-test.json']}
        with patch.object(m.shutil,'disk_usage',return_value=type('Usage',(),{'free':18*1024**3})()):
            result,execute=self.run_main()
        self.assertEqual(result,0);execute.assert_not_called()
        self.assertFalse((self.folder/'metadata_recovery.json').exists())
        self.assertFalse((self.config/'metadata-2026-12-11.json').exists())
        for p,raw in before.items():self.assertEqual(p.read_bytes(),raw)
        status=json.loads((self.data/'full_scope_metadata_status.json').read_text())
        self.assertEqual(status['status'],'waiting_storage_capacity')
        self.assertEqual(status['phase'],'query_or_export')
        self.assertEqual(status['required_free_gib'],23)
        self.assertTrue(status['last_verified_dependency_preserved'])

    def test_adequate_query_capacity_allows_normal_guarded_executor(self):
        with patch.object(m.shutil,'disk_usage',return_value=type('Usage',(),{'free':23*1024**3})()):
            result,execute=self.run_main(effect=self.fetching_executor)
        self.assertEqual(result,0);self.assertEqual(execute.call_count,1)

    def test_low_capacity_does_not_create_missing_normal_week_plan(self):
        self.path.unlink()
        with patch.object(m.shutil,'disk_usage',return_value=type('Usage',(),{'free':18*1024**3})()):
            result,execute=self.run_main()
        self.assertEqual(result,0);execute.assert_not_called();self.assertFalse(self.path.exists())

    def test_busy_lock_precedes_even_low_capacity_status_mutation(self):
        with (self.data/'.full-scope-materialize.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);before=self.snapshot()
            with patch.object(m.shutil,'disk_usage',return_value=type('Usage',(),{'free':18*1024**3})()):
                result,execute=self.run_main()
            self.assertEqual(result,0);execute.assert_not_called();self.assertEqual(self.snapshot(),before)

    def test_complete_export_is_preserved_while_new_build_waits_for_capacity(self):
        _,folder,_=self.complete_child();before={p:p.read_bytes() for p in folder.iterdir() if p.is_file()}
        with patch.object(m.shutil,'disk_usage',return_value=type('Usage',(),{'free':18*1024**3})()), \
                patch.object(m,'finalize_latest') as finalize:
            result,execute=self.run_main()
        self.assertEqual(result,0);execute.assert_not_called();finalize.assert_not_called()
        for p,raw in before.items():self.assertEqual(p.read_bytes(),raw)
        status=json.loads((self.data/'full_scope_metadata_status.json').read_text())
        self.assertEqual(status['status'],'waiting_storage_capacity')
        self.assertEqual(status['phase'],'feature_build')
        self.assertEqual(status['required_free_gib'],22)

    def test_existing_completed_features_finalize_under_original_reserve_without_new_query(self):
        _,_,output=self.complete_child(built=True)
        original=(output/'dependency_quality.json').read_bytes()
        with patch.object(m.shutil,'disk_usage',return_value=type('Usage',(),{'free':18*1024**3})()), \
                patch.object(m,'finalize_latest',return_value=output) as finalize:
            result,execute=self.run_main()
        self.assertEqual(result,0);execute.assert_not_called();finalize.assert_called_once()
        self.assertEqual((output/'dependency_quality.json').read_bytes(),original)
        status=json.loads((self.data/'full_scope_metadata_status.json').read_text())
        self.assertEqual(status['status'],'complete');self.assertEqual(status['quality_status'],'needs_review')

    def test_completed_export_new_build_can_finalize_with_adequate_build_headroom(self):
        self.complete_child()
        published=self.data/'published-test'
        self.write(published/'dependency_quality.json',{'quality_status':'needs_review'})
        with patch.object(m.shutil,'disk_usage',return_value=type('Usage',(),{'free':22*1024**3})()), \
                patch.object(m,'finalize_latest',return_value=published) as finalize:
            result,execute=self.run_main()
        self.assertEqual(result,0);execute.assert_not_called();finalize.assert_called_once()

    def test_existing_export_resume_waits_without_provider_call_when_headroom_is_low(self):
        _,folder=self.choose();self.write(folder/'manifest.json',{'status':'fetching','rows_fetched':10})
        before=self.snapshot()
        with patch.object(m.shutil,'disk_usage',return_value=type('Usage',(),{'free':22*1024**3})()):
            result,execute=self.run_main()
        self.assertEqual(result,0);execute.assert_not_called()
        for name,raw in before.items():
            if name!='data/full_scope_metadata_status.json':self.assertEqual((self.root/name).read_bytes(),raw)


if __name__=='__main__':unittest.main()
