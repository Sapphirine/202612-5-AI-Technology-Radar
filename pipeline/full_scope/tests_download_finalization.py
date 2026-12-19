"""Once-only delayed captures and maturity gates for retained rich inputs."""
from datetime import date, datetime, timedelta, timezone
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock
from unittest.mock import patch

import pypi_rich_plan as plans
import run_download_backfill as dispatch
import build_download_dimension_features as builder

REGISTRY = {'tools': [{'tool_id': 'torch', 'pypi_package': 'torch'}]}
MAPPING = {'torch': 'torch'}


def record(root, name, start, end, observed, kind='initial', state='complete'):
    definition = plans.plan(REGISTRY, str(start), str(end), capture_kind=kind)
    folder = root / name; folder.mkdir()
    (folder / 'query_plan.json').write_text(json.dumps(definition))
    payload = gzip.compress(b'fixture data', mtime=0)
    digest = hashlib.sha256(payload).hexdigest()
    manifest = {'source': 'pypi_download_dimensions', 'source_plan': definition,
        'query_sha256': definition['query_sha256'], 'status': state,
        'rows_fetched': 1, 'total_rows': 1, 'job_id': 'fixture-' + name,
        'decoded_records_sha256': digest, 'job_complete': True,
        'all_pages_fetched': True, 'last_page_fetched': True}
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    if state == 'complete':
        (folder / 'decoded_records.jsonl.gz').write_bytes(payload)
        receipt = {'query_sha256': definition['query_sha256'], 'total_rows': 1,
            'cloud_job_id': manifest['job_id'], 'output_sha256': digest,
            'observed_at': observed, 'all_pages_fetched': True, 'job_complete': True}
        (folder / 'completion_receipt.json').write_text(json.dumps(receipt))
        millis = str(int(datetime.fromisoformat(observed.replace('Z', '+00:00')).timestamp() * 1000))
        (folder / 'cloud_job.json').write_text(json.dumps({'jobReference': {'jobId': receipt['cloud_job_id']},
            'configuration': {'query': {'query': definition['query'], 'queryParameters': definition['query_parameters'],
                'useLegacySql': False, 'useQueryCache': kind != 'settled_v1'}},
            'statistics': {'creationTime': millis, 'startTime': millis, 'endTime': millis, 'query': {'cacheHit': False}},
            'status': {'state': 'DONE'}}))
    return folder


class CapturePlans(unittest.TestCase):
    def test_final_identity_changes_without_changing_query_aggregation(self):
        initial = plans.plan(REGISTRY, '2026-11-01', '2026-11-03')
        final = plans.plan(REGISTRY, '2026-11-01', '2026-11-03', capture_kind='settled_v1')
        self.assertNotIn('capture_kind', initial)
        self.assertNotIn('use_query_cache', initial)
        self.assertTrue(final['query'].startswith('SELECT '))
        self.assertNotIn(';', final['query'])
        self.assertEqual(final['query'].replace('/* radar capture final-v1 same artifact predicates */ ', ''), initial['query'])
        self.assertEqual(final['query_parameters'], initial['query_parameters'])
        self.assertNotEqual(final['query_sha256'], initial['query_sha256'])
        self.assertEqual(final['query_sha256'], plans.plan(REGISTRY, '2026-11-01', '2026-11-03', capture_kind='settled_v1')['query_sha256'])
        self.assertFalse(final['use_query_cache'])
        self.assertEqual(final['final_eligible_after'], '2026-11-05T00:00:00+00:00')

    def test_final_policy_cannot_enable_cached_provisional_results(self):
        final = plans.plan(REGISTRY, '2026-11-01', '2026-11-03', capture_kind='settled_v1')
        for key, value in [('use_query_cache', True), ('finalization_lag_days', 0),
                           ('final_eligible_after', '2026-11-04T00:00:00Z')]:
            changed = {**final, key: value}
            with self.subTest(key=key), self.assertRaises(ValueError): plans.capture_kind(changed)


class Lifecycle(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_legacy_week_has_only_two_day_provisional_tail(self):
        folder = record(self.root, 'legacy', date(2026,10,26), date(2026,11,2), '2026-11-03T03:44:00Z')
        definition = json.loads((folder/'query_plan.json').read_text())
        mature = dispatch.mature_capture_days({definition['query_sha256']: str(folder)}, date(2023,1,1), date(2026,11,3))
        self.assertIn(date(2026,10,31), mature)
        self.assertNotIn(date(2026,11,1), mature)
        covered = mature | {date(2026,11,1), date(2026,11,2)}
        windows = dispatch.finalization_windows(date(2023,1,1), date(2026,11,3), covered, mature, [], datetime(2026,11,16,tzinfo=timezone.utc))
        requested = {a+timedelta(days=i) for a,b in windows for i in range((b-a).days)}
        self.assertEqual(requested, {date(2026,11,1), date(2026,11,2)})
        self.assertTrue(all((b-a).days <= 7 for a,b in windows))

    def test_finalization_waits_until_lag_boundary_and_runs_only_once(self):
        day = date(2026,11,13)
        before = dispatch.finalization_windows(day, date(2026,11,16), {day}, set(), [], datetime(2026,11,15,23,59,59,tzinfo=timezone.utc))
        at = dispatch.finalization_windows(day, date(2026,11,16), {day}, set(), [], datetime(2026,11,16,tzinfo=timezone.utc))
        self.assertEqual(before, [])
        self.assertEqual(at, [(day, day+timedelta(days=1))])
        self.assertEqual(dispatch.finalization_windows(day, date(2026,11,16), {day}, {day}, [], datetime(2026,11,16,0,15,tzinfo=timezone.utc)), [])

    def test_uncovered_initial_and_inflight_queries_are_not_bought_twice(self):
        a,b = date(2026,11,9),date(2026,11,16)
        pending = [{'start':a,'end':b,'capture_kind':'initial'}]
        self.assertEqual(dispatch.finalization_windows(a,b,set(),set(),[],datetime(2026,11,19,tzinfo=timezone.utc)), [])
        all_days = {a+timedelta(days=i) for i in range(7)}
        self.assertEqual(dispatch.finalization_windows(a,b,all_days,set(),pending,datetime(2026,11,19,tzinfo=timezone.utc)), [])

    def test_pending_final_split_is_not_suppressed_by_initial_coverage(self):
        a,b=date(2026,11,2),date(2026,11,9)
        record(self.root,'initial',a,b,'2026-11-09T00:02:00Z')
        record(self.root,'final-parent',a,b,None,kind='settled_v1',state='split')
        _,covered,pending,_=dispatch.archive_inventory(self.root,REGISTRY,a,b)
        self.assertEqual(len(covered),7)
        self.assertEqual([(p['start'],p['end'],p['capture_kind']) for p in pending],[(a,b,'settled_v1')])
        record(self.root,'final-complete',a,b,'2026-11-11T00:00:00Z',kind='settled_v1')
        _,_,pending,_=dispatch.archive_inventory(self.root,REGISTRY,a,b)
        self.assertEqual(pending, [])

    def test_completed_final_cannot_claim_a_capture_before_its_lag(self):
        a,b=date(2026,11,2),date(2026,11,9)
        record(self.root,'too-early',a,b,'2026-11-10T23:59:59Z',kind='settled_v1')
        self.assertEqual(dispatch.archive_inventory(self.root,REGISTRY,a,b)[1],set())

    def test_delayed_page_fetch_does_not_mature_an_early_query(self):
        a,b=date(2026,11,2),date(2026,11,3)
        folder=record(self.root,'early-query-late-fetch',a,b,'2026-11-03T00:02:00Z')
        receipt=json.loads((folder/'completion_receipt.json').read_text())
        receipt['observed_at']='2026-11-16T00:00:00Z'
        (folder/'completion_receipt.json').write_text(json.dumps(receipt))
        definition=json.loads((folder/'query_plan.json').read_text())
        self.assertEqual(dispatch.mature_capture_days({definition['query_sha256']:str(folder)},a,b),set())

    def test_missing_provider_capture_time_cannot_certify_settlement(self):
        a,b=date(2026,11,2),date(2026,11,3)
        folder=record(self.root,'missing-provider',a,b,'2026-11-16T00:00:00Z')
        (folder/'cloud_job.json').unlink()
        definition=json.loads((folder/'query_plan.json').read_text())
        self.assertEqual(dispatch.mature_capture_days({definition['query_sha256']:str(folder)},a,b),set())

    def test_cached_legacy_result_cannot_claim_a_new_provider_capture(self):
        a,b=date(2026,11,2),date(2026,11,3)
        folder=record(self.root,'cached',a,b,'2026-11-16T00:00:00Z')
        job=json.loads((folder/'cloud_job.json').read_text())
        job['statistics']['query']['cacheHit']=True
        (folder/'cloud_job.json').write_text(json.dumps(job))
        definition=json.loads((folder/'query_plan.json').read_text())
        self.assertEqual(dispatch.mature_capture_days({definition['query_sha256']:str(folder)},a,b),set())

    def test_settled_provider_identity_and_cache_are_validated(self):
        a,b=date(2026,11,2),date(2026,11,3)
        folder=record(self.root,'final',a,b,'2026-11-16T00:00:00Z',kind='settled_v1')
        definition=json.loads((folder/'query_plan.json').read_text())
        receipt=json.loads((folder/'completion_receipt.json').read_text())
        job=json.loads((folder/'cloud_job.json').read_text())
        changed=json.loads(json.dumps(job));changed['configuration']['query']['useQueryCache']=True
        (folder/'cloud_job.json').write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError,'bypass the query cache'):
            plans.source_capture_time(folder,definition,receipt)
        changed=json.loads(json.dumps(job));changed['jobReference']['jobId']='other-job'
        (folder/'cloud_job.json').write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError,'capture identity'):
            plans.source_capture_time(folder,definition,receipt)


class BuilderMaturity(unittest.TestCase):
    def test_provisional_counts_stay_visible_but_cannot_form_model_ready_week(self):
        a,b='2026-11-02','2026-11-09'
        dates=builder.days(a,b)
        rows=[{'tool_id':'torch','date':str(day),'downloads':10,'logged_objects':12,
            'excluded_requests':2,'dimension_rows':1} for day in dates]
        import pandas as pd
        aggregate=pd.DataFrame(rows)
        winners={day:'same-source' for day in dates}
        reference={('torch',str(day)):10 for day in dates}
        queries=[{'input_path':'same-source','source_captured_at':'2026-11-09T00:02:00Z'}]
        mature=builder.mature_winner_days(queries,winners)
        self.assertEqual(len(mature),5)
        grid=builder.daily_grid(aggregate,MAPPING,winners,{'torch':date(2020,1,1)},reference,a,b,mature_days=mature)
        self.assertTrue(grid.downloads.notna().all())
        week=builder.week_features(grid,[],a,b).iloc[0]
        self.assertFalse(week.rich_week_complete)
        self.assertEqual(week.mature_capture_days,5)
        self.assertTrue(pd.isna(week.rich_dl_downloads))
        refreshed=builder.mature_winner_days([{'input_path':'same-source','source_captured_at':'2026-11-11T00:00:00Z'}],winners)
        fresh=builder.daily_grid(aggregate,MAPPING,winners,{'torch':date(2020,1,1)},reference,a,b,mature_days=refreshed)
        self.assertTrue(builder.week_features(fresh,[],a,b).iloc[0].rich_week_complete)
        self.assertTrue(grid.downloads.equals(fresh.downloads))


class CanonicalImportHook(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.data=Path(self.temp.name).resolve()
        self.archive=self.data/'raw/full_scope/bigquery';self.archive.mkdir(parents=True)
        self.config={'derive_canonical_daily_totals':True,
                     'derive_canonical_query_started_after':'2026-11-16T00:00:00Z'}
        self.folder=record(self.archive,'fresh',date(2026,11,3),date(2026,11,7),'2026-11-16T01:00:00Z')
        self.relative=str(self.folder.relative_to(self.data))
        self.receipts={'fresh':str(self.folder)}
        self.importer=types.SimpleNamespace(already_imported=Mock(return_value=False),run=Mock(return_value={
            'apply':True,'paid_queries_submitted':0,'new_core_query_charges':0,
            'captures':[{'capture':self.relative,'state':'imported'}]}))

    def sync(self):
        return dispatch.sync_canonical_totals(self.data,self.data/'registry.json',self.receipts,self.config,self.importer)

    def test_opt_in_import_has_source_floor_and_zero_query_contract(self):
        result=self.sync()
        self.assertEqual(result['status'],'complete')
        self.assertEqual(result['captures'][0]['source_query_started_at'],'2026-11-16T01:00:00+00:00')
        self.importer.run.assert_called_once_with(self.data,self.data/'registry.json',[self.relative],
            apply=True,min_query_started_at='2026-11-16T00:00:00+00:00')

    def test_failed_import_retries_from_same_complete_receipt_without_query(self):
        self.importer.run.side_effect=[BlockingIOError('Canonical collector lock busy'),{
            'apply':True,'paid_queries_submitted':0,'new_core_query_charges':0,
            'captures':[{'capture':self.relative,'state':'imported'}]}]
        self.assertEqual(self.sync()['status'],'partial')
        self.assertEqual(self.sync()['status'],'complete')
        self.assertEqual(self.importer.run.call_count,2)

    def test_already_imported_generation_skips_heavy_import(self):
        self.importer.already_imported.return_value=True
        self.assertEqual(self.sync()['captures'][0]['state'],'already_imported')
        self.importer.run.assert_not_called()

    def test_legacy_capture_cannot_be_made_new_by_recent_download(self):
        receipt_path=self.folder/'completion_receipt.json'
        receipt=json.loads(receipt_path.read_text());receipt['observed_at']='2026-11-17T00:00:00Z'
        receipt_path.write_text(json.dumps(receipt))
        self.config['derive_canonical_query_started_after']='2026-11-16T02:00:00Z'
        self.assertEqual(self.sync()['captures'],[])
        self.importer.already_imported.assert_not_called()
        self.importer.run.assert_not_called()

    def test_missing_opt_in_floor_or_claimed_new_charge_fails_closed(self):
        self.config.pop('derive_canonical_query_started_after')
        with self.assertRaisesRegex(ValueError,'explicit source query start floor'):self.sync()
        self.config['derive_canonical_query_started_after']='2026-11-16T00:00:00Z'
        self.importer.run.return_value['paid_queries_submitted']=1
        self.assertEqual(self.sync()['status'],'partial')

    def test_disabled_hook_does_not_access_importer(self):
        self.config['derive_canonical_daily_totals']=False
        self.assertEqual(self.sync()['status'],'disabled')
        self.importer.already_imported.assert_not_called()
        self.importer.run.assert_not_called()

    def test_dispatch_reads_only_explicit_derivation_policy_fields(self):
        class EmptyHistoryClock(datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2023,1,1,tzinfo=timezone.utc)
        config_dir=self.data/'config';config_dir.mkdir()
        (config_dir/'registry.json').write_text(json.dumps(REGISTRY))
        (config_dir/'backfill.json').write_text(json.dumps({'tool_registry':'config/registry.json',
            'data_dir':str(self.data),'derive_canonical_daily_totals':False}))
        (config_dir/'full_scope_execution.json').write_text(json.dumps({**self.config,
            'max_total_query_bytes':999999999999999999,'unrelated_execution_setting':'ignored'}))
        sync=Mock(return_value={'status':'complete','captures':[]})
        with patch.object(dispatch,'ROOT',self.data),patch.object(dispatch,'datetime',EmptyHistoryClock),\
                patch.object(dispatch,'sync_canonical_totals',sync),patch('sys.argv',['dispatch']):
            self.assertEqual(dispatch.main(),0)
        self.assertEqual(sync.call_args.args[3],self.config)


if __name__ == '__main__': unittest.main()
