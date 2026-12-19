"""Same-week daily revisions refresh verified primary data without timestamp loops."""
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock,patch

from radar import pipeline
from radar.primary_freshness import retained_primary_signature,source_signature


class SourceSignature(unittest.TestCase):
    def row(self,**values):
        return {'source':'pypi','tool_id':'__all__','start_date':'2026-11-02',
            'end_date':'2026-11-03','cursor':0,'sha256':'a'*64,**values}

    def signature(self,rows):
        return source_signature(rows,'f'*64,['alpha','beta'])['sha256']

    def test_order_duplicates_job_ids_and_heartbeat_times_do_not_change_content(self):
        a=self.row();b=self.row(source='pypi_releases',tool_id='alpha',sha256='b'*64)
        first=self.signature([a,b])
        noisy={**a,'job_id':'different','observed_at':'2026-11-16T01:00:00Z',
               'updated_at':'2026-11-16T02:00:00Z','attempts':99}
        self.assertEqual(first,self.signature([b,noisy,a]))

    def test_source_body_revision_new_date_and_cohort_are_detected(self):
        first=self.signature([self.row()])
        for changed in [self.row(sha256='b'*64),self.row(end_date='2026-11-04')]:
            self.assertNotEqual(first,self.signature([changed]))
        self.assertNotEqual(first,source_signature([self.row()],'e'*64,['alpha','beta'])['sha256'])

    def test_invalid_evidence_does_not_get_a_publishable_signature(self):
        for rows in [[],[self.row(sha256='bad')],[self.row(source='gharchive')],
                     [self.row(tool_id='outside')],[self.row(cursor=True)]]:
            with self.subTest(rows=rows),self.assertRaises(ValueError):self.signature(rows)


@unittest.skipUnless(importlib.util.find_spec('duckdb'),'DuckDB required for real metadata test')
class RetainedMetadata(unittest.TestCase):
    def test_only_done_primary_raw_evidence_changes_signature_under_collection_lock(self):
        import duckdb
        with tempfile.TemporaryDirectory() as tmp:
            project=Path(tmp);data=project/'data';data.mkdir();(project/'config').mkdir()
            (project/'config/backfill.json').write_text(json.dumps({'data_dir':str(data)}))
            (project/'config/tools.study.json').write_text(json.dumps({'tools':[{'tool_id':'alpha'}]}))
            database=data/'radar.duckdb'
            with duckdb.connect(str(database)) as con:
                con.execute('CREATE SCHEMA backfill')
                con.execute('CREATE TABLE backfill.jobs(job_id VARCHAR,source VARCHAR,tool_id VARCHAR,start_date DATE,end_date DATE,state VARCHAR,updated_at VARCHAR)')
                con.execute('CREATE TABLE backfill.objects(job_id VARCHAR,source VARCHAR,cursor BIGINT,sha256 VARCHAR)')
                con.execute("INSERT INTO backfill.jobs VALUES ('one','pypi','__all__','2026-11-02','2026-11-03','done','old')")
                con.execute("INSERT INTO backfill.objects VALUES ('one','pypi',0,?)",['a'*64])
            connect=lambda **kwargs:duckdb.connect(str(database),read_only=True)
            with patch.dict('sys.modules',{'query':types.SimpleNamespace(connect=connect)}):
                first=retained_primary_signature(project)
                with duckdb.connect(str(database)) as con:
                    con.execute("UPDATE backfill.jobs SET updated_at='new heartbeat'")
                    con.execute("INSERT INTO backfill.jobs VALUES ('two','pypi','__all__','2026-11-03','2026-11-04','fetching','new')")
                    con.execute("INSERT INTO backfill.objects VALUES ('two','pypi',0,?)",['b'*64])
                self.assertEqual(first,retained_primary_signature(project))
                with pipeline.locked(data/'.pilot-collection.lock') as acquired:
                    self.assertTrue(acquired)
                    with self.assertRaisesRegex(RuntimeError,'metadata is busy'):retained_primary_signature(project)
                with duckdb.connect(str(database)) as con:
                    con.execute("UPDATE backfill.jobs SET state='done' WHERE job_id='two'")
                self.assertNotEqual(first['sha256'],retained_primary_signature(project)['sha256'])


@unittest.skipUnless(importlib.util.find_spec('pyarrow'),'PyArrow required for coordinator fixture')
class CoordinatorRefresh(unittest.TestCase):
    def setUp(self):
        from radar.tests_data_access import make_bundle
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.project=Path(self.temp.name);(self.project/'config').mkdir()
        pipeline.write_json(self.project/'config/backfill.json',{'minimum_free_GiB':15,'query_budget_usd':80})
        self.primary=self.project/'data/study/primary';make_bundle(self.primary)
        (self.primary/'daily_normalized.parquet').write_bytes(b'raw daily fixture hash binding')
        self.bind_primary()
        pipeline.atomic_link(self.project/'data/study/latest',self.primary)
        self.spine=self.project/'data/full_scope/latest';self.spine.mkdir(parents=True)
        self.bind_spine()
        self.coordinator=pipeline.Coordinator(self.project,self.project/'data/radar')
        self.coordinator.state['last_attempt']={'run_id':'freshness-test'}
        self.now=datetime(2026,11,4,tzinfo=timezone.utc)
        self.old={'profile':'retained_primary_sources_v1','sha256':'a'*64}
        self.new={'profile':'retained_primary_sources_v1','sha256':'b'*64}
        self.coordinator.state['last_primary_source_signature']={**self.old,
            'eligible_feature_week':pipeline.score_week(self.now),
            'primary_manifest_sha256':pipeline.sha(self.primary/'study_manifest.json')}
        self.commands=[]

    def bind_primary(self):
        pipeline.write_json(self.primary/'study_manifest.json',{'profile':'validated_primary','status':'validated_primary',
            'files':{p.name:pipeline.sha(p) for p in self.primary.iterdir() if p.is_file() and p.name!='study_manifest.json'}})

    def bind_spine(self):
        pipeline.write_json(self.spine/'manifest.json',{'primary_manifest_sha256':pipeline.sha(self.primary/'study_manifest.json')})

    def successful(self,command,name,timeout):
        self.commands.append(name)
        if name=='primary':
            (self.primary/'daily_normalized.parquet').write_bytes(b'newly captured daily revision')
            self.bind_primary()
        elif name=='materialize':self.bind_spine()

    def refresh(self,evidence,command=None,now=None):
        with patch('radar.primary_freshness.retained_primary_signature',return_value=evidence),\
                patch.object(self.coordinator,'command',side_effect=command or self.successful):
            self.coordinator.refresh_inputs(now or self.now)

    def test_same_week_new_source_refreshes_primary_and_spine_then_skips_unchanged(self):
        self.refresh(self.new)
        self.assertEqual(self.commands,['primary','materialize'])
        self.assertEqual(self.coordinator.state['last_primary_source_signature']['sha256'],self.new['sha256'])
        self.refresh(self.new)
        self.assertEqual(self.commands,['primary','materialize'])

    def test_failed_publication_does_not_mark_source_as_adopted(self):
        with self.assertRaisesRegex(RuntimeError,'publisher failed'):
            self.refresh(self.new,Mock(side_effect=RuntimeError('publisher failed')))
        self.assertEqual(self.coordinator.state['last_primary_source_signature']['sha256'],self.old['sha256'])
        self.refresh(self.new)
        self.assertEqual(self.commands,['primary','materialize'])

    def test_unvalidated_primary_does_not_mark_source_as_adopted(self):
        def invalid(*args):pipeline.write_json(self.primary/'study_manifest.json',{'status':'failed'})
        with self.assertRaisesRegex(ValueError,'did not pass validation'):self.refresh(self.new,invalid)
        self.assertEqual(self.coordinator.state['last_primary_source_signature']['sha256'],self.old['sha256'])

    def test_eligible_week_turnover_refreshes_without_new_source_hash(self):
        self.refresh(self.old,now=datetime(2026,11,11,tzinfo=timezone.utc))
        self.assertEqual(self.commands,['primary','materialize'])

    def test_restored_primary_with_same_week_and_source_hash_is_not_falsely_current(self):
        body=json.loads((self.primary/'study_manifest.json').read_text());body['restored_revision']='earlier'
        pipeline.write_json(self.primary/'study_manifest.json',body)
        self.refresh(self.old)
        self.assertEqual(self.commands,['primary','materialize'])

    def test_materializer_contention_blocks_primary_change_and_keeps_retry_pending(self):
        before=pipeline.sha(self.primary/'study_manifest.json')
        with pipeline.locked(self.project/'data/.full-scope-materialize.lock') as acquired:
            self.assertTrue(acquired)
            with self.assertRaisesRegex(RuntimeError,'Source materializer busy'):self.refresh(self.new)
        self.assertEqual(self.commands,[])
        self.assertEqual(pipeline.sha(self.primary/'study_manifest.json'),before)
        self.assertEqual(self.coordinator.state['last_primary_source_signature']['sha256'],self.old['sha256'])
        self.refresh(self.new)
        self.assertEqual(self.commands,['primary','materialize'])


if __name__=='__main__':unittest.main()
