"""Preview receipt verification accepts canonical initial/final capture identities."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

from radar import native_preview_public as preview

PROJECT=Path(os.environ.get('RADAR_TEST_PROJECT',Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(PROJECT/'pipeline/full_scope'))
from pypi_rich_plan import plan


class NativeReceiptContracts(unittest.TestCase):
    def fixture(self,kind):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        project=Path(temporary.name)
        registry={'tools':[{'tool_id':'torch','pypi_package':'torch'}]}
        (project/'config').mkdir();(project/'config/tools.study.json').write_text(json.dumps(registry))
        root=project/'data/raw/full_scope/bigquery/capture';root.mkdir(parents=True)
        definition=plan(registry,'2026-11-01','2026-11-03',capture_kind=kind)
        (root/'query_plan.json').write_text(json.dumps(definition))
        raw=root/'decoded_records.jsonl.gz';raw.write_bytes(gzip.compress(b'fixture already producer-validated rows\n'))
        digest=hashlib.sha256(raw.read_bytes()).hexdigest()
        receipt={'query_sha256':definition['query_sha256'],'output_sha256':digest,
                 'job_complete':True,'all_pages_fetched':True,'total_rows':1}
        (root/'completion_receipt.json').write_text(json.dumps(receipt))
        (root/'manifest.json').write_text(json.dumps({'query_sha256':definition['query_sha256'],
            'status':'complete','rows_fetched':1}))
        query={'query_sha256':definition['query_sha256'],'path':str(root),'start':definition['start'],
            'end_exclusive':definition['end_exclusive'],'receipt_sha256':preview.sha(root/'completion_receipt.json'),
            'input_path':str(raw),'input_sha256':digest,'total_rows':1,'observed_at':'2026-11-16T00:00:00Z'}
        return project,root,definition,query

    def verify(self,project,query):
        return preview.verify_receipts(project,project/'data',{'queries':[query]},'2026-11-01')

    def test_initial_and_settled_canonical_receipts_both_verify(self):
        for kind in ['initial','settled_v1']:
            with self.subTest(kind=kind):
                project,root,definition,query=self.fixture(kind)
                checked=self.verify(project,query)
                self.assertEqual(len(checked),1)
                self.assertTrue(checked[0]['raw_rehashed_this_run'])

    def test_settled_policy_cannot_enable_cached_or_early_capture(self):
        project,root,definition,query=self.fixture('settled_v1')
        for key,value in [('use_query_cache',True),('finalization_lag_days',0),
                          ('final_eligible_after','2026-11-03T00:00:00+00:00')]:
            with self.subTest(key=key):
                (root/'query_plan.json').write_text(json.dumps({**definition,key:value}))
                with self.assertRaisesRegex(ValueError,'Settled capture policy changed'):self.verify(project,query)

    def test_query_hash_and_retained_raw_body_gates_remain_strict(self):
        project,root,definition,query=self.fixture('settled_v1')
        (root/'query_plan.json').write_text(json.dumps({**definition,'query':definition['query']+' '}))
        with self.assertRaisesRegex(ValueError,'completion contract differs'):self.verify(project,query)
        (root/'query_plan.json').write_text(json.dumps(definition))
        (root/'decoded_records.jsonl.gz').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'compressed rich source hash differs'):self.verify(project,query)


if __name__=='__main__':unittest.main()
