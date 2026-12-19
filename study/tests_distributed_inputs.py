"""Compact export integrity; no Spark service or provider access required."""
from pathlib import Path
import csv
from datetime import date,timedelta
import json
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq
import distributed_weekly_check as check


class PreparedInputs(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        rows=[]
        for tool in ['a','b','c']:
            for day in range(14):
                rows.append({'tool_id':tool,'date':str(date(2023,1,2)+timedelta(days=day)),
                    'dl_downloads':1.,'observed_gh_event_count':None if tool=='a' else 1.,'release_count':0.})
        pq.write_table(pa.Table.from_pylist(rows),self.root/'daily_normalized.parquet')
        with (self.root/'weekly_reference.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['tool_id','week_start',*check.METRICS])
            for tool in ['a','b','c']:
                for week in ['2023-01-02','2023-01-09']:w.writerow([tool,week,7,None if tool=='a' else 7,0])

    def test_roundtrip_binds_exact_sources_and_nulls(self):
        receipt=check.prepare(self.root);rows,reference,loaded=check.load_prepared(self.root)
        self.assertEqual(receipt,loaded);self.assertEqual(len(rows),42);self.assertEqual(len(reference),6)
        self.assertTrue(all(r[3] is None for r in rows if r[0]=='a'))
        self.assertEqual(receipt['records_sha256'],check.core.canonical_digest(rows))

    def test_changed_source_file_cannot_reuse_prepared_records(self):
        check.prepare(self.root);path=self.root/'weekly_reference.csv'
        path.write_text(path.read_text().replace(',7,',',8,',1))
        with self.assertRaisesRegex(ValueError,'sources'):check.load_prepared(self.root)

    def test_payload_hash_and_normalized_digest_are_both_required(self):
        check.prepare(self.root);path=self.root/check.PAYLOAD;payload=json.loads(path.read_text())
        payload['records'][0][2]=9.;check.write(path,payload)
        with self.assertRaisesRegex(ValueError,'hash'):check.load_prepared(self.root)
        receipt=json.loads((self.root/check.RECEIPT).read_text());receipt['payload']=check.record(path)
        check.write(self.root/check.RECEIPT,receipt)
        with self.assertRaisesRegex(ValueError,'normalized rows'):check.load_prepared(self.root)

    def test_duplicate_daily_or_reference_key_is_rejected(self):
        path=self.root/'daily_normalized.parquet';table=pq.read_table(path)
        pq.write_table(pa.concat_tables([table,table.slice(0,1)]),path)
        with self.assertRaisesRegex(ValueError,'Duplicate normalized'):check.prepare(self.root)

    def test_non_monday_reference_and_changed_code_binding_fail(self):
        path=self.root/'weekly_reference.csv';original=path.read_text()
        path.write_text(original.replace('2023-01-02','2023-01-03',1))
        with self.assertRaisesRegex(ValueError,'Monday'):check.prepare(self.root)
        path.write_text(original);check.prepare(self.root)
        receipt=json.loads((self.root/check.RECEIPT).read_text());receipt['core_sha256']='0'*64
        check.write(self.root/check.RECEIPT,receipt)
        with self.assertRaisesRegex(ValueError,'Core implementation'):check.load_prepared(self.root)


if __name__=='__main__':unittest.main()
