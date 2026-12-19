"""Adversarial publication-gate tests; no Spark, Parquet engine or network needed.

The fixture's source files are opaque test bytes. It tests receipt/report binding
after the separately tested exporter, not the Parquet-to-transport conversion.
"""
from copy import deepcopy
from datetime import date,timedelta
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import distributed_weekly_check as distributed
import publish_study as publisher

MASTER='spark://10.0.0.132:7077'


def make_receipts(root):
    core=distributed.core
    (root/'daily_normalized.parquet').write_bytes(b'opaque fake Parquet: receipt binding only')
    rows=[core.normalize_record([tool,(date(2026,11,2)+timedelta(days=i)).isoformat(),10+i,None,1 if i==0 else 0])
          for tool in ['alpha','beta','gamma'] for i in range(7)]
    references=[[tool,'2026-11-02',91.0,None,1.0] for tool in ['alpha','beta','gamma']]
    (root/'weekly_reference.csv').write_text('tool_id,week_start,dl_downloads,observed_gh_event_count,release_count\n'+
        ''.join(f'{r[0]},{r[1]},{r[2]},,{r[4]}\n' for r in references))
    inputs={'daily':distributed.record(root/'daily_normalized.parquet'),
            'reference':distributed.record(root/'weekly_reference.csv')}
    code={'core':distributed.sha(core.__file__),'driver':distributed.sha(distributed.__file__)}
    payload={'profile':distributed.PROFILE,'inputs':inputs,'metrics':list(core.METRICS),
             'records':rows,'reference':references,'core_sha256':code['core'],'driver_sha256':code['driver']}
    distributed.write(root/distributed.PAYLOAD,payload)
    receipt={'profile':distributed.PROFILE,'payload':distributed.record(root/distributed.PAYLOAD),
             'created_at':'2026-11-13T12:00:00+00:00','inputs':inputs,'daily_rows':len(rows),
             'reference_rows':len(references),'records_sha256':core.canonical_digest(rows),
             'reference_sha256':core.canonical_digest(references),'core_sha256':code['core'],'driver_sha256':code['driver']}
    distributed.write(root/distributed.RECEIPT,receipt)
    packets=[];expected={}
    for i,ip in enumerate(distributed.EXPECTED_IPS):
        chunk=rows[len(rows)*i//distributed.PARTITIONS:len(rows)*(i+1)//distributed.PARTITIONS]
        packet=core.aggregate_partition(i,chunk)
        expected[str(i)]={'rows':len(chunk),'input_sha256':core.canonical_digest(chunk)}
        packet.update(host='fixture-c'+str(i),local_ip=ip,stage_id=4,task_attempt_id=100+i,
                      attempt_number=0,worker_pid=1000+i,core_sha256=code['core'])
        packets.append(packet)
    weekly,diagnostics=core.merge_partials(packets)
    proof=[]
    for packet in packets:
        item={k:v for k,v in packet.items() if k!='partials'}
        item.update(weekly_partial_keys=len(packet['partials']),reference_scope_rows=sum(p[2] for p in packet['partials']))
        proof.append(item)
    checks={}
    for metric in core.METRICS:
        values=[r[metric] for r in weekly if r[metric] is not None]
        checks[metric]={'spark_nonnull_weeks':len(values),'reference_nonnull_weeks':len(values),
                        'spark_total':sum(values),'reference_total':sum(values),
                        'value_or_null_mismatches':0,'null_coverage_mismatches':0}
    report={'ok':True,'status':'matched','mismatch_rows':0,'application_id':'app-fixture-bound',
            'master':MASTER,'placement_profile':distributed.PROFILE,
            'expected_executor_ips':list(distributed.EXPECTED_IPS),'requested_partitions':distributed.PARTITIONS,
            'partition_aggregation':proof,'expected_partitions':expected,'daily_rows':len(rows),
            'reference_rows':len(references),'spark_weekly_rows':len(weekly),
            'duplicate_daily_excess_rows':diagnostics['duplicate_excess_rows'],'inputs':inputs,
            'prepared_inputs':distributed.record(root/distributed.PAYLOAD),
            'prepared_manifest':distributed.record(root/distributed.RECEIPT),'code_sha256':code,
            'spark_stop_succeeded':True,'security':{'authentication':True,'network_crypto':True},
            'metric_checks':checks,'executor_hosts':[p['host'] for p in proof],
            'executor_ips':[p['local_ip'] for p in proof]}
    distributed.write(root/'spark_validation.json',report)
    return report


class DistributedPublicationGate(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.good=make_receipts(self.root)

    def tearDown(self):self.temp.cleanup()

    def reject(self,edit):
        bad=deepcopy(self.good);edit(bad);distributed.write(self.root/'spark_validation.json',bad)
        with self.assertRaises(ValueError):publisher.validate_spark(self.root,MASTER)

    def test_real_partial_fixture_passes_and_preserves_null_metric(self):
        result=publisher.validate_spark(self.root,MASTER)
        self.assertTrue(result['ok']);self.assertEqual(result['daily_rows'],21)
        self.assertEqual(result['metric_checks']['observed_gh_event_count']['spark_nonnull_weeks'],0)
        self.assertEqual(result['metric_checks']['dl_downloads']['spark_total'],273.0)

    def test_missing_c0_or_c1_is_rejected(self):
        for i in range(distributed.PARTITIONS):
            with self.subTest(missing_node=i):self.reject(lambda r:r['partition_aggregation'].pop(i))

    def test_empty_micro_aggregation_is_rejected(self):
        for field in ['rows','reference_scope_rows','weekly_partial_keys']:
            for value in [0,False,-1,None]:
                with self.subTest(field=field,value=value):
                    self.reject(lambda r:r['partition_aggregation'][1].__setitem__(field,value))

    def test_duplicate_or_unknown_host_addresses_are_rejected(self):
        for ip in ['10.0.0.132','10.0.0.90','10.0.0.99',None]:
            with self.subTest(ip=ip):self.reject(lambda r:r['partition_aggregation'][1].__setitem__('local_ip',ip))
        self.reject(lambda r:r['partition_aggregation'][1].__setitem__('host',r['partition_aggregation'][0]['host']))

    def test_lost_repeated_or_unexpected_shard_is_rejected(self):
        self.reject(lambda r:r['partition_aggregation'].pop())
        for value in [0,99,None]:
            with self.subTest(partition=value):self.reject(lambda r:r['partition_aggregation'][1].__setitem__('partition',value))

    def test_legacy_three_worker_profile_is_rejected(self):
        self.reject(lambda r:r.__setitem__('placement_profile','distributed_weekly_v1'))
        self.reject(lambda r:r['expected_executor_ips'].append('10.0.0.90'))
        self.reject(lambda r:r.__setitem__('requested_partitions',3))

    def test_duplicate_expected_worker_is_rejected(self):
        self.reject(lambda r:r['expected_executor_ips'].append('10.0.0.132'))

    def test_missing_real_task_identity_is_rejected(self):
        for field in ['stage_id','task_attempt_id','attempt_number']:
            for value in [None,False,-1]:
                with self.subTest(field=field,value=value):
                    self.reject(lambda r:r['partition_aggregation'][1].__setitem__(field,value))

    def test_forged_expected_shard_is_recomputed_from_bound_inputs(self):
        def change(report):
            report['expected_partitions']['1']['rows']+=1
            report['partition_aggregation'][1]['rows']+=1
            report['daily_rows']+=1
        self.reject(change)
        self.reject(lambda r:r['partition_aggregation'][1].__setitem__('input_sha256','0'*64))

    def test_worker_or_driver_code_hash_change_is_rejected(self):
        self.reject(lambda r:r['partition_aggregation'][1].__setitem__('core_sha256','0'*64))
        self.reject(lambda r:r['code_sha256'].__setitem__('driver','0'*64))

    def test_wrong_master_missing_application_or_stop_failure_is_rejected(self):
        self.reject(lambda r:r.__setitem__('master','local[3]'))
        self.reject(lambda r:r.__setitem__('application_id',''))
        self.reject(lambda r:r.__setitem__('spark_stop_error','FixtureStopError'))
        self.reject(lambda r:r.__setitem__('spark_stop_succeeded',False))

    def test_security_flags_cannot_be_omitted_or_disabled(self):
        for key in ['authentication','network_crypto']:
            with self.subTest(flag=key):self.reject(lambda r:r['security'].__setitem__(key,False))

    def test_metric_value_and_null_mismatches_prevent_publication(self):
        for metric in distributed.METRICS:
            for key in ['value_or_null_mismatches','null_coverage_mismatches']:
                with self.subTest(metric=metric,key=key):
                    self.reject(lambda r:r['metric_checks'][metric].__setitem__(key,1))
        self.reject(lambda r:r['metric_checks'].pop('release_count'))
        self.reject(lambda r:r.__setitem__('mismatch_rows',1))

    def test_weekly_row_or_duplicate_accounting_cannot_be_skipped(self):
        self.reject(lambda r:r.__setitem__('spark_weekly_rows',2))
        self.reject(lambda r:r.__setitem__('duplicate_daily_excess_rows',1))
        self.reject(lambda r:r.pop('duplicate_daily_excess_rows'))

    def test_original_input_changes_invalidate_the_report(self):
        for name in ['daily_normalized.parquet','weekly_reference.csv']:
            with self.subTest(source=name):
                p=self.root/name;old=p.read_bytes();p.write_bytes(old+b'changed')
                with self.assertRaises(ValueError):publisher.validate_spark(self.root,MASTER)
                p.write_bytes(old)

    def test_payload_or_preparation_receipt_changes_invalidate_report(self):
        p=self.root/distributed.PAYLOAD;old=p.read_bytes();p.write_bytes(old+b' ')
        with self.assertRaises(ValueError):publisher.validate_spark(self.root,MASTER)
        p.write_bytes(old)
        p=self.root/distributed.RECEIPT;receipt=json.loads(p.read_text());receipt['created_at']='changed'
        distributed.write(p,receipt)
        with self.assertRaises(ValueError):publisher.validate_spark(self.root,MASTER)

    def test_changed_installed_implementation_is_rejected(self):
        folder=self.root/'changed-code';folder.mkdir()
        for name in ['distributed_weekly_core.py','distributed_weekly_check.py']:(folder/name).write_text('changed')
        with patch.object(publisher,'SCRIPTS',folder):
            with self.assertRaises(ValueError):publisher.validate_spark(self.root,MASTER)


if __name__=='__main__':unittest.main()
