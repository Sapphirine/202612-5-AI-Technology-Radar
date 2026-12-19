"""Production weekly verification with real bounded work on c0 and c1.

Prepare compact normalized records on c0 with its project venv. The Spark
driver/executors need stdlib + PySpark only; Spark RPC transports the records.
Worker partial aggregates, not placement probes, feed the final comparison.
"""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import tempfile
import time

import distributed_weekly_core as core

PROFILE='distributed_weekly_c0_c1_v2'
EXPECTED_IPS=('10.0.0.132','10.0.0.228')
PARTITIONS=2
MAX_ROWS=100000
MAX_BYTES=32*1024**2
METRICS=core.METRICS
PAYLOAD='spark_distributed_inputs.json'
RECEIPT='spark_distributed_inputs.manifest.json'


def now():return datetime.now(timezone.utc).isoformat()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def record(path):
    path=Path(path).resolve(strict=True)
    return {'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path)}


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n'
    fd,temp=tempfile.mkstemp(prefix='.'+path.name,dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:f.write(raw);f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if os.path.exists(temp):os.unlink(temp)


def prepare(root):
    import pyarrow.parquet as pq
    root=Path(root).resolve();daily=root/'daily_normalized.parquet';reference=root/'weekly_reference.csv'
    inputs={'daily':record(daily),'reference':record(reference)}
    source=pq.ParquetFile(daily)
    if not 0<source.metadata.num_rows<=MAX_ROWS:raise ValueError('Daily input row bound exceeded')
    rows=[]
    for batch in source.iter_batches(batch_size=4096,columns=['tool_id','date',*METRICS]):
        rows.extend(core.normalize_record(row) for row in batch.to_pylist())
    rows.sort(key=lambda r:(r[0],r[1]))
    if len({(r[0],r[1]) for r in rows})!=len(rows):raise ValueError('Duplicate normalized tool/date keys')
    refs=[]
    with reference.open(newline='') as stream:
        reader=csv.DictReader(stream)
        if not {'tool_id','week_start',*METRICS}<=set(reader.fieldnames or []):raise ValueError('Reference schema differs')
        for item in reader:
            values=[None if item[k] in ('','NaN','nan') else float(item[k]) for k in METRICS]
            row=core.normalize_record([item['tool_id'],item['week_start'],*values])
            if datetime.fromisoformat(row[1]).weekday()!=0:raise ValueError('Reference anchor is not Monday')
            refs.append(row)
    refs.sort(key=lambda r:(r[0],r[1]))
    if not 0<len(refs)<=20000 or len({(r[0],r[1]) for r in refs})!=len(refs):raise ValueError('Invalid reference key/row bounds')
    if inputs!={'daily':record(daily),'reference':record(reference)}:raise ValueError('Source changed during preparation')
    payload={'profile':PROFILE,'inputs':inputs,'metrics':list(METRICS),'records':rows,'reference':refs,
        'core_sha256':sha(core.__file__),'driver_sha256':sha(__file__)}
    path=root/PAYLOAD;write(path,payload)
    if path.stat().st_size>MAX_BYTES:path.unlink();raise ValueError('Prepared payload byte bound exceeded')
    receipt={'profile':PROFILE,'created_at':now(),'payload':record(path),'inputs':inputs,
        'daily_rows':len(rows),'reference_rows':len(refs),'records_sha256':core.canonical_digest(rows),
        'reference_sha256':core.canonical_digest(refs),'core_sha256':sha(core.__file__),'driver_sha256':sha(__file__)}
    write(root/RECEIPT,receipt)
    return receipt


def load_prepared(root):
    path=root/PAYLOAD;receipt=json.loads((root/RECEIPT).read_text())
    if not 0<path.stat().st_size<=MAX_BYTES:raise ValueError('Prepared payload size invalid')
    if receipt.get('profile')!=PROFILE or receipt.get('payload')!=record(path):raise ValueError('Prepared payload hash differs')
    data=json.loads(path.read_text())
    inputs={'daily':record(root/'daily_normalized.parquet'),'reference':record(root/'weekly_reference.csv')}
    if data.get('profile')!=PROFILE or data.get('inputs')!=inputs or receipt.get('inputs')!=inputs:raise ValueError('Prepared sources differ')
    if receipt.get('core_sha256')!=sha(core.__file__) or data.get('core_sha256')!=sha(core.__file__):raise ValueError('Core implementation changed')
    if receipt.get('driver_sha256')!=sha(__file__) or data.get('driver_sha256')!=sha(__file__):raise ValueError('Driver implementation changed')
    rows=[core.normalize_record(row) for row in data['records']]
    refs=[core.normalize_record(row) for row in data['reference']]
    if not 0<len(rows)<=MAX_ROWS or not 0<len(refs)<=20000:raise ValueError('Prepared row bounds invalid')
    if len(rows)!=receipt['daily_rows'] or len(refs)!=receipt['reference_rows']:raise ValueError('Prepared row counts differ')
    if core.canonical_digest(rows)!=receipt['records_sha256'] or core.canonical_digest(refs)!=receipt['reference_sha256']:raise ValueError('Prepared normalized rows differ')
    return rows,refs,receipt


def aggregation_task(iterator):
    from pyspark import BarrierTaskContext
    import distributed_weekly_core as worker_core
    import resource
    context=BarrierTaskContext.get();context.barrier()
    items=list(iterator)
    if len(items)!=1 or items[0][0]!=context.partitionId():raise ValueError('Unexpected real-data shard assignment')
    partition,rows=items[0]
    packet=worker_core.aggregate_partition(partition,rows)
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as route:
        route.connect(('10.0.0.132',7077));ip=route.getsockname()[0]
    packet.update(host=socket.gethostname(),local_ip=ip,worker_pid=os.getpid(),stage_id=context.stageId(),
        task_attempt_id=context.taskAttemptId(),attempt_number=context.attemptNumber(),
        core_sha256=sha(worker_core.__file__))
    memory={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        name,value=line.split(':',1)
        if name in {'MemTotal','MemAvailable','SwapTotal','SwapFree'}:memory[name+'_KiB']=int(value.split()[0])
    packet['worker_resource_observation']={'python_peak_rss_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'host_memory':memory,'scope':'Observed at real aggregation completion; JVM heap and other processes are additional memory.'}
    context.barrier()
    yield packet


def validate_placement(report):
    if report.get('placement_profile')!=PROFILE or set(report.get('expected_executor_ips',[]))!=set(EXPECTED_IPS):
        raise ValueError('Unrecognized distributed placement profile')
    if (report.get('requested_partitions')!=PARTITIONS
            or len(report.get('expected_executor_ips',[]))!=PARTITIONS):
        raise ValueError('Distributed worker/partition count differs')
    packets=report.get('partition_aggregation',[])
    if len(packets)!=PARTITIONS or {p.get('partition') for p in packets}!=set(range(PARTITIONS)):
        raise ValueError('Lost or repeated aggregation partitions')
    if {p.get('local_ip') for p in packets}!=set(EXPECTED_IPS) or len({p.get('host') for p in packets})!=PARTITIONS:
        raise ValueError('c0 and c1 must each perform real aggregation')
    expected=report.get('expected_partitions',{})
    for p in packets:
        for field in ['rows','reference_scope_rows','weekly_partial_keys']:
            if type(p.get(field)) is not int or p[field]<=0:raise ValueError('Empty/noninteger real aggregation work')
        item=expected.get(str(p['partition']),{})
        if p['rows']!=item.get('rows') or p.get('input_sha256')!=item.get('input_sha256'):
            raise ValueError('Aggregation shard lost or changed input')
        if p.get('core_sha256')!=report.get('code_sha256',{}).get('core'):raise ValueError('Worker implementation hash differs')
        for field in ['stage_id','task_attempt_id','attempt_number']:
            if type(p.get(field)) is not int or p[field]<0:raise ValueError('Missing real task identity')
    if sum(p['rows'] for p in packets)!=report.get('daily_rows'):raise ValueError('Input row accounting differs')
    if report.get('spark_stop_succeeded') is not True:raise ValueError('Spark stop was not confirmed')
    if report.get('security',{}).get('authentication') is not True or report.get('security',{}).get('network_crypto') is not True:
        raise ValueError('Expected authenticated/encrypted private Spark transport')
    return True


def resources(spark):
    rows=[]
    it=spark.sparkContext._jsc.sc().statusStore().executorList(True).iterator()
    while it.hasNext():
        e=it.next()
        if e.id()!='driver':rows.append({'executor_id':e.id(),'host_port':e.hostPort(),'cores':int(e.totalCores()),'completed_tasks':int(e.completedTasks())})
    return {'executors':rows,'active_executor_cores':sum(x['cores'] for x in rows)}


def run(root,output):
    started=time.monotonic();spark=None
    report={'ok':False,'status':'error','started_at':now(),'placement_profile':PROFILE,
        'placement_policy':'One real bounded aggregation partition on each of c0,c1; driver transports compact inputs via private Spark RPC',
        'expected_executor_ips':list(EXPECTED_IPS),'requested_partitions':PARTITIONS,'metrics':list(METRICS),
        'performance_claim':None,'multi_host_benchmark':False,'spark_stop_succeeded':False}
    try:
        rows,reference,receipt=load_prepared(root)
        report.update(inputs=receipt['inputs'],prepared_inputs=record(root/PAYLOAD),
            prepared_manifest=record(root/RECEIPT),code_sha256={'core':sha(core.__file__),'driver':sha(__file__)},
            daily_rows=len(rows),reference_rows=len(reference))
        shards=[rows[len(rows)*i//PARTITIONS:len(rows)*(i+1)//PARTITIONS] for i in range(PARTITIONS)]
        report['expected_partitions']={str(i):{'rows':len(r),'input_sha256':core.canonical_digest(r)} for i,r in enumerate(shards)}
        from pyspark.sql import SparkSession
        spark=SparkSession.builder.appName('AI Technology Radar production distributed weekly verification').getOrCreate()
        sc=spark.sparkContext;sc.setLogLevel('WARN')
        report.update(application_id=sc.applicationId,master=sc.master,spark_version=spark.version,
            cpu_resources={'driver_host':socket.gethostname(),'configured_executor_cores':sc.getConf().get('spark.executor.cores'),
                'configured_total_executor_cores':sc.getConf().get('spark.cores.max')},
            security={'authentication':sc.getConf().get('spark.authenticate','false').lower()=='true',
                'network_crypto':sc.getConf().get('spark.network.crypto.enabled','false').lower()=='true'})
        packets=sc.parallelize(list(enumerate(shards)),PARTITIONS).barrier().mapPartitions(aggregation_task).collect()
        weekly,diagnostics=core.merge_partials(packets)
        scope={r[1] for r in reference};proof=[]
        for packet in sorted(packets,key=lambda p:p['partition']):
            item={k:v for k,v in packet.items() if k!='partials'}
            item['weekly_partial_keys']=len(packet['partials'])
            item['reference_scope_rows']=sum(p[2] for p in packet['partials'] if p[1] in scope)
            proof.append(item)
        report['partition_aggregation']=proof;report['executor_hosts']=sorted(p['host'] for p in proof)
        report['executor_ips']=sorted(p['local_ip'] for p in proof)
        report['duplicate_daily_excess_rows']=diagnostics['duplicate_excess_rows']
        actual={(r['tool_id'],r['week_start']):r for r in weekly if r['week_start'] in scope}
        expected={(r[0],r[1]):dict(zip(METRICS,r[2:])) for r in reference}
        if len(expected)!=len(reference):raise ValueError('Duplicate reference keys')
        report['spark_weekly_rows']=len(actual)
        report['excluded_out_of_reference_week_rows']=len(weekly)-len(actual)
        failures=[];checks={}
        same=lambda a,b:(a is None and b is None) or a==b
        for key in sorted(set(actual)|set(expected)):
            if key not in actual or key not in expected or any(not same(actual[key].get(m),expected[key].get(m)) for m in METRICS):
                failures.append({'tool_id':key[0],'week_start':key[1],'actual':actual.get(key),'reference':expected.get(key)})
        for metric in METRICS:
            vals=[r[metric] for r in actual.values() if r[metric] is not None]
            refs=[r[metric] for r in expected.values() if r[metric] is not None]
            checks[metric]={'spark_nonnull_weeks':len(vals),'reference_nonnull_weeks':len(refs),
                'spark_total':sum(vals),'reference_total':sum(refs),
                'value_or_null_mismatches':sum(not same(actual.get(k,{}).get(metric),expected.get(k,{}).get(metric)) for k in set(actual)|set(expected)),
                'null_coverage_mismatches':sum((actual.get(k,{}).get(metric) is None)!=(expected.get(k,{}).get(metric) is None) for k in set(actual)|set(expected))}
        report.update(metric_checks=checks,mismatch_rows=len(failures),mismatch_examples=failures[:20])
        if diagnostics['duplicate_excess_rows'] or not sum(c['spark_nonnull_weeks'] for c in checks.values()):raise ValueError('Invalid duplicate/all-NULL aggregation')
        if report['inputs']!={'daily':record(root/'daily_normalized.parquet'),'reference':record(root/'weekly_reference.csv')}:
            raise ValueError('Original normalized inputs changed during Spark execution')
        if receipt['payload']!=record(root/PAYLOAD):raise ValueError('Prepared input changed during execution')
        if report['prepared_manifest']!=record(root/RECEIPT):raise ValueError('Prepared receipt changed during execution')
        if report['code_sha256']!={'core':sha(core.__file__),'driver':sha(__file__)}:
            raise ValueError('Verification implementation changed during execution')
        report['ok']=not failures;report['status']='matched' if report['ok'] else 'mismatch'
    except Exception as error:
        report.update(ok=False,status='error',error={'type':type(error).__name__,'message':str(error)[:1500]})
    finally:
        if spark is not None:
            try:report['executor_resources']=resources(spark)
            except Exception as error:report['executor_resource_error']=type(error).__name__
            try:spark.stop();report['spark_stop_succeeded']=True
            except Exception as error:report.update(ok=False,spark_stop_error=type(error).__name__)
        if report['ok']:
            try:validate_placement(report)
            except Exception as error:report.update(ok=False,status='error',error={'type':type(error).__name__,'message':str(error)})
        report.update(finished_at=now(),runtime_seconds=round(time.monotonic()-started,6))
        write(output,report)
    print(json.dumps({k:report.get(k) for k in ['ok','status','application_id','mismatch_rows','executor_ips','runtime_seconds']}),flush=True)
    return 0 if report['ok'] else 1


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true')
    p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args();root=a.data_dir.resolve(strict=True)
    if a.prepare:print(json.dumps({'prepared':prepare(root)}));return 0
    return run(root,a.output or root/'spark_validation.json')


if __name__=='__main__':raise SystemExit(main())
