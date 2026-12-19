"""Resume immutable dependency exports, then refresh once per completed week.

Every query uses full_scope_bq and the original cumulative reservation ledger.
No completed export is re-bought; retries reuse its deterministic cloud job.
"""
import argparse
from datetime import date, datetime, timedelta, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from dependency_sources import build_metadata_query
from review_dependency_conflicts import reviewed_source

ROOT=Path.home()/'6893'
QUERY_FREE_GIB=23
FEATURE_BUILD_FREE_GIB=22
MINIMUM_FREE_GIB=15


def endpoint(today, initial_end):
    stop=min(today,date(2027,1,1))
    weekly=stop if stop==date(2027,1,1) else stop-timedelta(days=stop.weekday())
    return max(initial_end,weekly)


def atomic(path,value):
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('w') as stream:
        stream.write(json.dumps(value,indent=2,default=str)+'\n');stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)
    descriptor=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(descriptor)
    finally:os.close(descriptor)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_cap_failure(plan_path,folder):
    """Recognize one identity-bound terminal byte-cap failure, never partial output."""
    manifest_path=folder/'manifest.json'
    if not manifest_path.is_file():return None
    manifest=json.loads(manifest_path.read_text())
    if (manifest.get('status')!='cloud_job_failed'
            or manifest.get('error',{}).get('reason')!='bytesBilledLimitExceeded'):
        return None
    plan=json.loads(plan_path.read_text())
    job_path=folder/'cloud_job.json';job=json.loads(job_path.read_text())
    definition=manifest.get('definition',{});query=job.get('configuration',{}).get('query',{})
    identifier='fullscope_'+hashlib.sha256(json.dumps(definition,sort_keys=True,
        ensure_ascii=False,allow_nan=False,default=str).encode()).hexdigest()[:40]
    query_sha=hashlib.sha256(json.dumps({'query':plan.get('query'),
        'parameters':plan.get('query_parameters')},sort_keys=True).encode()).hexdigest()
    ref=job.get('jobReference',{});execution=manifest.get('execution_route',{})
    if (plan.get('source')!='pypi_immutable_distribution_metadata' or plan.get('mode')!='candidate_history'
            or manifest.get('source_plan')!=plan or manifest.get('query_sha256')!=query_sha
            or plan.get('query_sha256')!=query_sha or definition.get('query')!=plan.get('query')
            or definition.get('parameters')!=plan.get('query_parameters')
            or manifest.get('job_id')!=identifier or manifest.get('ledger_job_id')!=identifier
            or ref.get('jobId')!=identifier or ref.get('projectId')!=definition.get('project')
            or ref.get('location')!='US' or execution.get('job_id')!=identifier
            or execution.get('execution_project')!=definition.get('project')
            or execution.get('route_kind')!='unbilled_sandbox'
            or query.get('query')!=definition.get('query') or query.get('useLegacySql') is not False
            or query.get('queryParameters')!=definition.get('parameters')
            or str(query.get('maximumBytesBilled'))!=str(manifest.get('maximum_bytes_billed'))
            or type(manifest.get('maximum_bytes_billed')) is not int or manifest['maximum_bytes_billed']<=0
            or job.get('status',{}).get('state')!='DONE'
            or job.get('status',{}).get('errorResult',{}).get('reason')!='bytesBilledLimitExceeded'
            or job.get('statistics',{}).get('query',{}).get('statementType')!='SELECT'
            or type(manifest.get('rows_fetched')) is not int or manifest['rows_fetched']!=0
            or manifest.get('pages') or manifest.get('job_complete') is True
            or manifest.get('all_pages_fetched') is True
            or (folder/'completion_receipt.json').exists() or (folder/'decoded_records.jsonl.gz').exists()):
        raise ValueError('Metadata cap failure lacks unchanged job identity and zero-export evidence')
    return {'profile':'metadata_byte_cap_recovery_v1','failed_job_id':identifier,
            'parent_manifest_sha256':checksum(manifest_path),'parent_job_sha256':checksum(job_path),
            'parent_plan_sha256':checksum(plan_path),'parent_end_exclusive':plan['end_exclusive']}


def recovery_plan(plan_path,folder,registry,today):
    """Freeze at most one fresher normal snapshot for the current failed week."""
    evidence=checked_cap_failure(plan_path,folder)
    sidecar=folder/'metadata_recovery.json'
    if evidence is None:
        if sidecar.exists():raise ValueError('Metadata recovery parent is no longer the retained failed job')
        return plan_path,folder
    failed_end=date.fromisoformat(evidence['parent_end_exclusive'])
    if type(today) is not date or failed_end>today:
        raise ValueError('Metadata recovery cannot use future or non-date endpoints')
    limit=min(today,date(2027,1,1))
    if sidecar.exists():
        record=json.loads(sidecar.read_text())
        if any(record.get(key)!=value for key,value in evidence.items()):
            raise ValueError('Frozen metadata recovery parent differs')
        stop=date.fromisoformat(record['recovery_end_exclusive'])
        if not failed_end<stop<=limit:raise ValueError('Frozen metadata recovery endpoint is out of bounds')
    else:
        if limit<=failed_end:return None
        stop=limit
        record={**evidence,'recovery_end_exclusive':str(stop)}
    plan=build_metadata_query(json.loads(registry.read_text()),str(stop))
    if sidecar.exists() and record.get('recovery_query_sha256')!=plan['query_sha256']:
        raise ValueError('Frozen metadata recovery query differs')
    record['recovery_query_sha256']=plan['query_sha256']
    if not sidecar.exists():atomic(sidecar,record)
    path=plan_path.parent/('metadata-'+str(stop)+'.json')
    if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Frozen metadata recovery plan changed')
    if not path.exists():atomic(path,plan)
    return path,folder.parent/('metadata-'+str(stop))


def latest_complete_export(plans):
    complete=[]
    for plan_path,folder in plans:
        receipt_path=folder/'completion_receipt.json'
        if not receipt_path.exists():continue
        receipt=json.loads(receipt_path.read_text())
        manifest=json.loads((folder/'manifest.json').read_text())
        if (manifest.get('status')=='complete' and receipt.get('all_pages_fetched') is True
                and receipt.get('job_complete') is True):
            complete.append((plan_path,folder,receipt))
    return complete[-1] if complete else None


def feature_output(plan_path,receipt,data):
    stop=json.loads(plan_path.read_text())['end_exclusive']
    return data/'full_scope/dependency_history_runs'/('-'.join([stop,receipt['query_sha256'][:12],receipt['output_sha256'][:12]]))


def capacity_ready(data,phase,stop,folder,required_gib=QUERY_FREE_GIB):
    """Defer optional work before network/build calls, without lowering the reserve."""
    available=shutil.disk_usage(data).free
    if available>=required_gib*1024**3:return True
    status={'source':'pypi_immutable_distribution_metadata','updated_at':datetime.now(timezone.utc).isoformat(),
        'status':'waiting_storage_capacity','phase':phase,'end_exclusive':str(stop),'export_path':str(folder),
        'required_free_gib':required_gib,'available_free_gib':round(available/1024**3,3),
        'minimum_reserve_gib':MINIMUM_FREE_GIB,'last_verified_dependency_preserved':True,
        'action':'deferred_before_provider_call' if phase=='query_or_export' else 'deferred_before_feature_build'}
    atomic(data/'full_scope_metadata_status.json',status);print(json.dumps(status))
    return False


def finalization_ready(plans,data):
    selected=latest_complete_export(plans)
    if selected is None:return True
    plan_path,folder,receipt=selected
    required=MINIMUM_FREE_GIB if feature_output(plan_path,receipt,data).exists() else FEATURE_BUILD_FREE_GIB
    return capacity_ready(data,'feature_build',json.loads(plan_path.read_text())['end_exclusive'],folder,required)


def finalize_latest(plans,data,registry):
    selected=latest_complete_export(plans)
    if selected is None:return
    plan_path,folder,receipt=selected;definition=json.loads(plan_path.read_text())
    endpoint=definition['end_exclusive'];output=feature_output(plan_path,receipt,data)
    output.parent.mkdir(parents=True,exist_ok=True)
    if not output.exists():
        result=subprocess.run([sys.executable,str(Path(__file__).with_name('build_dependency_features_streaming.py')),
            '--input',str(folder/'decoded_records.jsonl.gz'),'--registry',str(registry),
            '--query-plan',str(plan_path),'--query-receipt',str(folder/'completion_receipt.json'),
            '--output',str(output),'--end-exclusive',endpoint])
        if result.returncode:raise ValueError('Dependency features did not validate; previous publication retained')
    from assemble_full_scope import inspect_source,sha
    quality=json.loads((output/'dependency_quality.json').read_text())
    if (quality.get('query_receipt_sha256')!=sha(folder/'completion_receipt.json')
            or quality.get('query_plan_sha256')!=sha(plan_path)
            or quality.get('input_metadata_sha256')!=receipt['output_sha256']):
        raise ValueError('Dependency feature output is bound to another query receipt')
    # Keep the immutable base graph, but always adopt the deterministic reviewed
    # version. Repeated cron runs cannot roll back exact conflict-week masks.
    output=reviewed_source(output,registry)
    ids={tool['tool_id'] for tool in json.loads(registry.read_text())['tools']}
    # Reuse the joined-spine provenance gate before moving the source pointer.
    # Source validity flags remain independent of retrieval completion.
    features,catalog,_=inspect_source('dependency',output,sha(registry),ids)
    if features is None or catalog.get('retrieval_status')=='awaiting_weekly_features':
        raise ValueError('Dependency feature output lacks validated weekly observations; previous publication retained')
    pointer=data/'full_scope/dependency_history'
    if pointer.exists() and not pointer.is_symlink():
        if pointer.resolve()==output.resolve():return output
        raise ValueError('Canonical dependency path is a directory; preserve it before adopting immutable pointers')
    temporary=pointer.with_name('.dependency_history.next')
    if temporary.is_symlink():temporary.unlink()
    temporary.symlink_to(output);os.replace(temporary,pointer)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-seconds',type=int,default=600)
    args=parser.parse_args()
    if not 1<=args.max_seconds<=1800:parser.error('Use a bounded runtime')
    data=ROOT/'data';archive=data/'raw/full_scope/bigquery';archive.mkdir(parents=True,exist_ok=True)
    with (archive/'.metadata-dispatch.lock').open('a') as lock, (data/'.full-scope-materialize.lock').open('a') as materializer:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps({'source':'pypi_immutable_distribution_metadata','status':'skipped_collection_busy',
                              'lock':'metadata-dispatch'}))
            return 0
        try:fcntl.flock(materializer,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps({'source':'pypi_immutable_distribution_metadata','status':'skipped_collection_busy',
                              'lock':'full-scope-materialize'}))
            return 0
        initial_path=ROOT/'config/full_scope/metadata_history.json'
        initial=json.loads(initial_path.read_text());initial_end=date.fromisoformat(initial['end_exclusive'])
        registry=ROOT/'config/tools.study.json'
        today=datetime.now(timezone.utc).date()
        plans=[(initial_path,archive/'metadata-history')]
        target=endpoint(today,initial_end)
        if target>initial_end:
            plan=build_metadata_query(json.loads(registry.read_text()),str(target))
            path=ROOT/'config/full_scope'/('metadata-'+str(target)+'.json')
            if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Frozen metadata plan changed')
            out=archive/('metadata-'+str(target))
            if not path.exists():
                if not capacity_ready(data,'query_or_export',target,out):return 0
                atomic(path,plan)
            if checked_cap_failure(path,out) and not (out/'metadata_recovery.json').exists():
                if not capacity_ready(data,'query_or_export',target,out):return 0
            chosen=recovery_plan(path,out,registry,today)
            if chosen is None:
                print(json.dumps({'source':'pypi_immutable_distribution_metadata',
                    'status':'waiting_fresher_metadata_day','end_exclusive':str(target)}))
                return 0
            plans.append(chosen)
            target=date.fromisoformat(json.loads(chosen[0].read_text())['end_exclusive'])
        for plan_path,out in plans:
            manifest_path=out/'manifest.json'
            if manifest_path.exists() and json.loads(manifest_path.read_text()).get('status')=='complete':
                continue
            if not capacity_ready(data,'query_or_export',json.loads(plan_path.read_text())['end_exclusive'],out):return 0
            result=subprocess.run([sys.executable,str(Path(__file__).with_name('full_scope_bq.py')),
                '--plan',str(plan_path),'--output',str(out),'--execute',
                '--max-seconds',str(args.max_seconds),'--page-size','100000'])
            manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
            atomic(data/'full_scope_metadata_status.json',{'source':'pypi_immutable_distribution_metadata',
                'updated_at':datetime.now(timezone.utc).isoformat(),'end_exclusive':json.loads(plan_path.read_text())['end_exclusive'],
                'export_path':str(out),'status':manifest.get('status','failed'),
                'rows_fetched':manifest.get('rows_fetched'),'total_rows':manifest.get('total_rows'),
                'exit_code':result.returncode,'refresh_cadence':'weekly after initial backfill'})
            if result.returncode==0 and manifest.get('status')=='complete':
                if not finalization_ready(plans,data):return 0
                finalize_latest(plans,data,registry)
            return result.returncode
        if not finalization_ready(plans,data):return 0
        published=finalize_latest(plans,data,registry)
        quality=json.loads((published/'dependency_quality.json').read_text()) if published else {}
        status={'source':'pypi_immutable_distribution_metadata',
            'updated_at':datetime.now(timezone.utc).isoformat(),'status':'complete',
            'end_exclusive':str(target),'export_path':str(plans[-1][1]),'refresh_cadence':'weekly after initial backfill',
            'collection_complete':quality.get('collection_complete',False),
            'input_query_complete':quality.get('input_query_complete',False),
            'quality_status':quality.get('quality_status',quality.get('status')),
            'feature_source_path':str(published) if published else None,
            'query_submitted':False,'weekly_rows':quality.get('weekly_rows')}
        atomic(data/'full_scope_metadata_status.json',status)
        print(json.dumps(status))
        return 0


if __name__=='__main__':raise SystemExit(main())
