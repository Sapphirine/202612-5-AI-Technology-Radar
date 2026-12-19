"""Cheap offline research-lab refresh. Planning is read-only unless --execute.

Observed demand follows the current hash-bound primary snapshot. Paper evidence
and attention gaps retain their frozen source dates. Primary serving is never
published or changed here.
"""
import argparse
import csv
from datetime import datetime,timedelta,timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import selectors
import shutil
import signal
import statistics
import subprocess
import sys
import time
import uuid

from radar.lab_access import REQUIRED,load_research_bundle,publish_research_bundle,validate_payloads
from radar.pipeline import pin_inputs,verify_selected,write_json,sha

UTC=timezone.utc
STALE_SECONDS=7200
STATIC=sorted(REQUIRED)
LOG_LIMIT=64*1024

def stamp(value):
    result=datetime.fromisoformat(str(value).replace('Z','+00:00'))
    if result.tzinfo is None:raise ValueError('Timestamp needs a timezone')
    return result.astimezone(UTC)

def read(path):return json.loads(Path(path).read_text())

def contained(project,path):
    result=Path(path).resolve()
    if not result.is_relative_to((Path(project)/'data').resolve()):
        raise ValueError('Research refresh path leaves project data')
    return result

def load_primary(inputs):
    root=Path(inputs['primary']);manifest=read(root/'study_manifest.json')
    status=read(root/'study_status.json')
    # pin_inputs already verifies status and parquet. Prefer the separately bound
    # compact CSV when present, otherwise project-installed parquet support.
    if 'weekly_features.csv' in manifest.get('files',{}):
        selected='weekly_features.csv'
        verify_selected(root,manifest,['weekly_features.csv'])
        with (root/'weekly_features.csv').open() as stream:raw=list(csv.DictReader(stream))
    else:
        selected='weekly_features.parquet'
        import pandas as pd
        raw=pd.read_parquet(root/'weekly_features.parquet',columns=['tool_id','week_start','feature_cutoff','dl_downloads','dl_coverage_days']).to_dict('records')
    result=[]
    for row in raw:
        value=row.get('dl_downloads')
        try:value=float(value)
        except (ValueError,TypeError):value=None
        try:coverage=int(row.get('dl_coverage_days'))
        except (ValueError,TypeError,OverflowError):coverage=None
        week=str(row['week_start'])[:10]
        cutoff=row['feature_cutoff']
        if len(str(cutoff))==10:cutoff=str(cutoff)+'T00:00:00+00:00'
        result.append({'tool_id':row['tool_id'],'week_start':week,'feature_cutoff':stamp(cutoff).isoformat(),
            'downloads':value,'coverage_days':coverage})
    verify_selected(root,manifest,[selected,'study_status.json'])
    if sha(root/'study_manifest.json')!=inputs['bindings']['primary']['manifest_sha256']:
        raise ValueError('Primary manifest changed while reading')
    return result,stamp(status['as_of'])

def eligible_week(asof,now):
    value=(min(asof,now)-timedelta(days=9)).replace(hour=0,minute=0,second=0,microsecond=0)
    return (value-timedelta(days=value.weekday())).date().isoformat()

def observed_state(tool,week,raw,asof):
    end=stamp(week+'T00:00:00+00:00');cutoff=end+timedelta(days=9)
    indexed={}
    for row in raw:
        if row['tool_id']!=tool:continue
        if row['week_start'] in indexed:raise ValueError('Duplicate primary tool-week')
        indexed[row['week_start']]=row
    keys=[(end-timedelta(weeks=k)).date().isoformat() for k in range(15,-1,-1)]
    window=[indexed.get(k) for k in keys]
    result={'week_start':week,'feature_cutoff':cutoff.isoformat(),'source_as_of':asof.isoformat(),
        'state':'Unknown','units':'Weekly PyPI artifact requests, not unique users','window_weeks':16,
        'complete':False,'unknown_reasons':[],'previous_8w_median_requests':None,'recent_8w_median_requests':None,
        'recent_8w_weeks_above_110pct_reference':None,'median_growth_fraction':None,
        'historical_vintage_certified':False,'observed_at_snapshot_only':True}
    if cutoff>asof:result['unknown_reasons'].append('feature_cutoff_after_source_as_of')
    if any(r is None or r['coverage_days']!=7 or r['downloads'] is None or not math.isfinite(r['downloads']) or r['downloads']<0 or r['downloads']!=int(r['downloads']) or stamp(r['feature_cutoff'])>asof for r in window):
        result['unknown_reasons'].append('requires_16_consecutive_complete_7_day_weeks')
    if result['unknown_reasons']:return result
    values=[r['downloads'] for r in window];prior=statistics.median(values[:8]);recent=statistics.median(values[8:])
    hits=sum(v>1.1*prior for v in values[8:])
    state='Sustained growth' if hits>=6 else 'Declining' if recent<.9*prior else 'Emerging demand' if recent>prior else 'Stable'
    result.update(state=state,complete=True,previous_8w_median_requests=prior,recent_8w_median_requests=recent,
        recent_8w_weeks_above_110pct_reference=hits,median_growth_fraction=recent/prior-1 if prior>0 else None,
        ratio_unknown_reason=None if prior>0 else 'zero_reference_median',weekly_requests=values,
        previous_window_start=keys[0],recent_window_start=keys[8],observation_end_exclusive=(end+timedelta(days=7)).date().isoformat())
    return result

def prepare(project,now,pin=pin_inputs):
    project=Path(project).resolve();static=contained(project,project/'data/research_lab/static')
    inputs=pin(project);raw,asof=load_primary(inputs);week=eligible_week(asof,now)
    payloads={}
    for name in STATIC:
        path=(static/name).resolve(strict=True)
        if not path.is_relative_to(static) or not path.is_file() or not 0<path.stat().st_size<=8*1024**2:
            raise ValueError('Static research path or size differs')
        payloads[name]=read(path)
    tools=sorted(t['tool_id'] for t in read(project/'config/tools.study.json')['tools'])
    validate_payloads(payloads,tools)
    if set(r['tool_id'] for r in raw)!=set(tools):raise ValueError('Primary and research cohorts differ')
    code={str(p.relative_to(project)):sha(p) for p in sorted((project/'radar').glob('*.py')) if not p.name.startswith('tests_')}
    binding={'sources':inputs['bindings'],'static':{n:sha(static/n) for n in STATIC},'code':code,'eligible_week':week}
    fingerprint=hashlib.sha256(json.dumps(binding,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    return {'inputs':inputs,'raw':raw,'asof':asof,'week':week,'payloads':payloads,'tools':tools,'fingerprint':fingerprint,'binding':binding}

def run_native(project,output,log):
    """Producer owns its RSS guard. Bound wall time and captured output here."""
    env=os.environ.copy()
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[name]='1'
    proc=subprocess.Popen([sys.executable,'-m','radar.native_preview_public','--project',str(project),'--output',str(output)],
        cwd=project,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
    tail=b'';deadline=time.monotonic()+180;selector=selectors.DefaultSelector()
    try:
        os.set_blocking(proc.stdout.fileno(),False);selector.register(proc.stdout,selectors.EVENT_READ)
        while True:
            if time.monotonic()>deadline:
                os.killpg(proc.pid,signal.SIGKILL);proc.wait();raise TimeoutError('Native preview exceeded 180 seconds')
            ready=selector.select(.1)
            for key,_ in ready:
                chunk=os.read(key.fileobj.fileno(),8192)
                if chunk:tail=(tail+chunk)[-LOG_LIMIT:]
                else:selector.unregister(key.fileobj)
            if proc.poll() is not None and not selector.get_map():break
        if proc.returncode:raise RuntimeError('Native preview exited '+str(proc.returncode))
    finally:
        if proc.poll() is None:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        selector.close();proc.stdout.close();Path(log).write_bytes(tail)

def last_valid(root,tools):
    try:return load_research_bundle(root/'latest',tools)
    except (OSError,ValueError,KeyError,TypeError):return None

def prune(root,active):
    protected={active.resolve()}
    for name in ['latest','previous']:
        if (root/name).exists():protected.add((root/name).resolve())
    for folder in ['attempts','runs']:
        parent=root/folder
        if not parent.exists():continue
        candidates=sorted([p for p in parent.iterdir() if p.is_dir() and not p.is_symlink()],key=lambda p:p.name,reverse=True)
        for p in candidates[20:]:
            if p.resolve() not in protected and p.resolve().is_relative_to(parent.resolve()):shutil.rmtree(p)

def refresh(project,execute=False,now=None,pin=pin_inputs,native=run_native,publisher=publish_research_bundle):
    now=now or datetime.now(UTC);project=Path(project).resolve();root=contained(project,project/'data/research_lab')
    if not execute:
        prepared=prepare(project,now,pin)
        return {'status':'plan','execute':False,'input_fingerprint':prepared['fingerprint'],'eligible_week':prepared['week'],
            'primary_as_of':prepared['asof'].isoformat(),'fits':0,'provider_calls':0,'stale_after_seconds':STALE_SECONDS}
    root.mkdir(parents=True,exist_ok=True)
    with (root/'refresh.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return {'status':'skipped_busy'}
        state=read(root/'state.json') if (root/'state.json').exists() else {'schema_version':1}
        state.update(last_checked_at=now.isoformat(),stale_after_seconds=STALE_SECONDS,stale=False)
        attempt=None
        try:
            if shutil.disk_usage(root).free<15*1024**3:raise ValueError('Less than 15 GiB free')
            p=prepare(project,now,pin);prior=last_valid(root,p['tools'])
            unchanged=state.get('input_fingerprint')==p['fingerprint']
            pending_native=bool(state.get('native_error'))
            retry_at=state.get('native_retry_at')
            waiting=pending_native and retry_at and now<stamp(retry_at)
            if unchanged and prior and (not pending_native or waiting):
                state.update(last_status='unchanged',last_validated_at=now.isoformat());write_json(root/'state.json',state)
                return {'status':'unchanged','run_id':prior['root'].name,'fits':0,'native_retry_at':retry_at}
            attempt=root/'attempts'/(now.strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]);attempt.mkdir(parents=True)
            inputs=attempt/'inputs';inputs.mkdir()
            payloads=p['payloads'];latest=payloads['latest_evidence.json']
            # Only observed demand changes. Frozen attention, papers and methods
            # preserve all original fields and generation/source timestamps.
            for row in latest['tools']:
                demand=observed_state(row['tool_id'],p['week'],p['raw'],p['asof'])
                row.update(observed_demand=demand,demand_state=demand['state'],demand_week_start=demand['week_start'])
            native_status='fresh_preview';native_error=None;preview=attempt/'previewfresh'
            try:
                native(project,preview,attempt/'native.log')
                for name in ['native_forecast.json','native_quality.json']:
                    candidate=(preview/name).resolve(strict=True)
                    if not candidate.is_relative_to(attempt.resolve()) or candidate.stat().st_size>8*1024**2:raise ValueError('Native output path or size differs')
                    payloads[name]=read(candidate)
                validate_payloads(payloads,p['tools'])
                if sha(preview/'native_quality.json')!=payloads['native_forecast.json'].get('quality_sha256'):
                    raise ValueError('Native forecast quality binding differs')
                for name in ['native_forecast.json','native_quality.json']:shutil.copyfile(preview/name,inputs/name)
            except Exception as error:
                native_error=type(error).__name__+': '+str(error)[:400]
                payloads.pop('native_forecast.json',None);payloads.pop('native_quality.json',None)
                if (prior and {'native_forecast.json','native_quality.json'}<=set(prior['payloads'])
                    and prior['payloads']['native_forecast.json'].get('quality_sha256')==sha(prior['root']/'native_quality.json')):
                    native_status='retained_previous_preview'
                    for name in ['native_forecast.json','native_quality.json']:
                        shutil.copyfile(prior['root']/name,inputs/name);payloads[name]=prior['payloads'][name]
                else:native_status='preview_unavailable'
            latest['demand_refresh']={'refreshed_at':now.isoformat(),'primary_as_of':p['asof'].isoformat(),
                'research_source_refreshed':False,'native_status':native_status,'native_error':native_error}
            for name in STATIC:write_json(inputs/name,payloads[name])
            validate_payloads(payloads,p['tools'])
            # Refuse an input changed during the attempt without making another
            # model call. pin_inputs validates every selected source hash.
            current=prepare(project,now,pin)
            if current['fingerprint']!=p['fingerprint']:raise ValueError('Source or code changed during refresh')
            publication=publisher(inputs,root,project/'config/tools.study.json')
            if native_error:
                failures=min(32,(int(state.get('native_failures',0)) if unchanged else 0)+1)
                delay=min(6*3600,15*60*2**min(failures-1,5))
                native_retry_at=(now+timedelta(seconds=delay)).isoformat()
            else:
                failures=0;native_retry_at=None
            state.update(input_fingerprint=p['fingerprint'],last_status='published',last_validated_at=now.isoformat(),
                last_success={'published_at':now.isoformat(),'run_id':publication['run_id'],'manifest_sha256':publication['manifest_sha256']},
                native_status=native_status,native_error=native_error,native_failures=failures,native_retry_at=native_retry_at,
                native_generated_at=payloads.get('native_forecast.json',{}).get('generated_at'),source_bindings=p['binding'],last_error=None)
            write_json(root/'state.json',state);prune(root,attempt)
            return {**publication,'native_status':native_status,'native_error':native_error}
        except Exception as error:
            state.update(last_status='error',last_error={'at':now.isoformat(),'type':type(error).__name__,'message':str(error)[:500]})
            state['errors']=(state.get('errors',[])+[state['last_error']])[-10:]
            write_json(root/'state.json',state)
            if attempt:prune(root,attempt)
            return {'status':'error','error':state['last_error'],'last_good_retained':(root/'latest').exists()}

def status(project,now=None):
    now=now or datetime.now(UTC);path=contained(project,Path(project)/'data/research_lab/state.json')
    value=read(path) if path.exists() else {}
    checked=value.get('last_checked_at')
    return {**value,'stale':not checked or (now-stamp(checked)).total_seconds()>STALE_SECONDS}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path.home()/'6893')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--status',action='store_true')
    args=parser.parse_args()
    result=status(args.project) if args.status else refresh(args.project,args.execute)
    print(json.dumps(result,indent=2,allow_nan=False))
    return 1 if result.get('status')=='error' else 0

if __name__=='__main__':raise SystemExit(main())
