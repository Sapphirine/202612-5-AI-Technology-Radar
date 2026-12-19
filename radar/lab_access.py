"""Read and publish compact research evidence independently of primary forecasts.

This module does no collection, fitting or network access. An invalid optional
research bundle cannot change the canonical Radar serving pointer.
"""
from datetime import datetime, timezone
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from statistics import median
import uuid

PROFILE = 'research_lab_v1'
MANIFEST = 'lab_manifest.json'
ALLOWED = {'evidence_catalog.json','attention_gap_weekly.json','latest_evidence.json',
           'benchmark.json','secondary_study.json','native_forecast.json','native_quality.json'}
REQUIRED = {'evidence_catalog.json','attention_gap_weekly.json','latest_evidence.json',
            'benchmark.json','secondary_study.json'}
MAX_FILE = 8 * 1024**2
MAX_TOTAL = 24 * 1024**2


class ResearchBundleError(ValueError):
    pass


def _decode(data):
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ResearchBundleError('Duplicate research JSON key')
            result[key] = value
        return result
    def constant(value):
        raise ResearchBundleError('Nonfinite research JSON value: '+value)
    try:
        value = json.loads(data.decode('utf-8'),object_pairs_hook=pairs,parse_constant=constant)
    except (UnicodeError,ValueError) as error:
        raise ResearchBundleError('Invalid research JSON: '+str(error)[:120]) from error
    if not isinstance(value,dict):
        raise ResearchBundleError('Research payload must be a JSON object')
    return value


def _stamp(value):
    try:
        stamp = datetime.fromisoformat(str(value).replace('Z','+00:00'))
        if stamp.tzinfo is None:
            raise ValueError('missing timezone')
        return stamp.astimezone(timezone.utc)
    except (TypeError,ValueError) as error:
        raise ResearchBundleError('Invalid research timestamp') from error


def _signature(path):
    stat = path.stat()
    return stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns


def _read(root,name,receipt):
    if name not in ALLOWED or Path(name).name != name:
        raise ResearchBundleError('Unsupported research artifact')
    path = (root/name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ResearchBundleError('Research path leaves snapshot')
    size = receipt.get('bytes')
    checksum = receipt.get('sha256')
    if not isinstance(size,int) or isinstance(size,bool) or not 0 < size <= MAX_FILE:
        raise ResearchBundleError('Research artifact exceeds size guard')
    if not isinstance(checksum,str) or not re.fullmatch('[0-9a-f]{64}',checksum):
        raise ResearchBundleError('Invalid research checksum')
    before = _signature(path)
    if before[2] != size:
        raise ResearchBundleError('Research artifact size mismatch')
    with path.open('rb') as stream:
        data = stream.read(size+1)
    if _signature(path) != before or len(data) != size or hashlib.sha256(data).hexdigest() != checksum:
        raise ResearchBundleError('Research artifact hash or read changed')
    return _decode(data)


def validate_payloads(payloads,tools):
    catalog = payloads['evidence_catalog.json']
    entries = catalog.get('tools')
    if not isinstance(entries,list) or len(entries) != len(tools):
        raise ResearchBundleError('Research catalog differs from cohort')
    ids = [entry.get('tool_id') for entry in entries if isinstance(entry,dict)]
    if len(ids) != len(set(ids)) or set(ids) != set(tools):
        raise ResearchBundleError('Research tool identities differ')
    reserved = set(catalog.get('reserved_blind_paper_ids',[]))
    for entry in entries:
        evidence = entry.get('evidence',[])
        if not isinstance(evidence,list) or len(evidence)>3:
            raise ResearchBundleError('Evidence-card bound exceeded')
        for item in evidence:
            if not isinstance(item,dict) or item.get('paper_id') in reserved:
                raise ResearchBundleError('Reserved or invalid evidence card')
            if item.get('probability') is not None:
                raise ResearchBundleError('Uncalibrated evidence probability is not allowed')
            confidence=item.get('confidence',{})
            if not isinstance(confidence,dict) or confidence.get('probability') is not None:
                raise ResearchBundleError('Uncalibrated nested evidence probability is not allowed')
            if item.get('human_validated') is True:
                raise ResearchBundleError('This catalog has no human validation')
    latest=payloads['latest_evidence.json'].get('tools')
    if not isinstance(latest,list) or len(latest)!=len(tools) or {r.get('tool_id') for r in latest}!=set(tools):
        raise ResearchBundleError('Latest research rows differ from cohort')
    states={'Sustained growth','Emerging demand','Stable','Declining','Unknown'}
    for row in latest:
        observed=row.get('observed_demand',{})
        state=observed.get('state')
        if state not in states or row.get('demand_state')!=state:
            raise ResearchBundleError('Unknown or inconsistent observed-demand state')
        if observed.get('complete') is True:
            values=observed.get('weekly_requests')
            if not isinstance(values,list) or len(values)!=16 or any(type(v) not in (int,float) or not math.isfinite(v) or v<0 or v!=int(v) for v in values):
                raise ResearchBundleError('Observed demand needs sixteen complete request counts')
            prior,recent=median(values[:8]),median(values[8:])
            above=sum(v>1.1*prior for v in values[8:])
            actual='Sustained growth' if above>=6 else 'Declining' if recent<.9*prior else 'Emerging demand' if recent>prior else 'Stable'
            if state!=actual or observed.get('previous_8w_median_requests')!=prior or observed.get('recent_8w_median_requests')!=recent or observed.get('recent_8w_weeks_above_110pct_reference')!=above:
                raise ResearchBundleError('Observed-demand arithmetic or state differs')
            if _stamp(observed.get('feature_cutoff'))>_stamp(observed.get('source_as_of')):
                raise ResearchBundleError('Demand cutoff is after its source')
        elif state!='Unknown' or not observed.get('unknown_reasons'):
            raise ResearchBundleError('Incomplete demand must stay Unknown with a reason')
        gap=row.get('attention_demand_gap',{})
        if row.get('aag_value')!=gap.get('gap') or row.get('aag_week_start')!=gap.get('week_start'):
            raise ResearchBundleError('Latest gap display differs from source record')
        _validate_gap(gap)
        sensitivity=row.get('attention_demand_gap_30d_sensitivity')
        if sensitivity is not None:_validate_gap(sensitivity)
    weekly=payloads['attention_gap_weekly.json'].get('rows')
    if not isinstance(weekly,list) or not weekly or len(weekly)>12000:
        raise ResearchBundleError('Invalid attention timeline size')
    keys=set()
    for row in weekly:
        tool,week=row.get('tool_id'),row.get('week_start')
        if tool not in tools or not isinstance(week,str) or (tool,week) in keys:
            raise ResearchBundleError('Unknown or duplicate attention timeline key')
        stamp=_stamp(week+'T00:00:00+00:00')
        if stamp.weekday()!=0:
            raise ResearchBundleError('Attention timeline key is not a Monday')
        keys.add((tool,week))
        _validate_gap(row)
    if {key[0] for key in keys}!=set(tools):
        raise ResearchBundleError('Attention timeline omits cohort tools')
    native = payloads.get('native_forecast.json')
    if native is not None:
        if native.get('profile') != 'captured_requests_preview_v1':
            raise ResearchBundleError('Unknown native forecast profile')
        rows = native.get('forecasts',[])
        if rows:
            if not isinstance(rows,list) or len(rows) != len(tools) or {r.get('tool_id') for r in rows} != set(tools):
                raise ResearchBundleError('Native forecast cohort differs')
            _stamp(native.get('generated_at'))
            for row in rows:
                for field in ('target_log_growth','target_sustained','future_median_downloads','observed_future_median_requests','observed_future_median_downloads'):
                    if row.get(field) is not None:
                        raise ResearchBundleError('Native forecasts contain observed outcomes')
                for field,value in row.items():
                    if isinstance(value,float) and not math.isfinite(value):
                        raise ResearchBundleError('Nonfinite native forecast')
    return True


def _validate_gap(row):
    gap,attention,demand=row.get('gap'),row.get('attention_z'),row.get('demand_z')
    complete=row.get('complete_for_descriptive_calculation') is True
    if complete:
        if any(type(v) not in (int,float) or not math.isfinite(v) for v in [gap,attention,demand]) or not math.isclose(gap,attention-demand,rel_tol=1e-10,abs_tol=1e-10):
            raise ResearchBundleError('Attention gap arithmetic differs')
        for source in ('download_source_as_of','corpus_observed_as_of'):
            if source in row and _stamp(row['feature_cutoff'])>_stamp(row[source]):
                raise ResearchBundleError('Attention cutoff is after its source')
    elif any(v is not None for v in [gap,attention,demand]) or not row.get('unknown_reasons'):
        raise ResearchBundleError('Unavailable attention gap must stay NULL with a reason')
    if row.get('human_validated') is True or row.get('validated_hype_label') is True:
        raise ResearchBundleError('Research gap is not a validated hype label')


def load_research_bundle(path,expected_tools=None):
    root = Path(path).expanduser().resolve(strict=True)
    manifest_path = root/MANIFEST
    before = _signature(manifest_path)
    if before[2] > 128*1024:
        raise ResearchBundleError('Research manifest exceeds size guard')
    raw = manifest_path.read_bytes()
    manifest = _decode(raw)
    if type(manifest.get('schema_version')) is not int or manifest.get('schema_version') != 1 or manifest.get('profile') != PROFILE:
        raise ResearchBundleError('Unsupported research bundle profile')
    _stamp(manifest.get('generated_at'))
    tools = manifest.get('tool_ids')
    if not isinstance(tools,list) or not tools or any(not isinstance(t,str) or not t for t in tools) or len(tools) != len(set(tools)):
        raise ResearchBundleError('Invalid research cohort')
    if expected_tools is not None and set(expected_tools) != set(tools):
        raise ResearchBundleError('Research and application cohorts differ')
    files = manifest.get('files')
    if not isinstance(files,dict) or not REQUIRED <= set(files) or not set(files) <= ALLOWED:
        raise ResearchBundleError('Research bundle lacks required artifacts')
    if any(not isinstance(receipt,dict) for receipt in files.values()):
        raise ResearchBundleError('Invalid research receipt')
    if sum(receipt.get('bytes',0) for receipt in files.values() if isinstance(receipt.get('bytes'),int)) > MAX_TOTAL:
        raise ResearchBundleError('Research bundle exceeds total size guard')
    payloads = {name:_read(root,name,receipt) for name,receipt in files.items()}
    validate_payloads(payloads,tools)
    if _signature(manifest_path) != before or manifest_path.read_bytes() != raw:
        raise ResearchBundleError('Research manifest changed while loading')
    return {'root':root,'manifest':manifest,'manifest_sha256':hashlib.sha256(raw).hexdigest(),'payloads':payloads}


def publish_research_bundle(input_dir,output_root,registry):
    """Validate a new immutable research run before atomically advancing latest."""
    source,output_root = Path(input_dir).resolve(strict=True),Path(output_root).resolve()
    tools = sorted(t['tool_id'] for t in _decode(Path(registry).read_bytes())['tools'])
    output_root.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(output_root).free < 15*1024**3:
        raise ResearchBundleError('Less than 15 GiB free')
    run = output_root/'runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
    run.mkdir(parents=True)
    try:
        receipts = {}
        for name in sorted(ALLOWED):
            if not (source/name).is_file():
                continue
            selected=(source/name).resolve(strict=True)
            if not selected.is_relative_to(source) or not 0 < selected.stat().st_size <= MAX_FILE:
                raise ResearchBundleError('Research input path or size differs')
            data = selected.read_bytes()
            if not data or len(data)>MAX_FILE:
                raise ResearchBundleError('Invalid research input size')
            _decode(data)
            (run/name).write_bytes(data)
            receipts[name]={'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
        manifest={'schema_version':1,'profile':PROFILE,'generated_at':datetime.now(timezone.utc).isoformat(),
            'tool_ids':tools,'files':receipts,'source_scope':'Research evidence and exploratory method comparisons, separate from canonical primary forecasts'}
        (run/MANIFEST).write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
        verified = load_research_bundle(run,tools)
        pointer = output_root/'latest'
        if pointer.exists() and not pointer.is_symlink():
            raise ResearchBundleError('Research latest must be a symlink')
        if pointer.is_symlink():
            try:
                prior=load_research_bundle(pointer,tools)['root']
            except (OSError,ValueError):
                prior=None
            if prior is not None:
                previous_tmp=output_root/('.previous-'+uuid.uuid4().hex)
                try:
                    previous_tmp.symlink_to(prior,target_is_directory=True)
                    os.replace(previous_tmp,output_root/'previous')
                finally:
                    previous_tmp.unlink(missing_ok=True)
        temporary = output_root/('.latest-'+uuid.uuid4().hex)
        try:
            temporary.symlink_to(run,target_is_directory=True)
            os.replace(temporary,pointer)
        finally:
            temporary.unlink(missing_ok=True)
        return {'status':'published','run_id':run.name,'manifest_sha256':verified['manifest_sha256']}
    except BaseException:
        # Preserve failed attempts for diagnosis. Never move latest on failure.
        (run/'publication_failed.txt').write_text('Publication rejected, previous research pointer retained.\n')
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-dir',required=True,type=Path)
    ap.add_argument('--output-root',required=True,type=Path)
    ap.add_argument('--registry',required=True,type=Path)
    args = ap.parse_args()
    print(json.dumps(publish_research_bundle(args.input_dir,args.output_root,args.registry),indent=2))


if __name__ == '__main__':
    main()
