#!/usr/bin/env python3
"""Validate retained rich captures and import coherent canonical daily totals.

Run only after capture directories have been atomically adopted into data/raw.
Never submits cloud queries, overwrites old raw captures or adds a core charge.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,fcntl,hashlib,json,sys
from rich_daily_totals import derived_body,canonical,sha

def generation_imported(data,receipt_sha):
 import backfill as b
 with b.connect(read_only=True,data_dir=Path(data)) as con:
  return con.execute("SELECT count(*) FROM backfill.jobs WHERE source='pypi' AND generation=? AND state='done'",['rich-derived-v1-'+receipt_sha[:24]]).fetchone()[0]>0

already_imported=generation_imported

def stamp(value):
 result=datetime.fromisoformat(str(value).replace('Z','+00:00'))
 return result.replace(tzinfo=timezone.utc) if result.tzinfo is None else result.astimezone(timezone.utc)

def newer_overlapping_capture(con,plan_sha,start,end,source_time):
 cursor=con.execute("SELECT j.job_id,j.start_date,j.end_date,j.updated_at,o.observed_at,o.metadata FROM backfill.jobs j JOIN backfill.objects o USING(job_id) WHERE j.source='pypi' AND j.state='done' AND j.plan_sha=? AND j.start_date<? AND j.end_date>?",[plan_sha,end,start])
 rows=cursor.fetchall()
 for job_id,left,right,updated,observed,metadata in rows:
  metadata=json.loads(metadata) if isinstance(metadata,str) else metadata
  request=metadata.get('request') or {}
  evidence_time=request.get('source',{}).get('source_observed_at') if request.get('origin')=='derived_from_validated_joint_dimension_query' else observed
  if evidence_time is not None and stamp(evidence_time)>stamp(source_time):return {'job_id':job_id,'source_time':str(evidence_time)}
 return None

def run(data,registry_path,captures,apply=False,min_query_started_at=None):
 import backfill as b
 registry=json.loads(Path(registry_path).read_text());tools={t['tool_id']:t for t in registry['tools']}
 if min_query_started_at is None:
  config=json.loads((b.ROOT/'config/full_scope_execution.json').read_text())
  min_query_started_at=config.get('derive_canonical_query_started_after')
 if not min_query_started_at:raise ValueError('Canonical derivation needs an explicit minimum source query timestamp')
 digest=hashlib.sha256(b.FORMAT_VERSION.encode()+b'\0'+b.encode(registry).encode()).hexdigest()
 data=Path(data).resolve();results=[]
 with (data/'.pilot-collection.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for relative in captures:
   folder=(data/relative).resolve()
   if not folder.is_relative_to((data/'raw/full_scope/bigquery').resolve()):raise ValueError('Capture is outside retained rich archive')
   body=derived_body(data,folder,tools);plan=json.loads((folder/'manifest.json').read_text())['source_plan']
   if stamp(body['source']['source_observed_at'])<stamp(min_query_started_at):
    results.append({'capture':relative,'state':'skipped_legacy_before_activation'});continue
   generation='rich-derived-v1-'+body['source']['completion_receipt_sha256'][:24]
   identifier=b.key(b.FORMAT_VERSION,digest,'pypi','__all__',plan['start'],plan['end_exclusive'],generation)
   with b.connect(read_only=False,data_dir=data) as con:
    old=con.execute('SELECT state FROM backfill.jobs WHERE job_id=?',[identifier]).fetchone()
    if old and old[0]=='done':
     results.append({'job_id':identifier,'capture':relative,'state':'already_imported','rows':len(body['rows'])});continue
    newer=newer_overlapping_capture(con,digest,plan['start'],plan['end_exclusive'],body['source']['source_observed_at'])
    if newer:
     results.append({'capture':relative,'state':'skipped_older_than_retained_canonical_source','newer_source':newer});continue
    if apply:
     b.add_job(con,digest,'pypi','__all__',plan['start'],plan['end_exclusive'],generation,0)
     cursor=con.execute('SELECT * FROM backfill.jobs WHERE job_id=?',[identifier]);job=dict(zip([d[0] for d in cursor.description],cursor.fetchone()))
   if apply:
    b.save(data,job,{'raw_bytes':canonical(body).encode(),'rows':body['rows'],
      'metadata':{'origin':body['origin'],'cost_already_accounted_in_rich_source':True,'source':body['source']},
      'coverage':{'query_completed':True,'derived_from_original_complete_rich_query':True},'pagination':{'complete':True,'next_cursor':None}})
   results.append({'job_id':identifier,'capture':relative,'state':'imported' if apply else 'validated_dry_run','rows':len(body['rows']),'provenance':body['source']})
  if apply:
   from coherent_core_delegation import delegate
   with b.connect(read_only=False,data_dir=data) as con:
    cursor=con.execute("SELECT * FROM backfill.jobs WHERE source='pypi' AND plan_sha=? AND state NOT IN ('done','split','reused','superseded')",[digest])
    pending_jobs=[dict(zip([d[0] for d in cursor.description],row)) for row in cursor.fetchall()]
   for pending in pending_jobs:delegate(b,data,pending)
 return {'apply':apply,'plan_sha256':digest,'captures':results,'paid_queries_submitted':0,'new_core_query_charges':0}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--registry',type=Path,required=True);p.add_argument('--capture',action='append',required=True);p.add_argument('--apply',action='store_true');args=p.parse_args()
 print(json.dumps(run(args.data,args.registry,args.capture,args.apply),sort_keys=True),flush=True)
if __name__=='__main__':main()
