"""Keep one canonical download writer when joint-dimension imports are enabled."""
from datetime import timedelta
import json
from pathlib import Path

def enabled(config_path):
 path=Path(config_path)
 if not path.is_file():return False
 p=json.loads(path.read_text())
 return p.get('enabled') is True and p.get('derive_canonical_daily_totals') is True and bool(p.get('derive_canonical_query_started_after'))

def derived_coverage(con,job):
 values=con.execute("SELECT j.start_date,j.end_date,count(r.record_key) FROM backfill.jobs j JOIN backfill.records r USING(job_id) WHERE j.source='pypi' AND j.state='done' AND j.generation LIKE 'rich-derived-v1-%' AND j.plan_sha=? AND j.start_date<? AND j.end_date>? GROUP BY j.job_id,j.start_date,j.end_date",[job['plan_sha'],job['end_date'],job['start_date']]).fetchall()
 intervals=[]
 for left,right,n in values:
  if n!=30*(right-left).days:raise ValueError('Derived canonical coverage record count is inconsistent')
  intervals.append((max(left,job['start_date']),min(right,job['end_date'])))
 cursor=job['start_date']
 for left,right in sorted(intervals):
  if left>cursor:break
  cursor=max(cursor,right)
 return cursor>=job['end_date']

def delegate(b,root,job):
 """Caller holds collection lock. Only unsubmitted jobs can be superseded."""
 if job['source']!='pypi' or not enabled(b.ROOT/'config/full_scope_execution.json'):return False
 with b.connect(read_only=False,data_dir=root) as con:
  reserved=con.execute('SELECT reserved_bytes FROM backfill.budget WHERE job_id=?',[job['job_id']]).fetchone()
  if job.get('pending') or reserved:
   state='blocked';reason='Direct PyPI query retains an existing reservation or pending job. Coherent source ownership requires review before resuming it.'
  elif derived_coverage(con,job):
   state='superseded';reason='Verified joint-dimension query imports cover this unsubmitted canonical window. Source counts remain enabled.'
  else:
   state='delegated';reason='Awaiting canonical totals derived from the complete joint-dimension collector. No independent duplicate query is submitted.'
  stamp=b.now()
  con.execute('UPDATE backfill.jobs SET state=?,next_attempt=?,updated_at=?,error=? WHERE job_id=?',[state,stamp+timedelta(hours=1),stamp,b.encode({'origin':'coherent_rich_source_delegation','message':reason}),job['job_id']])
 return True
