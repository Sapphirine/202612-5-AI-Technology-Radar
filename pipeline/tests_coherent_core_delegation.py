from datetime import date,datetime,timezone
import json,tempfile,types,unittest
from pathlib import Path
from coherent_core_delegation import delegate,enabled,derived_coverage
class Result:
 def __init__(self,values):self.values=values
 def fetchone(self):return self.values[0] if self.values else None
 def fetchall(self):return self.values
class Con:
 def __init__(self,intervals,reserved=False):self.intervals=intervals;self.reserved=reserved;self.updates=[]
 def __enter__(self):return self
 def __exit__(self,*_):pass
 def execute(self,sql,args):
  if sql.startswith('SELECT reserved'):return Result([(10,)] if self.reserved else [])
  if sql.startswith('SELECT j.start_date'):return Result(self.intervals)
  if sql.startswith('UPDATE'):self.updates.append(args);return Result([])
  raise AssertionError(sql)
class Tests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);(self.root/'config').mkdir()
  (self.root/'config/full_scope_execution.json').write_text(json.dumps({'enabled':True,'derive_canonical_daily_totals':True,'derive_canonical_query_started_after':'2026-11-16T00:00:00Z'}))
  self.job={'job_id':'core','plan_sha':'plan','source':'pypi','start_date':date(2026,11,1),'end_date':date(2026,11,3),'pending':None}
 def run_delegate(self,intervals,**kw):
  c=Con(intervals,**kw);b=types.SimpleNamespace(ROOT=self.root,connect=lambda **_:c,now=lambda:datetime.now(timezone.utc),encode=json.dumps)
  result=delegate(b,self.root,self.job);return result,c.updates
 def test_verified_full_derived_coverage_supersedes_only_unsubmitted_job(self):
  result,updates=self.run_delegate([(date(2026,11,1),date(2026,11,2),30),(date(2026,11,2),date(2026,11,3),30)])
  self.assertTrue(result);self.assertEqual(updates[0][0],'superseded')
 def test_gap_awaits_collection_and_never_marks_complete(self):
  _,updates=self.run_delegate([(date(2026,11,1),date(2026,11,2),30)]);self.assertEqual(updates[0][0],'delegated')
 def test_existing_reservation_or_pending_job_not_superseded(self):
  _,updates=self.run_delegate([],reserved=True);self.assertEqual(updates[0][0],'blocked')
  self.job['pending']='cloud-job';_,updates=self.run_delegate([]);self.assertEqual(updates[0][0],'blocked')
 def test_inconsistent_derived_normalized_record_count_fails_closed(self):
  with self.assertRaises(ValueError):self.run_delegate([(date(2026,11,1),date(2026,11,3),30)])
 def test_other_sources_and_disabled_flag_preserve_old_behavior(self):
  self.job['source']='gharchive';r,u=self.run_delegate([]);self.assertFalse(r);self.assertFalse(u)
  self.job['source']='pypi';(self.root/'config/full_scope_execution.json').write_text('{}');r,u=self.run_delegate([]);self.assertFalse(r);self.assertFalse(u)
if __name__=='__main__':unittest.main()
