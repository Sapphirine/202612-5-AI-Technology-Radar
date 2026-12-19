"""Provider quota accounting fails closed, without any live cloud queries."""
import copy,json,tempfile,unittest
from datetime import datetime,timezone
from pathlib import Path
from unittest.mock import patch
import free_sandbox_quota as q
from tests_full_scope_bq import StreamingBudgetTests,engine,Cloud,MIB

INSTANT=datetime(2026,11,16,tzinfo=timezone.utc)
PROJECT='test-free-one'
def billing(client,project):return {'project_id':project,'response':{'projectId':project,'billingEnabled':False},'complete_job_visibility':{'project_id':project,'response':{'permissions':['bigquery.jobs.listAll','bigquery.jobs.list']}}}
def job(identifier='provider',amount=9,done=True):
 return {'jobReference':{'projectId':PROJECT,'jobId':identifier},'configuration':{'query':{'maximumBytesBilled':'20'}},'status':{'state':'DONE' if done else 'RUNNING'},'statistics':{'creationTime':'1794787200000','query':{'totalBytesBilled':str(amount)} if done else {}}}
class QuotaCloud:
 def __init__(self,pages):self.pages=pages;self.calls=[]
 def request(self,method,path,**kwargs):
  self.calls.append(kwargs);return self.pages[kwargs['params'].get('pageToken')]
class PureQuotaTests(unittest.TestCase):
 def test_actual_inflight_and_absent_reservations_are_not_double_counted(self):
  c=QuotaCloud({None:{'jobs':[job(),job('active',done=False)]}});o=q.observe(c,PROJECT,billing,INSTANT)
  routes={'a':{'route_kind':'unbilled_sandbox','execution_project':PROJECT,'billing_month':'2026-11','job_id':'provider','free_reserved_bytes':20},'b':{'route_kind':'unbilled_sandbox','execution_project':PROJECT,'billing_month':'2026-11','job_id':'notyetvisible','free_reserved_bytes':30}}
  v=q.allowance(o,routes,100,41);self.assertEqual(v['used_bytes'],59);self.assertTrue(v['fits']);self.assertFalse(q.allowance(o,routes,100,42)['fits'])
  self.assertEqual(c.calls[0]['params']['allUsers'],'true')
 def test_http200_without_cross_user_visibility_fails_closed(self):
  with self.assertRaisesRegex(ValueError,'cross-user'):q.observe(QuotaCloud({None:{'jobs':[]}}),PROJECT,lambda *_:{'project_id':PROJECT,'response':{'billingEnabled':False}},INSTANT)
 def test_redacted_unknown_job_configuration_cannot_disappear_from_quota(self):
  for item in [{'jobReference':{'projectId':PROJECT,'jobId':'hidden'}},{'configuration':{}}]:
   with self.assertRaisesRegex(ValueError,'configuration'):q.observe(QuotaCloud({None:{'jobs':[item]}}),PROJECT,billing,INSTANT)
  o=q.observe(QuotaCloud({None:{'jobs':[{'configuration':{'load':{}}}]}}),PROJECT,billing,INSTANT)
  self.assertEqual(o['provider_accounted_bytes'],0)
 def test_month_rollover_requires_current_provider_observation_and_ignores_old_holds(self):
  o=q.observe(QuotaCloud({None:{'jobs':[]}}),PROJECT,billing,INSTANT)
  routes={'old':{'route_kind':'unbilled_sandbox','execution_project':PROJECT,'billing_month':'2026-10','job_id':'prior','free_reserved_bytes':100}}
  self.assertEqual(q.allowance(o,routes,100,100)['used_bytes'],0)
 def test_billing_change_and_unknown_unbounded_cost_fail_closed(self):
  with self.assertRaisesRegex(ValueError,'billing verification'):q.observe(QuotaCloud({}),PROJECT,lambda *_:{'project_id':PROJECT,'response':{'billingEnabled':True}},INSTANT)
  v=job(done=False);del v['configuration']['query']['maximumBytesBilled']
  with self.assertRaisesRegex(ValueError,'bounded charge'):q.observe(QuotaCloud({None:{'jobs':[v]}}),PROJECT,billing,INSTANT)
 def test_duplicate_crossproject_and_repeating_pagination_fail_closed(self):
  for jobs in [[job(),job()],[dict(job(),jobReference={'projectId':'wrong','jobId':'x'})]]:
   with self.assertRaises(ValueError):q.observe(QuotaCloud({None:{'jobs':jobs}}),PROJECT,billing,INSTANT)
  with self.assertRaisesRegex(ValueError,'Repeated'):q.observe(QuotaCloud({None:{'jobs':[],'nextPageToken':'x'},'x':{'jobs':[],'nextPageToken':'x'}}),PROJECT,billing,INSTANT)
 def test_truncated_inventory_and_provider_errors_fail_closed(self):
  with patch.object(q,'MAX_PAGES',1),self.assertRaisesRegex(ValueError,'truncated'):q.observe(QuotaCloud({None:{'jobs':[],'nextPageToken':'x'}}),PROJECT,billing,INSTANT)
  with self.assertRaises(KeyError):q.observe(QuotaCloud({}),PROJECT,billing,INSTANT)
class ProviderRouteTests(StreamingBudgetTests):
 def provider_policy(self,allocation=100*MIB):
  p=self.free_policy();p['provider_free_usage_guard']={'enabled':True,'format_version':1,'projects':[PROJECT],'monthly_allocation_limit_bytes':allocation}
  (self.root/'config/full_scope_execution.json').write_text(json.dumps(p));return p
 def observation(self,usage=0):
  return {'profile':q.VERSION,'project_id':PROJECT,'billing_month':engine.datetime.now(engine.ZoneInfo('America/Los_Angeles')).strftime('%Y-%m'),'observed_at':engine.now(),'pagination_complete':True,'jobs':{},'provider_accounted_bytes':usage,'billing_disabled_verification':billing(None,PROJECT)}
 def test_provider_verified_free_route_survives_full_legacy_guard_without_reset(self):
  self.provider_policy();self.ledger.rows['old-history']=100*MIB
  with self.sandbox_guard(),patch.object(engine.free_sandbox_quota,'observe',return_value=self.observation()):result=self.run_engine()
  self.assertEqual(result['definition']['project'],PROJECT);self.assertEqual(self.ledger.rows['old-history'],100*MIB)
  self.assertEqual(len(self.cloud.submissions),1);self.assertEqual(next(iter(self.routes().values()))['provider_usage_guard'],q.VERSION)
 def test_provider_exhaustion_and_errors_prevent_submission(self):
  self.provider_policy()
  with self.sandbox_guard(),patch.object(engine.free_sandbox_quota,'observe',return_value=self.observation(100*MIB)),self.assertRaisesRegex(ValueError,'allocation exhausted'):self.run_engine()
  self.assertFalse(self.cloud.submissions);self.assertFalse(self.ledger.inserts)
  with patch.object(engine.free_sandbox_quota,'observe',side_effect=OSError('provider failed')),self.assertRaises(OSError):self.run_engine()
  self.assertFalse(self.cloud.submissions)
 def test_paid_route_remains_subject_to_legacy_cap(self):
  self.ledger.rows['previous-source']=100*MIB
  with self.assertRaisesRegex(ValueError,'Global cumulative'):self.run_engine()
  self.assertFalse(self.cloud.submissions)
 def test_distinct_concurrent_claims_cannot_overreserve_monthly_quota(self):
  from concurrent.futures import ThreadPoolExecutor
  self.provider_policy(30*MIB);policy=engine.execution_policy(self.plan)
  def claim(i):
   plan=copy.deepcopy(self.plan);plan['query_parameters'][0]['parameterValue']['value']=str(i)
   plan['query_sha256']=engine.hashlib.sha256(json.dumps({'query':plan['query'],'parameters':plan['query_parameters']},sort_keys=True).encode()).hexdigest()
   try:return engine.select_route(self.data,plan,None,self.root/('claim-'+str(i)),self.config,policy,cap=20*MIB,claim=True)
   except ValueError:return None
  with patch.object(engine.free_sandbox_quota,'observe',return_value=self.observation()),ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(claim,range(4)))
  self.assertEqual(sum(v is not None for v in results),1);self.assertEqual(len(self.ledger.inserts),1)
 def test_early_settled_capture_rejected_before_provider_calls(self):
  from datetime import timedelta
  tomorrow=engine.datetime.now(engine.timezone.utc).date()+timedelta(days=1)
  self.plan.update(source='pypi_download_dimensions',capture_kind='settled_v1',end_exclusive=str(tomorrow),finalization_lag_days=2,
   final_eligible_after=engine.datetime.combine(tomorrow+timedelta(days=2),engine.datetime.min.time(),engine.timezone.utc).isoformat(),use_query_cache=False)
  self.write_plan()
  with self.assertRaisesRegex(ValueError,'finalization delay'):self.run_engine()
  self.assertFalse(self.cloud.calls);self.assertFalse(self.ledger.inserts)
 def test_december_provider_guard_uses_fresh_month_despite_november_legacy_baseline(self):
  from datetime import datetime as RealDateTime,timezone
  class December(RealDateTime):
   @classmethod
   def now(cls,tz=None):return cls(2026,12,1,12,0,tzinfo=timezone.utc).astimezone(tz) if tz else cls(2026,12,1,12,0)
  policy=self.provider_policy(30*MIB)
  for item in policy['free_projects']:item['billing_month']='2026-11'
  (self.root/'config/full_scope_execution.json').write_text(json.dumps(policy))
  november=self.observation();november['billing_month']='2026-11'
  old=copy.deepcopy(self.plan);old['query_parameters'][0]['parameterValue']['value']='prior-month';old['query_sha256']=engine.hashlib.sha256(json.dumps({'query':old['query'],'parameters':old['query_parameters']},sort_keys=True).encode()).hexdigest()
  with patch.object(engine.free_sandbox_quota,'observe',return_value=november):engine.select_route(self.data,old,None,self.root/'november',self.config,policy,cap=20*MIB,claim=True)
  december=self.observation();december['billing_month']='2026-12'
  with patch.object(engine,'datetime',December),self.sandbox_guard(),patch.object(engine.free_sandbox_quota,'observe',return_value=december):result=self.run_engine()
  self.assertEqual(result['definition']['project'],PROJECT)
  months={r['billing_month'] for r in self.routes().values()};self.assertEqual(months,{'2026-11','2026-12'})
  self.assertEqual(len(self.cloud.submissions),1)
 def test_legacy_guard_still_rejects_expired_november_policy_in_december(self):
  from datetime import datetime as RealDateTime,timezone
  class December(RealDateTime):
   @classmethod
   def now(cls,tz=None):return cls(2026,12,1,12,0,tzinfo=timezone.utc).astimezone(tz) if tz else cls(2026,12,1,12,0)
  policy=self.free_policy()
  for item in policy['free_projects']:item['billing_month']='2026-11'
  (self.root/'config/full_scope_execution.json').write_text(json.dumps(policy))
  with patch.object(engine,'datetime',December),self.assertRaisesRegex(ValueError,'current billing month'):self.run_engine()
  self.assertFalse(self.cloud.submissions);self.assertFalse(self.ledger.inserts)
 def test_billing_change_after_route_claim_stops_insert(self):
  self.provider_policy()
  with patch.object(engine.free_sandbox_quota,'observe',return_value=self.observation()),patch.object(engine,'verify_unbilled',side_effect=ValueError('billing changed')),self.assertRaisesRegex(ValueError,'billing changed'):self.run_engine()
  self.assertFalse(self.cloud.submissions);self.assertEqual(len(self.ledger.inserts),1)
if __name__=='__main__':unittest.main()
