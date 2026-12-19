import copy,gzip,json,tempfile,unittest
from pathlib import Path
from datetime import datetime,timezone
from rich_daily_totals import *
from full_scope.pypi_rich_plan import plan as make_plan
class CaptureTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.data=Path(self.tmp.name);self.folder=self.data/'raw/full_scope/bigquery/test';self.folder.mkdir(parents=True)
  self.registry={'torch':{'tool_id':'torch','pypi_package':'torch'},'jax':{'tool_id':'jax','pypi_package':'jax'}}
  self.plan=make_plan({'tools':list(self.registry.values())},'2026-11-01','2026-11-02')
  names=[('package','STRING'),('date','DATE'),('package_version','STRING'),('downloads','INTEGER'),('logged_objects','INTEGER'),('excluded_requests','INTEGER')]
  self.schema={'fields':[{'name':n,'type':t} for n,t in names]}
  self.rows=[{'package':p,'date':'2026-11-01','package_version':'1','downloads':3,'logged_objects':4,'excluded_requests':1} for p in ['jax','torch']]
  self.write_fixture()
 def put(self,p,x):p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);p.write_text(canonical(x))
 def write_fixture(self):
  p=self.plan;definition={'query':p['query'],'parameters':p['query_parameters'],'project':'sandbox-test'}
  body={'jobComplete':True,'schema':self.schema,'totalRows':str(len(self.rows)),'rows':[{'f':[{'v':str(row[f['name']]) if row[f['name']] is not None else None} for f in self.schema['fields']]} for row in self.rows]}
  raw=self.folder/'raw/page.json.gz';raw.parent.mkdir(exist_ok=True);raw.write_bytes(gzip.compress(canonical(body).encode()))
  decoded=self.folder/'decoded/part.jsonl.gz';decoded.parent.mkdir(exist_ok=True);decoded.write_bytes(gzip.compress((''.join(canonical(r)+'\n' for r in self.rows)).encode()))
  combined=self.folder/'decoded_records.jsonl.gz';combined.write_bytes(decoded.read_bytes())
  receipt={'job_complete':True,'all_pages_fetched':True,'cloud_job_id':'id','execution_project':'sandbox-test','query_sha256':p['query_sha256'],'output_sha256':sha(combined),'actual_billed_bytes':10,'total_rows':len(self.rows),'observed_at':'2026-11-16T03:00:00+00:00'}
  m={'status':'complete','job_complete':True,'all_pages_fetched':True,'source_plan':p,'definition':definition,'query_sha256':p['query_sha256'],'job_id':'id','maximum_bytes_billed':20,'decoded_records_sha256':sha(combined),'total_rows':len(self.rows),'rows_fetched':len(self.rows),'schema':self.schema,'pages':[{'raw':'raw/page.json.gz','raw_sha256':sha(raw),'decoded':'decoded/part.jsonl.gz','decoded_sha256':sha(decoded),'rows':len(self.rows),'next_page_token':None}]}
  cloud={'jobReference':{'projectId':'sandbox-test','jobId':'id'},'status':{'state':'DONE'},'configuration':{'query':{'query':p['query'],'queryParameters':p['query_parameters'],'useLegacySql':False,'maximumBytesBilled':'20'}},'statistics':{'startTime':'1794794400000','query':{'totalBytesBilled':'10'}}}
  self.put(self.folder/'manifest.json',m);self.put(self.folder/'cloud_job.json',cloud);self.put(self.folder/'completion_receipt.json',receipt)
 def test_original_pages_aggregate_and_distinct_query_time(self):
  body=derived_body(self.data,self.folder,self.registry);v=verify_derived(self.data,body,self.registry)
  self.assertEqual(len(v['rows']),2);self.assertEqual(sum(r['downloads'] for r in v['rows']),6)
  self.assertNotEqual(v['source_observed_at'],v['receipt']['observed_at'])
 def test_corrupt_provider_or_decoded_pages_fail(self):
  for relative in ['raw/page.json.gz','decoded/part.jsonl.gz']:
   with self.subTest(relative=relative):
    self.write_fixture();(self.folder/relative).write_bytes(b'corrupt')
    with self.assertRaisesRegex(ValueError,'page changed'):verify_capture(self.folder,self.registry)
 def test_arithmetic_duplicates_missing_cohort_and_outside_date_fail(self):
  for kind in ['arithmetic','duplicate','missing','date']:
   self.setUp();self.addCleanup(self.tmp.cleanup)
   if kind=='arithmetic':self.rows[0]['downloads']=4
   if kind=='duplicate':self.rows.append(copy.deepcopy(self.rows[-1]))
   if kind=='missing':self.rows.pop()
   if kind=='date':self.rows[0]['date']='2026-10-31'
   self.write_fixture()
   with self.subTest(kind=kind),self.assertRaises(ValueError):verify_capture(self.folder,self.registry)
 def test_changed_derived_totals_or_retained_mapping_fail(self):
  body=derived_body(self.data,self.folder,self.registry);body['rows'][0]['downloads']+=1
  with self.assertRaisesRegex(ValueError,'daily totals'):verify_derived(self.data,body,self.registry)
  bad=copy.deepcopy(self.registry);bad['jax']['pypi_package']='torch'
  with self.assertRaisesRegex(ValueError,'mapping'):verify_capture(self.folder,bad)
 def test_changed_actual_cloud_config_and_predicates_fail(self):
  cloud=read(self.folder/'cloud_job.json');cloud['configuration']['query']['query']='SELECT 1';self.put(self.folder/'cloud_job.json',cloud)
  with self.assertRaisesRegex(ValueError,'Actual rich provider'):verify_capture(self.folder,self.registry)
  self.plan['query']=self.plan['query'].replace('whl','exe');self.plan['query_sha256']=hashlib.sha256(json.dumps({'query':self.plan['query'],'parameters':self.plan['query_parameters']},sort_keys=True).encode()).hexdigest();self.write_fixture()
  with self.assertRaisesRegex(ValueError,'artifact predicates'):verify_capture(self.folder,self.registry)
 def test_path_escape_and_incomplete_capture_fail(self):
  with self.assertRaisesRegex(ValueError,'escapes'):path_under(self.data,'../secret')
  m=read(self.folder/'manifest.json');m['status']='fetching';self.put(self.folder/'manifest.json',m)
  with self.assertRaisesRegex(ValueError,'incomplete'):verify_capture(self.folder,self.registry)
if __name__=='__main__':unittest.main()
