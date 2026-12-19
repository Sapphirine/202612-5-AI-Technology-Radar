"""Verify daily totals derived from retained, completed joint-dimension queries.

The original provider query and every response page remain the source evidence.
This contract never claims that a separate core query ran or incurred a charge.
"""
from collections import defaultdict
from datetime import date,timedelta,datetime,timezone
from pathlib import Path
import gzip,hashlib,json

FORMAT='rich_daily_totals_v1'
COUNTS=('downloads','logged_objects','excluded_requests')

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def canonical(value):return json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False)

def path_under(root,relative):
 root=Path(root).resolve();p=Path(relative)
 if p.is_absolute() or not (root/p).resolve().is_relative_to(root):raise ValueError('Derived source path escapes data directory')
 return root/p

def read(path):return json.loads(Path(path).read_text())

def verify_capture(folder,allowed_tools=None):
 folder=Path(folder);m=read(folder/'manifest.json');receipt=read(folder/'completion_receipt.json');plan=m['source_plan']
 if (m.get('status')!='complete' or m.get('job_complete') is not True or m.get('all_pages_fetched') is not True
     or receipt.get('job_complete') is not True or receipt.get('all_pages_fetched') is not True):raise ValueError('Rich source capture is incomplete')
 definition={'query':plan['query'],'parameters':plan['query_parameters'],'project':m['definition']['project']}
 query_sha=hashlib.sha256(json.dumps({'query':plan['query'],'parameters':plan['query_parameters']},sort_keys=True).encode()).hexdigest()
 if m['definition']!=definition or query_sha!=plan['query_sha256'] or query_sha!=m['query_sha256'] or query_sha!=receipt['query_sha256']:
  raise ValueError('Rich query identity differs from retained plan')
 mapping=plan['package_to_tool']
 if not mapping or len(mapping)!=len(set(mapping.values())) or allowed_tools is not None and set(mapping.values())!=set(allowed_tools):raise ValueError('Rich package/tool mapping differs from frozen cohort')
 if isinstance(allowed_tools,dict) and all(isinstance(t,dict) for t in allowed_tools.values()):
  expected_mapping={t['pypi_package']:tid for tid,t in allowed_tools.items()}
  if mapping!=expected_mapping:raise ValueError('Rich package mapping differs from retained registry identities')
 if plan['source']!='pypi_download_dimensions':raise ValueError('Unexpected derived source')
 start,end=date.fromisoformat(plan['start']),date.fromisoformat(plan['end_exclusive'])
 if start>=end:raise ValueError('Invalid derived date interval')
 from full_scope.pypi_rich_plan import plan as make_plan
 expected=make_plan({'tools':[{'pypi_package':pkg,'tool_id':tid} for pkg,tid in mapping.items()]},str(start),str(end),capture_kind=plan.get('capture_kind','initial'))
 if expected['query']!=plan['query'] or expected['query_parameters']!=plan['query_parameters']:raise ValueError('Rich source artifact predicates differ from the canonical plan')
 job=read(folder/'cloud_job.json');q=job['configuration']['query'];ref=job['jobReference']
 if (job.get('status',{}).get('state')!='DONE' or job['status'].get('errorResult')
     or ref.get('jobId')!=m['job_id'] or ref.get('projectId')!=definition['project']
     or receipt.get('cloud_job_id')!=m['job_id'] or receipt.get('execution_project')!=definition['project']
     or q.get('query')!=definition['query'] or sorted(q.get('queryParameters',[]),key=lambda x:x['name'])!=sorted(definition['parameters'],key=lambda x:x['name'])
     or q.get('useLegacySql') is not False or int(q.get('maximumBytesBilled',-1))!=m['maximum_bytes_billed']):raise ValueError('Actual rich provider job does not match the retained request')
 billed=int(job['statistics']['query']['totalBytesBilled'])
 if not 0<=billed<=m['maximum_bytes_billed'] or billed!=receipt['actual_billed_bytes']:raise ValueError('Rich billed bytes exceed reservation or differ from receipt')
 if sha(folder/'decoded_records.jsonl.gz')!=receipt['output_sha256'] or m['decoded_records_sha256']!=receipt['output_sha256']:raise ValueError('Rich combined output changed')
 totals=defaultdict(lambda:{c:0 for c in COUNTS});n=0;previous=None;schema=m['schema'];seen_tokens=set()
 from full_scope.dependency_sources import decode_rows
 for i,part in enumerate(m['pages']):
  rp=path_under(folder,part['raw']);dp=path_under(folder,part['decoded'])
  if sha(rp)!=part['raw_sha256'] or sha(dp)!=part['decoded_sha256']:raise ValueError('Rich raw or decoded page changed')
  body=json.loads(gzip.decompress(rp.read_bytes()))
  if body.get('jobComplete') is not True or body.get('schema',schema)!=schema or int(body.get('totalRows',-1))!=m['total_rows']:raise ValueError('Rich page schema/completion/total rows mismatch')
  rows=decode_rows(schema,body.get('rows',[]))
  # The independently decoded provider rows must also equal the retained decoded page.
  with gzip.open(dp,'rt') as f:decoded=[json.loads(line) for line in f]
  if decoded!=rows or len(rows)!=part['rows']:raise ValueError('Raw provider page differs from decoded rows')
  token=body.get('pageToken')
  if token!=part['next_page_token'] or bool(token)!=(i<len(m['pages'])-1) or token and token in seen_tokens:raise ValueError('Rich source pagination is incomplete or repeated')
  if token:seen_tokens.add(token)
  for row in rows:
   if row.get('package') not in mapping or not str(start)<=row.get('date','')<str(end):raise ValueError('Rich row outside cohort/date interval')
   if any(type(row.get(c)) is not int or row[c]<0 for c in COUNTS) or row['downloads']+row['excluded_requests']!=row['logged_objects']:raise ValueError('Rich count arithmetic is invalid')
   order=['date','package']+[f['name'] for f in schema['fields'] if f['name'] not in {'date','package',*COUNTS}]
   key=tuple((0,'') if row.get(name) is None else (1,row[name]) for name in order)
   if previous is not None and key<=previous:raise ValueError('Rich dimension keys are duplicated or unordered')
   previous=key
   target=totals[(row['date'],row['package'])]
   for c in COUNTS:target[c]+=row[c]
   n+=1
 expected={(str(start+timedelta(days=i)),pkg) for i in range((end-start).days) for pkg in mapping}
 if set(totals)!=expected or n!=m['total_rows'] or n!=receipt['total_rows'] or n!=m['rows_fetched']:raise ValueError('Rich source date/cohort coverage is incomplete')
 rows=[{'tool_id':mapping[pkg],'package':pkg,'date':day,**totals[(day,pkg)]} for day,pkg in sorted(totals)]
 return {'rows':rows,'manifest':m,'receipt':receipt,'source_observed_at':datetime.fromtimestamp(int(job['statistics']['startTime'])/1000,timezone.utc).isoformat(),'query_sha256':query_sha,'actual_billed_bytes':billed,'dimension_rows':n}

def verify_derived(data,body,allowed_tools=None):
 if body.get('format')!=FORMAT or body.get('origin')!='derived_from_validated_joint_dimension_query' or body.get('cost_already_accounted_in_rich_source') is not True:raise ValueError('Unknown rich-derived aggregate contract')
 source=body['source'];folder=path_under(data,source['capture_path'])
 for filename,key in [('manifest.json','manifest_sha256'),('completion_receipt.json','completion_receipt_sha256')]:
  if sha(folder/filename)!=source[key]:raise ValueError('Derived source manifest/receipt changed')
 verified=verify_capture(folder,allowed_tools)
 if body['rows']!=verified['rows'] or source['cloud_job_id']!=verified['manifest']['job_id'] or source['query_sha256']!=verified['query_sha256'] or source['output_sha256']!=verified['receipt']['output_sha256'] or source['source_observed_at']!=verified['source_observed_at']:raise ValueError('Derived daily totals or source provenance differ from original raw query')
 return verified

def derived_body(data,folder,allowed_tools=None):
 folder=Path(folder);v=verify_capture(folder,allowed_tools)
 return {'format':FORMAT,'origin':'derived_from_validated_joint_dimension_query','cost_already_accounted_in_rich_source':True,
  'aggregation':'SUM downloads, logged_objects, excluded_requests by package and UTC date from original joint-dimension query rows',
  'source':{'capture_path':str(folder.relative_to(data)),'manifest_sha256':sha(folder/'manifest.json'),'completion_receipt_sha256':sha(folder/'completion_receipt.json'),
   'cloud_job_id':v['manifest']['job_id'],'execution_project':v['manifest']['definition']['project'],'query_sha256':v['query_sha256'],'output_sha256':v['receipt']['output_sha256'],'source_observed_at':v['source_observed_at']},'rows':v['rows']}
