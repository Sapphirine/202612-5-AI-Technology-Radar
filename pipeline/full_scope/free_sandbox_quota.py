"""Monthly free-only reservations bound to current billing and provider jobs.

The paid/global ledger is retained unchanged. This opt-in guard is valid only
for projects whose billing remains disabled and whose complete monthly job
inventory is readable. Unknown charges hold their original cap.
"""
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
import hashlib,json,re

ALLOCATION=1024**4
MAX_PAGES=32
VERSION='provider_free_sandbox_v1'

def policy_projects(policy):
 guard=(policy or {}).get('provider_free_usage_guard',{})
 if not guard.get('enabled'):return None
 if guard.get('format_version')!=1 or policy.get('allow_paid_fallback') is not False:
  raise ValueError('Provider free guard requires version 1 and no paid fallback')
 names=guard.get('projects')
 allowed={p.get('project_id') for p in policy.get('free_projects',[])}
 if not isinstance(names,list) or not names or len(set(names))!=len(names):raise ValueError('Invalid provider free project list')
 for name in names:
  if not isinstance(name,str) or not re.fullmatch('[a-z][a-z0-9-]{4,61}[a-z0-9]',name) or name not in allowed:
   raise ValueError('Provider free project is outside the frozen policy')
 cap=guard.get('monthly_allocation_limit_bytes',ALLOCATION)
 if type(cap) is not int or not 0<cap<=ALLOCATION:raise ValueError('Invalid monthly sandbox allocation')
 return names,cap

def observe(client,project,verify_unbilled,instant=None):
 instant=instant or datetime.now(timezone.utc)
 local=instant.astimezone(ZoneInfo('America/Los_Angeles'))
 month=local.strftime('%Y-%m')
 start=local.replace(day=1,hour=0,minute=0,second=0,microsecond=0)
 start_ms=int(start.timestamp()*1000)
 billing=verify_unbilled(client,project)
 if (billing.get('project_id')!=project or billing.get('response',{}).get('billingEnabled') is not False
     or billing.get('response',{}).get('billingAccountName')):
  raise ValueError('Provider free billing verification is missing or changed')
 visibility=billing.get('complete_job_visibility',{})
 if (visibility.get('project_id')!=project or not {'bigquery.jobs.listAll','bigquery.jobs.list'}.issubset(visibility.get('response',{}).get('permissions',[]))):
  raise ValueError('Provider monthly inventory lacks verified cross-user job visibility')
 jobs={};token=None
 for page in range(MAX_PAGES):
  params={'allUsers':'true','projection':'full','maxResults':1000,'minCreationTime':start_ms}
  if token:params['pageToken']=token
  result=client.request('GET','/projects/'+project+'/jobs',params=params,timeout=30)
  for value in result.get('jobs',[]):
   config=value.get('configuration')
   if not isinstance(config,dict):raise ValueError('Provider job configuration is redacted or missing')
   if config.get('dryRun'):continue
   query=config.get('query')
   if query is None and any(isinstance(config.get(kind),dict) for kind in ['load','copy','extract']):continue
   if not isinstance(query,dict):raise ValueError('Provider job configuration is unknown or incomplete')
   ref=value.get('jobReference',{});identifier=ref.get('jobId')
   if ref.get('projectId')!=project or not isinstance(identifier,str) or identifier in jobs:
    raise ValueError('Provider job identity is missing, duplicated or cross-project')
   stats=value.get('statistics',{});created=int(stats.get('creationTime',0))
   if not start_ms<=created<=int(instant.timestamp()*1000)+300000:raise ValueError('Provider job lies outside the requested month')
   status=value.get('status',{});done=status.get('state')=='DONE'
   raw_billed=stats.get('query',{}).get('totalBytesBilled')
   raw_cap=query.get('maximumBytesBilled')
   if done and raw_billed is not None:
    amount=int(raw_billed);kind='actual_billed'
   elif done and stats.get('query',{}).get('cacheHit') is True:
    amount=0;kind='confirmed_cached'
   elif raw_cap is not None:
    amount=int(raw_cap);kind='unknown_or_inflight_cap'
   else:raise ValueError('Provider query has no bounded charge evidence')
   if amount<0:raise ValueError('Negative provider charge evidence')
   jobs[identifier]={'state':status.get('state'),'accounted_bytes':amount,'accounting':kind,'creation_time_ms':created}
  next_token=result.get('nextPageToken')
  if not next_token:break
  if next_token==token:raise ValueError('Repeated provider quota page token')
  token=next_token
 else:raise ValueError('Provider quota inventory was truncated')
 return {'profile':VERSION,'project_id':project,'billing_month':month,'observed_at':instant.isoformat(),
  'billing_disabled_verification':billing,'pagination_complete':True,'jobs':jobs,
  'provider_accounted_bytes':sum(j['accounted_bytes'] for j in jobs.values())}

def allowance(observation,routes,allocation,additional):
 if observation.get('profile')!=VERSION or observation.get('pagination_complete') is not True:
  raise ValueError('Unverified provider quota observation')
 if type(additional) is not int or additional<0:raise ValueError('Invalid additional sandbox reservation')
 held={}
 for route in routes.values():
  if (route.get('route_kind')!='unbilled_sandbox' or route.get('execution_project')!=observation['project_id']
      or route.get('billing_month')!=observation['billing_month']):continue
  identifier=route.get('job_id');cap=route.get('free_reserved_bytes')
  if not isinstance(identifier,str) or type(cap) is not int or cap<0:raise ValueError('Invalid retained sandbox reservation')
  if identifier not in observation['jobs']:held[identifier]=cap
 used=observation['provider_accounted_bytes']+sum(held.values())
 return {'used_bytes':used,'unseen_retained_reservations':held,'additional_bytes':additional,
  'allocation_limit_bytes':allocation,'fits':used+additional<=allocation}
