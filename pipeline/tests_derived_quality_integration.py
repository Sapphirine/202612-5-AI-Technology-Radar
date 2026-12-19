"""Run actual retained-page verification through the production spot-check API."""
import gzip,hashlib,json,unittest
from pathlib import Path
from tests_rich_daily_totals import CaptureTests
from rich_daily_totals import derived_body
import pandas as pd
from source_quality import raw_spot_checks
class Tests(CaptureTests):
 def setup_quality(self):
  self.body=derived_body(self.data,self.folder,self.registry)
  self.objects=[]
  for identifier,source,tid,body in [('derived','pypi','__all__',self.body)]+[(tid+'-release','pypi_releases',tid,{'info':{'name':tid},'releases':{}}) for tid in self.registry]:
   raw=json.dumps(body,sort_keys=True).encode();relative=identifier+'.gz';(self.data/relative).write_bytes(gzip.compress(raw))
   self.objects.append({'job_id':identifier,'source':source,'tool_id':tid,'raw_path':relative,'sha256':hashlib.sha256(raw).hexdigest(),'observed_at':'2026-11-16T03:00:00Z'})
  self.eligible={o['job_id']:{'tools':list(self.registry)} for o in self.objects}
  self.daily=pd.DataFrame([{'tool_id':tid,'date':'2026-11-01','dl_observation_status':'retrieved','dl_downloads':3,'observed_gh_event_count':float('nan')} for tid in self.registry])
  self.weekly=pd.DataFrame([{'tool_id':tid,'week_start':pd.Timestamp('2026-10-26'),'release_count':0} for tid in self.registry])
  self.winners={('pypi',tid,pd.Timestamp('2026-11-01').date()):'derived' for tid in self.registry}
 def check(self):return raw_spot_checks(self.data,self.objects,self.registry,self.eligible,self.winners,{},self.daily,self.weekly)
 def test_actual_verifier_connects_original_rich_pages_to_primary_spot_checks(self):
  self.setup_quality();result=self.check();self.assertEqual(result['status'],'passed',result);self.assertEqual(result['checked']['pypi_tool_days'],2)
 def test_real_verifier_rejects_corrupted_source_in_quality_path(self):
  self.setup_quality();(self.folder/'raw/page.json.gz').write_bytes(b'corrupt')
  with self.assertRaisesRegex(ValueError,'page changed'):self.check()
 def test_real_aggregate_still_compared_to_normalized_values(self):
  self.setup_quality();self.daily.loc[0,'dl_downloads']=4;self.assertEqual(self.check()['status'],'failed')
if __name__=='__main__':unittest.main()
