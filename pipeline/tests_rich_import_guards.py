from datetime import datetime,timezone
import json,unittest
from import_rich_daily_totals import newer_overlapping_capture
class Cursor:
 def __init__(self,rows):self.rows=rows
 def fetchall(self):return self.rows
class Con:
 def __init__(self,metadata,observed):self.metadata=metadata;self.observed=observed
 def execute(self,*_):return Cursor([('existing','2026-11-01','2026-11-03',self.observed,self.observed,self.metadata)])
class Tests(unittest.TestCase):
 def check(self,metadata,observed='2026-11-16T03:00:00+00:00',source='2026-11-16T02:00:00+00:00'):
  return newer_overlapping_capture(Con(metadata,observed),'plan','2026-11-01','2026-11-03',source)
 def test_newer_derived_source_not_replaced_by_late_import(self):
  self.assertTrue(self.check({'request':{'origin':'derived_from_validated_joint_dimension_query','source':{'source_observed_at':'2026-11-16T03:00:00Z'}}}))
 def test_older_derived_source_can_be_revised(self):
  self.assertIsNone(self.check({'request':{'origin':'derived_from_validated_joint_dimension_query','source':{'source_observed_at':'2026-11-16T01:00:00Z'}}}))
 def test_newer_legacy_ingestion_is_conservatively_protected(self):
  self.assertTrue(self.check({'request':{}}))
 def test_older_legacy_observation_can_be_revised(self):
  self.assertIsNone(self.check({'request':{}},observed='2026-11-15T03:00:00Z'))
if __name__=='__main__':unittest.main()
