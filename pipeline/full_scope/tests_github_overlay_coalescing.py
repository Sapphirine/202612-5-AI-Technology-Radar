from datetime import datetime,timedelta,timezone
from pathlib import Path
import json,tempfile,unittest
from unittest.mock import patch
import materialize_full_scope as m
UTC=timezone.utc
class Coalescing(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.p=Path(self.tmp.name)/'project';self.base=self.p/'data/full_scope'
  (self.p/'config').mkdir(parents=True);(self.p/'config/tools.study.json').write_text('{"tools":[]}')
  self.baseline=self.base/'github_activity';self.baseline.mkdir(parents=True);(self.baseline/'manifest.json').write_text('{"baseline":1}')
  self.now=datetime(2026,11,15,23,59,tzinfo=UTC)
  self.recipe={'build':True,'signature':'pending-full-input-signature','repair_context':'baseline-code-cohort','baseline':str(self.baseline),'incremental_root':'raw-retained','end_exclusive':'2026-11-15T00:00:00Z'}
 def previous(self,age=timedelta(hours=1)):
  root=self.base/'github_activity_update_runs/sealed';root.mkdir(parents=True)
  q={'source':'github_direct_issues_pulls','registry_sha256':m.sha(self.p/'config/tools.study.json'),'baseline_manifest_sha256':m.sha(self.baseline/'manifest.json'),'built_at':(self.now-age).isoformat(),'observed_at':(self.now-age-timedelta(minutes=5)).isoformat()}
  (root/'source_quality.json').write_text(json.dumps(q));(root/'github_activity_weekly.csv').write_text('retained weekly CSV\n');(root/'normalized_records.jsonl.gz').write_bytes(b'retained source view')
  body={k:q[k] for k in ['source','registry_sha256']};body['files']={p.name:m.sha(p) for p in root.iterdir()}
  (root/'manifest.json').write_text(json.dumps(body));(self.base/'github_activity_updated').symlink_to(root)
  return root,q
 def run_policy(self,state=None,now=None,recipe=None):
  with patch.object(m,'github_overlay_recipe',return_value=dict(recipe or self.recipe)):
   return m.scheduled_github_overlay_recipe(self.p,state or {},now or self.now)
 def test_missing_prior_bootstrap_immediate(self):self.assertTrue(self.run_policy()['build'])
 def test_valid_prior_defers_and_exposes_pending_and_true_source_clock(self):
  root,q=self.previous();before={p.name:p.read_bytes() for p in root.iterdir()};x=self.run_policy()
  self.assertFalse(x['build']);self.assertEqual(x['status'],'deferred_24h');self.assertEqual(x['pending_signature'],self.recipe['signature'])
  self.assertEqual(m.instant(x['previous_overlay']['source_as_of']),m.instant(q['observed_at']))
  self.assertEqual(before,{p.name:p.read_bytes() for p in root.iterdir()})
 def test_midnight_does_not_create_second_daily_copy(self):
  self.previous();self.assertEqual(self.run_policy(now=self.now+timedelta(minutes=2))['status'],'deferred_24h')
 def test_exact_24h_boundary_builds(self):
  self.previous(age=timedelta(hours=24));self.assertTrue(self.run_policy()['build'])
 def test_unchanged_inputs_never_rebuild_even_after24h(self):
  self.previous(age=timedelta(days=2));recipe={**self.recipe,'build':False};x=self.run_policy(recipe=recipe)
  self.assertEqual(x['status'],'unchanged');self.assertIsNone(x['pending_signature'])
 def test_tampered_body_invalidates_prior_and_repairs_immediately(self):
  root,q=self.previous();(root/'github_activity_weekly.csv').write_text('tampered');self.assertTrue(self.run_policy()['build'])
 def test_missing_required_file_repairs_immediately(self):
  root,q=self.previous();(root/'normalized_records.jsonl.gz').unlink();self.assertTrue(self.run_policy()['build'])
 def test_unbound_quality_cannot_defer(self):
  root,q=self.previous();q['built_at']=self.now.isoformat();(root/'source_quality.json').write_text(json.dumps(q));self.assertTrue(self.run_policy()['build'])
 def test_new_baseline_repairs_immediately_and_new_context_bypasses_old_failure(self):
  self.previous();(self.baseline/'manifest.json').write_text('{"baseline":2}')
  state={'github_overlay_next_retry_at':(self.now+timedelta(hours=6)).isoformat(),'github_overlay_retry_context':'old-baseline'}
  self.assertTrue(self.run_policy(state)['build'])
 def test_unknown_or_future_generation_clock_does_not_hide_new_data(self):
  self.previous(age=-timedelta(hours=1));self.assertTrue(self.run_policy()['build'])
 def test_failed_attempt_backoff_retains_full_pending_signature(self):
  state={};m.overlay_failure(state,self.recipe,self.now,RuntimeError('builder failed'))
  x=self.run_policy(state);self.assertEqual(x['status'],'backoff');self.assertFalse(x['build']);self.assertEqual(x['pending_signature'],self.recipe['signature'])
  self.assertTrue(self.run_policy(state,now=self.now+timedelta(minutes=15))['build'])
 def test_backoff_exponential_cap(self):
  state={}
  for _ in range(10):m.overlay_failure(state,self.recipe,self.now,RuntimeError('fail'))
  self.assertEqual(m.instant(state['github_overlay_next_retry_at'])-self.now,timedelta(hours=6))
 def test_new_completed_inputs_do_not_erase_previous_pending_signature_semantics(self):
  self.previous();first=self.run_policy();new={**self.recipe,'signature':'new-completed-input'};second=self.run_policy(recipe=new)
  self.assertNotEqual(first['pending_signature'],second['pending_signature']);self.assertEqual(first['next_eligible_at'],second['next_eligible_at'])
 def test_symlinked_data_file_rejected_even_if_hash_matches(self):
  root,q=self.previous();p=root/'github_activity_weekly.csv';body=p.read_bytes();p.unlink();external=self.p/'outside.csv';external.write_bytes(body);p.symlink_to(external)
  self.assertTrue(self.run_policy()['build'])
 def test_outside_run_root_rejected(self):
  root,q=self.previous();link=self.base/'github_activity_updated';link.unlink();link.symlink_to(self.baseline);self.assertTrue(self.run_policy()['build'])
 def test_no_input_stays_awaiting_without_writing(self):
  recipe={'build':False,'reason':'awaiting_baseline_or_update_state'};x=self.run_policy(recipe=recipe)
  self.assertEqual(x['status'],'awaiting_inputs');self.assertIsNone(x['pending_signature'])
 def test_raw_receipt_bytes_untouched_by_schedule_and_failure(self):
  self.previous();raw=self.p/'data/raw/github_direct_incremental';raw.mkdir(parents=True)
  files={'activity_update_state.json':b'completed+partial raw states','raw.json.gz':b'immutable raw receipts'}
  for name,body in files.items():(raw/name).write_bytes(body)
  self.run_policy();state={};m.overlay_failure(state,self.recipe,self.now,ValueError('failed'))
  self.assertEqual(files,{p.name:p.read_bytes() for p in raw.iterdir()})
 def test_execute_failed_overlay_persists_backoff_and_preserves_last_good(self):
  root,q=self.previous();before=(root/'manifest.json').read_bytes();recipe={**self.recipe,'status':'ready'}
  plan={'adopt_existing_rich_signature':False,'build_rich_features':False}
  with patch.object(m,'plan',return_value=plan),patch.object(m,'scheduled_github_overlay_recipe',return_value=recipe),patch.object(m,'bounded',return_value=124):
   with self.assertRaisesRegex(RuntimeError,'previous publication retained'):m.execute(self.p)
  state=m.read(self.base/'materialize_state.json')
  self.assertEqual(state['github_overlay_materialization']['status'],'failed');self.assertIn('github_overlay_next_retry_at',state)
  self.assertEqual((self.base/'github_activity_updated').resolve(),root.resolve());self.assertEqual((root/'manifest.json').read_bytes(),before)
 def test_execute_deferred_persists_pending_but_not_source_freshness(self):
  root,q=self.previous();recipe=self.run_policy();plan={'adopt_existing_rich_signature':False,'build_rich_features':False}
  (self.base/'materialize_state.json').write_text(json.dumps({'spine_signature':'same'}))
  with patch.object(m,'plan',return_value=plan),patch.object(m,'scheduled_github_overlay_recipe',return_value=recipe),patch.object(m,'sources',return_value={}),patch.object(m,'checkpoint_signature',return_value='same'),patch.object(m,'bounded') as builder:
   result=m.execute(self.p);builder.assert_not_called()
  state=m.read(self.base/'materialize_state.json');x=state['github_overlay_materialization']
  self.assertEqual(x['status'],'deferred_24h');self.assertEqual(x['pending_signature'],self.recipe['signature'])
  self.assertNotIn('github_overlay_built_at',state);self.assertEqual(m.read(root/'source_quality.json'),q)
  self.assertEqual(result['github_overlay_materialization']['status'],'deferred_24h')
if __name__=='__main__':unittest.main(verbosity=2)
