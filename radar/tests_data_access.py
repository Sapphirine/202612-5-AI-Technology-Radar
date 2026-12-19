"""Small real-Parquet fixtures for immutable application bundle contracts."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from radar import data_access as reader

HAVE_PARQUET = importlib.util.find_spec('pyarrow') is not None and importlib.util.find_spec('pandas') is not None


def bind(root, name):
    data = (root/name).read_bytes()
    return {'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}


def rewrite_manifest(root, **updates):
    p=root/reader.MANIFEST_NAME
    manifest=json.loads(p.read_text());manifest.update(updates)
    p.write_text(json.dumps(manifest,sort_keys=True)+'\n')
    return manifest


def rebind(root, name):
    manifest=json.loads((root/reader.MANIFEST_NAME).read_text());manifest['files'][name]=bind(root,name)
    rewrite_manifest(root,files=manifest['files'])


def make_bundle(root, model_status='baseline_fallback', *, composition=True, forecasts=True, run_id='fixture-one'):
    """Public helper also used by dashboard AppTest; two tools/two complete weeks."""
    import pandas as pd
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    tools=['alpha','beta'];weeks=['2026-10-19','2026-10-26']
    panel=pd.DataFrame([{'tool_id':tool,'week_start':week,'downloads':10,
                         'github_count':None,'github_count_complete':False}
                        for tool in tools for week in weeks])
    panel['github_count']=panel.github_count.astype('Float64')
    panel.to_parquet(root/'full_scope_weekly.parquet',index=False)
    panel.to_parquet(root/'weekly_features.parquet',index=False)
    selected='histgb_composition' if model_status=='candidate_ready' else 'histgb_dl_release'
    if composition:
        rows=[{'tool_id':tool,'week_start':week,'dimension':'country','dimension_value':value,
               'dimension_unknown':value is None,'downloads':count}
              for tool in tools for week in weeks for value,count in [('US',7),(None,3)]]
        pd.DataFrame(rows).to_parquet(root/'weekly_dimension_composition.parquet',index=False)
    historic=pd.DataFrame([{'tool_id':tool,'week_start':weeks[0],'model':selected,
                            'prediction_log_growth':0.1,'target_log_growth':0.2} for tool in tools])
    historic.to_parquet(root/'predictions.parquet',index=False)
    if forecasts and model_status!='unavailable':
        future=pd.DataFrame([{'tool_id':tool,'week_start':weeks[-1],'model':selected,
                              'prediction_log_growth':0.1,'target_log_growth':None,
                              'generated_at':'2026-11-04T12:00:00Z',
                              'target_window_start':'2026-11-09','target_window_end_exclusive':'2027-01-04'} for tool in tools])
        future.to_parquet(root/'latest_forecasts.parquet',index=False)
    json_files={
        'source_coverage.json':{'all_seed_sources_retrieval_complete':False,'historical_point_in_time_complete':False},
        'study_status.json':{'model_status':model_status,'selected_model':selected},
        'integrated_quality.json':{'status':'passed','profile':'exploratory_composition_v1','selected_model':selected},
        'data_quality.json':{'profile':'validated_primary','validation_status':'passed'},
        'metrics.json':{'profile':'exploratory_composition_v1','best_model':selected},
        'model_config.json':{'selected_model':selected,'feature_columns':['downloads']},
        'tools.study.json':{'tools':[{'tool_id':tool} for tool in tools]},
    }
    for name,value in json_files.items():(root/name).write_text(json.dumps(value)+'\n')
    manifest={'schema_version':1,'run_id':run_id,'profile':'exploratory_composition_v1',
              'created_at':'2026-11-04T12:01:00Z','sources':{'diagnostic':{'path':'/outside/metadata-only/not-opened'}},
              'cohort':{'tool_ids':tools,'expected_weeks_per_tool':2,'expected_rows':4},
              'selected_model':selected,'files':{p.name:bind(root,p.name) for p in root.iterdir() if p.is_file()}}
    (root/reader.MANIFEST_NAME).write_text(json.dumps(manifest,sort_keys=True)+'\n')
    return root


@unittest.skipUnless(HAVE_PARQUET,'Real-Parquet tests require pandas and pyarrow')
class BundleContracts(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.base=Path(self.temp.name).resolve()
        self.root=make_bundle(self.base/'one')

    def tearDown(self):self.temp.cleanup()

    def table(self,name,change):
        import pandas as pd
        frame=pd.read_parquet(self.root/name);change(frame)
        frame.to_parquet(self.root/name,index=False);rebind(self.root,name)

    def test_full_validation_lazy_composition_and_null_masks(self):
        bundle=reader.load_bundle(self.root)
        self.assertTrue(bundle['status']['validated']);self.assertTrue(bundle['status']['model_available'])
        self.assertEqual(bundle['status']['available_models'],['histgb_dl_release'])
        self.assertTrue(bundle['frames']['weekly_dimension_composition.parquet'].empty)
        self.assertEqual(bundle['lazy_tables']['weekly_dimension_composition.parquet']['row_count'],8)
        frame=reader.get_tool_history(bundle,'alpha',['github_count','github_count_complete'])
        self.assertTrue(frame.github_count.isna().all());self.assertFalse(frame.github_count_complete.any())
        frame.loc[0,'github_count']=99
        self.assertTrue(reader.get_tool_history(bundle,'alpha').github_count.isna().all())
        self.assertEqual(reader.validate_snapshot(self.root)['table_shapes']['full_scope_weekly.parquet'],[4,5])

    def test_candidate_quality_does_not_rewrite_primary_quality(self):
        bundle=reader.load_bundle(make_bundle(self.base/'candidate','candidate_ready'))
        self.assertEqual(bundle['status']['selected_model'],'histgb_composition')
        self.assertTrue(bundle['status']['model_verified'])
        self.assertEqual(bundle['files']['data_quality.json']['profile'],'validated_primary')

    def test_absent_composition_and_future_are_explicit_not_backtest_fallback(self):
        bundle=reader.load_bundle(make_bundle(self.base/'none','unavailable',composition=False))
        self.assertFalse(bundle['status']['model_available']);self.assertFalse(bundle['status']['composition_available'])
        self.assertTrue(reader.get_forecasts(bundle).empty)
        self.assertFalse(reader.get_forecasts(bundle,include_backtest=True).empty)
        self.assertTrue(reader.get_request_composition(bundle,'alpha').empty)
        self.assertTrue(bundle['errors'])

    def test_partial_supplementary_sources_do_not_block_valid_bundle(self):
        health=reader.get_source_health(reader.load_bundle(self.root))
        self.assertFalse(health['source_coverage']['all_seed_sources_retrieval_complete'])
        health['source_coverage']['all_seed_sources_retrieval_complete']=True
        self.assertFalse(reader.get_source_health(reader.load_bundle(self.root))['source_coverage']['all_seed_sources_retrieval_complete'])

    def test_composition_filters_inclusive_start_exclusive_end_and_preserves_unknown(self):
        bundle=reader.load_bundle(self.root)
        result=reader.get_request_composition(bundle,'alpha','country',start_week='2026-10-19',end_week='2026-10-26')
        self.assertEqual(len(result),2);self.assertEqual(result.downloads.sum(),10)
        self.assertEqual(result.loc[result.dimension_unknown,'downloads'].sum(),3)
        self.assertEqual(set(result.week_start),{'2026-10-19'})
        with self.assertRaises(reader.SnapshotValidationError):
            reader.get_request_composition(bundle,'alpha','country',max_rows=1)

    def test_lazy_composition_rechecks_bound_hash_after_bundle_load(self):
        bundle=reader.load_bundle(self.root)
        p=self.root/'weekly_dimension_composition.parquet';data=p.read_bytes();p.write_bytes(data[:-1]+bytes([data[-1]^1]))
        with self.assertRaises(reader.SnapshotValidationError):reader.get_request_composition(bundle,'alpha')

    def test_hash_mismatch_rejected_before_materialization(self):
        p=self.root/'full_scope_weekly.parquet';data=p.read_bytes();p.write_bytes(data[:-1]+bytes([data[-1]^1]))
        with self.assertRaisesRegex(reader.SnapshotValidationError,'hash mismatch'):reader.load_bundle(self.root)

    def test_bad_declared_size_and_boolean_size(self):
        for value in [1,True]:
            manifest=json.loads((self.root/reader.MANIFEST_NAME).read_text());manifest['files']['metrics.json']['bytes']=value
            rewrite_manifest(self.root,files=manifest['files'])
            with self.assertRaises(reader.SnapshotValidationError):reader.load_bundle(self.root)

    def test_traversal_absolute_and_noncanonical_paths(self):
        manifest=json.loads((self.root/reader.MANIFEST_NAME).read_text())
        for name in ['../metrics.json','/tmp/metrics.json','a//metrics.json','./metrics.json','a\\metrics.json']:
            files=dict(manifest['files']);files[name]=files['metrics.json'];rewrite_manifest(self.root,files=files)
            with self.assertRaises(reader.SnapshotValidationError):reader.load_bundle(self.root)

    def test_file_and_manifest_symlink_escape(self):
        outside=self.base/'outside.json';outside.write_bytes((self.root/'metrics.json').read_bytes())
        (self.root/'metrics.json').unlink();(self.root/'metrics.json').symlink_to(outside)
        with self.assertRaisesRegex(reader.SnapshotValidationError,'escapes'):reader.load_bundle(self.root)
        other=make_bundle(self.base/'other');manifest=other/reader.MANIFEST_NAME
        escaped=self.base/'outside-manifest.json';escaped.write_bytes(manifest.read_bytes());manifest.unlink();manifest.symlink_to(escaped)
        with self.assertRaisesRegex(reader.SnapshotValidationError,'escapes'):reader.load_bundle(other)

    def test_unknown_source_file_rejected(self):
        p=self.root/'credential.key';p.write_text('fixture-public-text')
        manifest=json.loads((self.root/reader.MANIFEST_NAME).read_text());manifest['files'][p.name]=bind(self.root,p.name)
        rewrite_manifest(self.root,files=manifest['files'])
        with self.assertRaisesRegex(reader.SnapshotValidationError,'Unsupported application'):reader.load_bundle(self.root)

    def test_duplicate_json_keys_rejected(self):
        p=self.root/reader.MANIFEST_NAME;p.write_text('{"schema_version":1,"schema_version":1}')
        with self.assertRaisesRegex(reader.SnapshotValidationError,'Duplicate JSON'):reader.load_bundle(self.root)

    def test_schema_version_and_naive_created_at_rejected(self):
        for version in [True,2,'1',1.0]:
            rewrite_manifest(self.root,schema_version=version)
            with self.assertRaises(reader.SnapshotValidationError):reader.load_bundle(self.root)
        rewrite_manifest(self.root,schema_version=1,created_at='2026-11-04T12:00:00')
        with self.assertRaisesRegex(reader.SnapshotValidationError,'timezone-aware'):reader.load_bundle(self.root)

    def test_duplicate_panel_and_unknown_tool_rejected(self):
        for field,value in [('tool_id','other'),('week_start','2026-10-20')]:
            root=make_bundle(self.base/field);import pandas as pd
            frame=pd.read_parquet(root/'full_scope_weekly.parquet');frame.loc[0,field]=value
            frame.to_parquet(root/'full_scope_weekly.parquet',index=False);rebind(root,'full_scope_weekly.parquet')
            with self.assertRaises(reader.SnapshotValidationError):reader.load_bundle(root)
        self.table('full_scope_weekly.parquet',lambda f:f.__setitem__('week_start','2026-10-19'))
        with self.assertRaisesRegex(reader.SnapshotValidationError,'Duplicate tool/week'):reader.load_bundle(self.root)

    def test_declared_cohort_grid_and_primary_grid_must_match(self):
        rewrite_manifest(self.root,cohort={'tool_ids':['alpha','beta'],'expected_weeks_per_tool':3})
        with self.assertRaisesRegex(reader.SnapshotValidationError,'cohort/grid'):reader.load_bundle(self.root)
        self.root=make_bundle(self.base/'fresh')
        self.table('weekly_features.parquet',lambda f:f.__setitem__('week_start',f.week_start.replace({'2026-10-19':'2026-10-12'})))
        with self.assertRaisesRegex(reader.SnapshotValidationError,'Primary feature grid'):reader.load_bundle(self.root)

    def test_forecast_outcomes_model_mismatch_and_target_windows_rejected(self):
        for field,value in [('target_log_growth',0.2),('model','other'),('target_window_end_exclusive','2026-12-28'),('generated_at','2026-11-04T12:00:00')]:
            root=make_bundle(self.base/field);import pandas as pd
            frame=pd.read_parquet(root/'latest_forecasts.parquet');frame[field]=value
            frame.to_parquet(root/'latest_forecasts.parquet',index=False);rebind(root,'latest_forecasts.parquet')
            with self.assertRaises(reader.SnapshotValidationError):reader.load_bundle(root)

    def test_failed_integrated_quality_cannot_enable_future(self):
        p=self.root/'integrated_quality.json';q=json.loads(p.read_text());q['status']='failed';p.write_text(json.dumps(q));rebind(self.root,p.name)
        with self.assertRaisesRegex(reader.SnapshotValidationError,'integrated quality'):reader.load_bundle(self.root)

    def test_file_row_and_column_guards(self):
        with patch.object(reader,'MAX_FILE_BYTES',2):
            with self.assertRaises(reader.SnapshotValidationError):reader.load_bundle(self.root)
        with patch.object(reader,'MAX_PANEL_ROWS',2):
            with self.assertRaisesRegex(reader.SnapshotValidationError,'row/column'):reader.load_bundle(self.root)
        with patch.object(reader,'MAX_COLUMNS',2):
            with self.assertRaisesRegex(reader.SnapshotValidationError,'row/column'):reader.load_bundle(self.root)

    def test_publisher_metadata_and_model_feature_files_are_supported(self):
        import pandas as pd
        names=['source_quality.json','download_dimension_quality.json','model_status.json','model_manifest.json',
               'selection.json','feature_groups.json','protocol.json','model_provenance.json']
        manifest=json.loads((self.root/reader.MANIFEST_NAME).read_text())
        for name in names:
            (self.root/name).write_text('{}');manifest['files'][name]=bind(self.root,name)
        (self.root/'folds.json').write_text('[{"fold":1}]');manifest['files']['folds.json']=bind(self.root,'folds.json')
        (self.root/'metrics.csv').write_text('model,mae\nhistgb_dl_release,0.1\n');manifest['files']['metrics.csv']=bind(self.root,'metrics.csv')
        pd.read_parquet(self.root/'weekly_features.parquet').to_parquet(self.root/'model_features.parquet',index=False)
        manifest['files']['model_features.parquet']=bind(self.root,'model_features.parquet');rewrite_manifest(self.root,files=manifest['files'])
        bundle=reader.load_bundle(self.root)
        self.assertEqual(bundle['files']['folds.json'],[{'fold':1}]);self.assertEqual(len(bundle['frames']['model_features.parquet']),4)

    def test_valid_prediction_population_can_exceed_panel_row_guard(self):
        import pandas as pd
        root=make_bundle(self.base/'long-history',forecasts=False)
        weeks=pd.date_range('2012-01-02',periods=750,freq='7D').strftime('%Y-%m-%d').tolist()
        panel=pd.DataFrame([{'tool_id':tool,'week_start':week,'downloads':10} for tool in ['alpha','beta'] for week in weeks])
        for name in ['full_scope_weekly.parquet','weekly_features.parquet']:
            panel.to_parquet(root/name,index=False);rebind(root,name)
        predictions=pd.DataFrame([{'tool_id':tool,'week_start':week,'model':'model-'+str(i),'prediction_log_growth':0.1}
                                  for tool in ['alpha','beta'] for week in weeks for i in range(8)])
        predictions.to_parquet(root/'predictions.parquet',index=False);rebind(root,'predictions.parquet')
        rewrite_manifest(root,cohort={'tool_ids':['alpha','beta'],'expected_weeks_per_tool':750})
        bundle=reader.load_bundle(root)
        self.assertEqual(len(bundle['frames']['predictions.parquet']),12000)

    def test_latest_flip_does_not_mix_two_valid_snapshots(self):
        second=make_bundle(self.base/'two',run_id='fixture-two');latest=self.base/'latest';latest.symlink_to(self.root,target_is_directory=True)
        original=reader._read_bound_bytes;changed=[]
        def flip(root,name,receipt):
            result=original(root,name,receipt)
            if not changed:
                changed.append(True);latest.unlink();latest.symlink_to(second,target_is_directory=True)
            return result
        with patch.object(reader,'_read_bound_bytes',side_effect=flip):bundle=reader.load_bundle(latest)
        self.assertEqual(bundle['run_id'],'fixture-one');self.assertEqual(bundle['root'],self.root)
        self.assertEqual(reader.load_bundle(latest)['run_id'],'fixture-two')

    def test_bound_file_mutation_during_load_rejected(self):
        original=reader._read_bound_bytes;changed=[]
        def mutate(root,name,receipt):
            result=original(root,name,receipt)
            if not changed:
                changed.append(True);p=root/name;p.write_bytes(p.read_bytes()+b' ')
            return result
        with patch.object(reader,'_read_bound_bytes',side_effect=mutate):
            with self.assertRaisesRegex(reader.SnapshotValidationError,'changed while loading'):reader.load_bundle(self.root)


if __name__=='__main__':unittest.main()
