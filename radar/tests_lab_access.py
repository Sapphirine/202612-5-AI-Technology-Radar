"""Meaningful contract checks for isolated research publication and unsafe data."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from radar import lab_access as lab


class ResearchBundleTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.source=self.root/'source';self.source.mkdir()
        self.output=self.root/'output'
        self.registry=self.root/'registry.json'
        self.registry.write_text(json.dumps({'tools':[{'tool_id':'a'},{'tool_id':'b'}]}))
        self.payloads={name:{} for name in lab.REQUIRED}
        self.payloads['evidence_catalog.json']={'tools':[{'tool_id':t,'evidence':[]} for t in ['a','b']]}
        gap={'gap':None,'attention_z':None,'demand_z':None,'week_start':'2026-10-19',
             'complete_for_descriptive_calculation':False,'unknown_reasons':['unavailable']}
        self.payloads['latest_evidence.json']={'tools':[{'tool_id':t,'demand_state':'Unknown',
            'observed_demand':{'state':'Unknown','complete':False,'unknown_reasons':['unavailable']},
            'attention_demand_gap':dict(gap),'aag_value':None,'aag_week_start':'2026-10-19'} for t in ['a','b']]}
        self.payloads['attention_gap_weekly.json']={'rows':[{'tool_id':t,**gap} for t in ['a','b']]}
        self.write_source()
        self.space=patch('radar.lab_access.shutil.disk_usage',return_value=SimpleNamespace(free=20*1024**3))
        self.space.start();self.addCleanup(self.space.stop)

    def write_source(self):
        for name,value in self.payloads.items():
            (self.source/name).write_text(json.dumps(value,allow_nan=False)+'\n')

    def publish(self):
        return lab.publish_research_bundle(self.source,self.output,self.registry)

    def test_published_reads_and_keeps_previous(self):
        self.publish();first=(self.output/'latest').resolve()
        self.publish();second=(self.output/'latest').resolve()
        self.assertNotEqual(first,second)
        self.assertEqual((self.output/'previous').resolve(),first)
        self.assertEqual(lab.load_research_bundle(self.output/'latest',['a','b'])['manifest']['tool_ids'],['a','b'])

    def test_rejected_new_catalog_does_not_move_latest(self):
        self.publish();prior=(self.output/'latest').resolve()
        self.payloads['evidence_catalog.json']['tools'][1]['tool_id']='a';self.write_source()
        with self.assertRaises(lab.ResearchBundleError):self.publish()
        self.assertEqual((self.output/'latest').resolve(),prior)

    def test_tampered_payload_is_rejected(self):
        self.publish();path=self.output/'latest/benchmark.json'
        path.write_text('{"different":true}')
        with self.assertRaises(lab.ResearchBundleError):lab.load_research_bundle(self.output/'latest')

    def test_primary_cohort_mismatch_is_rejected(self):
        self.publish()
        with self.assertRaises(lab.ResearchBundleError):lab.load_research_bundle(self.output/'latest',['a','c'])

    def test_no_uncalibrated_probability_or_human_gold(self):
        for field,value in [('probability',.99),('human_validated',True)]:
            with self.subTest(field=field):
                self.payloads['evidence_catalog.json']['tools'][0]['evidence']=[{field:value}];self.write_source()
                with self.assertRaises(lab.ResearchBundleError):self.publish()

    def test_reserved_review_example_is_rejected(self):
        catalog=self.payloads['evidence_catalog.json']
        catalog['reserved_blind_paper_ids']=['1234.56789']
        catalog['tools'][0]['evidence']=[{'paper_id':'1234.56789'}];self.write_source()
        with self.assertRaises(lab.ResearchBundleError):self.publish()

    def test_native_observed_outcome_is_rejected(self):
        self.payloads['native_forecast.json']={'profile':'captured_requests_preview_v1',
            'generated_at':'2026-11-15T18:00:00+00:00',
            'forecasts':[{'tool_id':'a','target_log_growth':.2},{'tool_id':'b'}]}
        self.write_source()
        with self.assertRaises(lab.ResearchBundleError):self.publish()

    def test_outside_symlink_cannot_enter_bundle(self):
        outside=self.root/'outside.json';outside.write_text('{}')
        (self.source/'benchmark.json').unlink()
        (self.source/'benchmark.json').symlink_to(outside)
        with self.assertRaises(lab.ResearchBundleError):self.publish()

    def test_manifest_cannot_add_path_or_boolean_version(self):
        self.publish();root=(self.output/'latest').resolve();path=root/lab.MANIFEST
        original=json.loads(path.read_text())
        for change in ['path','version']:
            value=json.loads(json.dumps(original))
            if change=='version':value['schema_version']=True
            else:value['files']['../outside.json']={'bytes':2,'sha256':hashlib.sha256(b'{}').hexdigest()}
            path.write_text(json.dumps(value))
            with self.assertRaises(lab.ResearchBundleError):lab.load_research_bundle(root)

    def test_nonfinite_json_rejected(self):
        (self.source/'benchmark.json').write_text('{"metric":NaN}')
        with self.assertRaises(lab.ResearchBundleError):self.publish()

    def test_nested_probability_or_fabricated_gap_rejected(self):
        self.payloads['evidence_catalog.json']['tools'][0]['evidence']=[{'confidence':{'probability':.99}}]
        self.write_source()
        with self.assertRaises(lab.ResearchBundleError):self.publish()
        self.payloads['evidence_catalog.json']['tools'][0]['evidence']=[]
        self.payloads['latest_evidence.json']['tools'][0]['attention_demand_gap']['gap']=.5
        self.write_source()
        with self.assertRaises(lab.ResearchBundleError):self.publish()

    def test_invented_demand_state_and_unknown_timeline_tool_rejected(self):
        self.payloads['latest_evidence.json']['tools'][0]['demand_state']='Validated hype'
        self.write_source()
        with self.assertRaises(lab.ResearchBundleError):self.publish()
        self.payloads['latest_evidence.json']['tools'][0]['demand_state']='Unknown'
        self.payloads['attention_gap_weekly.json']['rows'][0]['tool_id']='other'
        self.write_source()
        with self.assertRaises(lab.ResearchBundleError):self.publish()

    def test_missing_artifact_and_oversized_receipt_rejected(self):
        self.publish();root=(self.output/'latest').resolve();path=root/lab.MANIFEST
        original=json.loads(path.read_text())
        for change in ['missing','size']:
            value=json.loads(json.dumps(original))
            if change=='missing':del value['files']['benchmark.json']
            else:value['files']['benchmark.json']['bytes']=lab.MAX_FILE+1
            path.write_text(json.dumps(value))
            with self.assertRaises(lab.ResearchBundleError):lab.load_research_bundle(root)


if __name__=='__main__':unittest.main()
