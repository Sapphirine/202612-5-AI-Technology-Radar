"""Exercise scientific labels, optional failure isolation and saved-data controls."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest
from dashboard.tests_dashboard import fixture
from dashboard import research_views
from radar.lab_access import publish_research_bundle
import radar

APP=Path(__file__).with_name('app.py')


class ResearchViewTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        root=Path(self.temp.name);self.root=root
        primary=fixture(root/'primary')
        source=root/'source';source.mkdir()
        gap={'week_start':'2026-10-19','gap':None,'attention_z':None,'demand_z':None,
             'complete_for_descriptive_calculation':False,'unknown_reasons':['flat prior attention']}
        catalog={'tools':[{'tool_id':tool,'name':tool.title(),'coverage':{'human_reviewed_count':0},
            'evidence':[{'paper_id':'1234.56789','title':'Saved software example','channel':'reported_software_use',
                'review_status':'ai_reviewed_unvalidated','confidence':{'probability':None},
                'source_url':'https://openalex.org/W123','v1_url':'https://arxiv.org/abs/1234.56789v1',
                'excerpt':'The package is used in the implementation.','human_validated':False,
                'forecast_feature_eligible':False}]} for tool in ['alpha','beta']]}
        latest={'tools':[{'tool_id':tool,'demand_state':'Unknown','demand_week_start':None,
            'observed_demand':{'state':'Unknown','complete':False,'unknown_reasons':['not enough history']},
            'attention_demand_gap':gap,'aag_value':None,'aag_week_start':'2026-10-19',
            'aag_unknown_reason':'Flat previous attention levels'} for tool in ['alpha','beta']]}
        benchmark={'summary':{'new_fit_count':480,'test_rows':990,'test_origins':33},
            'primary_models':[{'model':'selected-2025','selection_rank_2025':1,'mae_2025_matured':.08,'mae_2026_exploratory':.12},
                              {'model':'better-seen-2026','selection_rank_2025':2,'mae_2025_matured':.09,'mae_2026_exploratory':.10}],
            'selected_2025_model':'selected-2025'}
        for name,value in {'evidence_catalog.json':catalog,'latest_evidence.json':latest,
            'attention_gap_weekly.json':{'rows':[{'tool_id':tool,**gap} for tool in ['alpha','beta']]},
            'benchmark.json':benchmark,'secondary_study.json':{}}.items():
            (source/name).write_text(json.dumps(value))
        registry=root/'registry.json';registry.write_text(json.dumps({'tools':[{'tool_id':t} for t in ['alpha','beta']]}))
        with patch('radar.lab_access.shutil.disk_usage',return_value=SimpleNamespace(free=20*1024**3)):
            publish_research_bundle(source,root/'lab',registry)
        self.env=patch.dict(os.environ,{'RADAR_BUNDLE_DIR':str(primary),'RADAR_STUDY_DIR':str(root/'none'),
            'RADAR_RESEARCH_DIR':str(root/'lab/latest'),'RADAR_HEALTH_PATH':str(root/'no-health'),
            'RADAR_WEB_ROOT':''})
        self.env.start();self.addCleanup(self.env.stop)

    def app(self,page):
        at=AppTest.from_file(str(APP),default_timeout=30).run()
        self.assertFalse(at.exception,at.exception)
        at.radio(key='navigation').set_value(page).run()
        self.assertFalse(at.exception,at.exception)
        return at

    def test_unknown_gap_stays_unknown_and_arxiv_fallback_link_works(self):
        at=self.app('Research evidence')
        self.assertEqual({v.label:v.value for v in at.metric}['Attention–demand gap'],'Unknown')
        self.assertTrue(any('human validation pending' in v.value for v in at.caption))
        self.assertEqual(research_views._paper_url({'source_url':'https://openalex.org/W1',
            'v1_url':'https://arxiv.org/abs/1234.56789v1'}),'https://arxiv.org/abs/1234.56789v1')
        at.selectbox(key='research_tool').set_value('beta').run()
        self.assertFalse(at.exception,at.exception)

    def test_methods_order_is_2025_selection_and_no_training_occurs(self):
        # The web runtime deliberately excludes the model-training dependency
        # stack. Guard its entry point without importing that offline module.
        modeling=ModuleType('radar.modeling')
        modeling.build_artifacts=Mock(side_effect=AssertionError('View attempted training'))
        with patch.dict(sys.modules,{'radar.modeling':modeling}), \
                patch.object(radar,'modeling',modeling,create=True):
            at=self.app('Methods lab')
        modeling.build_artifacts.assert_not_called()
        frame=at.dataframe[0].value
        self.assertEqual(frame.iloc[0]['Model'],'selected-2025')
        self.assertTrue(any('All 2026 outcomes were examined earlier' in v.value for v in at.info))
        self.assertTrue(any('No provider queries or training' in v.value for v in at.caption))

    def test_corrupt_research_cannot_break_canonical_forecast(self):
        (self.root/'lab/latest/evidence_catalog.json').write_text('{}')
        at=self.app('Research evidence')
        self.assertTrue(any('failed verification' in v.value for v in at.warning))
        at.radio(key='navigation').set_value('Radar').run()
        self.assertFalse(at.exception,at.exception)
        self.assertEqual(at.radio(key='prediction_view').value,'Future forecast')

    def test_display_excerpts_keep_shared_paper_budget_and_source_words(self):
        text='The implementation uses the alpha library with a carefully described experimental procedure and multiple reported settings in a reproducible software study.'
        cases=[{'paper_id':'shared','tool_id':t,'excerpt':text} for t in ['alpha','beta','gamma']]
        catalog={'tools':[{'tool_id':r['tool_id'],'evidence':[r]} for r in cases]}
        snippets=[research_views.display_excerpt(r,catalog) for r in cases]
        self.assertLessEqual(sum(len([w for w in snippet.split() if w!='...']) for snippet in snippets),24)
        self.assertTrue(all(snippet.replace('...','').strip() in text for snippet in snippets))


if __name__=='__main__':unittest.main()
