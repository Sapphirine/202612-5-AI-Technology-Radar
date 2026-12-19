"""Public presentation preserves science while keeping operator state private."""
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from dashboard.tests_dashboard import fixture, healthy

APP = Path(__file__).with_name('app.py')
SENTINEL = '/home/operator/PRIVATE_OPERATOR_PATH'


def rendered(at):
    return '\n'.join(str(element.proto) for element in at if hasattr(element, 'proto'))


class PublicPresentation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bundle = fixture(self.root / 'bundle', 'baseline_fallback')
        health = healthy()
        health['updated_at'] = datetime.now(timezone.utc).isoformat()
        health['overall_status'] = 'degraded'
        health['last_attempt']['error'] = SENTINEL
        health['sources'] = [{'source': 'dependency', 'status': 'complete', 'quality_status': 'needs_review'}]
        health['steps'][0]['message'] = SENTINEL
        health['workers'] = [{'name': 'worker', 'status': 'failed', 'errors': SENTINEL}]
        health['disk'] = {'free_gib': 60, 'path': SENTINEL}
        health['budget'] = {'limit_usd': 98765.12}
        health['model'] = {'path': SENTINEL}
        (self.root / 'health.json').write_text(json.dumps(health))
        env = patch.dict(os.environ, {'RADAR_PUBLIC_SITE': '1', 'RADAR_WEB_ROOT': '',
            'RADAR_BUNDLE_DIR': str(self.bundle), 'RADAR_STUDY_DIR': str(self.root / 'no-study'),
            'RADAR_RESEARCH_DIR': str(self.root / 'no-research'),
            'RADAR_HEALTH_PATH': str(self.root / 'health.json')})
        env.start()
        self.addCleanup(env.stop)

    def app(self, page=None):
        at = AppTest.from_file(str(APP), default_timeout=30).run()
        if page:
            at.radio(key='navigation').set_value(page).run()
        self.assertFalse(at.exception, at.exception)
        return at

    def test_public_monitoring_keeps_quality_and_hides_operator_records(self):
        at = self.app('Monitoring')
        text = rendered(at)
        self.assertNotIn(SENTINEL, text)
        self.assertNotIn('98765.12', text)
        self.assertNotIn('Authorized query budget', text)
        self.assertTrue(any('quality_status' in item.value.columns for item in at.dataframe))
        self.assertTrue(any('Pipeline status: degraded' in item.value for item in at.warning))
        self.assertEqual({item.label: item.value for item in at.metric}['Pipeline status'], 'Degraded')

    def test_private_monitoring_still_exposes_operator_recovery_details(self):
        with patch.dict(os.environ, {'RADAR_PUBLIC_SITE': '0'}):
            at = self.app('Monitoring')
        text = rendered(at)
        self.assertIn(SENTINEL, text)
        self.assertIn('Authorized query budget', text)

    def test_public_mode_retains_forecast_warning_and_all_navigation(self):
        at = self.app()
        self.assertEqual(len(at.radio(key='navigation').options), 7)
        self.assertTrue(any('Primary baseline fallback' in item.value for item in at.warning))
        self.assertTrue(any('previously examined' in item.value and 'exploratory' in item.value for item in at.caption))
        self.assertEqual(at.selectbox(key='radar_model').value, 'histgb_dl_release')

    def test_missing_health_does_not_disclose_operator_path(self):
        spec = importlib.util.spec_from_file_location('public_ui_contract_app', APP)
        app = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(app)
        result = app.read_health(SENTINEL)
        self.assertEqual(result['state'], 'unknown')
        self.assertNotIn(SENTINEL, result['reason'])

    def test_public_composition_failure_keeps_warning_without_path(self):
        source = """
import os
import streamlit as st
from unittest.mock import patch
from dashboard import app
st.session_state['detail_tool'] = 'alpha'
context = app.load_dashboard(os.environ['RADAR_BUNDLE_DIR'], os.environ['RADAR_STUDY_DIR'])
with patch.object(app, '_composition_rows', side_effect=ValueError('/home/operator/PRIVATE_OPERATOR_PATH')):
    app.integrated_tool_sections(context)
"""
        at = AppTest.from_string(source, default_timeout=30).run()
        self.assertFalse(at.exception, at.exception)
        self.assertTrue(any('request distribution could not be verified' in item.value for item in at.warning))
        self.assertNotIn(SENTINEL, rendered(at))


if __name__ == '__main__':
    unittest.main()
