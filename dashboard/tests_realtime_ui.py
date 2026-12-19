"""Content-aware refresh, last-good recovery and honest forecast timing."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from dashboard.tests_dashboard import fixture
from radar.tests_daily_activity import minimal

APP = Path(__file__).with_name('app.py')
spec = importlib.util.spec_from_file_location('radar_realtime_contract_app', APP)
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


class ContentRefresh(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.first = self.root / 'runs/first'
        fixture(self.first / 'radar', 'baseline_fallback')
        (self.first / 'health.json').write_text('{"updated_at":"2026-11-15T12:00:00Z"}')
        self.seal(self.first)
        self.pointer = self.root / 'current'
        self.pointer.symlink_to(self.first)
        self.release = app.resolve_web_release(self.pointer)
        app._cached_integrated.clear()
        self.addCleanup(app._cached_integrated.clear)

    def seal(self, root):
        files = {p.relative_to(root).as_posix(): {'bytes': p.stat().st_size,
            'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in root.rglob('*') if p.is_file() and p.name != 'mirror_manifest.json'}
        (root / 'mirror_manifest.json').write_text(json.dumps({'created_at': datetime.now(timezone.utc).isoformat(),
            'files': files}))

    def promote(self, candidate):
        self.pointer.unlink()
        self.pointer.symlink_to(candidate)

    def test_health_only_transfer_does_not_reload_or_rerun_the_analysis(self):
        second = self.root / 'runs/heartbeat'
        shutil.copytree(self.first, second)
        (second / 'health.json').write_text('{"updated_at":"2026-11-15T12:05:00Z"}')
        self.seal(second)
        self.promote(second)
        with patch.object(app, 'load_integrated', side_effect=AssertionError('Heartbeat reloaded wide data')):
            update = app.check_web_update(self.release)
        self.assertEqual(update['state'], 'unchanged')
        self.assertEqual(update['release']['root'], second)

    def test_real_changed_data_are_verified_before_triggering_app_rerun(self):
        second = self.root / 'runs/changed'
        fixture(second / 'radar', 'candidate_ready')
        self.seal(second)
        self.promote(second)
        update = app.check_web_update(self.release)
        self.assertEqual(update['state'], 'updated')
        with patch.object(app.st, 'session_state', {}), patch.object(app.st, 'rerun') as rerun:
            app.refresh_verified_web_content(self.release)
        rerun.assert_called_once_with(scope='app')

    def test_corrupt_same_inventory_does_not_replace_last_good(self):
        second = self.root / 'runs/bad'
        shutil.copytree(self.first, second)
        self.seal(second)
        (second / 'radar/metrics.json').write_text('{}')
        self.promote(second)
        update = app.check_web_update(self.release)
        self.assertEqual(update['state'], 'invalid')
        with patch.object(app.st, 'session_state', {}), patch.object(app.st, 'rerun') as rerun:
            app.refresh_verified_web_content(self.release)
        rerun.assert_not_called()
        release, context, notice = app.load_web_dashboard(self.pointer, last_good=self.first)
        self.assertEqual(release['root'], self.first)
        self.assertEqual(context['mode'], 'integrated')
        self.assertIn('last verified', notice)

    def test_pointer_swap_during_validation_defers_the_rerun(self):
        second = self.root / 'runs/changed'
        fixture(second / 'radar', 'candidate_ready')
        self.seal(second)
        self.promote(second)
        real_loader = app.load_integrated
        def move_after_read(path):
            result = real_loader(path)
            self.promote(self.first)
            return result
        with patch.object(app, 'load_integrated', side_effect=move_after_read):
            self.assertEqual(app.check_web_update(self.release)['state'], 'waiting')

    def test_export_time_only_daily_change_is_not_new_data(self):
        first = minimal()
        first['generated_at'] = '2026-11-16T02:00:00+00:00'
        (self.first / 'daily_activity.json').write_text(json.dumps(first))
        self.seal(self.first)
        before = app.resolve_web_release(self.pointer)
        second = self.root / 'runs/daily-heartbeat'
        shutil.copytree(self.first, second)
        first['generated_at'] = '2026-11-16T02:05:00+00:00'
        (second / 'daily_activity.json').write_text(json.dumps(first))
        self.seal(second)
        self.promote(second)
        with patch.object(app, 'load_integrated', side_effect=AssertionError('Export time is not new data')):
            self.assertEqual(app.check_web_update(before)['state'], 'unchanged')


class HumanFreshness(unittest.TestCase):
    def test_sidebar_uses_newer_verified_daily_context_beside_older_weekly_forecast(self):
        from radar.daily_activity import content_sha256
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixture(root / 'radar', 'baseline_fallback')
            payload = minimal()
            payload.update(primary_as_of_exclusive='2026-11-16T00:00:00+00:00',
                available_through='2026-11-15', window_start='2026-11-15', window_end='2026-11-15')
            for row in payload['rows']:
                row['date'] = '2026-11-15'
            payload['content_sha256'] = content_sha256(payload)
            (root / 'daily_activity.json').write_text(json.dumps(payload))
            files = {p.relative_to(root).as_posix(): {'bytes': p.stat().st_size,
                'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                for p in root.rglob('*') if p.is_file()}
            (root / 'mirror_manifest.json').write_text(json.dumps({'files': files}))
            source = "from dashboard import app\napp.main()"
            with patch.dict(os.environ, {'RADAR_WEB_ROOT': str(root), 'RADAR_PUBLIC_SITE': '1'}):
                at = AppTest.from_string(source, default_timeout=30).run()
            self.assertFalse(at.exception, at.exception)
            self.assertTrue(any('Nov 15, 2026' in item.value for item in at.sidebar.markdown))
            self.assertEqual(app.resolve_web_release(root)['daily_available_through'], '2026-11-15')

    def test_recent_complete_cohort_counts_still_have_provisional_label(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'daily_activity.json').write_text(json.dumps(minimal()))
            source = """
import os
from pathlib import Path
from dashboard import app
app.daily_activity_panel({'root': Path(os.environ['DAILY_TEST_ROOT'])}, 'alpha')
"""
            with patch.dict(os.environ, {'DAILY_TEST_ROOT': str(root)}):
                at = AppTest.from_string(source, default_timeout=30).run()
            self.assertFalse(at.exception, at.exception)
            text = ' '.join(item.value for item in at.caption)
            self.assertIn('provisional', text)
            self.assertIn('provider reporting settles', text)
            self.assertIn('does not certify settled counts', text)

    def test_selected_future_forecast_has_specific_dates_and_no_fake_actuals(self):
        frame = [{'week_start': '2026-11-02', 'feature_cutoff': '2026-11-11',
            'generated_at': '2026-11-15T18:52:03Z', 'target_window_start': '2026-11-16',
            'target_window_end_exclusive': '2027-01-11', 'label_available_at': '2027-01-13', 'actual': None}]
        saved = deepcopy(frame)
        with patch.object(app.st, 'info') as info, patch.object(app.st, 'caption') as caption:
            summary = app.forecast_timing_notice(frame, {'primary_reference_as_of': '2026-11-12'},
                now='2026-11-16T03:00:00Z')
        self.assertIn('Nov 16, 2026', info.call_args.args[0])
        self.assertIn('Jan 10, 2027', info.call_args.args[0])
        self.assertEqual(summary['daily_data_through'], '2026-11-11')
        self.assertTrue(any('Nov 18, 2026' in item.args[0] for item in caption.call_args_list))
        self.assertEqual(frame, saved)

    def test_degraded_status_explains_real_fallback_and_collection_flags(self):
        health = {'state': 'degraded', 'record': {'fallback': True,
            'published_snapshot': {'model_status': 'baseline_fallback'},
            'sources': [{'source': 'downloads', 'status': 'partial'},
                        {'source': 'dependency', 'status': 'complete', 'quality_status': 'needs_review'}],
            'workers': [{'name': 'Core downloads', 'status': 'needs_attention', 'errors': '/private/DO_NOT_SHOW'}]}}
        text = ' '.join(app.source_status_explanations(health))
        self.assertIn('validated baseline', text)
        self.assertIn('Detailed download dimensions', text)
        self.assertIn('needs attention', text)
        self.assertNotIn('/private/', text)
        self.assertEqual(health['state'], 'degraded')

    def test_complete_or_current_source_and_quality_flags_are_not_warnings(self):
        good = ['complete', 'validated', 'passed', 'healthy', 'ok', 'current']
        for state in good:
            for quality in good + ['unknown']:
                with self.subTest(state=state, quality=quality):
                    health = {'state': 'healthy', 'record': {'sources': [
                        {'source': 'research', 'status': state, 'quality_status': quality}]}}
                    self.assertEqual(app.source_status_explanations(health), [])

    def test_matching_partial_flags_produce_one_source_reason(self):
        health = {'state': 'degraded', 'record': {'sources': [
            {'source': 'downloads', 'status': 'partial', 'quality_status': 'partial'}]}}
        self.assertEqual(app.source_status_explanations(health), [
            'Detailed download dimensions: partial coverage. Missing records remain unknown.'])

    def test_review_reason_uses_plain_grammar_and_unknown_depends_on_source_state(self):
        health = {'state': 'degraded', 'record': {'sources': [
            {'source': 'dependency', 'status': 'complete', 'quality_status': 'needs_review'}]}}
        self.assertEqual(app.source_status_explanations(health), ['Dependency graph needs review.'])
        for state in ['unknown', 'stale']:
            health = {'state': 'degraded', 'record': {'sources': [
                {'source': 'research', 'status': state, 'quality_status': 'unknown'}]}}
            reasons = app.source_status_explanations(health)
            self.assertEqual(len(reasons), 1)
            self.assertNotIn('quality flag', reasons[0])


if __name__ == '__main__':
    unittest.main()
