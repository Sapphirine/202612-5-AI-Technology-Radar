"""Worker health must distinguish recent checkpoints from successful work."""
from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('tested_worker_health', HERE / 'health.py')
health = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(health)
UTC = timezone.utc


class WorkerExitCodeHealth(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.project = Path(self.temp.name)
        (self.project / 'data').mkdir()
        self.now = datetime(2026, 11, 16, 4, tzinfo=UTC)

    def worker(self, fields):
        path = self.project / 'data/full_scope_metadata_status.json'
        path.write_text(json.dumps({'updated_at': self.now.isoformat(), 'status': 'dry_run_ok', **fields}))
        return next(item for item in health.worker_observations(self.project, self.now)
                    if item['name'] == 'Metadata declarations')

    def test_failed_top_level_exit_is_not_mistaken_for_successful_dry_run(self):
        worker = self.worker({'exit_code': 1})
        self.assertEqual(worker['status'], 'needs_attention')
        self.assertEqual(worker['reported_status'], 'dry_run_ok')
        self.assertIn({'state': 'failed', 'reason': 'worker_exit_nonzero', 'exit_code': 1}, worker['errors'])
        self.assertEqual(worker['age_hours'], 0)

    def test_nonzero_negative_and_float_exit_values_signal_failure(self):
        for code in (-9, 2.5):
            with self.subTest(code=code):
                worker = self.worker({'exit_code': code})
                self.assertEqual(worker['status'], 'needs_attention')
                self.assertEqual(worker['errors'][0]['exit_code'], code)

    def test_zero_or_missing_exit_code_does_not_invent_failure(self):
        for fields in ({'exit_code': 0}, {'exit_code': 0.0}, {'exit_code': None}, {}):
            with self.subTest(fields=fields):
                worker = self.worker(fields)
                self.assertEqual(worker['status'], 'observed')
                self.assertEqual(worker['errors'], [])

    def test_malformed_exit_code_cannot_claim_success_or_echo_its_value(self):
        for code in ('private-invalid-field', True, {}, []):
            with self.subTest(code=code):
                worker = self.worker({'exit_code': code})
                self.assertEqual(worker['status'], 'needs_attention')
                self.assertEqual(worker['errors'], [{'state': 'invalid', 'reason': 'invalid_worker_exit_code'}])

    def test_stale_failure_retains_stale_age_even_if_retry_is_in_future(self):
        worker = self.worker({'exit_code': 1, 'updated_at': (self.now - timedelta(hours=2)).isoformat(),
                              'not_before': (self.now + timedelta(hours=1)).isoformat()})
        self.assertEqual(worker['status'], 'stale')
        self.assertEqual(worker['age_hours'], 2)
        self.assertEqual(worker['errors'][0]['exit_code'], 1)

    def test_invalid_observation_time_remains_unknown_with_failure(self):
        for observed in ('malformed', (self.now + timedelta(hours=1)).isoformat()):
            with self.subTest(observed=observed):
                worker = self.worker({'exit_code': 1, 'updated_at': observed,
                                      'not_before': (self.now + timedelta(hours=1)).isoformat()})
                self.assertEqual(worker['status'], 'unknown')
                self.assertIsNone(worker['age_hours'])

    def test_unfailed_rate_wait_keeps_cooldown(self):
        retry = (self.now + timedelta(minutes=15)).isoformat()
        worker = self.worker({'exit_code': 0, 'not_before': retry})
        self.assertEqual(worker['status'], 'cooldown')
        self.assertEqual(worker['retry_after'], retry)
        self.assertEqual(worker['errors'], [])

    def test_fresh_failure_with_retry_remains_visible(self):
        retry = (self.now + timedelta(minutes=15)).isoformat()
        worker = self.worker({'exit_code': 1, 'not_before': retry})
        self.assertEqual(worker['status'], 'needs_attention')
        self.assertEqual(worker['retry_after'], retry)

    def test_permanent_source_limit_is_visible_during_cooldown(self):
        retry = (self.now + timedelta(minutes=15)).isoformat()
        worker = self.worker({'not_before': retry, 'source_limits': {'langchain': {
            'reason': 'provider_release_pagination_limit', 'http_status': 422, 'page': 11,
            'retrieval_complete': False, 'raw_sha256': 'a' * 64}}})
        self.assertEqual(worker['status'], 'needs_attention')
        self.assertEqual(worker['retry_after'], retry)
        self.assertEqual(worker['errors'], [{'state': 'partial', 'reason': 'provider_release_pagination_limit',
            'tool_id': 'langchain', 'http_status': 422, 'page': 11, 'retrieval_complete': False}])

    def test_source_limit_errors_are_bounded_without_copying_raw_values(self):
        worker = self.worker({'source_limits': {str(i): {'reason': 'provider_release_pagination_limit',
            'page': 11, 'private_key': 'must-not-copy'} for i in range(100)}})
        self.assertEqual(len(worker['errors']), 30)
        self.assertNotIn('must-not-copy', json.dumps(worker))


if __name__ == '__main__':
    unittest.main()
