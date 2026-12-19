"""Real Parquet export checks and adversarial public daily-context contracts."""
from copy import deepcopy
from datetime import date, timedelta
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from radar import daily_activity as daily


def minimal():
    body = {'schema_version': 1, 'profile': daily.PROFILE, 'timezone': 'UTC',
        'generated_at': '2026-11-16T02:00:00+00:00',
        'primary_as_of_exclusive': '2026-11-12T00:00:00+00:00',
        'available_through': '2026-11-11', 'window_start': '2026-11-11',
        'window_end': '2026-11-11', 'days': 1, 'complete_cohort_days': 1,
        'tools': [{'tool_id': 'alpha', 'name': 'Alpha'}, {'tool_id': 'beta', 'name': 'Beta'}],
        'rows': [{'tool_id': 'alpha', 'date': '2026-11-11', 'downloads': 0,
                  'observed': True, 'observation_status': 'retrieved'},
                 {'tool_id': 'beta', 'date': '2026-11-11', 'downloads': 2,
                  'observed': True, 'observation_status': 'retrieved'}],
        'source_binding': {'manifest_sha256': '1' * 64, 'daily_sha256': '2' * 64, 'cohort_sha256': '3' * 64},
        'measurement': daily.MEASUREMENT, 'missing_policy': daily.MISSING_POLICY,
        'context_only': True, 'model_input': False}
    body['content_sha256'] = daily.content_sha256(body)
    return body


class DailyContextContracts(unittest.TestCase):
    def test_heartbeat_does_not_change_content_fingerprint(self):
        first = minimal(); later = deepcopy(first)
        later['generated_at'] = '2026-11-16T02:10:00+00:00'
        self.assertEqual(daily.content_sha256(first), daily.content_sha256(later))
        self.assertEqual(daily.validate_daily_activity(later, now='2026-11-16T03:00:00Z'), later)

    def test_count_change_requires_content_fingerprint_change(self):
        body = minimal(); body['rows'][1]['downloads'] = 3
        with self.assertRaises(daily.DailyActivityError):
            daily.validate_daily_activity(body, now='2026-11-16T03:00:00Z')

    def test_missing_values_cannot_be_mislabeled_as_observed_zero(self):
        for changes in [{'downloads': None}, {'downloads': -1}, {'downloads': True},
                        {'observed': False}, {'observation_status': '/home/operator/log'}]:
            body = minimal(); body['rows'][0].update(changes)
            body['content_sha256'] = daily.content_sha256(body)
            with self.subTest(changes=changes), self.assertRaises(daily.DailyActivityError):
                daily.validate_daily_activity(body, now='2026-11-16T03:00:00Z')

    def test_context_cannot_claim_to_be_model_input_or_users(self):
        for key, value in [('context_only', False), ('model_input', True), ('measurement', 'Unique users')]:
            body = minimal(); body[key] = value; body['content_sha256'] = daily.content_sha256(body)
            with self.subTest(key=key), self.assertRaises(daily.DailyActivityError):
                daily.validate_daily_activity(body, now='2026-11-16T03:00:00Z')

    def test_partial_cohort_and_duplicate_or_future_dates_fail_closed(self):
        for edit in [lambda b: b['rows'].pop(),
                     lambda b: b['rows'][1].update(tool_id='alpha'),
                     lambda b: b.update(available_through='2026-11-10'),
                     lambda b: b.update(generated_at='2026-11-17T00:00:00Z'),
                     lambda b: b.update(primary_as_of_exclusive=None)]:
            body = minimal(); edit(body); body['content_sha256'] = daily.content_sha256(body)
            with self.assertRaises(daily.DailyActivityError):
                daily.validate_daily_activity(body, now='2026-11-16T03:00:00Z')

    def test_load_rejects_extra_operator_fields_duplicate_keys_and_oversize(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'daily.json'
            body = minimal(); body['operator_path'] = '/home/operator'
            body['content_sha256'] = daily.content_sha256(body)
            path.write_text(json.dumps(body))
            with self.assertRaises(daily.DailyActivityError): daily.load_daily_activity(path, now='2026-11-16T03:00:00Z')
            path.write_text('{"schema_version":1,"schema_version":1}')
            with self.assertRaises(daily.DailyActivityError): daily.load_daily_activity(path)
            path.write_bytes(b' ' * (daily.MAX_JSON_BYTES + 1))
            with self.assertRaises(daily.DailyActivityError): daily.load_daily_activity(path)


@unittest.skipUnless(importlib.util.find_spec('pyarrow'), 'Real export requires the c0 PyArrow runtime')
class RealDailyExport(unittest.TestCase):
    def setUp(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        rows = []
        for offset in range(20):
            day = date(2026, 10, 23) + timedelta(days=offset)
            for tool in ['alpha', 'beta']:
                rows.append({'tool_id': tool, 'date': day, 'dl_downloads': offset,
                    'dl_observation_status': 'retrieved'})
        rows[-1]['dl_downloads'] = None
        rows[-2]['dl_downloads'] = 0
        pq.write_table(pa.Table.from_pylist(rows), self.root / 'daily_normalized.parquet')
        (self.root / 'tools.study.json').write_text(json.dumps({'tools': [
            {'tool_id': 'beta', 'name': 'Beta'}, {'tool_id': 'alpha', 'name': 'Alpha'}]}))
        self.rebind()

    def rebind(self):
        manifest = {'status': 'validated_primary', 'profile': 'validated_primary',
            'as_of': '2026-11-12T00:00:00Z', 'files': {name: daily._sha(self.root / name)
                for name in ['daily_normalized.parquet', 'tools.study.json']}}
        (self.root / 'study_manifest.json').write_text(json.dumps(manifest))

    def test_readonly_export_preserves_zero_null_and_exact_grid(self):
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.root.iterdir()}
        body = daily.build_daily_activity(self.root, now='2026-11-16T02:00:00Z')
        self.assertEqual(len(body['rows']), 28)
        self.assertEqual(body['window_start'], '2026-10-29')
        self.assertEqual(body['window_end'], '2026-11-11')
        self.assertEqual(body['available_through'], '2026-11-10')
        self.assertEqual(body['complete_cohort_days'], 13)
        self.assertEqual(body['rows'][-2]['downloads'], 0)
        self.assertTrue(body['rows'][-2]['observed'])
        self.assertIsNone(body['rows'][-1]['downloads'])
        self.assertFalse(body['rows'][-1]['observed'])
        self.assertEqual(before, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.root.iterdir()})
        later = daily.build_daily_activity(self.root, now='2026-11-16T03:00:00Z')
        self.assertEqual(body['content_sha256'], later['content_sha256'])

    def test_bound_source_corruption_is_rejected_before_reading_parquet(self):
        with (self.root / 'daily_normalized.parquet').open('ab') as stream: stream.write(b'changed')
        with self.assertRaisesRegex(daily.DailyActivityError, 'checksum'):
            daily.build_daily_activity(self.root, now='2026-11-16T02:00:00Z')

    def test_duplicate_rows_and_outside_endpoint_are_rejected(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        path = self.root / 'daily_normalized.parquet'
        original = pq.read_table(path).to_pylist()
        for changed in [original + [original[0]], original + [{'tool_id': 'alpha',
                'date': date(2026, 11, 12), 'dl_downloads': 1, 'dl_observation_status': 'retrieved'}]]:
            pq.write_table(pa.Table.from_pylist(changed), path); self.rebind()
            with self.assertRaises(daily.DailyActivityError):
                daily.build_daily_activity(self.root, now='2026-11-16T02:00:00Z')


if __name__ == '__main__':
    unittest.main()
