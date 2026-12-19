"""Derived raw bodies retain independent verification in raw spot checks."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import pandas as pd
import source_quality as quality


class DerivedRawRouting(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.data = Path(self.temp.name)
        self.days = pd.date_range('2026-11-02', periods=7)
        self.rows = [{'tool_id': 'torch', 'package': 'torch', 'date': str(day.date()),
                      'downloads': 10, 'excluded_requests': 2, 'logged_objects': 12}
                     for day in self.days]
        self.body = {'format': 'rich_daily_totals_v1', 'source': {'package_to_tool': {'torch': 'torch'}}}
        self.objects = []
        for job_id, source, value in [('derived', 'pypi', self.body),
                                      ('releases', 'pypi_releases', {'info': {'name': 'torch'}, 'releases': {}})]:
            raw = json.dumps(value, sort_keys=True).encode()
            path = job_id + '.json.gz'
            (self.data / path).write_bytes(gzip.compress(raw))
            self.objects.append({'job_id': job_id, 'source': source, 'tool_id': 'torch',
                'raw_path': path, 'sha256': hashlib.sha256(raw).hexdigest(),
                'observed_at': '2026-11-16T00:00:00Z'})
        self.eligible = {job_id: {'tools': ['torch']} for job_id in ['derived', 'releases']}
        self.winners = {('pypi', 'torch', day.date()): 'derived' for day in self.days}
        self.daily = pd.DataFrame([{'tool_id': 'torch', 'date': str(day.date()),
            'dl_observation_status': 'retrieved', 'dl_downloads': 10,
            'observed_gh_event_count': float('nan')} for day in self.days])
        self.weekly = pd.DataFrame([{'tool_id': 'torch', 'week_start': pd.Timestamp('2026-11-02'),
                                    'release_count': 0}])

    def check(self):
        return quality.raw_spot_checks(self.data, self.objects,
            {'torch': {'pypi_package': 'torch'}}, self.eligible, self.winners, {},
            self.daily, self.weekly)

    def test_derived_body_is_verified_before_normalized_spot_checks(self):
        verifier = Mock(return_value={'rows': self.rows})
        with patch.dict(sys.modules, {'rich_daily_totals': types.SimpleNamespace(verify_derived=verifier)}):
            result = self.check()
        self.assertEqual(result['status'], 'passed')
        verifier.assert_called_once_with(self.data, self.body, ['torch'])
        self.assertEqual(result['checked']['pypi_eligible_raw_rows_arithmetic'], 7)
        self.assertEqual(result['checked']['pypi_tool_days'], 7)

    def test_verifier_failure_cannot_be_replaced_by_trusting_aggregate_rows(self):
        verifier = Mock(side_effect=ValueError('Original source page hash changed'))
        with patch.dict(sys.modules, {'rich_daily_totals': types.SimpleNamespace(verify_derived=verifier)}):
            with self.assertRaisesRegex(ValueError, 'Original source page hash changed'):
                self.check()

    def test_verified_rows_still_must_match_normalized_values(self):
        changed = [dict(row) for row in self.rows]
        changed[0].update(downloads=11, logged_objects=13)
        verifier = Mock(return_value={'rows': changed})
        with patch.dict(sys.modules, {'rich_daily_totals': types.SimpleNamespace(verify_derived=verifier)}):
            result = self.check()
        self.assertEqual(result['status'], 'failed')
        self.assertTrue(any(error.startswith('Raw/normalized mismatch:pypi:torch:2026-11-02')
                            for error in result['errors']))


if __name__ == '__main__':
    unittest.main()
