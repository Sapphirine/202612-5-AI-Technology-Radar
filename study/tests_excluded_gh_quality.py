"""Independent raw-body regressions for excluded, missing GH diagnostics."""
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from build_weekly import weekly_rows
from source_quality import GH_NUMERIC, annotate_daily_quality, raw_spot_checks


class ExcludedGHQuality(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.objects, self.eligible, self.winners, self.latest = [], {}, {}, {}
        self.tools = {'tool': {'pypi_package': 'tool'}}
        self.start, self.end = pd.Timestamp('2023-01-02'), pd.Timestamp('2023-01-16')
        self.raw = pd.DataFrame(index=pd.date_range(self.start, self.end - pd.Timedelta(days=1)))
        for name in ['dl_downloads', *GH_NUMERIC]: self.raw[name] = 1.0
        self.raw['release_count'] = 0.0; self.raw.loc['2023-01-11', 'release_count'] = 1
        self.raw['gh_active_actors'] = np.nan; self.raw.loc[self.raw.index.weekday == 0, 'gh_active_actors'] = 1
        self.pypi, self.gh = [], []
        for day in self.raw.index:
            text = str(day.date())
            self.pypi.append({'tool_id': 'tool', 'date': text, 'downloads': 1,
                             'excluded_requests': 2, 'logged_objects': 3})
            self.gh.append({'tool_id': 'tool', 'date': text, 'event_type': 'PushEvent',
                            'action': '', 'event_count': 1, 'active_actors': 1, 'missing_event_id_rows': 0})
            for source in ['pypi', 'gharchive']: self.winners[(source, 'tool', day.date())] = source
        self.marker = {'tool_id': 'tool', 'date': '2023-01-09', 'event_type': '__all_types__',
                       'action': '__window_unique_actors__', 'event_count': None,
                       'active_actors': 1, 'missing_event_id_rows': 0}
        self.latest[('gharchive', 'tool', '2023-01-09', '__all_types__', '__window_unique_actors__')] = (None, {}, 'gharchive')
        self.save_queries()
        self.store('release', 'pypi_releases', {'info': {'name': 'tool'}, 'releases': {'1.0': [
            {'upload_time_iso_8601': '2023-01-11T01:00:00Z'}, {'upload_time_iso_8601': '2023-01-11T02:00:00Z'}]}})

    def ledger(self, records):
        fields = [{'name': key, 'type': 'INT64' if key in {
            'downloads', 'excluded_requests', 'logged_objects', 'event_count', 'active_actors', 'missing_event_id_rows'}
            else 'STRING'} for key in records[0]]
        return {'responses': [{'response': {'schema': {'fields': fields}, 'rows': [
            {'f': [{'v': row.get(field['name'])} for field in fields]} for row in records]}}]}

    def store(self, job, source, body):
        raw = json.dumps(body).encode(); path = job + '.json.gz'
        (self.root / path).write_bytes(gzip.compress(raw))
        self.objects[:] = [obj for obj in self.objects if obj['job_id'] != job]
        self.objects.append({'job_id': job, 'source': source, 'tool_id': 'tool', 'raw_path': path,
                             'sha256': hashlib.sha256(raw).hexdigest(), 'observed_at': '2023-01-17'})
        self.eligible[job] = {'tools': {'tool'}}

    def save_queries(self):
        self.store('pypi', 'pypi', self.ledger(self.pypi))
        self.store('gharchive', 'gharchive', self.ledger([*self.gh, self.marker]))

    def frames(self):
        daily = annotate_daily_quality(self.raw, pd.Timestamp('2020-01-01'))
        daily.insert(0, 'date', daily.index.strftime('%Y-%m-%d')); daily.insert(0, 'tool_id', 'tool')
        weekly = weekly_rows(self.raw, pd.Timestamp('2020-01-01'), 'tool', self.end)
        return daily, weekly

    def check(self, daily=None, weekly=None):
        if daily is None: daily, weekly = self.frames()
        return raw_spot_checks(self.root, self.objects, self.tools, self.eligible,
                               self.winners, self.latest, daily, weekly)

    def missing_gh(self):
        self.raw.loc[:, GH_NUMERIC] = np.nan
        self.winners = {key: value for key, value in self.winners.items() if key[0] != 'gharchive'}
        self.objects = [obj for obj in self.objects if obj['source'] != 'gharchive']
        self.latest = {}

    def partial_gh(self):
        self.raw.loc['2023-01-11', GH_NUMERIC] = np.nan
        self.gh[9]['missing_event_id_rows'] = 1
        self.marker['missing_event_id_rows'] = 1
        self.save_queries()

    def test_missing_gh_is_skipped_only_as_null_excluded_diagnostic(self):
        self.missing_gh(); daily, weekly = self.frames(); result = self.check(daily, weekly)
        self.assertEqual(result['status'], 'passed', result)
        self.assertEqual(result['excluded_source_skips']['gharchive_missing_winning_job_tool_days'], 14)
        self.assertEqual(result['checked']['pypi_tool_days'], 14)
        self.assertEqual(result['checked']['visible_release_versions'], 1)
        self.assertFalse(result['upstream_capture_validated'])
        self.assertTrue(daily.observed_gh_event_count.isna().all())
        self.assertTrue(weekly.observed_gh_event_count.isna().all())
        self.assertFalse(weekly.gh_primary_eligible.any()); self.assertFalse(weekly.gh_capture_validated.any())

    def test_fabricated_gh_zero_without_winning_provenance_is_fatal(self):
        self.missing_gh(); daily, weekly = self.frames(); daily.loc['2023-01-11', 'observed_gh_event_count'] = 0
        result = self.check(daily, weekly)
        self.assertEqual(result['status'], 'failed')
        self.assertIn('Missing sampled winning job:gharchive:tool:2023-01-11', result['errors'])

    def test_missing_pypi_winner_remains_fatal_even_when_normalized_null(self):
        del self.winners[('pypi', 'tool', pd.Timestamp('2023-01-11').date())]
        self.raw.loc['2023-01-11', 'dl_downloads'] = np.nan
        result = self.check()
        self.assertEqual(result['status'], 'failed')
        self.assertIn('Missing sampled winning job:pypi:tool:2023-01-11', result['errors'])

    def test_partial_gh_week_checks_raw_marker_but_preserves_null_actors(self):
        self.partial_gh(); daily, weekly = self.frames(); result = self.check(daily, weekly)
        self.assertEqual(result['status'], 'passed', result)
        self.assertEqual(result['excluded_source_skips']['gharchive_partial_actor_tool_weeks'], 1)
        self.assertTrue(pd.isna(weekly.loc[weekly.week_start.eq(pd.Timestamp('2023-01-09')), 'observed_gh_active_actors'].item()))
        self.assertEqual(result['checked']['gh_actor_tool_weeks'], 1)
        weekly.loc[weekly.week_start.eq(pd.Timestamp('2023-01-09')), 'observed_gh_active_actors'] = 1
        result = self.check(daily, weekly)
        self.assertIn('Raw weekly distinct captured actors mismatch:tool', result['errors'])

    def test_partial_week_does_not_skip_raw_marker_identity_or_valid_count(self):
        self.partial_gh()
        for field, value in [('tool_id', 'other'), ('date', '2023-01-08'), ('active_actors', -1), ('active_actors', None)]:
            with self.subTest(field=field, value=value):
                original = self.marker[field]; self.marker[field] = value; self.save_queries()
                self.assertIn('Raw weekly distinct captured actors mismatch:tool', self.check()['errors'])
                self.marker[field] = original

    def test_duplicate_raw_marker_is_fatal_even_for_partial_week(self):
        self.partial_gh(); self.store('gharchive', 'gharchive', self.ledger([*self.gh, self.marker, self.marker]))
        self.assertIn('Raw weekly distinct captured actors mismatch:tool', self.check()['errors'])

    def test_retained_gh_and_pypi_body_checksums_remain_mandatory(self):
        self.partial_gh()
        for source in ['gharchive', 'pypi']:
            with self.subTest(source=source):
                obj = next(obj for obj in self.objects if obj['source'] == source)
                original = obj['sha256']; obj['sha256'] = '0' * 64
                with self.assertRaisesRegex(ValueError, 'Raw checksum mismatch'): self.check()
                obj['sha256'] = original

    def test_every_retained_pypi_row_keeps_arithmetic_check(self):
        self.missing_gh()
        self.pypi.append({'tool_id': 'tool', 'date': '2023-02-01', 'downloads': 2, 'excluded_requests': 2, 'logged_objects': 3})
        self.store('pypi', 'pypi', self.ledger(self.pypi))
        self.assertTrue(any('Raw PyPI artifact/exclusion arithmetic:pypi:tool:2023-02-01' == error
                            for error in self.check()['errors']))

    def test_retained_gh_value_mismatch_still_fails(self):
        daily, weekly = self.frames(); daily.loc['2023-01-11', 'observed_gh_event_count'] = 2
        self.assertIn('Raw/normalized mismatch:gharchive:tool:2023-01-11', self.check(daily, weekly)['errors'])

    def test_release_metadata_remains_required_when_gh_is_missing(self):
        self.missing_gh(); self.objects = [obj for obj in self.objects if obj['source'] != 'pypi_releases']
        self.assertIn('Missing raw package metadata:tool', self.check()['errors'])


if __name__ == '__main__': unittest.main()
