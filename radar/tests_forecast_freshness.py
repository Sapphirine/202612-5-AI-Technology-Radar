"""Time-gate boundary and daily-versus-weekly display contracts."""
from datetime import datetime, timezone
import unittest

from radar.forecast_freshness import latest_time_eligible_week, summarize_forecast


def row():
    return {'week_start': '2026-11-02T00:00:00Z',
        'feature_cutoff': '2026-11-11T00:00:00Z',
        'generated_at': '2026-11-15T18:52:03Z',
        'target_window_start': '2026-11-16T00:00:00Z',
        'target_window_end_exclusive': '2027-01-11T00:00:00Z',
        'label_available_at': '2027-01-13T00:00:00Z'}


class ForecastFreshnessContracts(unittest.TestCase):
    def test_complete_week_and_two_day_lag_boundary(self):
        self.assertEqual(latest_time_eligible_week('2026-11-17T23:59:59Z').date().isoformat(), '2026-11-02')
        self.assertEqual(latest_time_eligible_week('2026-11-18T00:00:00Z').date().isoformat(), '2026-11-09')
        self.assertEqual(latest_time_eligible_week('2026-11-15T23:30:00-05:00').date().isoformat(), '2026-11-02')

    def test_current_forecast_is_fresh_even_with_older_week_label(self):
        out = summarize_forecast([row()], {'primary_reference_as_of': '2026-11-12T00:00:00Z'}, now='2026-11-16T02:45:00Z')
        self.assertEqual(out['weekly_forecast_freshness'], 'latest_time_eligible_week')
        self.assertEqual(out['weekly_inputs_through'], '2026-11-08')
        self.assertEqual(out['daily_data_through'], '2026-11-11')
        self.assertEqual(out['target_window_end_inclusive'], '2027-01-10')
        self.assertEqual(out['next_week_available_after'], '2026-11-18T00:00:00+00:00')
        self.assertFalse(out['daily_data_is_model_input'])

    def test_coordinator_asof_is_not_silently_used_as_coverage(self):
        out = summarize_forecast([row()], {'as_of': '2026-11-16T02:45:00Z', 'profile': 'exploratory_composition_v1'}, now='2026-11-16T02:45:00Z')
        self.assertIsNone(out['daily_data_through'])

    def test_primary_exclusive_endpoint_and_explicit_daily_context(self):
        out = summarize_forecast([row()], {'profile': 'validated_primary', 'as_of': '2026-11-12T00:00:00Z'}, now='2026-11-16T02:45:00Z')
        self.assertEqual(out['daily_data_through'], '2026-11-11')
        later = summarize_forecast([row()], {}, now='2026-11-16T02:45:00Z', daily_data_through='2026-11-15')
        self.assertEqual(later['daily_data_through'], '2026-11-15')
        self.assertEqual(later['forecast_week'], '2026-11-02')

    def test_mixed_origins_and_changed_protocol_fail_closed(self):
        changed = row(); changed['week_start'] = '2026-11-09T00:00:00Z'
        self.assertFalse(summarize_forecast([row(), changed], now='2026-11-16')['protocol_dates_valid'])
        changed = row(); changed['feature_cutoff'] = '2026-11-10T00:00:00Z'
        self.assertEqual(summarize_forecast([changed], now='2026-11-16')['weekly_forecast_freshness'], 'unknown')

    def test_outcome_clock_and_stale_origin_are_independent(self):
        out = summarize_forecast([row()], now='2027-01-12T00:00:00Z')
        self.assertTrue(out['outcome_window_complete_by_clock'])
        self.assertEqual(out['weekly_forecast_freshness'], 'behind_time_eligible_week')
        self.assertGreater(out['origin_lag_weeks'], 0)


if __name__ == '__main__':
    unittest.main()
