"""Offline checks for primary publication budget and exclusive UTC endpoint."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'pipeline')]
import query_budget
import tests_budget_evidence as fixture_module


class Connection:
    def __init__(self, rows): self.rows = rows
    def execute(self, sql):
        if sql != 'SELECT job_id,reserved_bytes FROM backfill.budget ORDER BY job_id':
            raise AssertionError('Unexpected database operation: ' + sql)
        return self
    def fetchall(self): return sorted(self.rows)


class PublicationBudgetTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture_module.BudgetEvidenceTests(methodName='test_verified_free_is_separate_preserving_all_rows')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        f = self.fixture
        (f.data / 'full_scope_query_routes.json').write_text(json.dumps(f.book))
        self.rows = list(f.budget.items())

    def test_builder_and_publication_can_recheck_raw_over_cap_without_charging_free(self):
        f = self.fixture
        before = deepcopy(self.rows)
        report = query_budget.ledger_budget_report(f.data, f.config, Connection(self.rows))
        status = query_budget.budget_status(report)
        self.assertGreater(status['budget_reserved_bytes'], f.config['max_total_query_bytes'])
        self.assertEqual(status['budget_paid_or_unknown_reserved_bytes'], f.config['max_total_query_bytes'])
        self.assertEqual(status['conservative_query_cost_usd'], 75)
        self.assertEqual(status['query_budget_usd'], 80)
        self.assertEqual(self.rows, before)

    def test_current_publisher_recheck_rejects_new_unclassified_spend(self):
        f = self.fixture
        query_budget.ledger_budget_report(f.data, f.config, Connection(self.rows))
        self.rows.append(('new_unclassified_query', 1))
        with self.assertRaisesRegex(ValueError, 'cumulative byte cap'):
            query_budget.ledger_budget_report(f.data, f.config, Connection(self.rows))

    def test_cached_builder_summary_does_not_exempt_a_tampered_route(self):
        f = self.fixture
        query_budget.ledger_budget_report(f.data, f.config, Connection(self.rows))
        f.book['routes'][f.logical]['paid_cap_exemption'] = 'free'
        (f.data / 'full_scope_query_routes.json').write_text(json.dumps(f.book))
        with self.assertRaises(ValueError):
            query_budget.ledger_budget_report(f.data, f.config, Connection(self.rows))

    def test_duplicate_rows_cannot_be_collapsed_into_an_understated_budget(self):
        f = self.fixture
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            query_budget.ledger_budget_report(f.data, f.config, Connection(self.rows + [self.rows[0]]))


class PrimaryEndpointTests(unittest.TestCase):
    def test_complete_primary_midday_request_uses_exclusive_utc_midnight(self):
        from publish_study import publication_asof, utc
        requested = utc('2026-11-16T03:24:18Z')
        self.assertEqual(publication_asof(requested, True), utc('2026-11-16'))
        self.assertEqual(requested, utc('2026-11-16T03:24:18Z'))

    def test_unbounded_mode_keeps_exact_requested_timestamp(self):
        from publish_study import publication_asof, utc
        requested = utc('2026-11-16T03:24:18Z')
        self.assertEqual(publication_asof(requested, False), requested)

    def test_timezone_input_is_normalized_after_utc_conversion(self):
        from publish_study import publication_asof, utc
        requested = utc('2026-11-15T22:24:18-05:00')
        self.assertEqual(publication_asof(requested, True), utc('2026-11-16'))


if __name__ == '__main__': unittest.main()
