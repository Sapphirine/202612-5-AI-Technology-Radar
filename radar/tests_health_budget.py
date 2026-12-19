"""Monitoring never infers paid spend by multiplying raw free-inclusive bytes."""
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('health_budget_under_test', Path(__file__).with_name('health.py'))
health = importlib.util.module_from_spec(spec)
spec.loader.exec_module(health)


class HealthBudgetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.project = Path(self.tmp.name)
        self.now = datetime(2026, 11, 16, 3, tzinfo=timezone.utc)
        self.config = {'query_budget_usd': 80, 'query_price_usd_per_TiB': 6.25, 'max_total_query_bytes': 12 * 1024**4}
        self.paid = 12 * 1024**4
        self.free = 4 * 1024**3
        self.raw = self.paid + self.free
        self.backfill = {'reserved_query_bytes': self.raw, 'updated_at': self.now.isoformat()}
        self.config_path = self.project / 'config/backfill.json'
        self.route_path = self.project / 'data/full_scope_query_routes.json'
        self.write(self.config_path, self.config)
        self.write(self.route_path, {'routes': {'retained': 'bound provider receipts'}})
        self.audit = {'ok': True, 'status': 'passed', 'finished_at': self.now.isoformat(),
                      'config_sha256': hashlib.sha256(self.config_path.read_bytes()).hexdigest(),
                      'budget': {'limit_usd': 80, 'configured_scan_byte_cap': self.paid,
                                 'reserved_and_known_billed_bytes': self.raw,
                                 'paid_or_unknown_reserved_bytes': self.paid, 'provider_verified_free_reserved_bytes': self.free,
                                 'free_classification': {'total_reserved_bytes_all_rows': self.raw,
                                     'paid_or_unknown_reserved_bytes': self.paid, 'verified_free_reserved_bytes': self.free,
                                     'verified_free_by_job': {'original_cloud_job': self.free},
                                     'route_registry_sha256': hashlib.sha256(self.route_path.read_bytes()).hexdigest()}}}

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def report(self, retain_audit=True):
        if retain_audit: self.write(self.project / 'data/collection_audit.json', self.audit)
        return health.budget_observation(self.project, self.config, self.backfill, self.now)

    def test_fresh_bound_audit_prices_paid_rows_and_preserves_raw_total(self):
        result = self.report()
        self.assertEqual(result['reserved_query_bytes'], self.raw)
        self.assertEqual(result['provider_verified_free_reserved_bytes'], self.free)
        self.assertEqual(result['conservative_known_reserved_usd'], 75)
        self.assertEqual(result['accounting_status'], 'fresh_retained_audit')
        self.assertFalse(result['is_invoice'])

    def test_raw_total_alone_never_labels_free_inclusive_bytes_as_paid_cost(self):
        result = self.report(False)
        self.assertEqual(result['reserved_query_bytes'], self.raw)
        self.assertIsNone(result['conservative_known_reserved_usd'])
        self.assertEqual(result['accounting_status'], 'raw_total_only')

    def test_stale_or_future_audit_cannot_price_current_ledger(self):
        for offset in (-2, 1):
            self.audit['finished_at'] = (self.now + timedelta(hours=offset)).isoformat()
            self.assertIsNone(self.report()['conservative_known_reserved_usd'])

    def test_config_hash_change_invalidates_old_estimate(self):
        self.write(self.config_path, {**self.config, 'changed_setting': True})
        self.assertIsNone(self.report()['conservative_known_reserved_usd'])

    def test_changed_route_registry_invalidates_free_exemption_display(self):
        self.write(self.route_path, {'routes': {'different': 'evidence'}})
        self.assertIsNone(self.report()['conservative_known_reserved_usd'])

    def test_mismatched_new_raw_total_invalidates_old_audit(self):
        self.backfill['reserved_query_bytes'] += 1
        self.assertIsNone(self.report()['conservative_known_reserved_usd'])

    def test_failed_audit_cannot_price_paid_or_free_bytes(self):
        self.audit['ok'] = False
        self.assertIsNone(self.report()['conservative_known_reserved_usd'])

    def test_invalid_free_arithmetic_cannot_price_current_ledger(self):
        self.audit['budget']['free_classification']['verified_free_by_job']['original_cloud_job'] -= 1
        self.assertIsNone(self.report()['conservative_known_reserved_usd'])

    def test_malformed_nested_budget_is_nonfatal_and_unverified(self):
        self.audit['budget'] = []
        self.assertIsNone(self.report()['conservative_known_reserved_usd'])


if __name__ == '__main__': unittest.main()
