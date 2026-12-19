"""Offline invariants for compact distributed weekly aggregation."""
from copy import deepcopy
from datetime import date, datetime
import hashlib
import json
import math
import unittest

from distributed_weekly_core import METRICS, aggregate_partition, canonical_digest, merge_partials, normalize_record


def records():
    return [['tool', '2026-11-' + str(day).zfill(2), 2, 3, 1] for day in range(2, 9)]


class DistributedWeeklyCore(unittest.TestCase):
    def rebind(self, packet):
        packet['partial_sha256'] = canonical_digest(packet['partials'])
        return packet

    def test_digest_exact_canonical_unicode_encoding(self):
        value = {'z': [1, None], 'é': '工具'}
        expected = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        self.assertEqual(canonical_digest(value), expected)
        self.assertEqual(canonical_digest(value), canonical_digest({'é': '工具', 'z': [1, None]}))
        with self.assertRaises(ValueError): canonical_digest(float('nan'))

    def test_codec_mapping_sequence_dates_and_nonfinite_nulls(self):
        row = {'tool_id': '工具', 'date': date(2026, 11, 2), **dict(zip(METRICS, [1, None, float('inf')]))}
        expected = ['工具', '2026-11-02', 1.0, None, None]
        self.assertEqual(normalize_record(row), expected); self.assertEqual(normalize_record(expected), expected)
        for value in [float('nan'), float('inf'), float('-inf')]:
            self.assertIsNone(normalize_record(['tool', '2026-11-02', value, 0, 0])[2])

    def test_bad_tools_dates_and_counts_rejected(self):
        valid = ['tool', '2026-11-02', 1, 2, 3]
        for index, value in [(0, None), (0, ''), (0, ' tool '), (0, True), (1, '2026-11-32'),
                             (1, '2026-1-2'), (1, datetime(2026, 11, 2)), (1, True),
                             (2, True), (2, '3'), (2, -1), (2, {}), (2, 10 ** 400)]:
            with self.subTest(index=index, value=str(value)[:20]):
                row = valid.copy(); row[index] = value
                with self.assertRaises(ValueError): normalize_record(row)
        with self.assertRaises(ValueError): normalize_record({'tool_id': 'tool'})

    def test_complete_week_aggregates_real_rows_across_shards(self):
        rows = records(); packets = [aggregate_partition(1, rows[3:]), aggregate_partition(0, iter(rows[:3]))]
        weekly, diagnostics = merge_partials(packets)
        row = weekly[0]
        self.assertEqual(row['week_start'], '2026-11-02')
        self.assertEqual([row[name] for name in METRICS], [14, 21, 7])
        self.assertEqual(row['daily_rows'], 7); self.assertEqual(row['distinct_days'], 7)
        self.assertEqual(diagnostics['input_rows'], 7); self.assertEqual(diagnostics['duplicate_excess_rows'], 0)
        self.assertEqual(merge_partials(reversed(packets)), (weekly, diagnostics))

    def test_sunday_monday_and_partial_week_boundaries(self):
        rows = [['tool', day, 1, 1, 1] for day in ['2026-11-01', '2026-11-02', '2026-11-09']]
        weekly, _ = merge_partials([aggregate_partition(0, rows)])
        self.assertEqual([row['week_start'] for row in weekly], ['2026-10-26', '2026-11-02', '2026-11-09'])
        self.assertTrue(all(row[name] is None for row in weekly for name in METRICS))

    def test_metric_null_completeness_is_independent(self):
        rows = records(); rows[2][3] = float('nan'); rows[4][4] = float('-inf')
        weekly, _ = merge_partials([aggregate_partition(0, rows)])
        row = weekly[0]
        self.assertEqual(row['dl_downloads'], 14)
        self.assertIsNone(row['observed_gh_event_count']); self.assertIsNone(row['release_count'])
        self.assertEqual(row['observed_gh_event_count_days'], 6); self.assertEqual(row['release_count_days'], 6)

    def test_all_null_gh_never_becomes_zero(self):
        rows = records()
        for row in rows: row[3] = None
        weekly, _ = merge_partials([aggregate_partition(0, rows)])
        self.assertEqual(weekly[0]['dl_downloads'], 14)
        self.assertIsNone(weekly[0]['observed_gh_event_count'])
        self.assertEqual(weekly[0]['observed_gh_event_count_days'], 0)

    def test_cross_partition_duplicates_use_union_not_sum_of_distinct_counts(self):
        rows = records()
        weekly, diagnostics = merge_partials([aggregate_partition(0, rows[:4]), aggregate_partition(1, rows[3:])])
        self.assertEqual(weekly[0]['daily_rows'], 8); self.assertEqual(weekly[0]['distinct_days'], 7)
        self.assertEqual(diagnostics['duplicate_excess_rows'], 1)
        self.assertTrue(all(weekly[0][metric] is None for metric in METRICS))
        # Seven rows can still have six distinct dates; neither count certifies a week alone.
        weekly, diagnostics = merge_partials([aggregate_partition(0, rows[:3]), aggregate_partition(1, rows[2:6])])
        self.assertEqual(weekly[0]['daily_rows'], 7); self.assertEqual(weekly[0]['distinct_days'], 6)
        self.assertEqual(diagnostics['duplicate_excess_rows'], 1)
        self.assertIsNone(weekly[0]['dl_downloads'])

    def test_partition_and_partial_hashes_bind_normalized_inputs(self):
        rows = records(); packet = aggregate_partition(0, rows)
        self.assertEqual(packet['input_sha256'], canonical_digest([normalize_record(row) for row in rows]))
        changed = deepcopy(rows); changed[0][2] += 1
        self.assertNotEqual(aggregate_partition(0, changed)['input_sha256'], packet['input_sha256'])
        corrupted = deepcopy(packet); corrupted['partials'][0][5][0] += 1
        with self.assertRaisesRegex(ValueError, 'checksum'): merge_partials([corrupted])
        corrupted = deepcopy(packet); corrupted['input_sha256'] = 'not a digest'
        with self.assertRaisesRegex(ValueError, 'input checksum'): merge_partials([corrupted])

    def test_malformed_rebound_partial_still_fails_structural_checks(self):
        packet = aggregate_partition(0, records())
        for field, value in [(1, '2026-11-03'), (2, True), (3, ['2026-11-02', '2026-11-02']),
                             (3, ['2026-11-09']), (4, [8, 7, 7]), (4, [0, 7, 7]), (5, [-1, 21, 7]),
                             (5, [True, 21, 7])]:
            with self.subTest(field=field, value=value):
                corrupted = deepcopy(packet); corrupted['partials'][0][field] = value; self.rebind(corrupted)
                with self.assertRaises(ValueError): merge_partials([corrupted])

    def test_repeated_partition_or_partial_and_row_accounting_rejected(self):
        packet = aggregate_partition(0, records())
        with self.assertRaisesRegex(ValueError, 'Repeated partition'): merge_partials([packet, packet])
        corrupted = deepcopy(packet); corrupted['partials'] *= 2; self.rebind(corrupted)
        with self.assertRaisesRegex(ValueError, 'Repeated partial'): merge_partials([corrupted])
        corrupted = deepcopy(packet); corrupted['rows'] += 1
        with self.assertRaisesRegex(ValueError, 'row accounting'): merge_partials([corrupted])
        with self.assertRaises(ValueError): aggregate_partition(True, records())

    def test_empty_partitions_and_deterministic_tool_order(self):
        empty = aggregate_partition(3, [])
        weekly, diagnostics = merge_partials([empty])
        self.assertEqual(weekly, []); self.assertEqual(diagnostics['input_rows'], 0)
        rows = records(); other = [["another", *row[1:]] for row in rows]
        weekly, _ = merge_partials([aggregate_partition(1, list(reversed(rows)) + other), empty])
        self.assertEqual([row['tool_id'] for row in weekly], ['another', 'tool'])


if __name__ == '__main__': unittest.main()
