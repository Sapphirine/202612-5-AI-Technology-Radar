"""Small deterministic weekly aggregation shared by the driver and executors."""
from collections.abc import Mapping
from datetime import date, datetime, timedelta
import hashlib
import json
import math
import re

METRICS = ('dl_downloads', 'observed_gh_event_count', 'release_count')


def canonical_digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'),
                     ensure_ascii=False, allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def _day(value):
    if isinstance(value, datetime):
        raise ValueError('Date must have day precision')
    if type(value) is date:
        return value
    if not isinstance(value, str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
        raise ValueError('Expected an ISO calendar date')
    return date.fromisoformat(value)


def _tool(value):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError('Expected a nonempty canonical tool string')
    return value


def _count(value, allow_missing=True):
    if value is None and allow_missing:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('Expected a numeric count')
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError('Count exceeds the finite numeric range') from error
    if not math.isfinite(number):
        if allow_missing and isinstance(value, float):
            return None
        raise ValueError('Expected a finite count')
    if number < 0:
        raise ValueError('Negative counts are invalid')
    return number


def _integer(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError('Expected an integer at or above ' + str(minimum))
    return value


def normalize_record(row):
    if isinstance(row, Mapping):
        try:
            values = [row['tool_id'], row['date'], *[row[name] for name in METRICS]]
        except KeyError as error:
            raise ValueError('Daily record is missing a required column') from error
    elif isinstance(row, (list, tuple)) and len(row) == 5:
        values = row
    else:
        raise ValueError('Expected a daily mapping or five-value sequence')
    return [_tool(values[0]), _day(values[1]).isoformat(), *[_count(x) for x in values[2:]]]


def aggregate_partition(shard_id, records):
    shard_id = _integer(shard_id)
    normalized = [normalize_record(row) for row in records]
    groups = {}
    for tool, text, *values in normalized:
        day = _day(text); monday = (day - timedelta(days=day.weekday())).isoformat()
        group = groups.setdefault((tool, monday), [0, set(), [0, 0, 0], [0.0, 0.0, 0.0]])
        group[0] += 1; group[1].add(text)
        for index, value in enumerate(values):
            if value is not None:
                group[2][index] += 1
                group[3][index] = _count(group[3][index] + value, allow_missing=False)
    partials = [[tool, monday, group[0], sorted(group[1]), group[2], group[3]]
                for (tool, monday), group in sorted(groups.items())]
    return {'partition': shard_id, 'rows': len(normalized),
            'input_sha256': canonical_digest(normalized), 'partials': partials,
            'partial_sha256': canonical_digest(partials)}


def merge_partials(packets):
    """Verify partial integrity; the driver separately binds expected input SHAs."""
    groups, partitions, input_hashes = {}, set(), {}
    input_rows = 0
    for packet in packets:
        if not isinstance(packet, Mapping):
            raise ValueError('Expected a partition packet')
        shard = _integer(packet.get('partition'))
        if shard in partitions:
            raise ValueError('Repeated partition ID')
        partitions.add(shard)
        rows = _integer(packet.get('rows'))
        digest = packet.get('input_sha256')
        if not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
            raise ValueError('Invalid partition input checksum')
        input_hashes[str(shard)] = digest
        partials = packet.get('partials')
        if not isinstance(partials, list) or packet.get('partial_sha256') != canonical_digest(partials):
            raise ValueError('Partition partial checksum differs')
        seen, partial_rows = set(), 0
        for partial in partials:
            if not isinstance(partial, list) or len(partial) != 6:
                raise ValueError('Invalid partial layout')
            tool, monday, count, dates, nonnull, sums = partial
            tool = _tool(tool); anchor = _day(monday)
            if anchor.weekday() != 0:
                raise ValueError('Partial week is not a Monday')
            key = (tool, anchor.isoformat())
            if key in seen:
                raise ValueError('Repeated partial tool/week key')
            seen.add(key); count = _integer(count, minimum=1)
            if (not isinstance(dates, list) or not dates or any(not isinstance(x, str) for x in dates)
                    or dates != sorted(set(dates)) or len(dates) > count):
                raise ValueError('Invalid unique partial dates')
            if any(not 0 <= (_day(day) - anchor).days < 7 for day in dates):
                raise ValueError('Partial date outside its week')
            if not isinstance(nonnull, list) or not isinstance(sums, list) or len(nonnull) != 3 or len(sums) != 3:
                raise ValueError('Partial metric width differs')
            nonnull = [_integer(value) for value in nonnull]
            sums = [_count(value, allow_missing=False) for value in sums]
            if any(value > count for value in nonnull) or any(n == 0 and s != 0 for n, s in zip(nonnull, sums)):
                raise ValueError('Partial count/sum accounting differs')
            group = groups.setdefault(key, [0, set(), [0, 0, 0], [[], [], []]])
            group[0] += count; group[1].update(dates)
            for index in range(3):
                group[2][index] += nonnull[index]; group[3][index].append(sums[index])
            partial_rows += count
        if partial_rows != rows:
            raise ValueError('Partition row accounting differs')
        input_rows += rows
    weekly, duplicate_rows, unique_dates = [], 0, 0
    for (tool, monday), (count, dates, nonnull, sums) in sorted(groups.items()):
        distinct = len(dates); duplicate_rows += count - distinct; unique_dates += distinct
        row = {'tool_id': tool, 'week_start': monday, 'daily_rows': count, 'distinct_days': distinct}
        for index, metric in enumerate(METRICS):
            total = _count(math.fsum(sorted(sums[index])), allow_missing=False)
            row[metric] = total if count == distinct == 7 and nonnull[index] == 7 else None
            row[metric + '_days'] = nonnull[index]
        weekly.append(row)
    return weekly, {'partition_count': len(partitions), 'input_rows': input_rows,
                    'weekly_rows': len(weekly), 'unique_tool_dates': unique_dates,
                    'duplicate_excess_rows': duplicate_rows,
                    'partition_input_sha256': dict(sorted(input_hashes.items(), key=lambda item: int(item[0])))}
