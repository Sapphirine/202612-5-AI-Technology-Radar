"""Compact, hash-bound daily context from an immutable validated primary run.

This exporter reads already collected data. It never fetches sources, fits a
model or alters forecast inputs. Counts remain artifact requests, not users.
"""
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import re

PROFILE = 'validated_daily_activity_v1'
MAX_JSON_BYTES = 1024 * 1024
MAX_SOURCE_BYTES = 256 * 1024**2
MAX_SOURCE_ROWS = 1_000_000
MAX_TOOLS = 100
MAX_DAYS = 14
UTC = timezone.utc
HASH = re.compile(r'^[0-9a-f]{64}$')
ID = re.compile(r'^[A-Za-z0-9_.-]{1,100}$')
STATUS = re.compile(r'^[a-z][a-z0-9_]{0,99}$')
MEASUREMENT = 'PyPI artifact requests in the validated primary daily inputs'
MISSING_POLICY = 'Unknown counts stay NULL. An observed zero is a returned zero count.'


class DailyActivityError(ValueError):
    pass


def _now(value=None):
    if value is None:
        return datetime.now(UTC)
    if isinstance(value, datetime):
        result = value
    else:
        try:
            result = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
        except (ValueError, TypeError) as error:
            raise DailyActivityError('Invalid UTC timestamp') from error
    if result.tzinfo is None:
        raise DailyActivityError('UTC timestamps must include a timezone')
    return result.astimezone(UTC)


def _day(value):
    try:
        if isinstance(value, datetime):
            if value.tzinfo is not None:
                value = value.astimezone(UTC)
            return value.date()
        if isinstance(value, date):
            return value
        parsed = date.fromisoformat(str(value))
        if str(value) != parsed.isoformat():
            raise ValueError()
        return parsed
    except (ValueError, TypeError) as error:
        raise DailyActivityError('Invalid UTC calendar date') from error


def _decode(raw):
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise DailyActivityError('Duplicate JSON key')
            out[key] = value
        return out
    def invalid(value):
        raise DailyActivityError('Nonfinite JSON values are not allowed')
    try:
        body = json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)
    except (ValueError, UnicodeError) as error:
        raise DailyActivityError('Invalid daily activity JSON') from error
    if not isinstance(body, dict):
        raise DailyActivityError('Daily activity must be a JSON object')
    return body


def _read_json(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > MAX_JSON_BYTES:
        raise DailyActivityError('Missing or oversized daily context input')
    return _decode(path.read_bytes())


def _signature(path):
    stat = Path(path).stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _sha(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > MAX_SOURCE_BYTES:
        raise DailyActivityError('Missing or oversized published source')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def _expected(manifest, name):
    value = manifest.get('files', {}).get(name)
    value = value.get('sha256') if isinstance(value, dict) else value
    if not isinstance(value, str) or not HASH.fullmatch(value):
        raise DailyActivityError('Published source is not checksum bound')
    return value


def content_sha256(payload):
    """A heartbeat export time alone must not look like new source data."""
    core = {key: value for key, value in payload.items()
            if key not in {'generated_at', 'content_sha256'}}
    raw = json.dumps(core, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def build_daily_activity(primary_dir, *, now=None, days=14):
    import pyarrow.parquet as pq
    if type(days) is not int or not 1 <= days <= MAX_DAYS:
        raise DailyActivityError('Daily context window must be 1 to 14 days')
    current = _now(now)
    root = Path(primary_dir).resolve(strict=True)
    names = ['study_manifest.json', 'daily_normalized.parquet', 'tools.study.json']
    for name in names:
        path = root / name
        if path.is_symlink() or not path.resolve(strict=True).is_relative_to(root):
            raise DailyActivityError('Published daily source escapes its run')
    before = {name: _signature(root / name) for name in names}
    manifest = _read_json(root / 'study_manifest.json')
    if manifest.get('status') != 'validated_primary' or manifest.get('profile') != 'validated_primary':
        raise DailyActivityError('Daily context requires a validated primary run')
    if not isinstance(manifest.get('as_of'), str):
        raise DailyActivityError('Primary data endpoint is missing')
    endpoint = _now(manifest['as_of'])
    if endpoint != endpoint.replace(hour=0, minute=0, second=0, microsecond=0) or endpoint > current:
        raise DailyActivityError('Invalid or future exclusive primary data endpoint')
    daily_hash = _sha(root / 'daily_normalized.parquet')
    cohort_hash = _sha(root / 'tools.study.json')
    if daily_hash != _expected(manifest, 'daily_normalized.parquet') or cohort_hash != _expected(manifest, 'tools.study.json'):
        raise DailyActivityError('Published daily/cohort checksum mismatch')
    catalog = _read_json(root / 'tools.study.json').get('tools')
    if not isinstance(catalog, list) or not 1 <= len(catalog) <= MAX_TOOLS:
        raise DailyActivityError('Invalid published tool cohort')
    tools = []
    for tool in catalog:
        tool_id = tool.get('tool_id')
        name = tool.get('name')
        if not isinstance(tool_id, str) or not ID.fullmatch(tool_id) or not isinstance(name, str) or not 0 < len(name) <= 120:
            raise DailyActivityError('Invalid published tool identity')
        tools.append({'tool_id': tool_id, 'name': name})
    tools.sort(key=lambda row: row['tool_id'])
    ids = {row['tool_id'] for row in tools}
    if len(ids) != len(tools):
        raise DailyActivityError('Duplicate published tool identity')
    source = pq.ParquetFile(root / 'daily_normalized.parquet')
    if not 0 < source.metadata.num_rows <= MAX_SOURCE_ROWS:
        raise DailyActivityError('Published daily row bound exceeded')
    columns = ['tool_id', 'date', 'dl_downloads']
    has_status = 'dl_observation_status' in source.schema.names
    if has_status:
        columns.append('dl_observation_status')
    records = {}
    last = None
    for batch in source.iter_batches(batch_size=4096, columns=columns):
        for raw in batch.to_pylist():
            tool = raw['tool_id']
            day = _day(raw['date'])
            if tool not in ids or day >= endpoint.date():
                raise DailyActivityError('Daily row is outside the published cohort or endpoint')
            key = tool, day
            if key in records:
                raise DailyActivityError('Duplicate published tool/date')
            count = raw['dl_downloads']
            if count is not None:
                if type(count) not in {int, float} or not math.isfinite(count) or count < 0 or count != math.floor(count):
                    raise DailyActivityError('Invalid published artifact-request count')
                count = int(count)
            status = raw.get('dl_observation_status', 'not_reported')
            if status is None:
                status = 'not_reported'
            if not isinstance(status, str) or not STATUS.fullmatch(status):
                raise DailyActivityError('Invalid daily observation status')
            records[key] = (count, status)
            last = day if last is None else max(last, day)
    if last is None:
        raise DailyActivityError('Published daily source has no rows')
    first = last - timedelta(days=days - 1)
    rows = []
    complete = []
    for offset in range(days):
        day = first + timedelta(days=offset)
        observed = 0
        for tool in sorted(ids):
            count, status = records.get((tool, day), (None, 'missing_published_row'))
            rows.append({'tool_id': tool, 'date': day.isoformat(), 'downloads': count,
                'observed': count is not None, 'observation_status': status})
            observed += count is not None
        if observed == len(tools):
            complete.append(day)
    if before != {name: _signature(root / name) for name in names}:
        raise DailyActivityError('Published source changed during export')
    payload = {'schema_version': 1, 'profile': PROFILE, 'timezone': 'UTC',
        'generated_at': current.isoformat(), 'primary_as_of_exclusive': endpoint.isoformat(),
        'available_through': complete[-1].isoformat() if complete else None,
        'window_start': first.isoformat(), 'window_end': last.isoformat(),
        'days': days, 'complete_cohort_days': len(complete), 'tools': tools, 'rows': rows,
        'source_binding': {'manifest_sha256': _sha(root / 'study_manifest.json'),
            'daily_sha256': daily_hash, 'cohort_sha256': cohort_hash},
        'measurement': MEASUREMENT,
        'missing_policy': MISSING_POLICY,
        'context_only': True, 'model_input': False}
    payload['content_sha256'] = content_sha256(payload)
    return validate_daily_activity(payload, now=current)


def validate_daily_activity(payload, *, now=None):
    if not isinstance(payload, dict) or payload.get('schema_version') != 1 or type(payload.get('schema_version')) is not int or payload.get('profile') != PROFILE:
        raise DailyActivityError('Unsupported daily activity profile')
    keys = {'schema_version', 'profile', 'timezone', 'generated_at', 'primary_as_of_exclusive',
        'available_through', 'window_start', 'window_end', 'days', 'complete_cohort_days',
        'tools', 'rows', 'source_binding', 'measurement', 'missing_policy', 'context_only',
        'model_input', 'content_sha256'}
    if set(payload) != keys or payload['timezone'] != 'UTC' or payload['context_only'] is not True or payload['model_input'] is not False:
        raise DailyActivityError('Daily context schema or role differs')
    current = _now(now)
    if not isinstance(payload['generated_at'], str) or not isinstance(payload['primary_as_of_exclusive'], str):
        raise DailyActivityError('Daily timestamps must be reported')
    generated, endpoint = _now(payload['generated_at']), _now(payload['primary_as_of_exclusive'])
    if (generated > current + timedelta(minutes=5) or endpoint > generated
            or endpoint != endpoint.replace(hour=0, minute=0, second=0, microsecond=0)):
        raise DailyActivityError('Daily source/export timestamp is in the future')
    first, last = _day(payload['window_start']), _day(payload['window_end'])
    days = payload['days']
    if type(days) is not int or not 1 <= days <= MAX_DAYS or (last - first).days + 1 != days or last >= endpoint.date():
        raise DailyActivityError('Daily context date window differs')
    tools = payload['tools']
    if not isinstance(tools, list) or not 1 <= len(tools) <= MAX_TOOLS:
        raise DailyActivityError('Invalid daily context cohort')
    ids = []
    for tool in tools:
        if not isinstance(tool, dict) or set(tool) != {'tool_id', 'name'} or not isinstance(tool['tool_id'], str) or not ID.fullmatch(tool['tool_id']) or not isinstance(tool['name'], str) or not 0 < len(tool['name']) <= 120:
            raise DailyActivityError('Invalid daily context tool')
        ids.append(tool['tool_id'])
    if ids != sorted(set(ids)):
        raise DailyActivityError('Daily cohort order or identity differs')
    rows = payload['rows']
    if not isinstance(rows, list) or len(rows) != len(ids) * days:
        raise DailyActivityError('Incomplete daily context grid')
    expected = [(tool, first + timedelta(days=offset)) for offset in range(days) for tool in ids]
    by_date = {}
    for row, (tool, day) in zip(rows, expected):
        if not isinstance(row, dict) or set(row) != {'tool_id', 'date', 'downloads', 'observed', 'observation_status'} or row['tool_id'] != tool or row['date'] != day.isoformat():
            raise DailyActivityError('Daily row keys/order differ')
        count = row['downloads']
        if count is not None and (type(count) is not int or count < 0):
            raise DailyActivityError('Invalid daily count')
        if type(row['observed']) is not bool or row['observed'] != (count is not None):
            raise DailyActivityError('Daily NULL semantics differ')
        if not isinstance(row['observation_status'], str) or not STATUS.fullmatch(row['observation_status']):
            raise DailyActivityError('Invalid daily observation status')
        by_date.setdefault(day, 0)
        by_date[day] += count is not None
    complete = [day for day, count in by_date.items() if count == len(ids)]
    available = complete[-1].isoformat() if complete else None
    if payload['available_through'] != available or type(payload['complete_cohort_days']) is not int or payload['complete_cohort_days'] != len(complete):
        raise DailyActivityError('Daily coverage summary differs')
    binding = payload['source_binding']
    if not isinstance(binding, dict) or set(binding) != {'manifest_sha256', 'daily_sha256', 'cohort_sha256'} or not all(isinstance(value, str) and HASH.fullmatch(value) for value in binding.values()):
        raise DailyActivityError('Daily source checksum bindings differ')
    if payload['measurement'] != MEASUREMENT or payload['missing_policy'] != MISSING_POLICY:
        raise DailyActivityError('Daily semantics must be reported')
    if not isinstance(payload['content_sha256'], str) or not HASH.fullmatch(payload['content_sha256']) or payload['content_sha256'] != content_sha256(payload):
        raise DailyActivityError('Daily content checksum differs')
    return payload


def load_daily_activity(path, *, now=None):
    return validate_daily_activity(_read_json(path), now=now)
