"""Plans for richer download observations; no requests or paid queries here."""
import hashlib
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

INITIAL_CAPTURE = 'initial'
FINAL_CAPTURE = 'settled_v1'
FINALIZATION_LAG_DAYS = 2


def final_eligible_after(end):
    endpoint = date.fromisoformat(str(end))
    return datetime.combine(endpoint, datetime.min.time(), timezone.utc) + timedelta(days=FINALIZATION_LAG_DAYS)


def capture_kind(value):
    kind = value.get('capture_kind', INITIAL_CAPTURE)
    if kind not in {INITIAL_CAPTURE, FINAL_CAPTURE}:
        raise ValueError('Unsupported rich capture kind')
    if kind == FINAL_CAPTURE:
        if (value.get('finalization_lag_days') != FINALIZATION_LAG_DAYS
                or value.get('final_eligible_after') != final_eligible_after(value['end_exclusive']).isoformat()
                or value.get('use_query_cache') is not False):
            raise ValueError('Settled capture policy changed')
    return kind


def source_capture_time(folder, definition, receipt):
    """Bind maturity to provider query execution, never a later page download.

    Missing legacy provider metadata cannot establish settlement. Its raw
    coverage remains reusable, but model inputs wait for a verifiable refresh.
    """
    path = Path(folder) / 'cloud_job.json'
    if not path.is_file():
        return None
    job = json.loads(path.read_text())
    query = job.get('configuration', {}).get('query', {})
    stats = job.get('statistics', {})
    if (job.get('jobReference', {}).get('jobId') != receipt.get('cloud_job_id')
            or query.get('query') != definition.get('query')
            or query.get('queryParameters') != definition.get('query_parameters')
            or query.get('useLegacySql') is not False
            or job.get('status', {}).get('state') != 'DONE'
            or job.get('status', {}).get('errorResult')):
        raise ValueError('Provider capture identity differs from completed source receipt')
    if stats.get('startTime') is None:
        return None
    def stamp(value):
        if isinstance(value, bool) or not str(value).isdigit():
            raise ValueError('Invalid provider capture timestamp')
        return datetime.fromtimestamp(int(value) / 1000, timezone.utc)
    started = stamp(stats['startTime'])
    ended = stamp(stats.get('endTime'))
    created = stamp(stats.get('creationTime'))
    collected = datetime.fromisoformat(str(receipt['observed_at']).replace('Z', '+00:00'))
    if collected.tzinfo is None or not created <= started <= ended <= collected:
        raise ValueError('Provider execution and collection timestamps are inconsistent')
    if capture_kind(definition) == FINAL_CAPTURE:
        if query.get('useQueryCache') is not False or stats.get('query', {}).get('cacheHit') is True:
            raise ValueError('Settled source capture must bypass the query cache')
    elif stats.get('query', {}).get('cacheHit') is True:
        # The retained startTime belongs to the cache lookup. It cannot prove
        # when the provider snapshot underlying that cache was queried.
        return None
    return started


def plan(registry, start, end, *, capture_kind=INITIAL_CAPTURE):
    start, end = date.fromisoformat(start), date.fromisoformat(end)
    if not start < end:
        raise ValueError('Empty download interval')
    if capture_kind not in {INITIAL_CAPTURE, FINAL_CAPTURE}:
        raise ValueError('Unsupported rich capture kind')
    mapping = {tool['pypi_package']: tool['tool_id'] for tool in registry['tools']}
    if len(mapping) != len(registry['tools']):
        raise ValueError('Duplicate distribution mapping')
    sql = r'''SELECT project AS package, DATE(timestamp, 'UTC') AS date,
 file.version AS package_version, file.type AS artifact_type,
 REGEXP_EXTRACT(details.python, r'^([0-9]+\.[0-9]+)') AS python_major_minor,
 details.implementation.name AS python_implementation,
 details.system.name AS operating_system,
 details.installer.name AS installer,
 country_code,
 CASE WHEN details.ci IS TRUE THEN 'reported_true'
      WHEN details.ci IS FALSE THEN 'reported_false' ELSE 'unknown' END AS ci_report,
 http.status_code AS http_status,
 COUNT(*) AS logged_objects,
 COUNTIF(REGEXP_CONTAINS(file.filename, r'\.(whl|tar\.gz|zip)$')) AS downloads,
 COUNT(*) - COUNTIF(REGEXP_CONTAINS(file.filename, r'\.(whl|tar\.gz|zip)$')) AS excluded_requests
FROM `bigquery-public-data.pypi.file_downloads`
WHERE timestamp >= TIMESTAMP(@start_date, 'UTC')
  AND timestamp < TIMESTAMP(@end_date, 'UTC')
  AND project IN UNNEST(@packages)
GROUP BY package, date, package_version, artifact_type, python_major_minor,
 python_implementation, operating_system, installer, country_code, ci_report, http_status
ORDER BY date, package, package_version, artifact_type, python_major_minor,
 python_implementation, operating_system, installer, country_code, ci_report, http_status'''
    if capture_kind == FINAL_CAPTURE:
        # Keep SELECT first for the executor's read-only SQL guard. A distinct
        # deterministic identity prevents reusing the provisional cloud job.
        sql = sql.replace('SELECT ', 'SELECT /* radar capture final-v1 same artifact predicates */ ', 1)
    params = [
        {'name':'start_date','parameterType':{'type':'DATE'},'parameterValue':{'value':str(start)}},
        {'name':'end_date','parameterType':{'type':'DATE'},'parameterValue':{'value':str(end)}},
        {'name':'packages','parameterType':{'type':'ARRAY','arrayType':{'type':'STRING'}},
         'parameterValue':{'arrayValues':[{'value':v} for v in sorted(mapping)]}},
    ]
    result = {'source':'pypi_download_dimensions','query':sql,'query_parameters':params,
            'start':str(start),'end_exclusive':str(end),'package_to_tool':mapping,
            'row_grain':'package/day/version/environment/country/reported-CI/HTTP-status aggregate',
            'measurement':'Artifact requests with the original filename filter; not installations, people, retention, or a reliable CI detector.',
            'missing_dimension_policy':'Provider nulls are unknown, never interpreted as a real platform or non-CI use.',
            'query_sha256':hashlib.sha256(json.dumps({'query':sql,'parameters':params},sort_keys=True).encode()).hexdigest()}
    if capture_kind == FINAL_CAPTURE:
        result.update(capture_kind=FINAL_CAPTURE, finalization_lag_days=FINALIZATION_LAG_DAYS,
            final_eligible_after=final_eligible_after(str(end)).isoformat(), use_query_cache=False)
    return result
