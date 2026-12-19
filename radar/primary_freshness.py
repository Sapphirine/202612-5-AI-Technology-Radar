"""Identify completed retained primary inputs without queries or timestamp noise."""
from collections import Counter
from datetime import date
import fcntl
import hashlib
import json
from pathlib import Path
import re
import sys

PROFILE = 'retained_primary_sources_v1'


def source_signature(rows, registry_sha256, tool_ids):
    """Hash source bodies and coverage, not job IDs, retries or observed times."""
    if not re.fullmatch(r'[0-9a-f]{64}', registry_sha256):
        raise ValueError('Primary source fingerprint needs a valid registry hash')
    cohort=set(tool_ids)
    if not cohort or '__all__' in cohort:
        raise ValueError('Primary source fingerprint needs a nonempty cohort')
    fragments=set()
    for row in rows:
        source,tool=row['source'],row['tool_id']
        if source not in {'pypi','pypi_releases'} or tool not in cohort|{'__all__'}:
            raise ValueError('Primary source fragment differs from the frozen cohort')
        start,end=str(row['start_date']),str(row['end_date'])
        if date.fromisoformat(start)>=date.fromisoformat(end):
            raise ValueError('Invalid primary source coverage window')
        digest=row['sha256'];cursor=row['cursor']
        if not isinstance(digest,str) or not re.fullmatch(r'[0-9a-f]{64}',digest):
            raise ValueError('Invalid retained primary source body hash')
        if type(cursor) is not int or cursor<0:
            raise ValueError('Invalid retained primary source cursor')
        fragments.add((source,tool,start,end,cursor,digest))
    if not fragments:
        raise ValueError('No completed primary source evidence is retained')
    binding={'profile':PROFILE,'registry_sha256':registry_sha256,'fragments':sorted(fragments)}
    return {'profile':PROFILE,'sha256':hashlib.sha256(json.dumps(binding,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            'registry_sha256':registry_sha256,'unique_source_fragments':len(fragments),
            'source_fragments':dict(Counter(row[0] for row in fragments))}


def retained_primary_signature(project):
    """Read only DONE primary objects while holding the collection lock."""
    project=Path(project).resolve()
    config=json.loads((project/'config/backfill.json').read_text())
    data=Path(config.get('data_dir',project/'data')).expanduser().resolve()
    if not data.is_relative_to(project/'data'):
        raise ValueError('Primary source database leaves the project data directory')
    registry_path=project/'config/tools.study.json'
    registry_bytes=registry_path.read_bytes()
    tools=json.loads(registry_bytes)['tools']
    ids=[tool['tool_id'] for tool in tools]
    if len(ids)!=len(set(ids)):
        raise ValueError('Duplicate primary source cohort IDs')
    sys.path.insert(0,str(project/'duckdb'))
    from query import connect
    with (data/'.pilot-collection.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Collection metadata is busy, keeping the prior verified primary')
        try:
            with connect(read_only=True,data_dir=data) as con:
                result=con.execute("""SELECT j.source,j.tool_id,j.start_date,j.end_date,o.cursor,o.sha256
                    FROM backfill.jobs j JOIN backfill.objects o USING(job_id)
                    WHERE j.state='done' AND j.source IN ('pypi','pypi_releases') AND o.source=j.source
                    AND (j.tool_id='__all__' OR j.tool_id IN (SELECT UNNEST(?)))
                    LIMIT 100001""",[ids])
                fields=[column[0] for column in result.description]
                rows=[dict(zip(fields,row)) for row in result.fetchall()]
            if len(rows)>100000:
                raise ValueError('Primary metadata exceeds its bounded fingerprint limit')
            if registry_path.read_bytes()!=registry_bytes:
                raise ValueError('Primary cohort changed while reading collection evidence')
            return source_signature(rows,hashlib.sha256(registry_bytes).hexdigest(),ids)
        finally:
            fcntl.flock(lock,fcntl.LOCK_UN)
