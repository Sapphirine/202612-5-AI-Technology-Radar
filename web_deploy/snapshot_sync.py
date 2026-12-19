"""Bounded dashboard-only replication. No provider access or model loading.

The c0 exporter pins published directories and copies only explicit UI inputs.
The c2 receiver accepts one hash-bound stream, validates it, then atomically
advances one serving pointer. Failed transfers never replace the last good copy.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import argparse
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tarfile
import tempfile
import uuid

PROFILE = 'radar_web_mirror_v1'
MANIFEST = 'mirror_manifest.json'
MAX_FILE = 64 * 1024**2
MAX_TOTAL = 128 * 1024**2
MAX_FILES = 96
MAX_MANIFEST = 128 * 1024
MIN_FREE = 1024**3
STUDY_FILES = {'weekly_features.parquet', 'predictions.parquet', 'latest_forecasts.parquet',
               'forecasts.parquet', 'metrics.json', 'study_status.json', 'data_quality.json',
               'source_ablation_metrics.json', 'study_manifest.json'}
SUPPLEMENTARY = {
    'git': ('github_git_history/latest', 'manifest.json', 'weekly_git_history.csv'),
    'stars': ('github_direct_stars/backfill', 'collection_manifest.json', 'github_direct_stars_weekly.csv'),
}
RADAR_FILES = {'bundle_manifest.json', 'full_scope_weekly.parquet',
               'weekly_dimension_composition.parquet', 'weekly_features.parquet',
               'predictions.parquet', 'latest_forecasts.parquet', 'model_features.parquet',
               'metrics.json', 'study_status.json', 'data_quality.json', 'source_coverage.json',
               'model_config.json', 'pipeline_health.json', 'integrated_quality.json',
               'tools.study.json', 'data_dictionary.json', 'model_metadata.json',
               'forecast_status.json', 'source_quality.json', 'download_dimension_quality.json',
               'model_status.json', 'model_manifest.json', 'folds.json', 'selection.json',
               'feature_groups.json', 'protocol.json', 'model_provenance.json',
               'supplementary_star_api_calendar.csv', 'supplementary_depsdev_current.csv', 'metrics.csv'}
RESEARCH_FILES = {'lab_manifest.json', 'evidence_catalog.json', 'attention_gap_weekly.json',
                  'latest_evidence.json', 'benchmark.json', 'secondary_study.json',
                  'native_forecast.json', 'native_quality.json'}


class MirrorError(ValueError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def stamp(value):
    try:
        value = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
        if value.tzinfo is None:
            raise ValueError()
        return value.astimezone(timezone.utc)
    except (TypeError, ValueError) as error:
        raise MirrorError('Invalid mirror timestamp') from error


def decode(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise MirrorError('Duplicate JSON key')
            result[key] = value
        return result
    def constant(value):
        raise MirrorError('Nonfinite JSON value')
    try:
        value = json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
    except (UnicodeError, ValueError) as error:
        raise MirrorError('Invalid mirror JSON') from error
    if not isinstance(value, dict):
        raise MirrorError('Expected a JSON object')
    return value


def raw_json(path, maximum=MAX_MANIFEST):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > maximum:
        raise MirrorError('Missing or oversized JSON input')
    return decode(path.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def signature(path):
    s = Path(path).stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def safe_name(name):
    if not isinstance(name, str) or '\\' in name or '\x00' in name:
        raise MirrorError('Invalid mirror member path')
    p = PurePosixPath(name)
    if p.is_absolute() or str(p) != name or any(x in {'', '.', '..'} for x in name.split('/')):
        raise MirrorError('Noncanonical mirror member path')
    if name in {'health.json', 'state.json', 'daily_activity.json'}:
        return name
    if len(p.parts) == 2 and p.parts[0] in {'radar', 'research', 'study'}:
        allowed = {'radar': RADAR_FILES, 'research': RESEARCH_FILES, 'study': STUDY_FILES}[p.parts[0]]
        if p.parts[1] not in allowed:
            raise MirrorError('Input filename is outside dashboard allowlist')
        return name
    for rel, manifest, csv in SUPPLEMENTARY.values():
        if name in {'supplementary/' + rel + '/' + x for x in [manifest, csv]}:
            return name
    raise MirrorError('Member is outside dashboard allowlist')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    temporary = path.with_name('.' + path.name + '.' + uuid.uuid4().hex)
    with temporary.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def copy_bound(source_root, name, output, expected=None):
    path = source_root / name
    # Published manifests may contain metadata paths, but only contained files
    # are ever opened. Symlinked input payloads are deliberately refused.
    if path.is_symlink() or not path.resolve(strict=True).is_relative_to(source_root):
        raise MirrorError('Source input escapes published directory')
    before = signature(path)
    if not 0 < before[2] <= MAX_FILE:
        raise MirrorError('Source file exceeds web capacity guard')
    output.parent.mkdir(parents=True, exist_ok=True)
    with path.open('rb') as src, output.open('xb') as dst:
        copied = 0
        for block in iter(lambda: src.read(1024**2), b''):
            copied += len(block)
            if copied > before[2]:
                raise MirrorError('Source grew while reading')
            dst.write(block)
    receipt = {'bytes': copied, 'sha256': sha(output)}
    if signature(path) != before or copied != before[2]:
        raise MirrorError('Source changed while reading')
    if expected is not None and receipt != expected:
        raise MirrorError('Source payload differs from published receipt')
    return receipt


def bound_group(source, destination, manifest_name):
    raw = source / manifest_name
    before = signature(raw)
    manifest = raw_json(raw)
    receipts = manifest.get('files')
    if not isinstance(receipts, dict) or not receipts or len(receipts) > 32:
        raise MirrorError('Invalid published file inventory')
    for name, expected in receipts.items():
        if Path(name).name != name or not isinstance(expected, dict):
            raise MirrorError('Invalid published file path or receipt')
        copy_bound(source, name, destination / name, {k: expected[k] for k in ['bytes', 'sha256']})
    copy_bound(source, manifest_name, destination / manifest_name)
    if signature(raw) != before:
        raise MirrorError('Published manifest changed during copy')
    return manifest


def validate_release(root):
    """Use the same semantic/hash validators as the serving application."""
    from radar.data_access import load_bundle
    from radar.lab_access import load_research_bundle
    bundle = load_bundle(root / 'radar')
    research = load_research_bundle(root / 'research', bundle['manifest']['cohort']['tool_ids'])
    # The old primary study is an explicit fallback only. Its existing loader
    # preserves the quality gate and refuses to claim invalid model readiness.
    for name in ['weekly_features.parquet', 'predictions.parquet', 'metrics.json',
                 'study_status.json', 'data_quality.json']:
        if not (root / 'study' / name).is_file():
            raise MirrorError('Primary fallback input is absent')
    fallback = raw_json(root / 'study/study_manifest.json')
    for path in (root / 'study').iterdir():
        if path.name != 'study_manifest.json' and sha(path) != fallback.get('files', {}).get(path.name):
            raise MirrorError('Primary fallback file differs from its source manifest')
    # Supplementary CSVs are independently hash-bound, never primary features.
    for kind, (rel, manifest_name, csv_name) in SUPPLEMENTARY.items():
        directory = root / 'supplementary' / rel
        if not directory.exists():
            continue
        body = raw_json(directory / manifest_name, 2 * 1024**2)
        expected = body.get('files', {}).get(csv_name) if kind == 'git' else body.get('weekly_csv_sha256')
        if not isinstance(expected, str) or sha(directory / csv_name) != expected:
            raise MirrorError('Supplementary CSV hash differs from its source manifest')
    health = raw_json(root / 'health.json', 2 * 1024**2)
    # Do not replace source timestamps with transfer time. Existing UI freshness
    # handling will show stale/unknown monitoring if synchronization stops.
    health_time = health.get('updated_at') or health.get('generated_at')
    stamp(health_time)
    result = {'radar_run_id': bundle['run_id'],
            'research_generated_at': research['manifest']['generated_at'],
            'health_updated_at': health_time,
            'tool_count': len(bundle['manifest']['cohort']['tool_ids'])}
    daily_path = root / 'daily_activity.json'
    if daily_path.exists():
        from radar.daily_activity import load_daily_activity
        daily = load_daily_activity(daily_path)
        if {row['tool_id'] for row in daily['tools']} != set(bundle['manifest']['cohort']['tool_ids']):
            raise MirrorError('Daily activity and forecast cohorts differ')
        binding = daily['source_binding']
        if (binding['manifest_sha256'] != sha(root / 'study/study_manifest.json')
                or binding['daily_sha256'] != fallback.get('files', {}).get('daily_normalized.parquet')
                or binding['cohort_sha256'] != fallback.get('files', {}).get('tools.study.json')):
            raise MirrorError('Daily activity does not bind to the mirrored primary source')
        result.update(daily_available_through=daily['available_through'],
                      daily_content_sha256=daily['content_sha256'])
    return result


def build_export(project, destination):
    project = Path(project).resolve(strict=True)
    destination = Path(destination)
    if destination.exists():
        raise MirrorError('Export destination already exists')
    destination.mkdir(parents=True)
    data = project / 'data'
    # Resolve each independently published stream exactly once. They retain
    # their distinct original dates and are not asserted to share a vintage.
    radar = (data / 'radar/latest').resolve(strict=True)
    research = (data / 'research_lab/latest').resolve(strict=True)
    study = (data / 'study/latest').resolve(strict=True)
    radar_manifest = bound_group(radar, destination / 'radar', 'bundle_manifest.json')
    research_manifest = bound_group(research, destination / 'research', 'lab_manifest.json')
    for name in sorted(STUDY_FILES):
        if (study / name).is_file():
            copy_bound(study, name, destination / 'study' / name)
    for rel, manifest_name, csv_name in SUPPLEMENTARY.values():
        directory = data / 'raw' / rel
        if not directory.exists():
            continue
        directory = directory.resolve(strict=True)
        before = signature(directory / manifest_name)
        for name in [manifest_name, csv_name]:
            copy_bound(directory, name, destination / 'supplementary' / rel / name)
        if signature(directory / manifest_name) != before:
            raise MirrorError('Supplementary manifest changed during export')
    copy_bound(data / 'radar', 'health.json', destination / 'health.json')
    if (data / 'research_lab/state.json').is_file():
        copy_bound(data / 'research_lab', 'state.json', destination / 'state.json')
    from radar.daily_activity import build_daily_activity
    daily = build_daily_activity(study)
    write_json(destination / 'daily_activity.json', daily)
    semantic = validate_release(destination)
    files = {}
    for path in sorted(destination.rglob('*')):
        if path.is_file():
            relative = safe_name(path.relative_to(destination).as_posix())
            files[relative] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
    if len(files) > MAX_FILES or sum(v['bytes'] for v in files.values()) > MAX_TOTAL:
        raise MirrorError('Published UI payload exceeds web transfer guards')
    manifest = {'schema_version': 1, 'profile': PROFILE, 'created_at': now(),
                'files': files, 'source': semantic,
                'radar_manifest_sha256': sha(destination / 'radar/bundle_manifest.json'),
                'research_manifest_sha256': sha(destination / 'research/lab_manifest.json'),
                'credentials_included': False, 'raw_archive_included': False}
    write_json(destination / MANIFEST, manifest)
    return manifest


def write_tar(root, stream):
    root = Path(root)
    manifest = raw_json(root / MANIFEST)
    # Python 3.11's streaming tar writer does not accept compresslevel.
    # An explicit stdlib gzip wrapper keeps this path portable across runtimes.
    with gzip.GzipFile(fileobj=stream, mode='wb', compresslevel=3, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode='w|') as archive:
            for name in [MANIFEST, *sorted(manifest['files'])]:
                path = root / name
                info = tarfile.TarInfo(name)
                info.size = path.stat().st_size
                info.mode = 0o640
                info.mtime = 0
                with path.open('rb') as payload:
                    archive.addfile(info, payload)


def validate_inventory(manifest):
    if manifest.get('schema_version') != 1 or type(manifest.get('schema_version')) is not int or manifest.get('profile') != PROFILE:
        raise MirrorError('Unsupported web mirror manifest')
    created = stamp(manifest.get('created_at'))
    if (created - datetime.now(timezone.utc)).total_seconds() > 300:
        raise MirrorError('Mirror creation time is in the future')
    files = manifest.get('files')
    if not isinstance(files, dict) or not 1 <= len(files) <= MAX_FILES:
        raise MirrorError('Invalid mirror file inventory')
    total = 0
    for name, receipt in files.items():
        safe_name(name)
        if not isinstance(receipt, dict) or type(receipt.get('bytes')) is not int or not 0 < receipt['bytes'] <= MAX_FILE:
            raise MirrorError('Invalid mirror file size')
        if not isinstance(receipt.get('sha256'), str) or not re.fullmatch('[0-9a-f]{64}', receipt['sha256']):
            raise MirrorError('Invalid mirror file checksum')
        total += receipt['bytes']
    if total > MAX_TOTAL:
        raise MirrorError('Mirror exceeds total web transfer guard')
    required = {'health.json', 'radar/bundle_manifest.json', 'research/lab_manifest.json'}
    if not required <= set(files):
        raise MirrorError('Mirror required inputs absent')
    return files


def unpack(stream, destination):
    """Read regular files only. Never use tar.extract or trust archive metadata."""
    seen = set()
    with tarfile.open(fileobj=stream, mode='r|gz') as archive:
        first = archive.next()
        if first is None or first.name != MANIFEST or not first.isfile() or not 0 < first.size <= MAX_MANIFEST:
            raise MirrorError('Mirror manifest must be the first regular member')
        raw = archive.extractfile(first).read(MAX_MANIFEST + 1)
        manifest = decode(raw)
        files = validate_inventory(manifest)
        (destination / MANIFEST).write_bytes(raw)
        while True:
            member = archive.next()
            if member is None:
                break
            name = safe_name(member.name)
            if not member.isfile() or name in seen or name not in files or member.size != files[name]['bytes']:
                raise MirrorError('Unexpected, duplicate or unsafe mirror member')
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            remaining = member.size
            with archive.extractfile(member) as source, target.open('xb') as output:
                while remaining:
                    block = source.read(min(1024**2, remaining))
                    if not block:
                        raise MirrorError('Truncated mirror member')
                    h.update(block)
                    output.write(block)
                    remaining -= len(block)
            if h.hexdigest() != files[name]['sha256']:
                raise MirrorError('Mirror member checksum mismatch')
            seen.add(name)
    if seen != set(files):
        raise MirrorError('Incomplete mirror transfer')
    return manifest


def atomic_link(root, name, target):
    temporary = root / ('.' + name + '.' + uuid.uuid4().hex)
    temporary.symlink_to(target.relative_to(root))
    os.replace(temporary, root / name)


@contextmanager
def locked(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.receive.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def receive(stream, output, *, validator=validate_release):
    output = Path(output).resolve()
    with locked(output):
        runs = output / 'runs'
        runs.mkdir(exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix='.incoming-', dir=output))
        attempt = now()
        try:
            if shutil.disk_usage(output).free < MIN_FREE + 2 * MAX_TOTAL:
                raise MirrorError('Insufficient free space for bounded web transfer')
            manifest = unpack(stream, staging)
            current = (output / 'current').resolve() if (output / 'current').exists() else None
            if current is not None:
                previous_manifest = raw_json(current / MANIFEST)
                if stamp(manifest['created_at']) < stamp(previous_manifest['created_at']):
                    raise MirrorError('An older mirror cannot replace the current release')
            semantic = validator(staging)
            if semantic != manifest.get('source'):
                raise MirrorError('Mirror source summary does not match semantic validation')
            for name, expected in [('radar/bundle_manifest.json', 'radar_manifest_sha256'),
                                   ('research/lab_manifest.json', 'research_manifest_sha256')]:
                if sha(staging / name) != manifest.get(expected):
                    raise MirrorError('Mirror nested manifest binding mismatch')
            checksum = sha(staging / MANIFEST)
            release = runs / (stamp(manifest['created_at']).strftime('%Y%m%dT%H%M%S%fZ') + '-' + checksum[:12])
            if release.exists():
                raise MirrorError('Duplicate release identifier')
            os.rename(staging, release)
            if current is not None:
                atomic_link(output, 'previous', current)
            atomic_link(output, 'current', release)
            result = {'status': 'passed', 'attempt_at': attempt, 'received_at': now(),
                      'source_created_at': manifest['created_at'], 'release_id': release.name,
                      'manifest_sha256': checksum, 'source': semantic,
                      'files': len(manifest['files']),
                      'bytes': sum(v['bytes'] for v in manifest['files'].values())}
            write_json(output / 'sync_status.json', result)
            # Keep three immutable payload releases, including current and its
            # immediate predecessor. Only known contained directories are pruned.
            protected = {release, current}
            entries = sorted((p for p in runs.iterdir() if p.is_dir() and not p.is_symlink()),
                             key=lambda p: p.name, reverse=True)
            keep = {p for p in protected if p is not None}
            for entry in entries:
                if len(keep) < 3:
                    keep.add(entry)
            for old in entries:
                if old not in keep:
                    shutil.rmtree(old)
            return result
        except Exception as error:
            prior_status = {}
            try:
                prior_status = raw_json(output / 'sync_status.json')
            except (MirrorError, OSError):
                pass
            write_json(output / 'sync_status.json', {'status': 'failed', 'attempt_at': attempt,
                       'failed_at': now(), 'error_type': type(error).__name__,
                       'last_received_at': prior_status.get('received_at') or prior_status.get('last_received_at'),
                       'release_id': prior_status.get('release_id'),
                       'last_good_retained': (output / 'current').exists()})
            raise
        finally:
            if staging.exists():
                shutil.rmtree(staging)


def rollback(output):
    output = Path(output).resolve()
    with locked(output):
        previous = (output / 'previous').resolve(strict=True)
        if not previous.is_relative_to(output / 'runs'):
            raise MirrorError('Rollback target is outside retained releases')
        validate_release(previous)
        current = (output / 'current').resolve(strict=True)
        atomic_link(output, 'current', previous)
        atomic_link(output, 'previous', current)
        write_json(output / 'sync_status.json', {'status': 'rolled_back', 'received_at': now(),
                   'release_id': previous.name, 'last_good_retained': True})
        return {'status': 'rolled_back', 'release_id': previous.name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, help='Read-only code import root')
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('export')
    export.add_argument('--output', help='Tar.gz destination, stdout when absent')
    receiver = commands.add_parser('receive')
    receiver.add_argument('--root', required=True)
    revert = commands.add_parser('rollback')
    revert.add_argument('--root', required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(args.project).resolve(strict=True)))
    if args.command == 'export':
        with tempfile.TemporaryDirectory(prefix='radar-web-export-') as temporary:
            root = Path(temporary) / 'release'
            build_export(args.project, root)
            if args.output:
                with Path(args.output).open('xb') as stream:
                    write_tar(root, stream)
            else:
                write_tar(root, sys.stdout.buffer)
    elif args.command == 'receive':
        print(json.dumps(receive(sys.stdin.buffer, args.root), sort_keys=True))
    else:
        print(json.dumps(rollback(args.root), sort_keys=True))


if __name__ == '__main__':
    main()
