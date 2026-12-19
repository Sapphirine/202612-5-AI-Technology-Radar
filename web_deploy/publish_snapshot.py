"""Push validated serving files from c0 through a restricted c2 SSH receiver."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile


def now():
    return datetime.now(timezone.utc).isoformat()


def write_status(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.replace(temporary, path)


def exported_binding(archive):
    """Bind a remote acknowledgement to the exact locally exported inventory."""
    with tarfile.open(archive, mode='r:gz') as payload:
        first = payload.next()
        if first is None or first.name != 'mirror_manifest.json' or not first.isfile() or not 0 < first.size <= 128 * 1024:
            raise ValueError('Export lacks a bounded first mirror manifest')
        raw = payload.extractfile(first).read(128 * 1024 + 1)
    manifest = json.loads(raw)
    files = manifest.get('files')
    if manifest.get('profile') != 'radar_web_mirror_v1' or not isinstance(files, dict) or not files or not isinstance(manifest.get('source'), dict):
        raise ValueError('Export mirror inventory is invalid')
    counts = [value.get('bytes') if isinstance(value, dict) else None for value in files.values()]
    if any(type(value) is not int or value <= 0 for value in counts):
        raise ValueError('Export mirror sizes are invalid')
    return {'manifest_sha256': hashlib.sha256(raw).hexdigest(),
            'files': len(files), 'bytes': sum(counts), 'source': manifest['source'],
            'source_created_at': manifest['created_at']}


def prior_status(path):
    try:
        if path.stat().st_size > 1024**2:
            return {}
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def publish(project, state):
    project, state = Path(project).resolve(strict=True), Path(state).resolve(strict=True)
    with (state / 'publish.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status_path = state / 'publisher_status.json'
        prior = prior_status(status_path)
        attempt = now()
        try:
            with tempfile.TemporaryDirectory(prefix='push-', dir=state) as temporary:
                archive = Path(temporary) / 'snapshot.tar.gz'
                exporter = [str(project / '.venv-duckdb/bin/python'),
                    str(project / 'web_deploy/snapshot_sync.py'), '--project', str(project),
                    'export', '--output', str(archive)]
                subprocess.run(exporter, check=True, timeout=120, stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE)
                binding = exported_binding(archive)
                ssh = ['/usr/bin/ssh', '-F', '/dev/null', '-T', '-i', str(state / 'id_ed25519'),
                    '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes',
                    '-o', 'StrictHostKeyChecking=yes', '-o', 'UserKnownHostsFile=' + str(state / 'known_hosts'),
                    '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=10',
                    '-o', 'ServerAliveCountMax=2', '-o', 'ClearAllForwardings=yes',
                    'radar-web@10.0.0.90']
                with archive.open('rb') as payload:
                    result = subprocess.run(ssh, stdin=payload, check=True, timeout=120,
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if len(result.stdout) > 128 * 1024:
                    raise ValueError('Receiver acknowledgement exceeds read guard')
                receipt = json.loads(result.stdout)
                if (not isinstance(receipt, dict) or receipt.get('status') != 'passed'
                    or not isinstance(receipt.get('release_id'), str) or not receipt['release_id']
                    or any(receipt.get(key) != value for key, value in binding.items())):
                    raise ValueError('Receiver acknowledgement does not bind to exported publication')
                status = {'status': 'passed', 'attempt_at': attempt, 'completed_at': now(),
                    'receiver': receipt, 'archive_bytes': archive.stat().st_size}
                write_status(status_path, status)
                return status
        except Exception as error:
            failure = {'status': 'failed', 'attempt_at': attempt, 'failed_at': now(),
                'error_type': type(error).__name__,
                'last_success_at': prior.get('completed_at') or prior.get('last_success_at'),
                'last_receiver_release': (prior.get('receiver') if isinstance(prior.get('receiver'), dict) else {}).get('release_id')
                    or prior.get('last_receiver_release')}
            write_status(status_path, failure)
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True)
    parser.add_argument('--state', required=True)
    args = parser.parse_args()
    print(json.dumps(publish(args.project, args.state), sort_keys=True))
