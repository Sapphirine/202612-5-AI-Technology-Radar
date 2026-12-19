"""Transport failures cannot replace the last semantically validated UI release."""
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from web_deploy import snapshot_sync as sync


def archive(payloads=None, *, created=None, alteration=None, extra=None):
    values = payloads or {'health.json': b'{"updated_at":"2026-11-15T12:00:00Z"}',
        'radar/bundle_manifest.json': b'{"fixture":"primary"}',
        'research/lab_manifest.json': b'{"fixture":"research"}'}
    manifest = {'schema_version': 1, 'profile': sync.PROFILE,
        'created_at': created or datetime.now(timezone.utc).isoformat(), 'source': {'fixture': True},
        'files': {name: {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
                  for name, raw in values.items()},
        'radar_manifest_sha256': hashlib.sha256(values['radar/bundle_manifest.json']).hexdigest(),
        'research_manifest_sha256': hashlib.sha256(values['research/lab_manifest.json']).hexdigest()}
    if alteration:
        alteration(manifest)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as tar:
        for name, raw in [('mirror_manifest.json', json.dumps(manifest).encode()), *values.items()]:
            member = tarfile.TarInfo(name)
            member.size = len(raw)
            tar.addfile(member, io.BytesIO(raw))
        if extra:
            member, raw = extra
            tar.addfile(member, io.BytesIO(raw) if raw is not None else None)
    buffer.seek(0)
    return buffer


class MirrorContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'web'

    def receive(self, stream, validator=None):
        return sync.receive(stream, self.root, validator=validator or (lambda root: {'fixture': True}))

    def test_daily_context_is_transferred_as_a_bound_root_artifact(self):
        values = {'health.json': b'{"updated_at":"2026-11-15T12:00:00Z"}',
                  'radar/bundle_manifest.json': b'{"fixture":"primary"}',
                  'research/lab_manifest.json': b'{"fixture":"research"}',
                  'daily_activity.json': b'{"fixture":"daily context transport only"}'}
        result = self.receive(archive(values))
        self.assertEqual(result['status'], 'passed')
        self.assertEqual((self.root / 'current/daily_activity.json').read_bytes(), values['daily_activity.json'])

    def test_bad_daily_context_checksum_keeps_the_last_good_release(self):
        self.receive(archive())
        prior = (self.root / 'current').resolve()
        values = {'health.json': b'{"updated_at":"2026-11-15T12:00:00Z"}',
                  'radar/bundle_manifest.json': b'{"fixture":"primary"}',
                  'research/lab_manifest.json': b'{"fixture":"research"}',
                  'daily_activity.json': b'{"fixture":"daily context transport only"}'}
        with self.assertRaises(sync.MirrorError):
            self.receive(archive(values, alteration=lambda m: m['files']['daily_activity.json'].update(sha256='0'*64)))
        self.assertEqual((self.root / 'current').resolve(), prior)

    def test_complete_transport_moves_one_pointer_and_retains_previous(self):
        first = self.receive(archive())
        prior = (self.root / 'current').resolve()
        second = self.receive(archive())
        self.assertNotEqual(first['release_id'], second['release_id'])
        self.assertEqual((self.root / 'previous').resolve(), prior)
        self.assertEqual((self.root / 'current/health.json').read_bytes(), b'{"updated_at":"2026-11-15T12:00:00Z"}')
        self.assertEqual(json.loads((self.root / 'sync_status.json').read_text())['status'], 'passed')

    def test_semantic_rejection_keeps_previous_and_last_receive_time(self):
        first = self.receive(archive())
        prior = (self.root / 'current').resolve()
        def reject(root):
            raise sync.MirrorError('invalid future outcomes')
        with self.assertRaises(sync.MirrorError):
            self.receive(archive(), reject)
        self.assertEqual((self.root / 'current').resolve(), prior)
        status = json.loads((self.root / 'sync_status.json').read_text())
        self.assertEqual(status['status'], 'failed')
        self.assertEqual(status['last_received_at'], first['received_at'])
        self.assertTrue(status['last_good_retained'])

    def test_checksum_tamper_rejected(self):
        with self.assertRaises(sync.MirrorError):
            self.receive(archive(alteration=lambda m: m['files']['health.json'].update(sha256='0' * 64)))
        self.assertFalse((self.root / 'current').exists())

    def test_missing_member_rejected(self):
        with self.assertRaises(sync.MirrorError):
            self.receive(archive(alteration=lambda m: m['files'].update({'study/metrics.json': {'bytes': 2, 'sha256': hashlib.sha256(b'{}').hexdigest()}})))

    def test_older_snapshot_cannot_overwrite_current(self):
        self.receive(archive())
        prior = (self.root / 'current').resolve()
        old = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        with self.assertRaises(sync.MirrorError):
            self.receive(archive(created=old))
        self.assertEqual((self.root / 'current').resolve(), prior)

    def test_path_traversal_links_and_duplicates_rejected(self):
        for name, kind in [('../outside', 'file'), ('health.json', 'file'), ('radar/metrics.json', 'symlink')]:
            with self.subTest(name=name, kind=kind):
                member = tarfile.TarInfo(name)
                member.size = 2 if kind == 'file' else 0
                if kind == 'symlink':
                    member.type = tarfile.SYMTYPE
                    member.linkname = '/etc/passwd'
                with self.assertRaises(sync.MirrorError):
                    self.receive(archive(extra=(member, b'{}' if kind == 'file' else None)))
        self.assertFalse((self.root.parent / 'outside').exists())

    def test_capacity_and_allowlist_guards(self):
        with self.assertRaises(sync.MirrorError):
            self.receive(archive(alteration=lambda m: m['files']['health.json'].update(bytes=sync.MAX_FILE + 1)))
        with self.assertRaises(sync.MirrorError):
            self.receive(archive(alteration=lambda m: m['files'].update({'radar/credential.key': {'bytes': 2, 'sha256': '0' * 64}})))

    def test_retention_keeps_current_previous_and_three_releases(self):
        for _ in range(5):
            self.receive(archive())
        self.assertEqual(len(list((self.root / 'runs').iterdir())), 3)
        self.assertTrue((self.root / 'previous').is_dir())
        self.assertTrue((self.root / 'current').is_dir())

    def test_copy_rejects_outside_symlink(self):
        source = self.root.parent / 'source'
        source.mkdir()
        secret = self.root.parent / 'secret'
        secret.write_bytes(b'secret')
        (source / 'health.json').symlink_to(secret)
        with self.assertRaises(sync.MirrorError):
            sync.copy_bound(source, 'health.json', self.root.parent / 'copied')

    def test_actual_writer_roundtrip_preserves_all_bound_bytes(self):
        source = self.root.parent / 'export-source'
        source.mkdir()
        seed = archive()
        original = sync.unpack(seed, source)
        outgoing = io.BytesIO()
        sync.write_tar(source, outgoing)
        self.assertFalse(outgoing.closed)
        outgoing.seek(0)
        destination = self.root.parent / 'roundtrip'
        destination.mkdir()
        received = sync.unpack(outgoing, destination)
        self.assertEqual(received, original)
        for name in [sync.MANIFEST, *original['files']]:
            self.assertEqual((source / name).read_bytes(), (destination / name).read_bytes())


if __name__ == '__main__':
    unittest.main()
