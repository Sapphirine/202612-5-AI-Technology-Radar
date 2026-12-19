"""Publisher transfer failures preserve success history and remove temporary data."""
from contextlib import contextmanager
import fcntl
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from web_deploy import publish_snapshot as publisher


class PublisherContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.root = self.root.resolve()
        self.project = self.root / 'project'
        self.project.mkdir()
        self.state = self.root / 'state'
        self.state.mkdir()
        (self.state / 'id_ed25519').write_text('TEST FIXTURE ONLY, NOT A PRIVATE KEY\n')
        (self.state / 'id_ed25519').chmod(0o600)
        (self.state / 'known_hosts').write_text('10.0.0.90 fixture-host-key\n')
        self.calls = []
        self.manifest = {'schema_version': 1, 'profile': 'radar_web_mirror_v1',
                         'created_at': '2026-11-15T22:00:00+00:00',
                         'source': {'radar_run_id': 'fixture-primary'},
                         'files': {'health.json': {'bytes': 2, 'sha256': hashlib.sha256(b'{}').hexdigest()}}}
        self.manifest_bytes = (json.dumps(self.manifest) + '\n').encode()
        self.receipt = {'status': 'passed', 'release_id': 'fixture-release',
                        'manifest_sha256': hashlib.sha256(self.manifest_bytes).hexdigest(),
                        'files': 1, 'bytes': 2, 'source': self.manifest['source'],
                        'source_created_at': self.manifest['created_at']}

    def process(self, command, **kwargs):
        self.calls.append((command, kwargs))
        if command[0].endswith('/python'):
            output = Path(command[command.index('--output') + 1])
            with tarfile.open(output, 'w:gz') as archive:
                info = tarfile.TarInfo('mirror_manifest.json')
                info.size = len(self.manifest_bytes)
                archive.addfile(info, io.BytesIO(self.manifest_bytes))
                info = tarfile.TarInfo('health.json')
                info.size = 2
                archive.addfile(info, io.BytesIO(b'{}'))
            return subprocess.CompletedProcess(command, 0, b'', b'')
        self.assertGreater(len(kwargs['stdin'].read()), 0)
        return subprocess.CompletedProcess(command, 0, json.dumps(self.receipt).encode(), b'')

    def invoke(self):
        with patch.object(publisher.subprocess, 'run', side_effect=self.process):
            return publisher.publish(self.project, self.state)

    def assert_clean(self):
        self.assertFalse(list(self.state.glob('push-*')))

    def test_success_uses_scoped_key_pinned_host_and_no_shell(self):
        result = self.invoke()
        self.assertEqual(result['status'], 'passed')
        ssh, arguments = self.calls[1]
        self.assertEqual(ssh[0], '/usr/bin/ssh')
        self.assertEqual(ssh[-1], 'radar-web@10.0.0.90')
        self.assertIn('StrictHostKeyChecking=yes', ssh)
        self.assertIn('ClearAllForwardings=yes', ssh)
        self.assertEqual(ssh[ssh.index('-i') + 1], str(self.state / 'id_ed25519'))
        self.assertEqual(ssh[ssh.index('-F') + 1], '/dev/null')
        self.assertNotIn('shell', arguments)
        self.assertTrue(arguments['check'])
        self.assertEqual(arguments['timeout'], 120)
        self.assert_clean()

    def test_export_failure_stops_before_ssh_and_preserves_last_success(self):
        (self.state / 'publisher_status.json').write_text(json.dumps({
            'status': 'passed', 'completed_at': '2026-11-15T20:00:00Z',
            'receiver': {'release_id': 'last-good'}}))
        with patch.object(publisher.subprocess, 'run', side_effect=subprocess.TimeoutExpired('fixture-export', 120)) as run:
            with self.assertRaises(subprocess.TimeoutExpired):
                publisher.publish(self.project, self.state)
        self.assertEqual(run.call_count, 1)
        status = json.loads((self.state / 'publisher_status.json').read_text())
        self.assertEqual(status['status'], 'failed')
        self.assertEqual(status['last_success_at'], '2026-11-15T20:00:00Z')
        self.assertEqual(status['last_receiver_release'], 'last-good')
        self.assert_clean()

    def test_ssh_failure_does_not_claim_success_or_publish_provider_errors(self):
        normal = self.process
        def fail(command, **kwargs):
            if command[0] == '/usr/bin/ssh':
                raise subprocess.CalledProcessError(255, command, stderr=b'fixture-sensitive-error')
            return normal(command, **kwargs)
        with patch.object(publisher.subprocess, 'run', side_effect=fail):
            with self.assertRaises(subprocess.CalledProcessError):
                publisher.publish(self.project, self.state)
        raw = (self.state / 'publisher_status.json').read_text()
        self.assertEqual(json.loads(raw)['status'], 'failed')
        self.assertNotIn('fixture-sensitive-error', raw)
        self.assert_clean()

    def test_receiver_failed_receipt_keeps_failure_state(self):
        self.receipt['status'] = 'failed'
        with self.assertRaises(ValueError):
            self.invoke()
        self.assertEqual(json.loads((self.state / 'publisher_status.json').read_text())['status'], 'failed')
        self.assert_clean()

    def test_invalid_receiver_json_is_not_success(self):
        normal = self.process
        def broken(command, **kwargs):
            if command[0] == '/usr/bin/ssh':
                return subprocess.CompletedProcess(command, 0, b'not-json', b'')
            return normal(command, **kwargs)
        with patch.object(publisher.subprocess, 'run', side_effect=broken):
            with self.assertRaises(ValueError):
                publisher.publish(self.project, self.state)
        self.assert_clean()

    def test_concurrent_sender_cannot_enter_export(self):
        with (self.state / 'publish.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with patch.object(publisher.subprocess, 'run') as run:
                with self.assertRaises(BlockingIOError):
                    publisher.publish(self.project, self.state)
            run.assert_not_called()
        self.assert_clean()

    def test_acknowledgement_must_bind_exact_exported_inventory(self):
        for key, value in [('manifest_sha256', '0' * 64), ('files', 2), ('bytes', 999),
                           ('source', {'radar_run_id': 'wrong-run'}),
                           ('source_created_at', '2026-11-14T22:00:00Z')]:
            with self.subTest(field=key):
                original = dict(self.receipt)
                self.receipt[key] = value
                with self.assertRaises(ValueError):
                    self.invoke()
                self.receipt = original
                self.assertEqual(json.loads((self.state / 'publisher_status.json').read_text())['status'], 'failed')
                self.assert_clean()

    def test_corrupt_or_nonobject_prior_status_cannot_block_recovery(self):
        for raw in ['not-json', '[]', '"bad"', '{"receiver":"bad"}']:
            with self.subTest(raw=raw):
                (self.state / 'publisher_status.json').write_text(raw)
                self.assertEqual(self.invoke()['status'], 'passed')
                self.assert_clean()


if __name__ == '__main__':
    unittest.main()
