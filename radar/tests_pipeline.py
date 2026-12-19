"""Real-file publication/recovery tests; model fitting is isolated behind a stub."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from radar import data_access, health, pipeline
from radar.install_runtime import replace_block
from radar.tests_data_access import make_bundle


class RecoveryContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.project = Path(self.temp.name) / "project"
        self.project.mkdir()
        (self.project / "config").mkdir()
        (self.project / "radar").mkdir()
        (self.project / "study").mkdir()
        (self.project / "study/model_study.py").write_text("# fixed model dependency\n")
        (self.project / "study/protocol_frozen.json").write_text("{}\n")
        self.runtime = self.project / "data/radar"
        self.primary = self.project / "data/study/runs/primary"
        self.spine = self.project / "data/full_scope/runs/spine"
        fixture = make_bundle(self.primary, composition=False)
        self.registry = {"tools": [{"tool_id": "alpha"}, {"tool_id": "beta"}]}
        pipeline.write_json(self.project / "config/tools.study.json", self.registry)
        pipeline.write_json(self.project / "config/backfill.json", {"minimum_free_GiB": 15, "query_budget_usd": 80})
        shutil.copyfile(self.project / "config/tools.study.json", self.primary / "tools.study.json")
        pipeline.write_json(self.primary / "source_quality.json", {"profile": "validated_primary"})
        pipeline.write_json(self.primary / "data_quality.json", {"validation_status": "passed", "profile": "validated_primary",
            "input_hashes": {"weekly_features.parquet": pipeline.sha(self.primary / "weekly_features.parquet")}})
        pipeline.write_json(self.primary / "study_manifest.json", {"profile": "validated_primary", "status": "validated_primary",
            "files": {p.name: pipeline.sha(p) for p in self.primary.iterdir() if p.is_file() and p.name != "study_manifest.json"}})
        self.spine.mkdir(parents=True)
        for name in ["full_scope_weekly.parquet", "tools.study.json"]:
            shutil.copyfile(self.primary / name, self.spine / name)
        pipeline.write_json(self.spine / "data_dictionary.json", {})
        pipeline.write_json(self.spine / "source_coverage.json", {"source_catalog": {"primary": {
            "path": str(self.primary), "manifest_sha256": pipeline.sha(self.primary / "study_manifest.json"),
            "collection_complete": True, "history_end_exclusive": "2026-11-03"}}})
        pipeline.write_json(self.spine / "manifest.json", {"registry_sha256": pipeline.sha(self.project / "config/tools.study.json"),
            "primary_manifest_sha256": pipeline.sha(self.primary / "study_manifest.json"),
            "files": {p.name: pipeline.sha(p) for p in self.spine.iterdir() if p.is_file()}})
        pipeline.atomic_link(self.project / "data/full_scope/latest", self.spine)
        self.coordinator = pipeline.Coordinator(self.project, self.runtime)
        self.fit_calls = 0

    def tearDown(self):
        self.temp.cleanup()

    def model_stub(self, primary_dir, rich_dir, output, as_of, **kwargs):
        self.fit_calls += 1
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        for name in ["predictions.parquet", "latest_forecasts.parquet", "metrics.json", "model_config.json"]:
            shutil.copyfile(self.primary / name, output / name)
        return {"status": "baseline_fallback", "selected_model": "histgb_dl_release", "fallback_reason": "Fixture rich source absent"}

    def run_job(self, **kwargs):
        with patch("radar.modeling.build_artifacts", side_effect=self.model_stub):
            return self.coordinator.run(**kwargs)

    def test_failure_withholds_pointer_then_resumes_and_skips_duplicate(self):
        first = self.run_job()
        self.assertEqual(first["status"], "published")
        original = (self.runtime / "latest").resolve()
        original_hash = pipeline.sha(original / "bundle_manifest.json")
        with self.assertRaisesRegex(RuntimeError, "Recovery drill"):
            self.run_job(force=True, failpoint="before_publish")
        self.assertEqual((self.runtime / "latest").resolve(), original)
        self.assertEqual(pipeline.sha(original / "bundle_manifest.json"), original_hash)
        state = health.read_json(self.runtime / "state.json")
        self.assertEqual(state["consecutive_failures"], 1)
        self.assertTrue(state["next_retry_at"])
        pending = state["pending"]["run_id"]
        recovered = self.run_job(force=True)
        self.assertEqual(recovered["run_id"], pending)
        self.assertEqual(data_access.validate_snapshot(self.runtime / "latest")["run_id"], pending)
        count = self.fit_calls
        self.assertEqual(self.run_job()["status"], "unchanged")
        self.assertEqual(self.fit_calls, count)
        self.assertEqual(health.read_json(self.runtime / "state.json")["consecutive_failures"], 0)

    def test_hash_corruption_is_withheld_and_previous_good_serves(self):
        self.run_job()
        first = (self.runtime / "latest").resolve()
        self.run_job(force=True)
        second = (self.runtime / "latest").resolve()
        p = second / "metrics.json"
        p.write_text("{}\n")
        self.coordinator.restore_previous_if_needed()
        self.assertEqual((self.runtime / "latest").resolve(), first)
        self.assertEqual(self.coordinator.state['last_success']['run_id'], first.name)
        data_access.validate_snapshot(self.runtime / "latest")

    def test_restored_older_inputs_are_not_mistaken_for_current_success(self):
        self.run_job()
        first = (self.runtime / "latest").resolve()
        (self.project / "radar/revision.py").write_text("# a changed reviewed recipe\n")
        self.run_job()
        second = (self.runtime / "latest").resolve()
        self.assertNotEqual(first, second)
        (second / "metrics.json").write_text("{}\n")
        calls = self.fit_calls
        result = self.run_job()
        self.assertEqual(result['status'], 'published')
        self.assertEqual(self.fit_calls, calls+1)
        self.assertNotEqual((self.runtime / 'latest').resolve(), first)
        data_access.validate_snapshot(self.runtime / 'latest')

    def test_source_hash_failure_never_replaces_valid_snapshot(self):
        self.run_job()
        first = (self.runtime / "latest").resolve()
        (self.spine / "full_scope_weekly.parquet").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "hash differs"):
            self.run_job(force=True)
        self.assertEqual((self.runtime / "latest").resolve(), first)
        data_access.validate_snapshot(first)

    def test_sole_corrupt_snapshot_rebuilds_without_deleting_evidence(self):
        self.run_job()
        broken = (self.runtime / 'latest').resolve()
        (broken / 'metrics.json').write_text('{}\n')
        self.assertFalse((self.runtime / 'previous').exists())
        self.assertEqual(self.run_job()['status'], 'published')
        self.assertNotEqual((self.runtime / 'latest').resolve(), broken)
        self.assertTrue(broken.is_dir())
        data_access.validate_snapshot(self.runtime / 'latest')
        state = health.read_json(self.runtime / 'state.json')
        self.assertTrue(state['quarantined_snapshot']['files_preserved'])
        self.assertNotIn('recovery_error', state)

    def test_backoff_still_restores_corrupt_current_snapshot(self):
        self.run_job()
        first = (self.runtime / "latest").resolve()
        self.run_job(force=True)
        second = (self.runtime / "latest").resolve()
        (second / "metrics.json").write_text("{}\n")
        self.coordinator.state['next_retry_at'] = (datetime.now(timezone.utc)+timedelta(hours=4)).isoformat()
        self.coordinator.save()
        self.assertEqual(self.run_job()['status'], 'backoff')
        self.assertEqual((self.runtime / 'latest').resolve(), first)

    def test_lock_contention_does_not_start_second_job(self):
        with pipeline.locked(self.runtime / ".pipeline.lock") as acquired:
            self.assertTrue(acquired)
            self.assertEqual(self.run_job()["status"], "skipped_busy")
        self.assertEqual(self.fit_calls, 0)

    def test_interrupted_state_is_detected_on_next_owned_run(self):
        self.coordinator.state = {"last_attempt": {"run_id": "crashed", "status": "running"}}
        self.coordinator.save()
        self.run_job()
        state = health.read_json(self.runtime / "state.json")
        self.assertEqual(state["interrupted_run"]["run_id"], "crashed")
        self.assertTrue(state["last_recovered_at"])

    def test_current_primary_resumes_unfinished_spine_handoff(self):
        pipeline.atomic_link(self.project / 'data/study/latest', self.primary)
        body = health.read_json(self.primary / 'study_manifest.json')
        body['new_primary_revision'] = True
        pipeline.write_json(self.primary / 'study_manifest.json', body)
        expected = pipeline.sha(self.primary / 'study_manifest.json')
        commands = []
        def complete_materializer(command, name, timeout):
            commands.append(name)
            self.assertEqual(name, 'materialize')
            manifest = health.read_json(self.spine / 'manifest.json')
            manifest['primary_manifest_sha256'] = expected
            pipeline.write_json(self.spine / 'manifest.json', manifest)
        self.coordinator.state['last_attempt'] = {'run_id': 'handoff-check'}
        evidence={'sha256':'a'*64}
        self.coordinator.state['last_primary_source_signature']={**evidence,
            'eligible_feature_week':pipeline.score_week(datetime(2026,11,4,tzinfo=timezone.utc)),
            'primary_manifest_sha256':expected}
        with patch.object(self.coordinator, 'command', side_effect=complete_materializer),\
                patch('radar.primary_freshness.retained_primary_signature',return_value=evidence):
            self.coordinator.refresh_inputs(datetime(2026,11,4,tzinfo=timezone.utc))
        self.assertEqual(commands, ['materialize'])


class HealthAndScheduleContracts(unittest.TestCase):
    def test_missing_and_future_checkpoints_never_healthy(self):
        now = datetime(2026, 11, 4, tzinfo=timezone.utc)
        source = {"primary": {"collection_complete": True, "observed_at": "2027-01-01T00:00:00Z"}}
        self.assertEqual(health.source_observations(Path("."), source, now)[0]["status"], "unknown")
        with tempfile.TemporaryDirectory() as tmp:
            workers = health.worker_observations(Path(tmp), now)
            self.assertTrue(all(w["status"] == "unknown" for w in workers))

    def test_budget_is_reservations_and_not_invoice(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            pipeline.write_json(project / "config/backfill.json", {"query_budget_usd": 80, "query_price_usd_per_TiB": 6.25})
            pipeline.write_json(project / "data/backfill-status.json", {"reserved_query_bytes": 1024**4})
            report = health.build_health(project, project / "data/radar")
            self.assertIsNone(report["budget"]["conservative_known_reserved_usd"])
            self.assertEqual(report["budget"]["reserved_query_bytes"], 1024**4)
            self.assertEqual(report["budget"]["accounting_status"], "raw_total_only")
            self.assertFalse(report["budget"]["is_invoice"])
            self.assertEqual(report["overall_status"], "unknown")

    def test_retrieval_complete_keeps_quality_review_separate(self):
        now = datetime(2026, 11, 4, tzinfo=timezone.utc)
        source = {'dependency': {'collection_complete': True, 'observed_at': now.isoformat(), 'quality_status': 'needs_review'}}
        row = health.source_observations(Path('.'), source, now)[0]
        self.assertEqual(row['status'], 'needs_review')
        self.assertEqual(row['quality_status'], 'needs_review')

    def test_cron_preserves_collectors_and_is_idempotent(self):
        prior = "# collectors\n*/15 * * * * existing-collector\n"
        one = replace_block(prior, ["*/5 * * * * radar-monitor"])
        self.assertEqual(one, replace_block(one, ["*/5 * * * * radar-monitor"]))
        self.assertIn("existing-collector", one)
        for malformed in ["# BEGIN EECS6893_RADAR_RUNTIME\n", "# END EECS6893_RADAR_RUNTIME\n"]:
            with self.assertRaises(ValueError):
                replace_block(malformed, [])

    def test_errors_redact_credentials(self):
        text = health.safe_error('Bearer secret123 access_token=secret456')
        self.assertNotIn('secret123', text)
        self.assertNotIn('secret456', text)


if __name__ == "__main__":
    unittest.main()
