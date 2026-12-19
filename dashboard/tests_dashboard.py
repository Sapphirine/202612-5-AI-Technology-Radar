"""Read-only dashboard contracts, using real Parquet and Streamlit controls."""
import importlib.util
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest
from radar.tests_data_access import make_bundle, rebind

APP = Path(__file__).with_name("app.py")
spec = importlib.util.spec_from_file_location("radar_dashboard_test_app", APP)
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


def fixture(root, state="candidate_ready"):
    root = make_bundle(root, state)
    panel = pd.read_parquet(root / "full_scope_weekly.parquet")
    panel["downloads__rich_week_complete"] = True
    panel["downloads__source_collection_complete"] = True
    panel["downloads__historical_primary_eligible"] = False
    panel["github_api__github_pr_merged_count"] = None
    panel["github_api__github_pr_merged_count_complete"] = False
    panel["github_api__source_collection_complete"] = False
    panel["github_api__retrieval_complete"] = False
    panel.to_parquet(root / "full_scope_weekly.parquet", index=False)
    rebind(root, "full_scope_weekly.parquet")
    composition = pd.read_parquet(root / "weekly_dimension_composition.parquet")
    composition["dimension"] = "country_code"
    composition.to_parquet(root / "weekly_dimension_composition.parquet", index=False)
    rebind(root, "weekly_dimension_composition.parquet")
    return root


def healthy():
    return {"updated_at": "2026-11-04T12:00:00Z", "stale_after_seconds": 1800,
            "overall_status": "healthy",
            "last_attempt": {"started_at": "2026-11-04T11:59:00Z", "status": "complete"},
            "last_success": {"published_at": "2026-11-04T12:00:00Z"},
            "steps": [{"name": "publish", "status": "complete"}],
            "published_snapshot": {"run_id": "fixture-one", "profile": "exploratory_composition_v1"}}


class PresentationContracts(unittest.TestCase):
    def test_web_resource_bundle_is_shared_while_view_outputs_remain_isolated(self):
        with tempfile.TemporaryDirectory() as temp:
            bundle_path = fixture(Path(temp) / "bundle")
            with patch.dict(os.environ, {"RADAR_WEB_ROOT": str(Path(temp) / "current")}):
                web_spec = importlib.util.spec_from_file_location("radar_web_cache_test_app", APP)
                web_app = importlib.util.module_from_spec(web_spec)
                web_spec.loader.exec_module(web_app)
            web_app._cached_integrated.clear()
            self.addCleanup(web_app._cached_integrated.clear)
            first, _ = web_app.load_integrated(bundle_path)
            second, _ = web_app.load_integrated(bundle_path)
            self.assertIs(first, second)
            frames = {name: frame.copy(deep=True) for name, frame in first["frames"].items()}
            metadata = deepcopy({key: first[key] for key in ("manifest", "files", "status", "errors")})
            context = web_app.load_dashboard(bundle_path, Path(temp) / "absent")
            context["artifacts"]["metrics.json"]["best_model"] = "changed-view-only"
            feature_view = web_app.features_frame(first["frames"]["weekly_features.parquet"])
            feature_view.loc[feature_view.index[0], "downloads"] = -1
            prediction_view = web_app.predictions_frame(first["frames"]["predictions.parquet"])
            prediction_view.loc[prediction_view.index[0], "prediction"] = -999
            panel = web_app.panel_frame(first)
            selected = web_app.panel_frame(first, "alpha")
            pd.testing.assert_frame_equal(selected, panel.loc[panel.tool_id.eq("alpha")])
            selected.loc[selected.index[0], "downloads"] = -2
            reader = web_app._reader()
            forecast = reader.get_forecasts(first)
            forecast.loc[forecast.index[0], "prediction_log_growth"] = -3
            history = reader.get_tool_history(first, "alpha")
            history.loc[history.index[0], "downloads"] = -4
            health = reader.get_source_health(first)
            health["model_status"]["selected_model"] = "changed-copy-only"
            for name, expected in frames.items():
                pd.testing.assert_frame_equal(first["frames"][name], expected)
            self.assertEqual({key: first[key] for key in metadata}, metadata)

    def test_non_web_bundle_cache_keeps_copy_per_reader_behavior(self):
        with tempfile.TemporaryDirectory() as temp:
            path = fixture(Path(temp) / "bundle")
            with patch.dict(os.environ, {"RADAR_WEB_ROOT": ""}):
                local_spec = importlib.util.spec_from_file_location("radar_local_cache_test_app", APP)
                local_app = importlib.util.module_from_spec(local_spec)
                local_spec.loader.exec_module(local_app)
            local_app._cached_integrated.clear()
            self.addCleanup(local_app._cached_integrated.clear)
            first, _ = local_app.load_integrated(path)
            second, _ = local_app.load_integrated(path)
            self.assertIsNot(first, second)
            first["frames"]["full_scope_weekly.parquet"].loc[0, "downloads"] = -99
            self.assertGreaterEqual(second["frames"]["full_scope_weekly.parquet"].loc[0, "downloads"], 0)

    def test_web_release_pins_all_paths_until_the_next_rerun(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp).resolve()
            first, second = base / "runs" / "first", base / "runs" / "second"
            for root in (first, second):
                root.mkdir(parents=True)
                (root / "mirror_manifest.json").write_text(json.dumps({"created_at": "2026-11-15T18:00:00Z"}))
                (root / "health.json").write_text(json.dumps({"release": root.name}))
                for name in ("radar", "study", "research", "supplementary"):
                    (root / name).mkdir()
            pointer = base / "current"
            pointer.symlink_to(first)
            pinned = app.resolve_web_release(pointer)
            replacement = base / "next"
            replacement.symlink_to(second)
            os.replace(replacement, pointer)
            self.assertEqual(pinned["root"], first)
            self.assertEqual(json.loads(pinned["health_path"].read_text())["release"], "first")
            for key, name in [("bundle_dir", "radar"), ("study_dir", "study"),
                              ("research_dir", "research"), ("supplementary_dir", "supplementary")]:
                self.assertEqual(pinned[key], first / name)
            self.assertEqual(pinned["status_path"], base / "sync_status.json")
            # A new full rerun, or live monitoring fragment tick, sees the new pointer.
            self.assertEqual(app.resolve_web_release(pointer)["root"], second)

    def test_web_release_rejects_inputs_outside_its_published_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root, outside = base / "release", base / "outside"
            root.mkdir()
            outside.mkdir()
            (root / "mirror_manifest.json").write_text("{}")
            (root / "radar").symlink_to(outside)
            with self.assertRaises(ValueError):
                app.resolve_web_release(root)

    def test_web_sync_freshness_does_not_refresh_source_health_dates(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / "release"
            root.mkdir()
            (root / "mirror_manifest.json").write_text(json.dumps({"created_at": "2026-11-15T17:59:00Z"}))
            health = root / "health.json"
            health.write_text(json.dumps(healthy()))
            original = health.read_bytes()
            release = app.resolve_web_release(root)
            status = {"status": "passed", "received_at": "2026-11-15T18:00:00Z",
                "release_id": root.name, "manifest_sha256": release["manifest_sha256"]}
            release["status_path"].write_text(json.dumps(status))
            self.assertEqual(app.read_web_sync_status(release, "2026-11-15T18:15:00Z")["state"], "fresh")
            stale = app.read_web_sync_status(release, "2026-11-15T18:15:01Z")
            self.assertEqual(stale["state"], "stale")
            self.assertEqual(stale["age_seconds"], 901)
            self.assertEqual(app.read_health(health, "2026-11-15T18:01:00Z")["state"], "unknown")
            self.assertEqual(health.read_bytes(), original)

    def test_web_sync_failed_missing_malformed_future_and_other_release_states(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / "release"
            root.mkdir()
            (root / "mirror_manifest.json").write_text("{}")
            release = app.resolve_web_release(root)
            path = release["status_path"]
            now = "2026-11-15T18:05:00Z"
            self.assertEqual(app.read_web_sync_status(release, now)["state"], "unknown")
            for raw in ("invalid", "[]", json.dumps({"status": "passed", "release_id": root.name,
                         "received_at": "2026-11-15T19:00:00Z"}),
                         json.dumps({"status": "passed", "release_id": root.name,
                         "received_at": "2026-11-15T18:00:00Z", "manifest_sha256": "bad"})):
                path.write_text(raw)
                self.assertEqual(app.read_web_sync_status(release, now)["state"], "unknown")
            path.write_text(json.dumps({"status": "failed", "last_good_retained": True}))
            self.assertEqual(app.read_web_sync_status(release, now)["state"], "failed")
            path.write_text(json.dumps({"status": "failed", "last_good_retained": True,
                "release_id": root.name, "last_received_at": "2026-11-15T18:00:00Z"}))
            failed = app.read_web_sync_status(release, now)
            self.assertEqual(failed["state"], "failed")
            self.assertEqual(failed["age_seconds"], 300)
            self.assertEqual(failed["received_at"], "2026-11-15T18:00:00+00:00")
            path.write_text(json.dumps({"status": "passed", "release_id": "other"}))
            self.assertEqual(app.read_web_sync_status(release, now)["state"], "newer")
            path.write_text(json.dumps({"status": "rolled_back", "release_id": root.name,
                                       "received_at": "2026-11-15T18:00:00Z"}))
            self.assertEqual(app.read_web_sync_status(release, now)["state"], "fresh")

    def test_unknown_requests_and_tail_keep_original_denominator(self):
        frame = pd.DataFrame([{"dimension_value": str(i), "dimension_unknown": False, "downloads": 1} for i in range(15)]
                             + [{"dimension_value": None, "dimension_unknown": True, "downloads": 5}])
        rows, plotted, total, unknown = app.composition_display(frame)
        self.assertEqual(total, 20); self.assertEqual(unknown, .25)
        self.assertEqual(plotted.downloads.sum(), 20)
        self.assertEqual(plotted.loc[plotted.category.eq("Unknown"), "request_share_pct"].item(), 25)
        self.assertAlmostEqual(rows.request_share.sum(), 1)

    def test_zero_denominator_is_unknown_and_bad_counts_rejected(self):
        frame = pd.DataFrame([{"dimension_value": None, "dimension_unknown": True, "downloads": 0}])
        self.assertIsNone(app.composition_display(frame)[3]); frame["downloads"] = -1
        with self.assertRaises(ValueError): app.composition_display(frame)

    def test_each_context_signal_uses_its_own_quality_flag(self):
        frame = pd.DataFrame({"week_start": pd.to_datetime(["2026-10-19", "2026-10-26"]),
                              "github_api__github_pr_merged_count": [0, 8],
                              "github_api__github_pr_merged_count_complete": [False, True]})
        result = app._context_values(frame, ["github_api__github_pr_merged_count"])
        self.assertTrue(pd.isna(result.iloc[0, 1])); self.assertEqual(result.iloc[1, 1], 8)

    def test_historical_exploratory_split_is_not_future(self):
        rows = app.predictions_frame(pd.DataFrame({"split": ["exploratory_2026", "future_unobserved"],
            "target_log_growth": [.2, None], "prediction_log_growth": [.1, .3],
            "outcome_start": ["2026-01-12", "2026-11-09"]}))
        self.assertEqual(len(app.holdout_rows(rows)), 1); self.assertEqual(len(app.forecast_rows({}, rows)), 1)
        self.assertIn("target_window_start", rows); self.assertTrue(app.forecast_rows({}, rows).actual.isna().all())

    def test_missing_stale_future_and_incomplete_health_are_unknown(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "health.json"; now = "2026-11-04T12:05:00Z"
            self.assertEqual(app.read_health(path, now)["state"], "unknown")
            for record in [{"overall_status": "healthy"},
                           {**healthy(), "updated_at": "2026-11-04T10:00:00Z"},
                           {**healthy(), "updated_at": "2026-11-04T13:00:00Z"},
                           {**healthy(), "steps": ["malformed"]},
                           {**healthy(), "last_success": {"published_at": "invalid"}}]:
                path.write_text(json.dumps(record)); self.assertEqual(app.read_health(path, now)["state"], "unknown")

    def test_live_health_changes_without_a_snapshot_change(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "health.json"; record = healthy(); path.write_text(json.dumps(record))
            self.assertEqual(app.read_health(path, "2026-11-04T12:05:00Z")["state"], "healthy")
            record["steps"][0]["status"] = "failed"; path.write_text(json.dumps(record))
            self.assertEqual(app.read_health(path, "2026-11-04T12:05:00Z")["state"], "degraded")


class DashboardSmoke(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.bundle = fixture(self.root / "bundle")
        self.env = patch.dict(os.environ, {"RADAR_BUNDLE_DIR": str(self.bundle),
            "RADAR_STUDY_DIR": str(self.root / "absent-primary"), "RADAR_HEALTH_PATH": str(self.root / "health.json"),
            "RADAR_WEB_ROOT": ""})
        self.env.start(); app._cached_integrated.clear(); app._composition_rows.clear()

    def tearDown(self): self.env.stop(); self.temp.cleanup()

    def run_app(self):
        result = AppTest.from_file(str(APP), default_timeout=30).run()
        self.assertFalse(result.exception, result.exception); return result

    def test_candidate_future_and_historical_views_stay_separate(self):
        at = self.run_app()
        self.assertEqual(at.selectbox(key="radar_model").value, "histgb_composition")
        self.assertIn("Exploratory", at.selectbox(key="radar_model").options[0])
        self.assertTrue(any("actual generation date" in item.value for item in at.caption))
        self.assertEqual(at.radio(key="prediction_view").value, "Future forecast")
        at.radio(key="prediction_view").set_value("Historical backtest").run(); self.assertFalse(at.exception)
        self.assertTrue(any("outcomes shown have already occurred" in item.value for item in at.warning))

    def test_seven_views_keep_report_benchmark_separate(self):
        at = self.run_app()
        self.assertEqual(at.radio(key="navigation").options, [
            "Radar", "Tool explorer", "Research evidence", "Methods lab",
            "Evaluation", "Data spine", "Monitoring",
        ])
        self.assertIn("Ranking options", [item.label for item in at.expander])
        at.radio(key="navigation").set_value("Evaluation").run()
        self.assertFalse(at.exception, at.exception)
        self.assertTrue(any("separate exploratory benchmark" in item.value
                            and "0.104" in item.value and "77.6%" in item.value
                            for item in at.caption))

    def test_offline_demo_reports_saved_health_without_live_refresh(self):
        release = self.root / "release"
        fixture(release / "radar")
        (release / "mirror_manifest.json").write_text(json.dumps({"created_at": "2026-11-04T12:01:00Z"}))
        (release / "health.json").write_text(json.dumps(healthy()))
        with patch.dict(os.environ, {"RADAR_OFFLINE_DEMO": "1", "RADAR_WEB_ROOT": str(release)}):
            at = self.run_app()
            self.assertTrue(any("Offline demo" in item.value and "2026 12:01 UTC" in item.value for item in at.caption))
            self.assertEqual(at.radio(key="prediction_view").value, "Saved forecast")
            self.assertNotIn("Check for updates", [item.label for item in at.button])
            self.assertNotIn("Publication details", [item.label for item in at.expander])
            at.radio(key="navigation").set_value("Monitoring").run()
            self.assertFalse(at.exception, at.exception)
            self.assertNotIn("Refresh monitoring", [item.label for item in at.button])
            self.assertEqual({item.label: item.value for item in at.metric}["Recorded pipeline status"], "Healthy")
            self.assertTrue(any("1.0 minutes" in item.value for item in at.caption))
            self.assertNotIn("Free storage", [item.label for item in at.metric])

    def test_web_mode_uses_received_bundle_and_warns_when_sync_is_stale(self):
        web = self.root / "web"
        release = web / "runs" / "received-one"
        fixture(release / "radar", "baseline_fallback")
        (release / "mirror_manifest.json").write_text(json.dumps({"created_at": "2026-11-15T17:59:00Z"}))
        source_health = healthy()
        (release / "health.json").write_text(json.dumps(source_health))
        (web / "current").symlink_to(release)
        (web / "sync_status.json").write_text(json.dumps({"status": "passed", "release_id": release.name,
                                                        "received_at": "2026-11-15T18:00:00Z"}))
        with patch.dict(os.environ, {"RADAR_WEB_ROOT": str(web / "current"),
                "RADAR_WEB_STATUS_PATH": str(web / "sync_status.json"),
                "RADAR_BUNDLE_DIR": str(self.root / "wrong-bundle"),
                "RADAR_RESEARCH_DIR": str(self.root / "wrong-research")}):
            at = self.run_app()
            self.assertEqual(at.selectbox(key="radar_model").value, "histgb_dl_release")
            self.assertTrue(any("Website checked" in item.value for item in at.caption))
            self.assertTrue(any("Website updates are delayed" in item.value for item in at.warning))
            at.radio(key="navigation").set_value("Monitoring").run()
            self.assertFalse(at.exception, at.exception)
            self.assertEqual({item.label: item.value for item in at.metric}["Pipeline status"], "Unknown")
        self.assertEqual(json.loads((release / "health.json").read_text()), source_health)

    def test_shared_web_bundle_is_unchanged_after_real_view_reruns(self):
        web = self.root / "web-views"
        release = web / "runs" / "shared-one"
        bundle_path = fixture(release / "radar")
        (release / "mirror_manifest.json").write_text(json.dumps({"created_at": pd.Timestamp.now(tz="UTC").isoformat()}))
        (web / "current").symlink_to(release)
        (web / "sync_status.json").write_text(json.dumps({"status": "passed", "release_id": release.name,
            "received_at": pd.Timestamp.now(tz="UTC").isoformat()}))
        shared = app._reader().load_bundle(bundle_path)
        frames = {name: frame.copy(deep=True) for name, frame in shared["frames"].items()}
        metadata = deepcopy({key: shared[key] for key in ("manifest", "files", "status", "errors")})
        with patch.dict(os.environ, {"RADAR_WEB_ROOT": str(web / "current"),
                "RADAR_WEB_STATUS_PATH": str(web / "sync_status.json")}), \
                patch("radar.data_access.load_bundle", return_value=shared) as loader:
            at = self.run_app()
            for page in ("Tool explorer", "Data spine", "Evaluation", "Research evidence", "Methods lab", "Monitoring", "Radar"):
                at.radio(key="navigation").set_value(page).run()
                self.assertFalse(at.exception, at.exception)
            loader.assert_called_once()
        for name, expected in frames.items():
            pd.testing.assert_frame_equal(shared["frames"][name], expected)
        self.assertEqual({key: shared[key] for key in metadata}, metadata)

    def test_missing_web_release_does_not_fall_back_to_a_local_c0_bundle(self):
        with patch.dict(os.environ, {"RADAR_WEB_ROOT": str(self.root / "missing-web-release")}):
            at = self.run_app()
        self.assertTrue(any("saved results are unavailable" in item.value for item in at.error))
        self.assertFalse(at.selectbox)

    def test_tool_distribution_preserves_unknown_and_missing_context(self):
        at = self.run_app(); at.radio(key="navigation").set_value("Tool explorer").run(); self.assertFalse(at.exception)
        at.selectbox(key="mix_dimension").set_value("country_code").run(); self.assertFalse(at.exception)
        values = {item.label: item.value for item in at.metric}
        self.assertEqual(values["Unknown share"], "30.0%")
        self.assertEqual(values["Requests represented"], "10")
        self.assertTrue(any("unknown under" in item.value for item in at.info))
        at.radio(key="navigation").set_value("Data spine").run(); self.assertFalse(at.exception)
        self.assertTrue(any("Collection-complete tool-weeks" in item.value.columns for item in at.dataframe))

    def test_incomplete_week_never_gets_a_composition_chart(self):
        panel = pd.read_parquet(self.bundle / "full_scope_weekly.parquet"); panel["downloads__rich_week_complete"] = False
        panel.to_parquet(self.bundle / "full_scope_weekly.parquet", index=False); rebind(self.bundle, "full_scope_weekly.parquet")
        at = self.run_app(); at.radio(key="navigation").set_value("Tool explorer").run(); self.assertFalse(at.exception)
        self.assertFalse(any(item.label == "Request dimension" for item in at.selectbox))
        self.assertTrue(any("No complete request-distribution weeks" in item.value for item in at.info))

    def test_corrupt_bundle_falls_back_without_exposing_candidate(self):
        path = self.bundle / "metrics.json"; path.write_text(path.read_text() + " ")
        at = self.run_app()
        self.assertTrue(any("integrated snapshot could not be verified" in item.value for item in at.warning))
        self.assertFalse(any(item.label == "Model" for item in at.selectbox)); self.assertIn("Data evidence", at.radio(key="navigation").options)

    def test_corrupt_integrated_bundle_can_use_a_verified_primary_study(self):
        primary = make_bundle(self.root / "primary", "baseline_fallback")
        metrics = {"profile": "validated_primary", "best_model": "histgb_dl_release",
                   "analysis_type": "post_audit_corrective_sensitivity", "excluded_feature_groups": ["gh", "research"]}
        status = {"primary_analysis_ready": True, "publication_status": "validated_primary",
                  "spark_validation": {"ok": True, "mismatch_rows": 0}}
        quality = {"profile": "validated_primary", "validation_status": "passed", "sources": {
            "pypi": {"status": "primary_enabled"}, "pypi_releases": {"status": "primary_enabled"},
            "gharchive": {"primary_eligible": False}}}
        for name, value in [("metrics.json", metrics), ("study_status.json", status), ("data_quality.json", quality)]:
            (primary / name).write_text(json.dumps(value))
        (self.bundle / "metrics.json").write_text("corrupt")
        with patch.dict(os.environ, {"RADAR_STUDY_DIR": str(primary)}):
            at = self.run_app()
        self.assertEqual(at.selectbox(key="radar_model").value, "histgb_dl_release")
        self.assertIn("Data evidence", at.radio(key="navigation").options)
        self.assertTrue(any("integrated snapshot could not be verified" in item.value for item in at.warning))

    def test_integrated_baseline_fallback_is_explicit(self):
        baseline = fixture(self.root / "baseline", "baseline_fallback")
        with patch.dict(os.environ, {"RADAR_BUNDLE_DIR": str(baseline)}):
            at = self.run_app()
        self.assertEqual(at.selectbox(key="radar_model").value, "histgb_dl_release")
        self.assertTrue(any("Primary baseline fallback" in item.value for item in at.warning))

    def test_missing_health_is_unknown_while_published_results_stay_visible(self):
        at = self.run_app(); at.radio(key="navigation").set_value("Monitoring").run(); self.assertFalse(at.exception)
        self.assertEqual({item.label:item.value for item in at.metric}["Pipeline status"], "Unknown")
        self.assertTrue(any("Monitoring is unavailable" in item.value for item in at.warning))

    def test_monitoring_exposes_quality_cooldowns_and_storage_guard(self):
        record = healthy(); record["updated_at"] = pd.Timestamp.now(tz="UTC").isoformat()
        record["sources"] = [{"source": "dependency", "status": "complete", "quality_status": "needs_review"}]
        record["workers"] = [{"name": "github", "status": "cooldown", "retry_after": "2026-11-04T14:00:00Z",
                              "historical_failed_cycles": 2, "active_stream_cycles": 1}]
        record["disk"] = {"free_gib": 60, "minimum_free_gib": 15}
        (self.root / "health.json").write_text(json.dumps(record))
        at = self.run_app(); at.radio(key="navigation").set_value("Monitoring").run(); self.assertFalse(at.exception)
        self.assertTrue(any("quality_status" in item.value.columns for item in at.dataframe))
        self.assertTrue(any("retry_after" in item.value.columns and "active_stream_cycles" in item.value.columns for item in at.dataframe))
        self.assertTrue(any("15.0 GiB minimum free" in item.value for item in at.caption))


if __name__ == "__main__": unittest.main()
