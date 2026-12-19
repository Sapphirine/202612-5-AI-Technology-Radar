"""Temporal, preprocessing, source-gate and cache tests for the live candidate."""
from pathlib import Path
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from radar import modeling as m


class DummyModel:
    def fit(self, x, y):
        self.value = float(np.median(y)); return self

    def predict(self, x):
        return np.full(len(x), self.value)


def fixture():
    parts, rich = [], []
    for tool in ["a", "b"]:
        weeks = pd.date_range("2023-01-02", periods=200, freq="W-MON", tz="UTC")
        f = pd.DataFrame({"tool_id": tool, "week_start": weeks})
        f["dl_downloads"] = 100 + np.arange(200) * 3 + (np.arange(200) % 7) * 5 + (tool == "b") * 30
        for lag in range(8): f[f"dl_lag_{lag}"] = f.dl_downloads.shift(lag)
        f["dl_log_downloads"] = np.log1p(f.dl_downloads)
        for lag in [1, 4, 8]: f[f"dl_log_change_{lag}w"] = f.dl_log_downloads - f.dl_log_downloads.shift(lag)
        f["dl_log_median_4w"] = np.log1p(f.dl_downloads.rolling(4, min_periods=4).median())
        f["release_count"] = (np.arange(200) % 13 == 0).astype(float)
        f["release_count_4w"] = f.release_count.rolling(4, min_periods=4).sum()
        f["tool_age_weeks"] = np.arange(200) + 30
        f["dl_coverage_days"] = 7
        f["feature_cutoff"] = weeks + pd.Timedelta(days=9)
        f["label_available_at"] = weeks + pd.Timedelta(days=72)
        baseline = f.dl_downloads.rolling(8, min_periods=8).median()
        future = pd.concat([f.dl_downloads.shift(-k) for k in range(2, 10)], axis=1)
        full = future.notna().all(axis=1)
        f["target_log_growth"] = (np.log1p(future.median(axis=1)) - np.log1p(baseline)).where(full)
        f["target_sustained"] = future.gt(1.1 * baseline, axis=0).sum(axis=1).ge(6).astype(float).where(full & baseline.notna())
        f["prediction_eligible"] = baseline.notna() & f.feature_cutoff.le(pd.Timestamp("2026-11-03T01:25:00Z"))
        f["coverage_complete"] = f.prediction_eligible & f.target_log_growth.notna() & f.label_available_at.le(pd.Timestamp("2026-11-03T01:25:00Z"))
        parts.append(f)
        r = f[[*m.KEYS, "feature_cutoff"]].copy()
        r["rich_dl_downloads"] = f.dl_downloads
        r["rich_week_complete"] = True
        r["download_coverage_days"] = r["query_coverage_days"] = 7
        for dim in m.DIM_NAMES:
            r["dl_" + dim + "_unknown_share"] = .2
            r["dl_" + dim + "_entropy"] = -(np.array([.2, .4, .4]) * np.log([.2, .4, .4])).sum()
            r["dl_" + dim + "_top_known_share"] = .4
        r["dl_version_distinct_known"] = r["dl_country_distinct_known"] = 2
        r["dl_recent_version_28d_share_lower_bound"] = .2
        r["dl_release_date_known_share"] = 1.
        rich.append(r)
    return pd.concat(parts, ignore_index=True), pd.concat(rich, ignore_index=True)


def write_sources(root, primary, rich):
    p, r = root / "primary", root / "rich"
    p.mkdir(); r.mkdir()
    primary.to_parquet(p / "weekly_features.parquet", index=False)
    policy = {"profile": "validated_primary", "source_policy": "capture_quality_v1",
        "excluded_feature_groups": ["gh", "research"], "enabled_feature_groups": ["dl", "release", "controls"],
        "sources": {"gharchive": {"primary_eligible": False, "capture_validated": False}}}
    (p / "source_quality.json").write_text(json.dumps(policy))
    q = {"profile": "validated_primary", "source_policy": "capture_quality_v1",
        "excluded_feature_groups": ["gh", "research"], "validation_status": "passed",
        "as_of": "2026-11-03T01:25:00Z", "cohort_sha256": "a" * 64,
        "source_policy_sha256": m._sha(p / "source_quality.json"),
        "input_hashes": {"weekly_features.parquet": m._sha(p / "weekly_features.parquet"), "source_quality.json": m._sha(p / "source_quality.json")}}
    (p / "data_quality.json").write_text(json.dumps(q))
    rich.to_parquet(r / "weekly_download_dimension_features.parquet", index=False)
    rows = []
    for record in rich.to_dict("records"):
        for dimension in m.DIM_NAMES.values():
            for value, unknown, share in [("x", False, .4), ("y", False, .4), (None, True, .2)]:
                rows.append({**{k: record[k] for k in m.KEYS}, "dimension": dimension,
                    "dimension_value": value, "dimension_unknown": unknown, "downloads": record["rich_dl_downloads"] * share})
    pd.DataFrame(rows).to_parquet(r / "weekly_dimension_composition.parquet", index=False)
    manifest = {"source": "pypi_download_dimensions", "status": "partial", "registry_sha256": "a" * 64,
        "files": {name: m._sha(r / name) for name in ["weekly_download_dimension_features.parquet", "weekly_dimension_composition.parquet"]}}
    (r / "manifest.json").write_text(json.dumps(manifest))
    return p, r


def fake_cached(train, recipe, cutoff, cache_dir, force=False):
    if not train.label_available_at.le(cutoff).all(): raise AssertionError("Future training label")
    return DummyModel().fit(train[recipe["features"]], train.target_log_growth), {
        "cache_hit": False, "fitted_at": "2026-11-04T00:00:00Z", "signature": {"cutoff": cutoff.isoformat()}}


class FeatureTests(unittest.TestCase):
    def setUp(self): self.p, self.r = fixture()

    def test_exact_predictor_schema_and_known_conditioning(self):
        f = m.build_features(self.p, self.r)
        self.assertEqual(len(m.BASE), 17); self.assertEqual(len(m.EXTRAS), 18)
        self.assertEqual(len(set(m.RECIPES[m.SELECTED]["features"])), 35)
        x = f.iloc[30]
        self.assertAlmostEqual(x.dim__dl_python_entropy, np.log(2))
        self.assertAlmostEqual(x.dim__dl_python_top_known_share, .5)
        self.assertFalse(any("quality" in c or "eligible" in c for c in m.RECIPES[m.SELECTED]["features"]))

    def test_unknown_coverage_and_partial_week_are_not_zero(self):
        self.r.loc[30, "dl_python_unknown_share"] = .9
        self.r.loc[31, "rich_week_complete"] = False
        f = m.build_features(self.p, self.r).set_index(m.KEYS)
        a = f.loc[("a", self.r.loc[30, "week_start"])]
        b = f.loc[("a", self.r.loc[31, "week_start"])]
        self.assertTrue(pd.isna(a.dim__dl_python_entropy))
        self.assertTrue(pd.isna(b.dim__dl_version_entropy))
        self.assertFalse(b.composition_week_complete)

    def test_future_rich_values_do_not_change_past_features(self):
        old = m.build_features(self.p, self.r)
        self.r.loc[self.r.week_start.ge("2026-01-01"), "dl_version_distinct_known"] = 900
        new = m.build_features(self.p, self.r)
        mask = old.week_start.lt("2026-01-01")
        pd.testing.assert_frame_equal(old.loc[mask, m.KEYS + m.EXTRAS], new.loc[mask, m.KEYS + m.EXTRAS])

    def test_reject_duplicate_calendar_gaps_and_bad_timestamps(self):
        with self.assertRaises(ValueError): m.build_features(pd.concat([self.p, self.p.iloc[:1]]), self.r)
        with self.assertRaises(ValueError): m.build_features(self.p.drop(index=30), self.r)
        bad = self.p.copy(); bad.loc[30, "feature_cutoff"] -= pd.Timedelta(days=1)
        with self.assertRaises(ValueError): m.build_features(bad, self.r)
        bad = self.p.copy(); bad.loc[30, "label_available_at"] = bad.loc[30, "week_start"] + pd.Timedelta(days=71)
        with self.assertRaises(ValueError): m.build_features(bad, self.r)

    def test_reject_mismatched_totals_and_unrelated_tool(self):
        self.r.loc[30, "rich_dl_downloads"] += 1
        with self.assertRaises(ValueError): m.build_features(self.p, self.r)
        self.r.loc[30, "rich_dl_downloads"] -= 1; self.r.loc[30, "tool_id"] = "alien"
        with self.assertRaises(ValueError): m.build_features(self.p, self.r)

    def test_primary_indicator_reproduces_frozen_pipeline_exactly(self):
        f = m._primary(self.p)
        train = f.loc[f.week_start.ge("2023-02-20") & f.week_start.lt("2025-01-01") & f.target_log_growth.notna()]
        self.assertTrue(train.dl_log_change_8w.isna().any())
        a = m.ms.build_pipeline("histgb", n_jobs=1); b = m._pipeline(m.RECIPES[m.FALLBACK])
        with m.ms.limited_threads(1):
            a.fit(train[m.BASE], train.target_log_growth); b.fit(train[m.BASE], train.target_log_growth)
            np.testing.assert_array_equal(a.predict(train[m.BASE]), b.predict(train[m.BASE]))


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.p, self.r = fixture(); self.frame = m.build_features(self.p, self.r)
        self.cut = pd.Timestamp("2025-01-15", tz="UTC")
        self.train = m.ms.select_train_rows(self.frame, self.cut).sort_values(["week_start", "tool_id"])

    def test_reuses_only_unchanged_mature_training_and_cutoff(self):
        with tempfile.TemporaryDirectory() as d, patch.object(m, "_pipeline", side_effect=lambda r: DummyModel()) as factory:
            _, a = m._fit_cached(self.train, m.RECIPES[m.FALLBACK], self.cut, d)
            changed = self.frame.copy(); changed.loc[changed.label_available_at.gt(self.cut), "target_log_growth"] = 500
            train = m.ms.select_train_rows(changed, self.cut).sort_values(["week_start", "tool_id"])
            _, b = m._fit_cached(train, m.RECIPES[m.FALLBACK], self.cut, d)
            self.assertFalse(a["cache_hit"]); self.assertTrue(b["cache_hit"]); self.assertEqual(factory.call_count, 1)
            train = train.copy(); train.loc[train.index[0], "target_log_growth"] += .1
            m._fit_cached(train, m.RECIPES[m.FALLBACK], self.cut, d)
            self.assertEqual(factory.call_count, 2)
            m._fit_cached(train, m.RECIPES[m.FALLBACK], self.cut + pd.Timedelta(days=7), d)
            self.assertEqual(factory.call_count, 3)

    def test_corrupt_cache_is_refitted_and_force_refit_is_explicit(self):
        with tempfile.TemporaryDirectory() as d, patch.object(m, "_pipeline", side_effect=lambda r: DummyModel()) as factory:
            _, a = m._fit_cached(self.train, m.RECIPES[m.FALLBACK], self.cut, d)
            Path(a["model_path"]).write_bytes(b"not a model")
            _, b = m._fit_cached(self.train, m.RECIPES[m.FALLBACK], self.cut, d)
            self.assertFalse(b["cache_hit"]); self.assertEqual(factory.call_count, 2)
            m._fit_cached(self.train, m.RECIPES[m.FALLBACK], self.cut, d, True)
            self.assertEqual(factory.call_count, 3)


class ArtifactTests(unittest.TestCase):
    def build(self, root, primary=None, rich=None, absent=False):
        p0, r0 = fixture(); p, r = write_sources(root, primary if primary is not None else p0, rich if rich is not None else r0)
        out = root / "output"
        with patch.object(m, "_fit_cached", side_effect=fake_cached):
            result = m.build_artifacts(p, None if absent else r, out, "2026-11-04T00:00:00Z")
        return result, out

    def test_live_cutoff_recomputed_and_only_selected_redacted_forecasts(self):
        with tempfile.TemporaryDirectory() as d:
            result, out = self.build(Path(d))
            self.assertEqual(result["status"], "candidate_ready")
            f = pd.read_parquet(out / "latest_forecasts.parquet")
            self.assertEqual(set(f.model), {m.SELECTED}); self.assertEqual(len(f), 2)
            self.assertTrue(f.week_start.eq(pd.Timestamp("2026-10-26", tz="UTC")).all())
            self.assertTrue(f[["target_log_growth", "target_sustained", "future_median_downloads", "observed_future_median_downloads"]].isna().all().all())
            self.assertTrue(f.train_cutoff.eq(pd.Timestamp("2026-10-14", tz="UTC")).all())
            self.assertTrue((f.generated_at >= f.feature_cutoff).all())
            features = pd.read_parquet(out / "model_features.parquet")
            latest = features.loc[features.week_start.eq(f.week_start.iloc[0])]
            self.assertTrue(latest.prediction_eligible.all()); self.assertFalse(latest.historical_prediction_eligible.any())
            self.assertFalse((out / "weekly_features.parquet").exists())
            metadata = json.loads((out / "metrics.json").read_text())
            self.assertEqual(metadata["best_model"], m.SELECTED)
            self.assertEqual(metadata["candidate_model"], m.SELECTED)
            self.assertEqual(metadata["target_semantics"], m.ms.TARGET_SEMANTICS)
            self.assertTrue(metadata["selection"]["fixed_predeclared_2025"])
            self.assertEqual(metadata["selection"]["model"], m.SELECTED)
            self.assertEqual(metadata["selection"]["n_weeks"], 42)
            self.assertEqual(metadata["selection"]["n_tools"], 2)

    def test_missing_rich_source_has_explicit_baseline_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            result, out = self.build(Path(d), absent=True)
            self.assertEqual(result["status"], "baseline_fallback")
            self.assertEqual(result["selected_model"], m.FALLBACK)
            self.assertTrue(result["reasons"])
            self.assertEqual(set(pd.read_parquet(out / "latest_forecasts.parquet").model), {m.FALLBACK})
            self.assertNotIn(m.SELECTED, set(pd.read_parquet(out / "predictions.parquet").model))
            metadata = json.loads((out / "metrics.json").read_text())
            self.assertEqual(metadata["best_model"], m.FALLBACK)
            self.assertEqual(metadata["selection"]["model"], m.SELECTED)
            self.assertTrue(metadata["selection"]["fixed_predeclared_2025"])

    def test_latest_partial_rich_does_not_silently_score_old_candidate_week(self):
        p, r = fixture(); r.loc[r.week_start.eq(r.week_start.max()), "rich_week_complete"] = False
        with tempfile.TemporaryDirectory() as d:
            result, out = self.build(Path(d), p, r)
            self.assertEqual(result["status"], "baseline_fallback")
            f = pd.read_parquet(out / "latest_forecasts.parquet")
            self.assertEqual(set(f.model), {m.FALLBACK})
            self.assertEqual(f.week_start.max(), p.week_start.max())

    def test_primary_hash_failure_is_not_fallback_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); p, r = write_sources(root, *fixture())
            original = m._sha(p / "weekly_features.parquet")
            report = json.loads((p / "data_quality.json").read_text()); report["input_hashes"]["weekly_features.parquet"] = "b" * 64
            (p / "data_quality.json").write_text(json.dumps(report))
            with self.assertRaises(ValueError): m.build_artifacts(p, r, root / "output", "2026-11-04T00:00:00Z")
            self.assertEqual(m._sha(p / "weekly_features.parquet"), original)
            self.assertFalse((root / "output/model_manifest.json").exists())

    def test_bad_rich_hash_is_a_labeled_baseline_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); p, r = write_sources(root, *fixture())
            manifest = json.loads((r / "manifest.json").read_text())
            manifest["files"]["weekly_download_dimension_features.parquet"] = "0" * 64
            (r / "manifest.json").write_text(json.dumps(manifest))
            with patch.object(m, "_fit_cached", side_effect=fake_cached):
                result = m.build_artifacts(p, r, root / "output", "2026-11-04T00:00:00Z")
            self.assertEqual(result["status"], "baseline_fallback")
            self.assertIn("hash binding failed", result["reasons"][0]["reason"])

    def test_candidate_fit_failure_keeps_all_reference_rows_and_no_candidate_zeros(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); p, r = write_sources(root, *fixture())
            def failure(train, recipe, cutoff, cache_dir, force=False):
                if len(recipe["features"]) == 35: raise RuntimeError("candidate fit failed")
                return fake_cached(train, recipe, cutoff, cache_dir, force)
            with patch.object(m, "_fit_cached", side_effect=failure):
                result = m.build_artifacts(p, r, root / "output", "2026-11-04T00:00:00Z")
            self.assertEqual(result["status"], "baseline_fallback")
            forecasts = pd.read_parquet(root / "output/latest_forecasts.parquet")
            self.assertEqual(set(forecasts.model), {m.FALLBACK})
            self.assertTrue(np.isfinite(forecasts.prediction_log_growth).all())
            self.assertTrue(forecasts.prediction_log_growth.ne(0).all())
            predictions = pd.read_parquet(root / "output/predictions.parquet")
            self.assertEqual(predictions.model.nunique(), 7)
            self.assertEqual(predictions.groupby("model").size().nunique(), 1)

    def test_future_asof_is_rejected(self):
        with self.assertRaises(ValueError): m.build_artifacts("/missing", None, "/missing", "2200-01-01")


if __name__ == "__main__": unittest.main()
