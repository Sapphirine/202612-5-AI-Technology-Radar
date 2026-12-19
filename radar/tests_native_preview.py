"""Focused native-vintage boundary tests, no provider access or model fits."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from radar import native_preview_public as n

PROJECT = Path(os.environ.get("RADAR_TEST_PROJECT", Path(__file__).resolve().parents[1]))
sys.path[:0] = [str(PROJECT), str(PROJECT / "study")]
import build_weekly as bw
from source_quality import GH_NUMERIC


def daily_fixture():
    index = pd.date_range("2023-01-01", periods=180, freq="D")
    p = pd.DataFrame({"tool_id": "fixture", "date": index,
                      "dl_downloads": 100., "release_count": 0.})
    r = pd.DataFrame({"tool_id": "fixture", "date": index, "downloads": 80.})
    coverage = pd.DataFrame([{"tool_id": "fixture", "first_visible_artifact": "2022-01-01T00:00:00Z"}])
    return p, r, coverage


class NativeBoundaries(unittest.TestCase):
    def test_full_native_series_drives_lags_baseline_targets(self):
        p, r, coverage = daily_fixture()
        f, delta = n.coherent_weekly(r, p, coverage, pd.Timestamp("2023-06-30", tz="UTC"), bw.weekly_rows, GH_NUMERIC)
        self.assertEqual(len(delta), 180)
        good = f.dropna(subset=["target_log_growth", "dl_lag_7"])
        self.assertTrue(good.dl_lag_0.eq(560).all())
        self.assertTrue(good.dl_lag_7.eq(560).all())
        self.assertTrue(good.baseline_median_downloads.eq(560).all())
        self.assertTrue(good.future_median_downloads.eq(560).all())
        self.assertTrue(good.target_log_growth.eq(0).all())
        self.assertTrue(good.target_sustained.eq(0).all())
        self.assertTrue(f.gh_event_count.isna().all())

    def test_missing_native_day_remains_unknown_not_primary_fill(self):
        p, r, coverage = daily_fixture()
        r.loc[r.date.eq(pd.Timestamp("2023-03-15")), "downloads"] = np.nan
        f, _ = n.coherent_weekly(r, p, coverage, pd.Timestamp("2023-06-30", tz="UTC"), bw.weekly_rows, GH_NUMERIC)
        week = f.set_index("week_start").loc[pd.Timestamp("2023-03-13", tz="UTC")]
        self.assertTrue(pd.isna(week.dl_downloads))
        self.assertEqual(week.dl_coverage_days, 6)
        self.assertFalse(week.prediction_eligible)

    def test_preartifact_nulls_and_incomplete_calendar_week_stay_missing(self):
        p, r, coverage = daily_fixture()
        coverage.loc[0, "first_visible_artifact"] = "2023-01-10T12:00:00Z"
        r.loc[r.date.lt(pd.Timestamp("2023-01-10")), "downloads"] = np.nan
        p.loc[p.date.lt(pd.Timestamp("2023-01-10")), "release_count"] = np.nan
        f, _ = n.coherent_weekly(r, p, coverage, pd.Timestamp("2023-06-30", tz="UTC"), bw.weekly_rows, GH_NUMERIC)
        self.assertEqual(f.week_start.min(), pd.Timestamp("2023-01-02", tz="UTC"))
        self.assertTrue(f.loc[f.week_start.lt(pd.Timestamp("2023-01-16", tz="UTC")), "dl_downloads"].isna().all())

    def test_wrong_source_alias_and_duplicate_keys_are_rejected(self):
        p, r, coverage = daily_fixture()
        for bad in [r.rename(columns={"downloads": "dl_downloads"}), pd.concat([r, r.iloc[[0]]])]:
            with self.assertRaises(ValueError):
                n.coherent_weekly(bad, p, coverage, pd.Timestamp("2023-06-30", tz="UTC"), bw.weekly_rows, GH_NUMERIC)

    def test_negative_fractional_and_infinite_captured_counts_rejected(self):
        p, r, coverage = daily_fixture()
        for value in [-1., .5, float("inf")]:
            bad = r.copy(); bad.loc[0, "downloads"] = value
            with self.assertRaises(ValueError):
                n.coherent_weekly(bad, p, coverage, pd.Timestamp("2023-06-30", tz="UTC"), bw.weekly_rows, GH_NUMERIC)

    def test_non_midnight_daily_time_and_non_monday_week_rejected(self):
        p, r, coverage = daily_fixture()
        r.loc[0, "date"] += pd.Timedelta(seconds=1)
        with self.assertRaises(ValueError):
            n.coherent_weekly(r, p, coverage, pd.Timestamp("2023-06-30", tz="UTC"), bw.weekly_rows, GH_NUMERIC)
        with self.assertRaises(ValueError):
            n.keyed(pd.DataFrame({"tool_id": ["x"], "week_start": ["2026-11-03"]}))

    def test_primary_release_source_is_preserved_while_demand_is_native(self):
        p, r, coverage = daily_fixture()
        p.loc[p.date.eq(pd.Timestamp("2023-02-15")), "release_count"] = 2
        f, _ = n.coherent_weekly(r, p, coverage, pd.Timestamp("2023-06-30", tz="UTC"), bw.weekly_rows, GH_NUMERIC)
        row = f.set_index("week_start").loc[pd.Timestamp("2023-02-13", tz="UTC")]
        self.assertEqual(row.release_count, 2)
        self.assertEqual(row.dl_downloads, 560)

    def test_future_change_cannot_change_past_predictor_values(self):
        p, r, coverage = daily_fixture()
        a, _ = n.coherent_weekly(r, p, coverage, pd.Timestamp("2023-06-30", tz="UTC"), bw.weekly_rows, GH_NUMERIC)
        r.loc[r.date.ge(pd.Timestamp("2023-05-01")), "downloads"] = 10000
        b, _ = n.coherent_weekly(r, p, coverage, pd.Timestamp("2023-06-30", tz="UTC"), bw.weekly_rows, GH_NUMERIC)
        cols = ["dl_downloads", "dl_lag_0", "dl_lag_7", "dl_log_change_4w", "baseline_median_downloads"]
        pd.testing.assert_frame_equal(a.loc[a.week_start.lt(pd.Timestamp("2023-05-01", tz="UTC")), cols],
                                      b.loc[b.week_start.lt(pd.Timestamp("2023-05-01", tz="UTC")), cols])

    def test_hash_mutation_and_symlink_escape_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); p = root / "saved.json"; p.write_text("{}")
            manifest = {"files": {p.name: n.sha(p)}}
            n.verify_file(root, manifest, p.name)
            p.write_text('{"changed":true}')
            with self.assertRaises(ValueError): n.verify_file(root, manifest, p.name)
            with self.assertRaises(ValueError): n.verify_file(root, manifest, "../escape")
            p.unlink(); p.symlink_to("/etc/hosts")
            with self.assertRaises(ValueError): n.verify_file(root, manifest, p.name)

    def test_recipe_exactly_matches_frozen_helper_preprocessing_without_model_fit(self):
        from study import model_study as ms
        from radar import modeling as rm
        columns = sorted(["dl_log_change_1w", "relative_lag_0", "dim__dl_version_entropy", "cat__nlp"])
        pipe = n.pipeline(columns, set(rm.BASE))
        parameters = pipe.get_params()
        self.assertEqual(parameters["model__loss"], "absolute_error")
        self.assertEqual(parameters["model__max_iter"], 120)
        self.assertFalse(parameters["model__early_stopping"])
        self.assertEqual(parameters["model__random_state"], 6893)
        transforms = parameters["imputer__transformers"]
        self.assertEqual(transforms[0][2], ["dl_log_change_1w"])
        self.assertTrue(transforms[0][1].add_indicator)
        self.assertFalse(transforms[1][1].add_indicator)
        helper_path = Path(__file__).with_name("frozen_helper_for_test.py")
        if helper_path.is_file():
            spec = importlib.util.spec_from_file_location("frozen_helper_test", helper_path)
            helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
            old = helper.pipeline(ms, columns, set(rm.BASE)); old.set_params(model__loss="absolute_error")
            x = pd.DataFrame({c: [1., np.nan, 3.] for c in columns})
            np.testing.assert_array_equal(pipe[:2].fit_transform(x), old[:2].fit_transform(x))
            self.assertEqual(pipe.named_steps["model"].get_params(), old.named_steps["model"].get_params())

    def test_three_sensitivity_calls_use_training_medians_and_are_nonadditive(self):
        class Model:
            calls = 0
            def predict(self, x):
                self.calls += 1
                return x.sum(axis=1).to_numpy() ** 2
        columns = ["relative_lag_0", "dim__mix", "cat__nlp"]
        train = pd.DataFrame({c: [0., 1., 2.] for c in columns})
        now = pd.DataFrame({c: [3.] for c in columns})
        model = Model()
        result, groups = n.neutralized_sensitivities(model, train, now, columns,
                                                    actual=np.array([81.]), floor=np.array([-100.]))
        self.assertEqual(model.calls, 3)
        self.assertEqual(set(groups), {"relative_history", "request_mix", "category_controls"})
        for value in result.values(): self.assertEqual(value[0], 32.)
        self.assertNotEqual(sum(x[0] for x in result.values()), 81.-9.)


if __name__ == "__main__":
    unittest.main()
