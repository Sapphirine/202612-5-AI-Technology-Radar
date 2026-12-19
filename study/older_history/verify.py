"""Recompute the older-history comparison from the archived forecasts, offline."""
import gzip
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs"
RESULTS = ROOT / "results"
BENCHMARK = ROOT.parent / "complex_modeling"
PRIMARY = BENCHMARK / "prior" / "primary"
FOLDS = PRIMARY / "folds.json"
KEYS = ["week_start", "tool_id"]
BASE = "canonical_mix_baseline"
SELECTED = "canonical_mix_proxy2019"
SELECTION_END = pd.Timestamp("2026-01-01", tz="UTC")
ARCHIVED = {
    "transfer": "492c372750d195c438cbbe468f38c347144ad6e2de43c96217acc0dd78c1ad45",
    "within_provider": "d81aff758e67d78a9ff2c13f68992cb58d47e9529351c9ea624cbcbdfcb0a38e",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def old_training(logged, start):
    eligible = logged.coverage_complete & logged.prediction_eligible
    available = logged.label_available_at <= pd.Timestamp("2023-01-01", tz="UTC")
    sample = logged.loc[eligible & available & (logged.week_start.dt.year >= start)].sort_values(KEYS)
    require(len(sample) == {2016: 616, 2019: 608}[start], "Unexpected old training cohort")
    return sample


def load_inputs():
    for path, digest in [
        (PRIMARY / "feature_panel.parquet", "762c9300fae250904d57037b47bf6104f882bb6b76d3fbab5ac3433ad48501bd"),
        (FOLDS, "f2bd5f4ce0a8d6312043d245ea5950533433b4eb156586ecee3538b1d1be4c89"),
        (BENCHMARK / "estimator_factory.py", "7fd2041b758468d8dc257136f20e06dcdf268155615749b2c68ee3e37093a502"),
        (BENCHMARK / "protocol_frozen.json", "731482f460970e3da8165b0148938ce5c3a3f5f0d087ed3a77fda8933977dd21"),
        (INPUTS / "logged_feature_panel.csv.gz", "676ba6110af6f8dd72f8e3b00053a0ee53e3b80fd317dda9f74cf7310339c4d3"),
        (INPUTS / "identity_and_missingness.csv", "f8a63cd451d39ff2dd95fc488cc9a98f1d7957c0f5b42bfb43d88146c1f9684d"),
    ]:
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"Input changed: {path}")
    panel = pd.read_parquet(PRIMARY / "feature_panel.parquet")
    logged = pd.read_csv(INPUTS / "logged_feature_panel.csv.gz")
    for col in ("week_start", "label_available_at", "feature_cutoff"):
        logged[col] = pd.to_datetime(logged[col], utc=True)
    for data, count in [(panel, 6000), (logged, 16980)]:
        require(len(data) == count and not data.duplicated(KEYS).any(), "Bad panel keys")
    bounds = pd.read_csv(INPUTS / "identity_and_missingness.csv")
    approved = set(bounds.loc[bounds.old_identity_approved, "tool_id"])
    for year in [2016, 2019]:
        older = old_training(logged, year)
        require(len(approved) == 7 and set(older.tool_id) == approved, "Identity mismatch")
        print(f"{year}+ proxy: {len(older)} rows, {len(approved)} tools, "
              f"first origin {older.week_start.min().date()}")
    valid = panel.coverage_complete & panel.prediction_eligible
    keys = panel.loc[valid & panel.week_start.dt.year.isin([2025, 2026]), KEYS].sort_values(KEYS)
    require(len(keys) == 2550 and keys.groupby("week_start").size().eq(30).all(), "Unexpected origins")
    return panel, logged, keys


def predictions(folder, stage, panel, keys):
    filename = f"{stage}_predictions.csv.gz"
    if folder == RESULTS:
        with gzip.open(folder / filename, "rb") as f:
            require(hashlib.sha256(f.read()).hexdigest() == ARCHIVED[stage], "Archive changed")
    df = pd.read_csv(folder / filename)
    df.week_start = pd.to_datetime(df.week_start, utc=True)
    require(np.isfinite(df.prediction_log_growth).all(), "Nonfinite forecast")
    expected = keys.merge(panel[KEYS + ["target_log_growth", "target_sustained", "label_available_at"]],
                          on=KEYS, validate="one_to_one").set_index(KEYS).sort_index()
    models = 4 if stage == "transfer" else 6
    require(df.experiment.nunique() == models and len(df) == 2550 * models, "Incomplete forecasts")
    for name, group in df.groupby("experiment"):
        rows = group.set_index(KEYS).sort_index()
        require(rows.index.equals(expected.index), f"Unmatched predictions for {name}")
        for col in ["target_log_growth", "target_sustained"]:
            np.testing.assert_allclose(rows[col], expected[col], atol=1e-12, rtol=0)
    df["label_available_at"] = pd.to_datetime(df["label_available_at"], utc=True)
    require(df.label_available_at.eq(df.week_start + pd.Timedelta(days=72)).all(), "Label timing")
    df["abs_error"] = (df.prediction_log_growth - df.target_log_growth).abs()
    return df


def weekly(frame):
    top = frame.sort_values(["prediction_log_growth", "tool_id"], ascending=[False, True])
    hits = top.groupby(["week_start", "experiment"]).head(5)
    p5 = hits.groupby(["week_start", "experiment"]).target_sustained.mean().unstack()
    mae = frame.groupby(["week_start", "experiment"]).abs_error.mean().unstack()
    return mae, p5


def interval(gain, block):
    n = len(gain)
    rng = np.random.default_rng(6893 + block)
    starts = rng.integers(0, n, size=(10000, math.ceil(n / block)))
    index = ((starts[:, :, None] + np.arange(block)) % n).reshape(10000, -1)[:, :n]
    return np.quantile(gain.to_numpy()[index].mean(axis=1), [0.025, 0.975])


def compare(table, mae, p5):
    ref = table.set_index("experiment").sort_index()
    require(ref.index.equals(mae.columns.sort_values()), "Unexpected recipe names")
    for actual, col in [(mae, "mae"), (p5, "precision_at_5")]:
        np.testing.assert_allclose(actual.mean().loc[ref.index], ref[col], atol=1e-11, rtol=0)


def refit_difference(refit, stage):
    keys = ["experiment", *KEYS]
    source = pd.read_csv(RESULTS / f"{stage}_predictions.csv.gz")
    source.week_start = pd.to_datetime(source.week_start, utc=True)
    rows = refit.merge(source, on=keys, suffixes=("", "_saved"), validate="one_to_one")
    require(len(rows) == len(source) == len(refit), "Unmatched forecast keys")
    delta = (rows.prediction_log_growth - rows.prediction_log_growth_saved).abs()
    print(f"{stage}: {len(rows):,} matching forecast keys, largest prediction change {delta.max():.6g}")


def verify(folder=RESULTS, transfer_only=False):
    panel, logged, keys = load_inputs()
    saved = folder == RESULTS
    df = predictions(folder, "transfer", panel, keys)
    mature = df[(df.week_start.dt.year == 2025) & (df.label_available_at <= SELECTION_END)]
    selection, top = weekly(mature)
    require(len(selection) == 42, "Expected 42 fully matured 2025 weeks")
    winner = selection.mean().idxmin()
    test, p5 = weekly(df[df.week_start.dt.year == 2026])
    require(len(test) == 33, "Expected 33 exploratory 2026 weeks")
    print(pd.DataFrame({"2025 selection MAE": selection.mean(), "2026 MAE": test.mean(),
                        "2026 Precision@5": p5.mean()}).to_string(float_format="{:.6f}".format))
    print("Selected on matured 2025 weeks:", winner)
    gain = test[BASE] - test[winner]
    lo, hi = interval(gain, 8)
    print(f"2026 MAE gain vs baseline: {gain.mean():.6f} (8-week 95% interval [{lo:.6f}, {hi:.6f}])")
    if saved:
        require(winner == SELECTED, "Selection changed")
        compare(pd.read_csv(RESULTS / "selection_matured_2025.csv"), selection, top)
        table = pd.read_csv(RESULTS / "metrics.csv")
        compare(table[table.split == "exploratory_2026"], test, p5)
        for row in pd.read_csv(RESULTS / "paired_intervals.csv").itertuples():
            change = (test[row.reference] - test[row.candidate] if row.measure == "mae_gain"
                      else p5[row.candidate] - p5[row.reference])
            np.testing.assert_allclose(interval(change, row.block_weeks),
                                       [row.ci95_low, row.ci95_high], atol=1e-11, rtol=0)
        bench = pd.read_parquet(BENCHMARK / "results" / "predictions.parquet")
        reference = bench.loc[bench.experiment == "catboost_mae__mix"].set_index(KEYS).sort_index()
        actual = df.loc[df.experiment == BASE].set_index(KEYS).sort_index()
        require(reference.index.equals(actual.index), "Unmatched benchmark keys")
        np.testing.assert_allclose(actual.prediction_log_growth, reference.prediction_log_growth,
                                   atol=1e-12, rtol=0)
    else:
        reference = pd.read_csv(RESULTS / "metrics.csv")
        archived = reference.loc[reference.split == "exploratory_2026"].set_index("experiment").mae
        print("Refit minus archived MAE by model:", (test.mean() - archived).to_dict())
        refit_difference(df, "transfer")
    if not transfer_only:
        within = predictions(folder, "within_provider", logged, keys)
        strict = within[(within.week_start.dt.year == 2026) &
                        (within.week_start + pd.Timedelta(days=70) <= pd.Timestamp("2026-08-24", tz="UTC"))]
        within_mae, within_p5 = weekly(strict)
        require(len(within_mae) == 24, "Expected 24 strict pre-break weeks")
        if saved:
            compare(pd.read_csv(RESULTS / "metrics_strict_prebreak2026.csv"), within_mae, within_p5)
        else:
            refit_difference(within, "within_provider")
        print("Separate logged-request target, 24 pre-break weeks:")
        print(within_mae.mean().to_string(float_format="{:.6f}".format))
    if saved:
        print("Frozen predictions and reported comparisons verified.")


if __name__ == "__main__":
    verify()
