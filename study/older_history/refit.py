"""Refit the November 15 older-history models from two frozen weekly panels."""
import argparse
import json
import os
import sys
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

from verify import BASE, BENCHMARK, FOLDS, KEYS, load_inputs, old_training, verify

sys.path[:0] = [str(BENCHMARK), str(BENCHMARK.parent)]
from estimator_factory import build_estimator
from model_study import select_train_rows


def design(frame, features):
    return frame[features].astype(float).replace([np.inf, -np.inf], np.nan)


def forecast(panel, keys, folds, protocol, view, family, recipe, first_year=None):
    """Fit once per month. All transformations are inside the training pipeline."""
    features = protocol["views"][view]
    parts = []
    for fold in folds:
        month = fold["month"]
        origins = keys.loc[keys.week_start.dt.strftime("%Y-%m").eq(month)]
        test = origins.merge(panel, on=KEYS, validate="one_to_one").sort_values(KEYS)
        cutoff = pd.Timestamp(fold["fit_cutoff"])
        train = select_train_rows(panel, cutoff, test.week_start.min()).sort_values(KEYS)
        if first_year is not None:
            train = train.loc[train.week_start.dt.year >= first_year]
        elif len(train) != fold["train_rows"]:
            raise ValueError(f"Canonical training cohort changed for {month}")
        if len(test) != fold["eval_rows"] or not test.coverage_complete.all():
            raise ValueError(f"Evaluation cohort changed for {month}")
        model = build_estimator(family, view, protocol)
        model.fit(design(train, features), train.target_log_growth.to_numpy(float))
        estimates = model.predict(design(test, features))
        # A forecast may not imply negative median requests.
        floor = -np.log1p(test[[f"dl_lag_{i}" for i in range(8)]].median(axis=1))
        result = test[KEYS + ["feature_cutoff", "label_available_at", "target_log_growth",
                              "target_sustained"]].copy()
        result["prediction_log_growth"] = np.maximum(estimates, floor.to_numpy())
        result["experiment"] = recipe
        result["train_cutoff"] = cutoff
        result["train_rows"] = len(train)
        parts.append(result)
    print(f"Finished {recipe}: {len(parts)} monthly fits", flush=True)
    return pd.concat(parts, ignore_index=True)


def run(output, transfer_only):
    panel, logged, keys = load_inputs()
    protocol = json.loads((BENCHMARK / "protocol_frozen.json").read_text())
    folds = json.loads(FOLDS.read_text())
    output.mkdir(parents=True, exist_ok=False)
    baseline = forecast(panel, keys, folds, protocol, "mix", "catboost_mae", BASE)
    variants = [baseline]
    protocol["views"]["mix_transfer"] = protocol["views"]["mix"] + ["old_history_score"]
    features = protocol["views"]["history"]
    for name, start in [("proxy2016", 2016), ("proxy2019", 2019), ("placebo2016", 2016)]:
        older = old_training(logged, start)
        labels = older.target_log_growth.to_numpy(float)
        if name == "placebo2016":
            labels = np.random.default_rng(6893).permutation(labels)
        proxy = build_estimator("catboost_mae", "history", protocol)
        proxy.fit(design(older, features), labels)
        # Only the auxiliary prediction transfers. Main labels are artifact requests.
        scored = panel.assign(old_history_score=proxy.predict(design(panel, features)))
        variants.append(forecast(scored, keys, folds, protocol, "mix_transfer",
                                 "catboost_mae", "canonical_mix_" + name))
    pd.concat(variants).to_csv(output / "transfer_predictions.csv.gz", index=False)
    if not transfer_only:
        within = []
        for family in ("catboost_mae", "reference_histgb"):
            for year in (2016, 2019, 2023):
                within.append(forecast(logged, keys, folds, protocol, "history", family,
                                       f"logged_{family}_{year}", year))
        pd.concat(within).to_csv(output / "within_provider_predictions.csv.gz", index=False)
    print("Completed", 83 if transfer_only else 203, "fits")
    verify(output, transfer_only)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new output directory")
    parser.add_argument("--transfer-only", action="store_true",
                        help="Run the 83 fits for the main report comparison only")
    args = parser.parse_args()
    run(args.output, args.transfer_only)
