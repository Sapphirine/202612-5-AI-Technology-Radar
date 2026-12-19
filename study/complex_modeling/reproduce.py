"""Recompute Table 5, model selection and the held-out test without fitting."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import correlation, fmean, median

ROOT = Path(__file__).resolve().parent
TRANSFER = ROOT / "generalization-v1"
REFERENCE = "reference__history_mix_category"
NAMES = {
    "lightgbm_mae": "LightGBM", "catboost_mae": "CatBoost",
    "extra_trees": "ExtraTrees", "random_forest": "RandomForest",
    "rbf_svr": "RBF-SVR", "mlp_small": "Small MLP",
    "huber": "Huber", "elastic_net": "ElasticNet", "median": "Median ensemble",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def check_hash(path, expected):
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as stream:
            actual = sha256(stream.read()).hexdigest()
    else:
        actual = sha256(path.read_bytes()).hexdigest()
    require(actual == expected, f"Hash mismatch in {path}")


def verify_inputs():
    protocol = read(ROOT / "protocol_frozen.json")
    grouped = read(TRANSFER / "generalization_protocol_v1.json")
    check_hash(ROOT / "estimator_factory.py", grouped["factory_sha256"])
    check_hash(ROOT / "protocol_frozen.json", grouped["parent_protocol_sha256"])
    for name, path in {
        "primary_feature_panel_parquet": "prior/primary/feature_panel.parquet",
        "primary_protocol": "prior/primary/protocol.json",
        "primary_predictions_csv": "prior/primary/predictions.csv",
        "primary_folds": "prior/primary/folds.json",
        "analysis_config": "frozen_code/analysis_config.json",
        "helper": "frozen_code/deeper_models.py",
        "model_study": "frozen_code/model_study.py",
    }.items():
        check_hash(ROOT / path, protocol["input_hashes"][name])
    for base, script, settings in (
        (ROOT, "complex_benchmark.py", "protocol_frozen.json"),
        (TRANSFER, "run_generalization.py", "generalization_protocol_v1.json"),
    ):
        manifest = read(base / "results/manifest.json")
        check_hash(base / script, manifest["code_sha256"])
        check_hash(base / settings, manifest["protocol_sha256"])
        for name, expected in manifest["files"].items():
            path = name + ".gz" if name == "predictions.csv" else name
            check_hash(base / "results" / path, expected)
    return protocol, grouped


@lru_cache(maxsize=512)
def stamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def predictions(path, labels, assignment=None):
    """Return aligned predictions keyed by date and tool. Share labels across studies."""
    groups = defaultdict(dict)
    for row in records(path):
        week = stamp(row["week_start"])
        tool = row["tool_id"]
        key = (week, tool)
        label = float(row["target_log_growth"]), float(row["target_sustained"])
        value = float(row["prediction_log_growth"])
        group = groups[row["experiment"]]
        require(key not in group and isfinite(value), f"Invalid prediction {key}")
        require(label[1] in (0, 1) and isfinite(label[0]), f"Invalid label {key}")
        require(labels.setdefault(key, label) == label, f"Inconsistent target {key}")
        require(stamp(row["feature_cutoff"]) == week + timedelta(days=9), str(key))
        require(stamp(row["label_available_at"]) == week + timedelta(days=72), str(key))
        if assignment is not None:
            require(assignment[tool] == row["group"], f"Wrong held-out group for {tool}")
        group[key] = value
    require(len(labels) == 2550, "Expected 85 weeks of observations for 30 tools")
    for name, values in groups.items():
        require(values.keys() == labels.keys(), f"Unmatched keys for {name}")
    return groups


def mae(values, labels, keys):
    return fmean(abs(values[k] - labels[k][0]) for k in keys)


def ranks(values):
    positions = defaultdict(list)
    for i, x in enumerate(sorted(values)):
        positions[x].append(i)
    return [fmean(positions[x]) for x in values]


def weekly_metrics(values, labels, weeks):
    # Rank descending by forecast with tool ID ascending to break ties.
    errors, precision, correlations = [], [], []
    for keys in weeks.values():
        ordered = sorted(keys, key=lambda k: (-values[k], k[1]))
        actual = [labels[k][0] for k in ordered]
        predicted = [values[k] for k in ordered]
        errors.append(mae(values, labels, keys))
        precision.append(fmean(labels[k][1] for k in ordered[:5]))
        if len(set(predicted)) > 1 and len(set(actual)) > 1:
            correlations.append(correlation(ranks(predicted), ranks(actual)))
    return errors, precision, median(correlations) if correlations else None


def selection(groups, labels, protocol):
    rules = protocol["selection"]
    cutoff = stamp(rules["labels_available_by"])
    eligible = [k for k in labels
                if k[0].year == rules["year"] and k[0] + timedelta(days=72) <= cutoff]
    require(len(eligible) == rules["rows"] and len({k[0] for k in eligible}) == rules["weeks"],
            "Incorrect selection period")
    scores = sorted((mae(values, labels, eligible), name) for name, values in groups.items()
                    if not name.startswith("reference__") or name == REFERENCE)
    public = [s for s in scores if s[1] == REFERENCE or s[1].endswith(("__mix", "__history"))]
    for choices, tag in ((scores, "deployment"), (public, "public")):
        expected = read(ROOT / f"results/selected_{tag}_recipe.json")
        require(expected["selected"] == choices[0][1], f"Unexpected {tag} selection")
    print(f"2025 selection ({len(eligible):,} matured rows): all views {scores[0][1]}, "
          f"serving-eligible {public[0][1]}")
    return public[0][1]


def evaluate(base, groups, labels, weeks):
    saved = {r["experiment"]: r for r in records(base / "results/metrics.csv")
             if r["split"] == "exploratory_2026"}
    require(saved.keys() == groups.keys(), f"Incomplete experiments in {base}")
    scores = {}
    for name, values in groups.items():
        errors, precision, rho = weekly_metrics(values, labels, weeks)
        row = saved[name]
        for key, value in [("mae", fmean(errors)), ("precision_at_5", fmean(precision)),
                           ("median_weekly_spearman", rho)]:
            if value is None:
                require(not row[key], name + " " + key)
            else:
                require(isclose(value, float(row[key]), abs_tol=1e-12), name + " " + key)
        scores[name] = (errors, precision, rho)
    return scores


def print_table(scores):
    print("\nTable 5. Mean absolute error, exploratory 2026 (33 weeks, 990 rows)")
    print(f"{'Learner':24} {'History (17)':>13} {'Mix (35)':>12} {'Mix + context (69)':>20}")
    for family, name in NAMES.items():
        h, m, c = (fmean(scores[family + "__" + v][0]) for v in ("history", "mix", "context"))
        print(f"{name:24} {h:13.4f} {m:12.4f} {c:20.4f}")
    print(f"{'HistGB reference':24} {'-':>13} {fmean(scores[REFERENCE][0]):12.4f} {'-':>20}")


def verify_intervals(path, scores):
    """Optional replay of both circular moving-block bootstrap lengths."""
    import numpy as np

    for row in records(path):
        a, b = scores[row["reference"]], scores[row["candidate"]]
        block = int(row["block_weeks"])
        rng = np.random.default_rng(6893 + block)
        starts = rng.integers(0, 33, size=(10000, (33 + block - 1) // block))
        ix = ((starts[:, :, None] + np.arange(block)) % 33).reshape(10000, -1)[:, :33]
        differences = np.array(a[0]) - b[0]
        changes = [("mae_" if "mae_ci95_low" in row else "", differences)]
        if "p5_ci95_low_pp" in row:
            changes.append(("p5_", (np.array(b[1]) - a[1]) * 100))
        for prefix, values in changes:
            actual = np.quantile(values[ix].mean(axis=1), [.025, .975])
            suffix = "_pp" if prefix == "p5_" else ""
            expected = [float(row[prefix + "ci95_" + name + suffix]) for name in ("low", "high")]
            require(np.allclose(actual, expected, atol=1e-12, rtol=0), f"Interval mismatch in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intervals", action="store_true", help="also check block intervals with NumPy")
    args = parser.parse_args()
    protocol, heldout = verify_inputs()
    labels = {}
    groups = predictions(ROOT / "results/predictions.csv.gz", labels)
    assignment = {tool: name for name, tools in heldout["groups"].items() for tool in tools}
    transfer = predictions(TRANSFER / "results/predictions.csv.gz", labels, assignment)
    require(len(groups) == 31 and len(transfer) == 4, "Incomplete study")
    weeks = defaultdict(list)
    for key in sorted(labels):
        if key[0].year == 2026:
            weeks[key[0]].append(key)
    require(len(weeks) == 33 and all(len(v) == 30 for v in weeks.values()), "Unexpected 2026 grid")
    winner = selection(groups, labels, protocol)
    scores = evaluate(ROOT, groups, labels, weeks)
    print_table(scores)
    errors, precision, rho = scores[winner]
    print(f"\n{winner}: MAE {fmean(errors):.6f}, Precision@5 {fmean(precision):.1%}, "
          f"median weekly Spearman {rho:.3f}")
    held = evaluate(TRANSFER, transfer, labels, weeks)
    gains = []
    for group, tools in heldout["groups"].items():
        keys = [k for v in weeks.values() for k in v if k[1] in tools]
        require(len(keys) == 165, group)
        gains.append(mae(transfer["reference_histgb"], labels, keys) -
                     mae(transfer["catboost_mae"], labels, keys))
    print(f"Held-out tools: CatBoost {fmean(held['catboost_mae'][0]):.4f}, "
          f"HistGB {fmean(held['reference_histgb'][0]):.4f}. "
          f"CatBoost wins {sum(g > 0 for g in gains)}/{len(gains)} groups.")
    if args.intervals:
        verify_intervals(ROOT / "results/paired_8_13_week_intervals.csv", scores)
        verify_intervals(ROOT / "diagnostics/public_candidate_paired_intervals.csv", scores)
        verify_intervals(TRANSFER / "results/paired_8_13_week_intervals.csv", held)
        print("Paired 8- and 13-week bootstrap intervals verified.")


if __name__ == "__main__":
    main()
