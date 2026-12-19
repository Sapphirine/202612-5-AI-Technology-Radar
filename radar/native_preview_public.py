"""Bounded captured-request-vintage forecast preview, separate from primary.

No provider calls, raw analytical scans, historical refit loop or source writes.
This program reads compact sealed materializations and fits three fixed
November-origin models. SQL result completion is not source-finality evidence.
"""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import base64
import csv
import io
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import resource
import shutil
import signal
import sys
import tempfile
import threading
import time

import numpy as np
import pandas as pd

PROFILE = "captured_requests_preview_v1"
KEYS = ["tool_id", "week_start"]
MODEL_NAMES = ("history_category", "history_mix_category")
PUBLIC_MODEL = "catboost_mae__mix"
PUBLIC_FACTORY_SHA = "7fd2041b758468d8dc257136f20e06dcdf268155615749b2c68ee3e37093a502"
PUBLIC_PROTOCOL_SHA = "731482f460970e3da8165b0148938ce5c3a3f5f0d087ed3a77fda8933977dd21"
PUBLIC_RECIPE_SHA = "44fa1b0d3c4d77db64ef9a0384f3f83445ca655051a0e9f4cb4f916d3e010de2"
EXPECTED_COHORT = "f89567ca699597ce9cddc6ac52efa718c4a2310cf06078724f1e5655d6caaf4c"
EXPECTED_PANEL = "f574e7f3d4efa226c0783b0cb61bc8bd4c17eaea1e7eb981343f3d0244bc34f2"
EXPECTED_PREDICTIONS = "5f0817e94f08b0a99d415817e82e91d8ffc042639e9d241bb67da8cdb543db21"
MAX_COMPACT_BYTES = 64 * 1024**2
ENTROPY_REFERENCE_COLUMNS = frozenset({
    "dim__dl_version_entropy", "dim__dl_python_entropy", "dim__dl_os_entropy",
    "dim__dl_country_entropy", "dim__dl_installer_entropy",
    "dim__dl_version_entropy_change_4w", "dim__dl_python_entropy_change_4w",
    "dim__dl_country_entropy_change_4w",
})


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    path = Path(path)
    if path.stat().st_size > 16 * 1024**2:
        raise ValueError("JSON source exceeds bound")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("Expected JSON object")
    return value


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def dump(path, value):
    Path(path).write_text(json.dumps(clean(value), indent=2, allow_nan=False) + "\n")


def binding(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}


def inside(path, parent):
    path = Path(path).resolve(strict=True)
    if not path.is_relative_to(Path(parent).resolve(strict=True)):
        raise ValueError("Input leaves permitted project data root")
    return path


def verify_file(root, manifest, name, maximum=MAX_COMPACT_BYTES):
    rel = Path(name)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("Unsafe source relative filename")
    candidate = Path(root) / name
    if candidate.is_symlink():
        raise ValueError("Sealed file must not be a symlink")
    path = inside(candidate, root)
    if path.stat().st_size > maximum:
        raise ValueError("Source type/size differs")
    entry = manifest.get("files", {}).get(name)
    expected = entry.get("sha256") if isinstance(entry, dict) else entry
    if not expected or sha(path) != expected:
        raise ValueError("Source hash mismatch: " + name)
    return binding(path)


def keyed(frame):
    frame = frame.copy()
    if not set(KEYS) <= set(frame):
        raise ValueError("Missing weekly identity")
    frame.week_start = pd.to_datetime(frame.week_start, utc=True, errors="raise")
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError("Missing/duplicate tool-week")
    if not frame.week_start.dt.day_of_week.eq(0).all():
        raise ValueError("Weeks are not Monday UTC")
    return frame.sort_values(KEYS).reset_index(drop=True)


def dates(frame):
    frame = frame.copy()
    if not {"tool_id", "date"} <= set(frame):
        raise ValueError("Missing daily identity")
    frame["date"] = pd.to_datetime(frame.date, utc=True, errors="raise").dt.tz_localize(None)
    if not frame.date.eq(frame.date.dt.normalize()).all():
        raise ValueError("Daily keys are not midnightUTC")
    if frame[["tool_id", "date"]].isna().any().any() or frame.duplicated(["tool_id", "date"]).any():
        raise ValueError("Missing/duplicate tool-date")
    return frame


def coherent_weekly(rich_daily, primary_daily, coverage, asof, weekly_rows, gh_columns):
    """Replace the whole demand series before deriving any lags or outcomes."""
    rich = dates(rich_daily)
    primary = dates(primary_daily)
    if "downloads" not in rich or not {"dl_downloads", "release_count"} <= set(primary):
        raise ValueError("Use exact native downloads and primary release_count aliases")
    if set(rich.tool_id) != set(primary.tool_id):
        raise ValueError("Daily cohort differs")
    for frame, column in [(rich, "downloads"), (primary, "release_count")]:
        values = pd.to_numeric(frame[column], errors="raise").dropna().to_numpy(float)
        if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
            raise ValueError("Captured counts must be nonnegative finite integers")
    p = primary.set_index(["tool_id", "date"])
    r = rich.set_index(["tool_id", "date"])
    if set(p.index) != set(r.index):
        raise ValueError("Rich/primary daily key sets differ")
    first = {str(row.tool_id): pd.Timestamp(row.first_visible_artifact).tz_localize(None)
             for row in coverage.itertuples()}
    if set(first) != set(rich.tool_id):
        raise ValueError("First artifact cohort differs")
    compare = r[["downloads"]].join(p[["dl_downloads"]], validate="one_to_one")
    valid = compare.downloads.notna() & compare.dl_downloads.notna()
    delta = compare.loc[valid].assign(difference=lambda x: x.downloads - x.dl_downloads)
    differences = delta.loc[delta.difference.ne(0)].reset_index()
    rows = []
    for tool in sorted(first):
        daily = p.loc[tool].copy().sort_index()
        native = r.loc[tool].reindex(daily.index)
        daily["dl_downloads"] = native.downloads
        # Do not import any GitHub primary source values into this profile.
        for col in gh_columns:
            daily[col] = np.nan
        if "release_count" not in daily:
            raise ValueError("Daily release counts missing")
        rows.append(weekly_rows(daily, first[tool], tool,
                    pd.Timestamp(asof).tz_localize(None)))
    return keyed(pd.concat(rows, ignore_index=True)), differences


def add_relative_categories(frame, registry):
    out = keyed(frame)
    categories = {x["tool_id"]: x["category"] for x in registry["tools"]}
    if set(out.tool_id) != set(categories):
        raise ValueError("Feature/registry cohort differs")
    med = out[["dl_lag_" + str(i) for i in range(8)]].median(axis=1)
    for i in range(8):
        out["relative_lag_" + str(i)] = np.log1p(out["dl_lag_" + str(i)]) - np.log1p(med)
    for category in sorted(set(categories.values())):
        out["cat__" + category] = out.tool_id.map(categories).eq(category).astype(float)
    return out


def pipeline(columns, primary_columns):
    """Exact fixed primary_experiment/get_pipe preprocessing and MAE HistGB."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    main = [c for c in columns if c in primary_columns]
    extra = [c for c in columns if c not in primary_columns]
    transforms = []
    if main:
        transforms.append(("primary", SimpleImputer(strategy="median", add_indicator=True,
                            keep_empty_features=True), main))
    if extra:
        transforms.append(("extra", SimpleImputer(strategy="median", add_indicator=False,
                            keep_empty_features=True), extra))
    return Pipeline([
        ("imputer", ColumnTransformer(transforms, remainder="drop", sparse_threshold=0)),
        ("scaler", StandardScaler()),
        ("model", HistGradientBoostingRegressor(loss="absolute_error", learning_rate=.05,
            max_iter=120, max_leaf_nodes=8, max_depth=3, min_samples_leaf=20,
            l2_regularization=10., early_stopping=False, random_state=6893)),
    ])


def known_composition(path):
    """Bounded compact Parquet aggregation, never the368M-row raw dataset."""
    import duckdb
    con = duckdb.connect()
    try:
        con.execute("SET threads=1")
        con.execute("SET memory_limit='256MB'")
        con.read_parquet(str(path)).create_view("composition")
        return con.execute("""WITH k AS (
          SELECT * FROM composition WHERE NOT dimension_unknown AND downloads>0
        ), totals AS (
          SELECT tool_id,week_start,dimension,SUM(downloads)::DOUBLE AS total FROM k GROUP BY ALL
        ) SELECT k.tool_id,k.week_start,k.dimension,
          -SUM((downloads::DOUBLE/total)*LN(downloads::DOUBLE/total)) AS entropy_known,
          MAX(downloads)::DOUBLE/MAX(total) AS top_share_known
          FROM k JOIN totals USING(tool_id,week_start,dimension) GROUP BY ALL""").df()
    finally:
        con.close()


def neutralized_sensitivities(model, train, current, columns, actual, floor):
    """Three prediction calls only. Synthetic marginal-median sensitivity.

    These are neither SHAP values nor causal or additive attributions. Replacing
    every category dummy by its marginal median can describe no real category.
    """
    groups = {
        "relative_history": [c for c in columns if c.startswith("relative_lag_") or c.startswith("dl_log_change_")],
        "request_mix": [c for c in columns if c.startswith("dim__")],
        "category_controls": [c for c in columns if c.startswith("cat__")],
    }
    x = current[columns].astype(float).replace([np.inf, -np.inf], np.nan)
    median = train[columns].astype(float).replace([np.inf, -np.inf], np.nan).median()
    result = {}
    for name, cols in groups.items():
        if not cols:
            raise ValueError("Empty fixed sensitivity group")
        counterfactual = x.copy()
        for column in cols:
            counterfactual[column] = median[column]
        neutral = np.maximum(model.predict(counterfactual), floor)
        if not np.isfinite(neutral).all():
            raise ValueError("Nonfinite sensitivity prediction")
        result[name] = np.asarray(actual) - neutral
    return result, groups


def validate_public_contract(recipe, protocol, columns):
    """Only the preselected35-column public recipe is executable here."""
    expected = {
        "selected_by": "matured2025MAEonly", "selected": PUBLIC_MODEL,
        "family": "catboost_mae", "view": "mix",
        "scope": "optional_methods_lab_native_vintage_only",
        "source_protocol_sha256": PUBLIC_PROTOCOL_SHA,
        "factory_sha256": PUBLIC_FACTORY_SHA,
        "factory_function": "build_estimator",
        "factory_arguments": {"family": "catboost_mae", "view": "mix", "members": None},
        "production_promoted": False, "validated_primary_default_changed": False,
        "context_research_verified_for_primary": False,
    }
    for name, value in expected.items():
        if recipe.get(name) != value:
            raise ValueError("Public recipe identity/selection differs: " + name)
    if (recipe.get("features") != list(columns) or protocol.get("views", {}).get("mix") != list(columns)
            or len(columns) != 35 or len(set(columns)) != 35):
        raise ValueError("Public recipe feature schema differs")
    selection = protocol.get("selection", {})
    if (selection.get("year") != 2025 or selection.get("labels_available_by") != "2026-01-01T00:00:00Z"
            or selection.get("rows") != 1260 or selection.get("weeks") != 42
            or protocol.get("feature_cutoff_days") != 9 or protocol.get("label_available_days") != 72
            or protocol.get("future_weeks") != list(range(2, 10))):
        raise ValueError("Public recipe timing/selection contract differs")
    expected_params = {"class_name": "catboost.CatBoostRegressor", "iterations": 200,
        "depth": 5, "learning_rate": .05, "l2_leaf_reg": 3, "loss_function": "MAE",
        "thread_count": 1, "has_time": True, "task_type": "CPU", "bootstrap_type": "No",
        "random_seed": 6893, "allow_writing_files": False, "verbose": False}
    if protocol.get("families", {}).get("catboost_mae") != expected_params:
        raise ValueError("Frozen public estimator parameters differ")
    if any(any(x in c for x in ["paper_", "devinnov", "conv__", "target", "future", "eligible"]) for c in columns):
        raise ValueError("Unapproved context/outcome feature in public recipe")


def installed_runtime_bindings(runtime, recipe, reports):
    """Verify installed RECORD files and retain exact wheel-install evidence.

    Pip reports bind the recorded source wheel SHA. Installed files are checked
    against their RECORD hashes and independently SHA-bound for end-of-run
    mutation checks. No network or package installation is performed.
    """
    runtime = Path(runtime).resolve(strict=True)
    expected = {x["name"].lower().replace("-", "_"): x for x in recipe.get("isolated_wheels", [])}
    if set(expected) != {"catboost", "lightgbm", "graphviz", "six"}:
        raise ValueError("Frozen isolated wheel inventory differs")
    found = {}
    bindings, skipped, relocated = {}, [], []
    for path in reports:
        report = read(path)
        bindings["runtime_report/" + Path(path).name] = binding(path)
        for item in report.get("install", []):
            name = item.get("metadata", {}).get("name", "").lower().replace("-", "_")
            if name not in expected:
                raise ValueError("Unexpected installed wheel report entry")
            target = expected[name]
            download = item.get("download_info", {})
            digest = download.get("archive_info", {}).get("hashes", {}).get("sha256")
            if (item["metadata"].get("version") != target["version"]
                    or download.get("url") != target["url"] or digest != target["sha256"]
                    or name in found):
                raise ValueError("Installed wheel source/version/SHA differs")
            found[name] = True
    if set(found) != set(expected):
        raise ValueError("Missing frozen wheel provenance")
    distributions = {}
    for dist in importlib.metadata.distributions(path=[str(runtime)]):
        name = dist.metadata["Name"].lower().replace("-", "_")
        if name not in expected or name in distributions:
            raise ValueError("Unexpected/duplicate isolated runtime distribution")
        if dist.version != expected[name]["version"]:
            raise ValueError("Isolated runtime version differs")
        distributions[name] = dist
        # Some Python versions omit missing files from Distribution.files.
        # Check every declared row, including pip --target data relocations.
        inventory = dist.read_text("RECORD")
        if not inventory or len(inventory) > 4 * 1024**2:
            raise ValueError("Missing/oversized installed RECORD")
        entries = list(csv.reader(io.StringIO(inventory)))
        if not entries or len(entries) > 5000:
            raise ValueError("Missing/oversized installed RECORD")
        for row in entries:
            if len(row) != 3 or not row[0] or Path(row[0]).is_absolute():
                raise ValueError("Invalid installed RECORD row")
            entry, expected_hash, size = row
            parts = Path(entry).parts
            if ".." in parts:
                # pip --target retains wheel .data paths in RECORD, but places
                # these CatBoost widget assets under runtime/etc or /share.
                # Only this observed data-only mapping is allowed. Importable
                # package code and arbitrary traversal must never use it.
                tail = Path(*parts[2:]) if parts[:2] == ("..", "..") else Path("INVALID")
                text = tail.as_posix()
                allowed = (text == "etc/jupyter/nbconfig/notebook.d/catboost-widget.json"
                           or text.startswith("share/jupyter/labextensions/catboost-widget/")
                           or text.startswith("share/jupyter/nbextensions/catboost-widget/"))
                if name != "catboost" or not allowed or ".." in tail.parts or tail.is_absolute():
                    raise ValueError("Unapproved installed RECORD traversal")
                path = runtime / tail
                relocated.append({"record_entry": str(entry), "installed_relative_path": text})
            else:
                path = Path(dist.locate_file(entry))
            if path.is_symlink():
                raise ValueError("Installed package file is a symlink")
            path = inside(path, runtime)
            if not path.is_file():
                raise ValueError("Installed package file missing")
            if not expected_hash:
                if path.name != "RECORD" and path.suffix != ".pyc":
                    raise ValueError("Unexpected unbound installed package file")
                skipped.append(str(path.relative_to(runtime)))
                if path.name == "RECORD":
                    bindings["runtime/" + str(path.relative_to(runtime))] = binding(path)
                continue
            if not expected_hash.startswith("sha256=") or str(path.stat().st_size) != size:
                raise ValueError("Installed package RECORD algorithm/size differs")
            record = binding(path)
            digest = base64.urlsafe_b64encode(bytes.fromhex(record["sha256"])).decode().rstrip("=")
            if "sha256=" + digest != expected_hash:
                raise ValueError("Installed package RECORD hash differs")
            bindings["runtime/" + str(path.relative_to(runtime))] = record
    if set(distributions) != set(expected):
        raise ValueError("Missing isolated runtime distribution")
    return bindings, {"wheel_sources": expected, "verified_file_count": len(bindings),
                      "unhashed_generated_or_record_entries": skipped,
                      "verified_pip_target_data_relocations": relocated,
                      "wheel_bytes_rehashed": False,
                      "meaning": "Retained pip wheel-SHA evidence plus installed RECORD checks and current installed-file SHAs. Original wheel archives were not downloaded or rehashed."}


def load_public_release(project, columns, release=None, runtime=None, factory_path=None,
                        protocol_path=None, recipe_path=None):
    data = Path(project) / "data"
    release = inside(release or data / "exploration/completion-study-20261115/models", data)
    runtime = inside(runtime or release / "runtime", data)
    paths = {"factory": inside(factory_path or release / "estimator_factory.py", project),
             "protocol": inside(protocol_path or release / "protocol_frozen.json", data),
             "recipe": inside(recipe_path or release / "results/selected_public_recipe.json", data)}
    expected = {"factory": PUBLIC_FACTORY_SHA, "protocol": PUBLIC_PROTOCOL_SHA, "recipe": PUBLIC_RECIPE_SHA}
    bindings = {}
    for name, path in paths.items():
        record = binding(path)
        if record["sha256"] != expected[name]:
            raise ValueError("Frozen public release SHA differs: " + name)
        bindings["public/" + name] = record
    recipe, protocol = read(paths["recipe"]), read(paths["protocol"])
    validate_public_contract(recipe, protocol, columns)
    runtime_files, runtime_proof = installed_runtime_bindings(runtime, recipe,
        [release / "runtime_install_report.json", release / "runtime_support_install_report.json"])
    bindings.update(runtime_files)
    sys.path.insert(0, str(runtime))
    for name, expected_version in recipe["versions"].items():
        if importlib.metadata.version(name) != expected_version:
            raise ValueError("Model runtime version differs: " + name)
    spec = importlib.util.spec_from_file_location("radar_public_frozen_estimator_factory", paths["factory"])
    factory = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(factory)
    # Import and bind the actual native module. The factory will use this exact
    # isolated package, never an unrelated globally installed CatBoost.
    import catboost
    import catboost._catboost as native
    for name, module in [("catboost", catboost), ("catboost_native", native)]:
        path = inside(module.__file__, runtime)
        bindings["loaded/" + name] = binding(path)
    return factory, protocol, recipe, bindings, runtime_proof


def public_row_fields(log_growth, baseline_median, sensitivity):
    values = np.asarray([log_growth, baseline_median, *sensitivity.values()], dtype=float)
    if not np.isfinite(values).all() or baseline_median < 0:
        raise ValueError("Nonfinite/invalid public forecast fields")
    log_growth = max(float(log_growth), -float(np.log1p(baseline_median)))
    median = max(0., float(np.expm1(np.log1p(baseline_median) + log_growth)))
    if not np.isfinite(median):
        raise ValueError("Nonfinite public request median")
    if set(sensitivity) != {"relative_history", "request_mix", "category_controls"}:
        raise ValueError("Public sensitivity group schema differs")
    return {"selected_public_model": PUBLIC_MODEL, "public_prediction_log_growth": log_growth,
            "public_predicted_median_requests": median, "public_group_sensitivity": sensitivity}


def matrix_comparison(current, reference, columns):
    a, b = keyed(current).set_index(KEYS), keyed(reference).set_index(KEYS)
    if not set(b.index) <= set(a.index):
        raise ValueError("Frozen reference keys absent from native series")
    a = a.reindex(b.index)
    if any(a.index.levels[i].dtype != b.index.levels[i].dtype for i in range(len(KEYS))):
        raise ValueError("Frozen reference key dtype differs")
    result = {}
    accepted_cells, accepted_maximum = 0, 0.
    for column in columns:
        if column not in a or column not in b:
            raise ValueError("Missing reference feature: " + column)
        if a[column].dtype != b[column].dtype:
            raise ValueError("Frozen reference feature dtype differs: " + column)
        left = pd.to_numeric(a[column], errors="raise").to_numpy(float)
        right = pd.to_numeric(b[column], errors="raise").to_numpy(float)
        bad = ~(np.equal(left, right) | (np.isnan(left) & np.isnan(right)))
        if column in ENTROPY_REFERENCE_COLUMNS:
            # Only floating aggregation roundoff in these eight known entropy
            # fields is comparable within ULPs. Inputs are never rounded or
            # replaced. Count, target, other-feature and NULL gates stay exact.
            finite = np.isfinite(left) & np.isfinite(right)
            scale = np.maximum(1., np.maximum(np.abs(left), np.abs(right)))
            tolerance = 8 * np.spacing(scale)
            accepted = bad & finite & (np.abs(left-right) <= tolerance)
            accepted_cells += int(accepted.sum())
            if accepted.any():
                accepted_maximum = max(accepted_maximum, float(np.max(np.abs(left[accepted]-right[accepted]))))
            bad &= ~accepted
        result[column] = {"different_cells": int(bad.sum()),
                          "maximum_absolute_difference": float(np.nanmax(np.abs(left-right)))
                          if np.any(np.isfinite(left-right)) else 0.}
    print(json.dumps({"stage": "frozen_reference_entropy_roundoff",
        "accepted_cells": accepted_cells, "maximum_absolute_difference": accepted_maximum,
        "maximum_ULPs": 8, "scope": "explicit entropy allowlist only, both values finite"}),
        file=sys.stderr, flush=True)
    return {"rows": len(b), "columns": len(columns),
            "different_cells": sum(x["different_cells"] for x in result.values()),
            "per_column": result}


def verify_reference(frame, panel_path, predictions_path):
    if sha(panel_path) != EXPECTED_PANEL or sha(predictions_path) != EXPECTED_PREDICTIONS:
        raise ValueError("Frozen original reference bytes differ")
    old = pd.read_parquet(panel_path)
    columns = [c for c in frame if (c.startswith("dim__") or c.startswith("dl_"))
               and c in old]
    columns += [c for c in ["baseline_median_downloads", "future_median_downloads",
                           "target_log_growth", "target_sustained", "release_count",
                           "release_count_4w", "tool_age_weeks"] if c in old]
    # Preserve every old known target exactly. Later-observed outcomes that were
    # NULL in the old source are not reference facts and remain separately counted.
    left = keyed(frame).set_index(KEYS)
    old_keyed = keyed(old).set_index(KEYS)
    newly_observed = {}
    for column in ["future_median_downloads", "target_log_growth", "target_sustained"]:
        aligned = left.reindex(old_keyed.index)[column]
        unavailable = old_keyed[column].isna()
        newly_observed[column] = int((aligned.notna() & unavailable).sum())
        left.loc[old_keyed.index[unavailable], column] = np.nan
    left = left.reset_index()
    check = matrix_comparison(left, old, list(dict.fromkeys(columns)))
    if check["different_cells"]:
        raise ValueError("Original frozen native feature/target matrix differs: " + str(check))
    saved = pd.read_parquet(predictions_path)
    if saved.duplicated(["model", *KEYS]).any():
        raise ValueError("Duplicate original reference prediction")
    models = {}
    for name, rows in saved.groupby("model"):
        models[str(name)] = len(rows)
        if len(rows) != 2550:
            raise ValueError("Reference model does not have2550 saved predictions")
        ref = keyed(rows)
        q = keyed(frame).merge(ref[KEYS + ["target_log_growth", "target_sustained"]],
               on=KEYS, how="inner", suffixes=("", "_saved"), validate="one_to_one")
        for c in ["target_log_growth", "target_sustained"]:
            if not np.allclose(q[c], q[c+"_saved"], rtol=0, atol=2e-14, equal_nan=True):
                raise ValueError("Saved reference prediction target differs")
    return {"feature_matrix": check, "newly_observed_old_unknown_outcome_cells": newly_observed,
            "saved_prediction_rows_per_model": models,
            "prediction_values_recomputed": False,
            "meaning": "Counts, targets, NULL masks, dtypes and nonentropy features match exactly. Only eight named entropy fields allow finite roundoff within eight ULPs at max(1, absolute values), recorded separately in the native log. Saved prediction integrity is checked without historical model refits or a2550prediction-value parity claim."}


def verify_receipts(project, rich, quality, changed_start):
    """Bind every receipt. Rehash only recent compressed source files, no parse."""
    rows = []
    registry = read(project / "config/tools.study.json")
    sys.path.insert(0, str(project / "pipeline/full_scope"))
    from pypi_rich_plan import plan as rich_plan, capture_kind
    for query in quality.get("queries", []):
        root = inside(query["path"], project / "data/raw/full_scope/bigquery")
        receipt_path = root / "completion_receipt.json"
        if sha(receipt_path) != query["receipt_sha256"]:
            raise ValueError("Retained rich receipt binding differs")
        receipt, plan, manifest = [read(root / name) for name in
                    ["completion_receipt.json", "query_plan.json", "manifest.json"]]
        expected = query["query_sha256"]
        exact = rich_plan(registry, query["start"], query["end_exclusive"],
                          capture_kind=capture_kind(plan))
        sql_sha = hashlib.sha256(json.dumps({"query": plan["query"],
                   "parameters": plan["query_parameters"]}, sort_keys=True).encode()).hexdigest()
        if (sql_sha != expected or exact["query_sha256"] != expected
                or plan.get("query_sha256") != expected
                or manifest.get("query_sha256") != expected
                or receipt.get("query_sha256") != expected
                or receipt.get("output_sha256") != query["input_sha256"]
                or receipt.get("job_complete") is not True
                or receipt.get("all_pages_fetched") is not True
                or manifest.get("status") != "complete"
                or manifest.get("rows_fetched") != query["total_rows"]
                or receipt.get("total_rows") != query["total_rows"]):
            raise ValueError("Rich receipt/query completion contract differs")
        raw = inside(query["input_path"], root)
        checked_raw = query["end_exclusive"] > changed_start
        if checked_raw and sha(raw) != query["input_sha256"]:
            raise ValueError("Recent raw compressed rich source hash differs")
        rows.append({"path": str(root), "receipt_sha256": sha(receipt_path),
                     "query_plan_sha256": sha(root / "query_plan.json"),
                     "source_manifest_sha256": sha(root / "manifest.json"),
                     "raw_sha256": query["input_sha256"],
                     "raw_compressed_bytes": raw.stat().st_size,
                     "raw_rehashed_this_run": checked_raw,
                     "observed_at": query["observed_at"]})
    if not rows:
        raise ValueError("No retained validated rich query receipts")
    return rows


def resource_guard(stop):
    while not stop.wait(.2):
        try:
            fields = Path("/proc/self/status").read_text().splitlines()
            rss = int(next(x.split()[1] for x in fields if x.startswith("VmRSS:")))
            if rss > 1024**2:
                os.write(2, b"Native preview exceeded1GiBRSS\n")
                os._exit(137)
        except (FileNotFoundError, StopIteration):
            pass


def build(project, output, as_of=None, reference_panel=None, reference_predictions=None,
          model_release=None, model_runtime=None, model_factory=None,
          model_protocol=None, public_recipe=None):
    started = time.monotonic()
    project, output = Path(project).resolve(strict=True), Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError("Preview output must be fresh")
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < 15 * 1024**3:
        raise ValueError("15GiB free-space guard")
    generated = pd.Timestamp(datetime.now(timezone.utc))
    now = pd.Timestamp(as_of) if as_of else generated
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    if now > generated + pd.Timedelta(minutes=5):
        raise ValueError("Future as-of")
    sys.path[:0] = [str(project), str(project / "study")]
    code_names = ["study/build_weekly.py", "study/source_quality.py", "study/model_study.py",
                  "radar/modeling.py", "pipeline/full_scope/pypi_rich_plan.py"]
    code = {name: binding(project / name) for name in code_names}
    code["native_preview.py"] = binding(__file__)
    import build_weekly as bw
    from study import model_study as ms
    from radar import modeling as rm
    from source_quality import GH_NUMERIC
    data = (project / "data").resolve(strict=True)
    primary = inside(data / "study/latest", data / "study/runs")
    rich = inside(data / "full_scope/download_dimensions", data / "full_scope/download_feature_runs")
    pm, rmanifest = read(primary / "study_manifest.json"), read(rich / "manifest.json")
    registry_path = project / "config/tools.study.json"
    if sha(registry_path) != EXPECTED_COHORT or pm.get("profile") != "validated_primary":
        raise ValueError("Primary/cohort identity differs")
    sources = {"primary_manifest": binding(primary / "study_manifest.json"),
               "rich_manifest": binding(rich / "manifest.json"), "registry": binding(registry_path)}
    for name in ["daily_normalized.parquet", "coverage.csv", "weekly_features.parquet", "data_quality.json"]:
        sources["primary/" + name] = verify_file(primary, pm, name)
    for name in ["daily_totals.parquet", "weekly_download_dimension_features.parquet",
                 "weekly_dimension_composition.parquet", "download_dimension_quality.json"]:
        sources["rich/" + name] = verify_file(rich, rmanifest, name)
    quality = read(rich / "download_dimension_quality.json")
    if (quality.get("registry_sha256") != EXPECTED_COHORT
            or quality.get("frozen_primary_manifest_sha256") != sha(primary / "study_manifest.json")
            or quality.get("primary_dataset_modified") is not False
            or quality.get("pre_artifact_observed_artifact_requests") != 0
            or quality.get("unobserved_cohort_tool_days_after_artifact") != 0):
        raise ValueError("Rich primary/cohort/quality identity differs")
    for name, expected in quality.get("code_sha256", {}).items():
        path = project / "pipeline/full_scope" / name
        if not path.is_file() or sha(path) != expected:
            raise ValueError("Validated rich producer code differs: " + name)
    # Keep original quality intact, and use a separate captured-source gate.
    ms.validate_quality_gate(primary / "weekly_features.parquet", read(primary / "data_quality.json")["as_of"])
    p = pd.read_parquet(primary / "daily_normalized.parquet")
    r = pd.read_parquet(rich / "daily_totals.parquet")
    native, differences = coherent_weekly(r, p, pd.read_csv(primary / "coverage.csv"),
                          pd.Timestamp(pm["as_of"]), bw.weekly_rows, GH_NUMERIC)
    if len(differences) != quality["frozen_primary_difference_tool_days"]:
        raise ValueError("Retained daily difference count differs")
    qref = differences.date.min().date().isoformat() if len(differences) else quality["end_exclusive"]
    receipts = verify_receipts(project, rich, quality, qref)
    print(json.dumps({"stage": "bound_compact_inputs_and_receipts", "receipt_count": len(receipts)}), file=sys.stderr, flush=True)
    rich_weekly = pd.read_parquet(rich / "weekly_download_dimension_features.parquet")
    rich_weekly.attrs["known_composition"] = known_composition(rich / "weekly_dimension_composition.parquet")
    native = rm.build_features(native, rich_weekly)
    native = add_relative_categories(native, read(registry_path))
    frozen = data / "exploration/20261103T221214Z/results"
    reference_panel = inside(reference_panel or frozen / "analysis_features.parquet", data)
    reference_predictions = inside(reference_predictions or frozen / "full_cohort/predictions.parquet", data)
    sources["reference_panel"], sources["reference_predictions"] = binding(reference_panel), binding(reference_predictions)
    comparison = verify_reference(native, reference_panel, reference_predictions)
    print(json.dumps({"stage": "reference_checks_passed", "cells": comparison["feature_matrix"]["different_cells"]}), file=sys.stderr, flush=True)
    proto_path = inside(data / "exploration/proposal-rescue-20261115/primary/protocol.json", data)
    proto = read(proto_path)
    if (proto.get("source_hashes", {}).get("registry") != EXPECTED_COHORT
            or proto.get("source_hashes", {}).get("panel") != EXPECTED_PANEL
            or proto.get("source_hashes", {}).get("model_code") != code["study/model_study.py"]["sha256"]):
        raise ValueError("Frozen model recipe cohort/panel/model code differs")
    sources["recipe_protocol"] = binding(proto_path)
    recipes = {name: proto["recipes"][name]["cols"] for name in MODEL_NAMES}
    expected_base = sorted([c for c in native if c.startswith("relative_lag_") or c.startswith("cat__")]
                           + ["dl_log_change_1w", "dl_log_change_4w", "dl_log_change_8w"])
    if recipes[MODEL_NAMES[0]] != expected_base or recipes[MODEL_NAMES[1]] != sorted(set(expected_base + rm.EXTRAS)):
        raise ValueError("Unexpected fixed recipe columns")
    for columns in recipes.values():
        if any(any(t in c for t in ["target", "future", "observed", "eligible"]) for c in columns):
            raise ValueError("Forbidden predictor field")
    public_factory, public_protocol, selected_recipe, public_bindings, runtime_proof = load_public_release(
        project, recipes[MODEL_NAMES[1]], model_release, model_runtime, model_factory,
        model_protocol, public_recipe)
    sources.update(public_bindings)
    recipes[PUBLIC_MODEL] = list(selected_recipe["features"])
    eligible = native.live_primary_coverage_complete & native.feature_cutoff.le(now)
    eligible &= native.target_window_end_exclusive.gt(now)
    week = native.loc[eligible, "week_start"].max()
    if pd.isna(week):
        raise ValueError("No eligible native projection week")
    current = native.loc[eligible & native.week_start.eq(week)].copy().sort_values("tool_id")
    if len(current) != 30 or not current.composition_week_complete.all():
        raise ValueError("Latest week does not have30 native composition rows")
    first = native.loc[eligible & native.week_start.dt.strftime("%Y-%m").eq(week.strftime("%Y-%m")), "week_start"].min()
    cutoff = first + pd.Timedelta(days=9)
    train = ms.select_train_rows(native, cutoff, first).sort_values(["week_start", "tool_id"]).reset_index(drop=True)
    if train.week_start.nunique() < 52 or not train.label_available_at.le(cutoff).all():
        raise ValueError("Training history/time guard failed")
    model_results, sensitivities, sensitivity_groups, public_sensitivities = {}, {}, {}, {}
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        for name, columns in recipes.items():
            model = (public_factory.build_estimator("catboost_mae", "mix", public_protocol)
                     if name == PUBLIC_MODEL else pipeline(columns, set(rm.BASE)))
            x = train[columns].astype(float).replace([np.inf, -np.inf], np.nan)
            model.fit(x, train.target_log_growth.to_numpy(float))
            pred = model.predict(current[columns].astype(float).replace([np.inf, -np.inf], np.nan))
            if not np.isfinite(pred).all():
                raise ValueError("Nonfinite forecast prediction")
            floor = -np.log1p(current.baseline_median_downloads.to_numpy(float))
            model_results[name] = np.maximum(pred, floor)
            if name == MODEL_NAMES[1]:
                sensitivities, sensitivity_groups = neutralized_sensitivities(
                    model, train, current, columns, model_results[name], floor)
            elif name == PUBLIC_MODEL:
                public_sensitivities, public_groups = neutralized_sensitivities(
                    model, train, current, columns, model_results[name], floor)
                if public_groups != sensitivity_groups:
                    raise ValueError("Public/reference sensitivity feature groups differ")
    rows = []
    for i, row in enumerate(current.itertuples()):
        item = {"tool_id": row.tool_id, "week_start": row.week_start,
                "feature_cutoff": row.feature_cutoff, "train_cutoff": cutoff,
                "target_window_start": row.target_window_start,
                "target_window_end_exclusive": row.target_window_end_exclusive,
                "generated_at": generated, "label_available_at": row.label_available_at,
                "outcome_period_has_started": bool(row.target_window_start <= generated),
                "captured_feature_week_requests": row.dl_downloads,
                "captured_baseline_median_requests": row.baseline_median_downloads,
                "target_log_growth": None, "target_sustained": None,
                "observed_future_median_downloads": None}
        item["candidate_group_sensitivity_log_growth"] = {name: float(values[i])
                                                          for name, values in sensitivities.items()}
        item.update(public_row_fields(model_results[PUBLIC_MODEL][i], row.baseline_median_downloads,
            {name: float(values[i]) for name, values in public_sensitivities.items()}))
        for name in MODEL_NAMES:
            log = float(model_results[name][i])
            item[name + "_prediction_log_growth"] = log
            median_requests = max(0., float(np.expm1(np.log1p(row.baseline_median_downloads) + log)))
            if not np.isfinite(median_requests):
                raise ValueError("Nonfinite predicted request median")
            item[name + "_predicted_median_requests"] = median_requests
        rows.append(item)
    fingerprint = hashlib.sha256(json.dumps(clean({"sources": sources, "code": code,
                  "feature_week": week, "profile": PROFILE}), sort_keys=True).encode()).hexdigest()
    # Refuse publication if any pinned compact source/producer bytes changed.
    for value in list(sources.values()) + list(code.values()):
        if sha(value["path"]) != value["sha256"]:
            raise ValueError("Input/code changed during preview")
    if shutil.disk_usage(output.parent).free < 15 * 1024**3:
        raise ValueError("Final15GiB guard")
    staging = Path(tempfile.mkdtemp(prefix=".native-preview-", dir=output.parent))
    try:
        differences.to_csv(staging / "native_primary_differences.csv", index=False)
        quality_out = {"schema_version": 1, "profile": PROFILE, "status": "captured_preview_only",
            "generated_at": generated, "input_fingerprint": fingerprint, "sources": sources,
            "code": code, "source_quality_preserved": quality,
            "source_receipt_bindings": receipts, "reference_checks": comparison,
            "same_target_matched_models": True, "primary_promoted": False,
            "historical_predictions_refit": False, "fit_count": 3, "threads": 1,
            "selected_public_model": PUBLIC_MODEL, "selected_public_recipe": selected_recipe,
            "public_runtime": runtime_proof,
            "training_rows": len(train), "training_weeks": train.week_start.nunique(),
            "maximum_training_label_available_at": train.label_available_at.max(),
            "group_sensitivity": {"method": "actual candidate prediction minus prediction after replacing one group with November training marginal medians",
                "models": [MODEL_NAMES[1], PUBLIC_MODEL], "groups": sensitivity_groups,
                "extra_prediction_calls": 6, "extra_fits": 0,
                "units": "log-growth", "causal": False, "additive": False, "is_shap": False,
                "limitations": "Synthetic marginal-median inputs may not describe a real request distribution or category. Group differences need not sum to the full forecast."},
            "daily_difference_rows": len(differences), "source_vintage_certified": False,
            "runtime_seconds": time.monotonic() - started,
            "peak_rss_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "warnings": ["Early captured rich counts can omit later arriving source records.",
                "This profile is separate from canonical validated-primary demand and does not pass its exact-total candidate gate.",
                "SQL completion is retrieval evidence, not final source-count completeness.",
                "Historical public availability and the two-day source-settlement assumption are uncertified.",
                "2026 outcomes were previously examined. No new backtest or fresh holdout was created.",
                "Requests are not users, installations, retention or a validated hype label."],
            "files": {"native_primary_differences.csv": binding(staging / "native_primary_differences.csv")}}
        quality_out["files"]["native_primary_differences.csv"].pop("path")
        dump(staging / "native_quality.json", quality_out)
        forecast = {"schema_version": 1, "profile": PROFILE, "status": "provisional_captured_vintage",
            "generated_at": generated, "input_fingerprint": fingerprint, "feature_week": week,
            "feature_cutoff": current.feature_cutoff.iloc[0], "train_cutoff": cutoff,
            "target_window_start": current.target_window_start.iloc[0],
            "target_window_end_exclusive": current.target_window_end_exclusive.iloc[0],
            "outcome_period_has_started": bool(current.target_window_start.iloc[0] <= generated),
            "selected_public_model": PUBLIC_MODEL,
            "models": {name: {"features": cols, "loss": "MAE" if name == PUBLIC_MODEL else "absolute_error",
                       "kind": "CatBoostRegressor" if name == PUBLIC_MODEL else "HistGradientBoostingRegressor"}
                       for name, cols in recipes.items()},
            "sensitivity_semantics": "Candidate actual-minus-group-median prediction differences in log-growth units. Nonadditive, noncausal model sensitivity, not SHAP or evidence that a source caused adoption.",
            "forecasts": rows, "quality_file": "native_quality.json",
            "quality_sha256": sha(staging / "native_quality.json"),
            "canonical_primary_default_changed": False}
        dump(staging / "native_forecast.json", forecast)
        dump(staging / "manifest.json", {"schema_version": 1, "profile": PROFILE,
            "generated_at": generated, "input_fingerprint": fingerprint,
            "files": {p.name: {"sha256": sha(p), "bytes": p.stat().st_size} for p in staging.iterdir() if p.is_file()}})
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {"status": "built", "profile": PROFILE, "output": str(output),
            "feature_week": week.isoformat(), "rows": len(rows), "fit_count": 3,
            "runtime_seconds": time.monotonic()-started, "manifest_sha256": sha(output / "manifest.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--as-of")
    parser.add_argument("--reference-panel", type=Path)
    parser.add_argument("--reference-predictions", type=Path)
    parser.add_argument("--model-release", type=Path)
    parser.add_argument("--model-runtime", type=Path)
    parser.add_argument("--model-factory", type=Path)
    parser.add_argument("--model-protocol", type=Path)
    parser.add_argument("--public-recipe", type=Path)
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CPU, (175, 180))
    signal.alarm(180)
    stop = threading.Event()
    thread = threading.Thread(target=resource_guard, args=(stop,), daemon=True)
    thread.start()
    try:
        print(json.dumps(build(args.project, args.output, args.as_of,
                               args.reference_panel, args.reference_predictions,
                               args.model_release, args.model_runtime, args.model_factory,
                               args.model_protocol, args.public_recipe)))
    finally:
        stop.set()


if __name__ == "__main__":
    main()
