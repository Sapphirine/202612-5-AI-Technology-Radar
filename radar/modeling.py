"""Fixed exploratory composition model; no provider access or primary publication.

The repository's study helpers define the unchanged target, fixed estimators,
monthly folds, metrics and primary preprocessing. This module adds only the
predeclared composition recipe and an explicit operational fallback.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from study import model_study as ms

PROFILE = "exploratory_composition_v1"
SELECTED = "histgb_composition"
FALLBACK = "histgb_base"
KEYS = ["tool_id", "week_start"]
BASE = sorted(["dl_downloads", *[f"dl_lag_{i}" for i in range(8)],
    "dl_log_change_1w", "dl_log_change_4w", "dl_log_change_8w", "dl_log_downloads",
    "dl_log_median_4w", "release_count", "release_count_4w", "tool_age_weeks"])
HISTORY = [c for c in BASE if not c.startswith("release_")]
DIMENSIONS = ["dl_version_top_known_share", "dl_version_entropy", "dl_version_distinct_known",
    "dl_python_entropy", "dl_python_top_known_share", "dl_os_entropy", "dl_os_top_known_share",
    "dl_country_entropy", "dl_country_top_known_share", "dl_country_distinct_known",
    "dl_installer_entropy", "dl_installer_top_known_share", "dl_artifact_top_known_share",
    "dl_recent_version_28d_share_lower_bound"]
CHANGES = ["dl_version_top_known_share", "dl_version_entropy", "dl_python_entropy", "dl_country_entropy"]
EXTRAS = sorted(["dim__" + c for c in DIMENSIONS] + ["dim__" + c + "_change_4w" for c in CHANGES])
DIM_NAMES = {"version": "package_version", "python": "python_major_minor", "os": "operating_system",
    "country": "country_code", "installer": "installer", "artifact": "artifact_type"}
RECIPES = {**{kind + "_" + family: {"kind": kind, "features": columns}
    for family, columns in [("base", BASE), ("history", HISTORY)] for kind in ["ridge", "histgb"]},
    SELECTED: {"kind": "histgb", "features": sorted(BASE + EXTRAS)}}


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def _clean(value):
    if isinstance(value, dict): return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_clean(v) for v in value]
    if isinstance(value, (pd.Timestamp, datetime)): return value.isoformat()
    if isinstance(value, Path): return str(value)
    if isinstance(value, np.generic): return _clean(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def _json(path, value):
    Path(path).write_text(json.dumps(_clean(value), indent=2, allow_nan=False) + "\n")


def _flags(series):
    return ms._flag(series, series.name or "flag")


def _keyed(frame):
    f = frame.copy()
    if not set(KEYS) <= set(f): raise ValueError("Source is missing tool_id/week_start")
    if f.tool_id.isna().any() or f.tool_id.astype(str).str.strip().eq("").any():
        raise ValueError("Invalid source tool_id")
    f["tool_id"] = f.tool_id.astype(str)
    f["week_start"] = pd.to_datetime(f.week_start, utc=True, errors="raise")
    if f.week_start.isna().any() or f.duplicated(KEYS).any(): raise ValueError("Missing/duplicate source keys")
    if (f.week_start.dt.dayofweek != 0).any() or (f.week_start != f.week_start.dt.normalize()).any():
        raise ValueError("Source week_start must be Monday midnight UTC")
    return f.sort_values(KEYS).reset_index(drop=True)


def _primary(frame):
    f = ms.normalize_frame(frame)
    if not set(BASE + ["dl_coverage_days"]) <= set(f): raise ValueError("Primary feature schema is incomplete")
    ordered = _keyed(f)
    delta = ordered.groupby("tool_id").week_start.diff().dropna()
    if not delta.eq(pd.Timedelta(days=7)).all(): raise ValueError("Primary weekly calendar has gaps")
    for c in BASE:
        ordered[c] = pd.to_numeric(ordered[c], errors="raise")
        if np.isinf(ordered[c].to_numpy(float)).any(): raise ValueError("Infinite primary feature " + c)
    for c in ["dl_downloads", *[f"dl_lag_{i}" for i in range(8)], "release_count", "release_count_4w", "tool_age_weeks"]:
        if ordered[c].dropna().lt(0).any(): raise ValueError("Negative primary count/age")
    days = pd.to_numeric(ordered.dl_coverage_days, errors="raise")
    if not days.dropna().between(0, 7).all(): raise ValueError("Invalid download coverage")
    complete = days.eq(7).groupby(ordered.tool_id).transform(lambda s: s.rolling(8, min_periods=8).min()).eq(1)
    ordered["live_primary_coverage_complete"] = (complete & ms.valid_lag_mask(ordered, ms.lag_columns(ordered))
        & ordered[["release_count", "release_count_4w", "tool_age_weeks"]].notna().all(axis=1))
    return ordered


def build_features(primary_frame, rich_weekly_frame):
    """Join the fixed 35 predictors; leave historical primary flags unchanged.

    A raw rich weekly frame is sufficient: unknown-only entropy is removed
    algebraically. build_artifacts supplies exact frozen-SQL known summaries
    through attrs['known_composition'] to reproduce the audited experiment.
    """
    p = _primary(primary_frame)
    r = _keyed(rich_weekly_frame)
    required = set(DIMENSIONS + ["rich_week_complete", "rich_dl_downloads", "dl_release_date_known_share"])
    required |= {"dl_" + name + "_unknown_share" for name in DIM_NAMES}
    if not required <= set(r): raise ValueError("Rich weekly schema missing: " + str(sorted(required - set(r))))
    if not set(r.tool_id) <= set(p.tool_id): raise ValueError("Rich source includes unknown cohort tools")
    complete = _flags(r.rich_week_complete)
    for c in ["download_coverage_days", "query_coverage_days"]:
        if c in r and (complete & pd.to_numeric(r[c], errors="raise").ne(7)).any():
            raise ValueError("Complete rich week lacks seven-day coverage")
    if "feature_cutoff" in r:
        if not pd.to_datetime(r.feature_cutoff, utc=True).eq(r.week_start + pd.Timedelta(days=9)).all():
            raise ValueError("Rich feature cutoff differs from t+9")
    counts = r.merge(p[KEYS + ["dl_downloads"]], on=KEYS, how="left", validate="one_to_one")
    if counts.loc[complete, "dl_downloads"].isna().any(): raise ValueError("Rich complete week outside primary calendar")
    if not counts.loc[complete, "rich_dl_downloads"].eq(counts.loc[complete, "dl_downloads"]).all():
        raise ValueError("Rich totals differ from primary artifact requests")
    known = rich_weekly_frame.attrs.get("known_composition")
    if known is not None:
        known = known.copy()
        known["week_start"] = pd.to_datetime(known.week_start, utc=True)
        if known.duplicated(KEYS + ["dimension"]).any(): raise ValueError("Duplicate known-composition summary")
    for name, dimension in DIM_NAMES.items():
        u = pd.to_numeric(r["dl_" + name + "_unknown_share"], errors="raise")
        if not u.dropna().between(0, 1).all(): raise ValueError("Unknown share outside [0,1]")
        reported = 1 - u
        for suffix in ["entropy", "top_known_share"]:
            column = "dl_" + name + "_" + suffix
            if column not in r: continue
            if known is not None:
                k = known.loc[known.dimension.eq(dimension)].set_index(KEYS)
                metric = "entropy_known" if suffix == "entropy" else "top_share_known"
                value = k[metric].reindex(pd.MultiIndex.from_frame(r[KEYS])).to_numpy()
                r[column] = value
            else:
                x = pd.to_numeric(r[column], errors="raise")
                if suffix == "top_known_share": r[column] = x / reported.where(reported.gt(0))
                else:
                    def xlogx(x): return x.where(x.gt(0), 1).map(np.log) * x
                    r[column] = (x + xlogx(u) + xlogx(reported)) / reported.where(reported.gt(0))
            r.loc[reported.lt(.5), column] = np.nan
    extra = r[KEYS].copy()
    extra["composition_week_complete"] = complete
    for c in DIMENSIONS:
        value = pd.to_numeric(r[c], errors="raise")
        if np.isinf(value.to_numpy(float)).any(): raise ValueError("Infinite composition feature")
        valid = complete.copy()
        if c == "dl_recent_version_28d_share_lower_bound": valid &= r.dl_release_date_known_share.ge(.95)
        extra["dim__" + c] = value.where(valid)
        if "distinct_known" in c: extra["dim__" + c] = np.log1p(extra["dim__" + c])
    joined = p.merge(extra, on=KEYS, how="left", validate="one_to_one").sort_values(KEYS).reset_index(drop=True)
    joined["composition_week_complete"] = joined.composition_week_complete.fillna(False).astype(bool)
    for c in CHANGES:
        name = "dim__" + c
        joined[name + "_change_4w"] = joined[name] - joined.groupby("tool_id")[name].shift(4)
    return joined


def _pipeline(recipe):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    primary = [c for c in recipe["features"] if c in BASE]
    extra = [c for c in recipe["features"] if c not in BASE]
    transforms = [("primary", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), primary)]
    if extra: transforms.append(("expanded", SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True), extra))
    pipeline = ms.build_pipeline(recipe["kind"], n_jobs=1)
    pipeline.set_params(imputer=ColumnTransformer(transforms, remainder="drop", sparse_threshold=0))
    return pipeline


def _versions():
    return {name: importlib.metadata.version(name) for name in ["numpy", "pandas", "scikit-learn", "joblib"]}


def _fit_cached(train, recipe, cutoff, cache_dir, force=False):
    """Only load our hash-bound cache; changes to training labels invalidate it."""
    import joblib
    columns = KEYS + recipe["features"] + ["target_log_growth", "label_available_at"]
    values = train.sort_values(["week_start", "tool_id"])[columns]
    data_sha = hashlib.sha256(pd.util.hash_pandas_object(values, index=False).values.tobytes()).hexdigest()
    signature = {"profile": PROFILE, "recipe": recipe, "cutoff": ms.utc_timestamp(cutoff).isoformat(),
        "training_values_sha256": data_sha, "code_sha256": _sha(__file__),
        "study_code_sha256": _sha(ms.__file__), "versions": _versions()}
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    cache = Path(cache_dir); cache.mkdir(parents=True, exist_ok=True)
    model_path, metadata_path = cache / (key + ".joblib"), cache / (key + ".json")
    with (cache / (key + ".lock")).open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not force and metadata_path.is_file() and model_path.is_file():
            try: metadata = json.loads(metadata_path.read_text())
            except (ValueError, OSError): metadata = {}
            if metadata.get("signature") == signature and metadata.get("model_sha256") == _sha(model_path):
                return joblib.load(model_path), {**metadata, "cache_hit": True, "model_path": str(model_path)}
        model = _pipeline(recipe)
        with ms.limited_threads(1):
            model.fit(train[recipe["features"]].astype(float).replace([np.inf, -np.inf], np.nan), train.target_log_growth.to_numpy(float))
        fd, temporary = tempfile.mkstemp(prefix=key, suffix=".tmp", dir=cache); os.close(fd)
        try:
            joblib.dump(model, temporary)
            os.replace(temporary, model_path)
        finally:
            if os.path.exists(temporary): os.unlink(temporary)
        metadata = {"signature": signature, "model_sha256": _sha(model_path),
            "fitted_at": datetime.now(timezone.utc).isoformat(), "training_rows": len(train),
            "maximum_label_available_at": train.label_available_at.max().isoformat()}
        fd, temporary = tempfile.mkstemp(prefix=key, suffix=".json.tmp", dir=cache); os.close(fd)
        _json(temporary, metadata); os.replace(temporary, metadata_path)
        return model, {**metadata, "cache_hit": False, "model_path": str(model_path)}


def _predict(rows, train, cutoff, cache_dir, candidate, force=False):
    predictions = {"persistence": np.zeros(len(rows)), "training_median": np.full(len(rows), train.target_log_growth.median()),
        "trend8": ms.trend8_prediction(rows)}
    cache_records, errors = {}, []
    for name, recipe in RECIPES.items():
        if name == SELECTED and not candidate: continue
        try:
            if name == SELECTED and not train.composition_week_complete.any(): raise ValueError("No complete rich training weeks")
            model, binding = _fit_cached(train, recipe, cutoff, cache_dir, force)
            with ms.limited_threads(1):
                values = model.predict(rows[recipe["features"]].astype(float).replace([np.inf, -np.inf], np.nan))
            if not np.isfinite(values).all(): raise ValueError("Non-finite model predictions")
            predictions[name] = values
            cache_records[name] = binding
        except Exception as error:
            if name != SELECTED: raise
            errors.append({"model": name, "reason": type(error).__name__ + ": " + str(error)[:500]})
    lower = -np.log1p(np.median(rows[ms.lag_columns(rows)].to_numpy(float), axis=1))
    predictions = {name: np.maximum(value, lower) for name, value in predictions.items()}
    return predictions, cache_records, errors


def _records(rows, predictions, cutoff, train, generated_at, future=False):
    frame = ms.prediction_records(rows, predictions, cutoff, train, generated_at, future=future)
    frame["profile"] = PROFILE
    frame["analysis_type"] = "exploratory_retrospective_expanded_source_sensitivity"
    if not future: frame["split"] = np.where(frame.week_start.dt.year.eq(2025), "validation_2025", "exploratory_2026")
    return frame


def _known_metrics(path):
    import duckdb
    con = duckdb.connect()
    try:
        con.execute("SET memory_limit='1GB'"); con.execute("SET threads=1")
        con.read_parquet(str(path)).create_view("composition")
        return con.execute("""WITH k AS (
          SELECT * FROM composition WHERE NOT dimension_unknown AND downloads>0
        ), totals AS (
          SELECT tool_id,week_start,dimension,SUM(downloads)::DOUBLE AS total FROM k GROUP BY ALL
        ) SELECT k.tool_id,k.week_start,k.dimension,
          -SUM((downloads::DOUBLE/total)*LN(downloads::DOUBLE/total)) AS entropy_known,
          MAX(downloads)::DOUBLE/MAX(total) AS top_share_known
          FROM k JOIN totals USING(tool_id,week_start,dimension) GROUP BY ALL""").df()
    finally: con.close()


def _quality(primary_dir, rich_dir):
    """Verify bound required inputs without demanding unrelated-source completion."""
    p = Path(primary_dir); r = Path(rich_dir)
    primary_path = p / "weekly_features.parquet"
    report = json.loads((p / "data_quality.json").read_text())
    _, _, primary_binding = ms.validate_quality_gate(primary_path, report["as_of"])
    manifest = json.loads((r / "manifest.json").read_text())
    files = manifest.get("files", {})
    bound = {}
    for name in ["weekly_download_dimension_features.parquet", "weekly_dimension_composition.parquet"]:
        entry = files.get(name)
        expected = entry.get("sha256") if isinstance(entry, dict) else entry
        if not expected or expected != _sha(r / name): raise ValueError("Rich input hash binding failed: " + name)
        bound[name] = expected
    if manifest.get("registry_sha256") != primary_binding["cohort_sha256"]:
        raise ValueError("Rich and primary cohort registry hashes differ")
    return {"primary": primary_binding, "rich_manifest_sha256": _sha(r / "manifest.json"), "rich_files": bound}


def build_artifacts(primary_dir, rich_dir, output_dir, as_of, model_cache_dir=None, force_refit=False):
    """Create a fresh immutable bundle. Never changes study/latest or source data."""
    p, r, out = Path(primary_dir), Path(rich_dir) if rich_dir is not None else None, Path(output_dir)
    if out.exists() and any(out.iterdir()): raise FileExistsError("Model output must be a fresh directory")
    asof = ms.utc_timestamp(as_of)
    generated_at = ms.utc_timestamp(datetime.now(timezone.utc))
    if asof > generated_at + pd.Timedelta(minutes=5): raise ValueError("as_of cannot be in the future")
    primary = _primary(pd.read_parquet(p / "weekly_features.parquet"))
    report = json.loads((p / "data_quality.json").read_text())
    _, _, primary_binding = ms.validate_quality_gate(p / "weekly_features.parquet", report["as_of"])
    reasons, source_binding = [], {"primary": primary_binding}
    candidate = True
    try:
        if r is None: raise FileNotFoundError("Rich source is unavailable")
        source_binding = _quality(p, r)
        rich = pd.read_parquet(r / "weekly_download_dimension_features.parquet")
        rich.attrs["known_composition"] = _known_metrics(r / "weekly_dimension_composition.parquet")
        frame = build_features(primary, rich)
    except Exception as error:
        candidate = False
        reasons.append({"stage": "rich_input", "reason": type(error).__name__ + ": " + str(error)[:500]})
        frame = primary.copy()
        for c in EXTRAS: frame[c] = np.nan
        frame["composition_week_complete"] = False
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(model_cache_dir) if model_cache_dir else out / "models"
    mature = (frame.coverage_complete & frame.prediction_eligible & frame.target_log_growth.notna()
        & frame.target_sustained.notna() & frame.label_available_at.le(asof) & frame.feature_cutoff.le(asof)
        & ms.valid_lag_mask(frame, ms.lag_columns(frame)))
    evaluation = frame.loc[mature & frame.week_start.ge(pd.Timestamp("2025-01-06", tz="UTC"))
        & frame.week_start.lt(pd.Timestamp("2027-01-01", tz="UTC"))].copy()
    parts, folds, cache_bindings = [], [], []
    for month, rows in evaluation.groupby(evaluation.week_start.dt.strftime("%Y-%m"), sort=True):
        rows = rows.sort_values(["week_start", "tool_id"]).reset_index(drop=True)
        first = rows.week_start.min(); cutoff = rows.loc[rows.week_start.eq(first), "feature_cutoff"].min()
        train = ms.select_train_rows(frame, cutoff, first).sort_values(["week_start", "tool_id"]).reset_index(drop=True)
        if train.week_start.nunique() < 52 or len(train) < 50: continue
        preds, bindings, errors = _predict(rows, train, cutoff, cache_dir, candidate, force_refit)
        if errors: candidate = False; reasons.extend(errors)
        parts.append(_records(rows, preds, cutoff, train, generated_at))
        folds.append({"month": month, "training_cutoff": cutoff, "training_rows": len(train),
            "training_weeks": train.week_start.nunique(), "maximum_label_available_at": train.label_available_at.max(), "evaluation_rows": len(rows)})
        cache_bindings.append({"purpose": "historical", "month": month, "models": bindings})
    observed = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if not candidate and len(observed): observed = observed.loc[observed.model.ne(SELECTED)].copy()
    metrics = ms.calculate_metrics(observed)[0] if len(observed) else []
    operational = frame.copy()
    operational["historical_prediction_eligible"] = operational.prediction_eligible
    operational["historical_coverage_complete"] = operational.coverage_complete
    operational["prediction_eligible"] = operational.live_primary_coverage_complete & operational.feature_cutoff.le(asof)
    operational["coverage_complete"] = (operational.prediction_eligible & operational.target_log_growth.notna()
        & operational.target_sustained.notna() & operational.label_available_at.le(asof))
    eligible = operational.prediction_eligible & operational.target_window_end_exclusive.gt(asof)
    latest = operational.loc[eligible, "week_start"].max() if eligible.any() else None
    future = pd.DataFrame(columns=observed.columns if len(observed) else [*KEYS, "model", "prediction_log_growth"])
    selected, status, live_training = SELECTED if candidate else FALLBACK, "unavailable", None
    if latest is not None:
        rows = operational.loc[eligible & operational.week_start.eq(latest)].copy()
        month = latest.strftime("%Y-%m")
        origin = operational.loc[operational.week_start.dt.strftime("%Y-%m").eq(month)
            & operational.prediction_eligible, "week_start"].min()
        cutoff = origin + pd.Timedelta(days=9)
        train = ms.select_train_rows(frame, cutoff, origin).sort_values(["week_start", "tool_id"]).reset_index(drop=True)
        if train.week_start.nunique() >= 52 and len(train) >= 50:
            if not rows.composition_week_complete.all():
                candidate = False
                reasons.append({"stage": "latest_features", "reason": "Latest primary week lacks complete rich composition for every eligible tool"})
            preds, bindings, errors = _predict(rows, train, cutoff, cache_dir, candidate, force_refit)
            if errors: candidate = False; reasons.extend(errors)
            selected = SELECTED if candidate and SELECTED in preds else FALLBACK
            future = _records(rows, {selected: preds[selected]}, cutoff, train, generated_at, future=True)
            future["future_median_downloads"] = np.nan
            status = "candidate_ready" if selected == SELECTED else "baseline_fallback"
            live_training = {"origin_month": month, "training_cutoff": cutoff, "training_rows": len(train),
                "maximum_label_available_at": train.label_available_at.max(), "model_binding": bindings[selected]}
            cache_bindings.append({"purpose": "latest", "month": month, "models": bindings})
        else: reasons.append({"stage": "latest_training", "reason": "Fewer than52 mature training weeks or50 rows"})
    else: reasons.append({"stage": "latest_features", "reason": "No eligible unobserved outcome window"})
    operational.to_parquet(out / "model_features.parquet", index=False)
    observed.to_parquet(out / "predictions.parquet", index=False)
    future.to_parquet(out / "latest_forecasts.parquet", index=False)
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    selection_rows = observed.loc[observed["split"].eq("validation_2025")
        & observed["label_available_at"].le(pd.Timestamp("2026-01-01", tz="UTC"))] if len(observed) else observed
    selection_keys = selection_rows[KEYS].drop_duplicates() if len(selection_rows) else pd.DataFrame(columns=KEYS)
    selection = {"model": SELECTED, "fixed_predeclared_2025": True,
        "label_availability_cutoff": "2026-01-01T00:00:00Z", "previously_examined_2026": True,
        "n_rows_per_model": len(selection_keys), "n_weeks": selection_keys.week_start.nunique(),
        "n_tools": selection_keys.tool_id.nunique(),
        "rule": "Candidate fixed from the predeclared 2025 comparison; never reselected by this publisher. best_model records the actually served candidate or fallback."}
    _json(out / "metrics.json", {"profile": PROFILE, "results": metrics, "best_model": selected,
        "candidate_model": SELECTED, "selection": selection, "target_semantics": ms.TARGET_SEMANTICS,
        "previously_examined_2026": True})
    _json(out / "feature_groups.json", {"base": BASE, "history": HISTORY, "composition": EXTRAS})
    _json(out / "folds.json", folds)
    protocol = {"profile": PROFILE, "target": ms.TARGET_SEMANTICS, "seed": ms.SEED,
        "selection": "Fixed histgb_composition from predeclared2025 comparison; no new selection",
        "historical_2026": "Previously examined; exploratory retrospective sensitivity",
        "historical_refit": "First eligible origin feature cutoff per origin month; >=52 mature training weeks",
        "live_refit": "Same origin-month cutoff; cache invalidates on changed mature training values",
        "primary_preprocessing": "Frozen median imputation with indicators; expanded fields have no indicators",
        "composition": "Known-only entropy/top shares; reported fraction>=0.5; recent-version release coverage>=0.95",
        "availability": "Additional historical public availability not certified; counts are artifact requests, not people",
        "code_sha256": _sha(__file__), "study_code_sha256": _sha(ms.__file__)}
    _json(out / "protocol.json", protocol)
    _json(out / "model_provenance.json", {"source_binding": source_binding, "cache": cache_bindings,
        "actual_generated_at": generated_at, "versions": _versions()})
    config = {"schema_version": 1, "profile": PROFILE, "status": status, "selected_model": selected,
        "candidate_model": SELECTED, "fallback_model": FALLBACK, "as_of": asof, "generated_at": generated_at,
        "recipes": RECIPES, "previously_examined_2026": True, "reselected": False,
        "primary_protocol_changed": False, "live_training": live_training, "reasons": reasons,
        "source_binding": source_binding, "protocol": protocol}
    _json(out / "model_config.json", config)
    files = {path.name: _sha(path) for path in out.iterdir() if path.is_file()}
    _json(out / "model_manifest.json", {"profile": PROFILE, "status": status, "selected_model": selected,
        "files": files, "source_binding": source_binding, "generated_at": generated_at})
    return _clean({"status": status, "selected_model": selected, "profile": PROFILE,
        "output_dir": out, "historical_predictions": len(observed), "latest_forecasts": len(future),
        "reasons": reasons, "files": [*files, "model_manifest.json"], "live_training": live_training})
