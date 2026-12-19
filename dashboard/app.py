"""Read-only views of an atomically published AI Technology Radar study."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
except ImportError:
    go = None


INK = "#183438"
TEAL = "#187c70"
ORANGE = "#ce623c"
GOLD = "#b58a37"
PAPER = "#f5f3eb"
RULE = "#dcded4"
COLORS = [TEAL, INK, ORANGE, GOLD, "#6e84a0", "#80766d"]
PRIMARY_MODELS = {"persistence", "training_median", "trend8", "ridge_dl", "ridge_dl_release", "histgb_dl", "histgb_dl_release"}
EXPLORATORY_MODEL = "histgb_composition"
INTEGRATED_MODELS = {"histgb_composition", "histgb_base", "histgb_history", "ridge_base", "ridge_history"}
MODEL_NAMES = {
    "persistence": "No-change baseline",
    "training_median": "Past-training median baseline",
    "trend8": "Eight-week trend",
    "ridge_dl": "Ridge · downloads",
    "ridge_dl_release": "Ridge · downloads + releases",
    "histgb_dl": "Boosted trees · downloads",
    "histgb_dl_release": "Boosted trees · downloads + releases",
    "ridge_gh": "Ridge · GitHub",
    "ridge_dl_gh": "Ridge · downloads + GitHub",
    "ridge_dl_gh_release": "Ridge · downloads + GitHub + releases",
    "histgb_dl_gh_release": "Boosted trees · combined sources",
    "xgboost_dl_gh_release": "XGBoost · combined sources",
    EXPLORATORY_MODEL: "Exploratory · downloads + request composition",
    "histgb_base": "Boosted trees · primary baseline",
    "histgb_history": "Boosted trees · extended history",
    "ridge_base": "Ridge · primary baseline",
    "ridge_history": "Ridge · extended history",
}
SIGNALS = {
    "downloads": ("Package downloads", TEAL),
    "gh_event_count": ("GitHub events", INK),
    "gh_push_events": ("Push events", "#507f95"),
    "gh_issue_events": ("Issue events", GOLD),
    "gh_pr_events": ("Pull request events", ORANGE),
    "gh_active_actors": ("Active GitHub actors", "#677a54"),
    "release_count": ("Package releases", ORANGE),
    "research_candidate_count": ("Candidate research matches", GOLD),
    "research_eligible_count": ("Date-eligible research matches", "#677a54"),
}
ARCHIVE_SIGNALS = {
    "observed_gh_event_count": ("Archived observed events", INK),
    "observed_gh_push_events": ("Archived observed push events", "#507f95"),
    "observed_gh_issue_events": ("Archived observed issue events", GOLD),
    "observed_gh_pr_events": ("Archived observed pull-request events", ORANGE),
    "observed_gh_watch_events": ("Archived observed watch events", "#6e84a0"),
    "observed_gh_active_actors": ("Archived observed actors", "#677a54"),
}
FILES = ("weekly_features.parquet", "predictions.parquet", "latest_forecasts.parquet",
         "forecasts.parquet", "metrics.json", "study_status.json", "data_quality.json", "source_ablation_metrics.json")
SUPPLEMENTARY_SOURCES = {
    "git": ("github_git_history/latest", "manifest.json", "weekly_git_history.csv"),
    "stars": ("github_direct_stars/backfill", "collection_manifest.json", "github_direct_stars_weekly.csv"),
}
# Streamlit can launch the file directly from dashboard/ on c2. Both web
# and standalone mode need the same sibling packages before reading any data.
PROJECT = str(Path(__file__).resolve().parents[1])
if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)

OFFLINE_DEMO = os.environ.get("RADAR_OFFLINE_DEMO") == "1"
WEB_CACHE_MODE = OFFLINE_DEMO or bool(os.environ.get("RADAR_WEB_ROOT"))
REFRESH_SECONDS = None if OFFLINE_DEMO else 30


def public_site():
    """Keep operator details in the SSH-accessible dashboard and logs."""
    return OFFLINE_DEMO or os.environ.get("RADAR_PUBLIC_SITE") == "1"


def resolve_web_release(web_root, status_path=None):
    """Pin every serving input to one received release for the whole rerun."""
    pointer = Path(web_root).expanduser().absolute()
    root = pointer.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Website release is not a directory")
    manifest_path = root / "mirror_manifest.json"
    if manifest_path.stat().st_size > 2 * 1024**2:
        raise ValueError("Website manifest exceeds its read limit")
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    if not isinstance(manifest, dict):
        raise ValueError("Website manifest must be an object")
    result = {"root": root, "pointer": pointer, "release_id": root.name,
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "exported_at": manifest.get("created_at"),
        "status_path": Path(status_path).expanduser().absolute() if status_path else pointer.parent / "sync_status.json"}
    files = manifest.get("files")
    if isinstance(files, dict) and files:
        # Receipt times and operational health do not change the analytical
        # results. Avoid reloading a wide bundle for a health-only transfer.
        relevant = {name: receipt for name, receipt in files.items()
                    if name not in {"health.json", "state.json"}}
        if "daily_activity.json" in relevant:
            path = root / "daily_activity.json"
            if path.stat().st_size > 1024 * 1024:
                raise ValueError("Daily activity exceeds its display limit")
            from radar.daily_activity import load_daily_activity
            daily = load_daily_activity(path)
            relevant["daily_activity.json"] = {"content_sha256": daily["content_sha256"]}
            result["daily_available_through"] = daily["available_through"]
        result["content_fingerprint"] = hashlib.sha256(json.dumps(relevant,
            sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    else:
        # Older fixtures/releases did not carry an outer file inventory.
        bound = root / "radar/bundle_manifest.json"
        result["content_fingerprint"] = hashlib.sha256(bound.read_bytes() if bound.is_file() else raw).hexdigest()
    for key, relative in [("bundle_dir", "radar"), ("study_dir", "study"),
                          ("research_dir", "research"), ("supplementary_dir", "supplementary"),
                          ("health_path", "health.json")]:
        target = root / relative
        if target.exists() and not target.resolve(strict=True).is_relative_to(root):
            raise ValueError("Website input points outside its release")
        result[key] = target
    return result


def check_web_update(release):
    """Validate changed content before requesting a whole-app rerun."""
    try:
        candidate = resolve_web_release(release["pointer"], release.get("status_path"))
        same_content = candidate["content_fingerprint"] == release["content_fingerprint"]
        if same_content and candidate["root"] == release["root"]:
            return {"state": "unchanged", "release": candidate}
        manifest = json.loads((candidate["root"] / "mirror_manifest.json").read_text())
        files = manifest.get("files", {})
        if not isinstance(files, dict):
            raise ValueError("Invalid website file inventory")
        total = 0
        for name, receipt in files.items():
            if not isinstance(receipt, dict):
                raise ValueError("Invalid website file receipt")
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in name:
                raise ValueError("Invalid website file path")
            path = candidate["root"] / relative
            if not path.resolve(strict=True).is_relative_to(candidate["root"]):
                raise ValueError("Website file leaves its release")
            size = receipt.get("bytes")
            if type(size) is not int or not 0 < size <= 64 * 1024**2:
                raise ValueError("Invalid website file size")
            total += size
            if total > 128 * 1024**2:
                raise ValueError("Website release exceeds its size limit")
            before = _signature(path)
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024**2), b""):
                    digest.update(block)
            if before != _signature(path) or path.stat().st_size != size or digest.hexdigest() != receipt.get("sha256"):
                raise ValueError("Website file changed or failed verification")
        if not same_content:
            bundle, _ = load_integrated(candidate["bundle_dir"])
            if (candidate["research_dir"] / "lab_manifest.json").is_file():
                from radar.lab_access import load_research_bundle
                load_research_bundle(candidate["research_dir"], bundle["manifest"]["cohort"]["tool_ids"])
        after = resolve_web_release(release["pointer"], release.get("status_path"))
        if after["manifest_sha256"] != candidate["manifest_sha256"]:
            return {"state": "waiting", "release": release}
        return {"state": "unchanged" if same_content else "updated", "release": candidate}
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return {"state": "invalid", "release": release}


def read_web_sync_status(release, now=None):
    """Report transfer freshness without changing any source or health date."""
    current = pd.to_datetime(now or datetime.now(timezone.utc), utc=True)
    result = {"state": "unknown", "received_at": None, "age_seconds": None,
              "exported_at": release.get("exported_at"),
              "message": "Website update status is unavailable. Saved results remain available."}
    try:
        path = Path(release["status_path"])
        if path.stat().st_size > 64 * 1024:
            raise ValueError("Website status exceeds its read limit")
        record = json.loads(path.read_text())
        if not isinstance(record, dict):
            raise ValueError("Website status must be an object")
        if record.get("status") == "failed":
            if record.get("release_id") == release["release_id"]:
                previous = pd.to_datetime(record.get("last_received_at"), utc=True, errors="coerce")
                if pd.notna(previous):
                    age = (current - previous).total_seconds()
                    if age >= -60:
                        result.update(received_at=previous.isoformat(), age_seconds=max(0, age))
            return {**result, "state": "failed",
                    "message": "Website updates are delayed. Showing the last verified results."}
        if record.get("status") not in {"passed", "rolled_back"}:
            return result
        if record.get("release_id") != release["release_id"]:
            return {**result, "state": "newer",
                    "message": "The website release has changed. Refresh the published snapshot to load it."}
        if record.get("manifest_sha256") and record["manifest_sha256"] != release["manifest_sha256"]:
            return result
        received = pd.to_datetime(record.get("received_at"), utc=True, errors="coerce")
        if pd.isna(received):
            return result
        age = (current - received).total_seconds()
        if age < -60:
            return result
        stale = age > 15 * 60
        return {**result, "state": "stale" if stale else "fresh",
                "received_at": received.isoformat(), "age_seconds": max(0, age),
                "message": "Website updates are delayed. Showing the last verified results." if stale else "Website copy is current."}
    except (OSError, ValueError, TypeError, KeyError):
        return result


def refresh_verified_web_content(release):
    """A fragment can request a full rerun only after changed data verify."""
    update = check_web_update(release)
    current = update["release"]
    if update["state"] in {"unchanged", "updated"}:
        st.session_state["last_good_web_release"] = str(current["root"])
    if update["state"] == "updated":
        st.rerun(scope="app")
    return update


@st.fragment(run_every=REFRESH_SECONDS)
def website_sync_notice(release):
    update = refresh_verified_web_content(release)
    current = update["release"]
    status = read_web_sync_status(current)
    if status["received_at"]:
        stamp = pd.Timestamp(status["received_at"]).strftime("%b %d, %Y %H:%M UTC")
        st.caption("Website checked " + stamp)
    elif status["exported_at"]:
        try:
            stamp = pd.to_datetime(status["exported_at"], utc=True).strftime("%b %d, %Y %H:%M UTC")
            st.caption("Website copy updated " + stamp)
        except (ValueError, TypeError):
            pass
    if update["state"] == "invalid":
        st.warning("A newer update could not be verified. Keeping the last verified results.")
    elif update["state"] == "waiting":
        st.caption("A data update is finishing. The last verified results remain visible.")
    elif status["state"] not in {"fresh", "newer"}:
        st.warning(status["message"])
    st.caption("New verified data appear automatically. Source data arrive in batches.")


def primary_ready(status, metrics, quality):
    """Old retrieval-only snapshots must never inherit a source-validity claim."""
    return (status.get("primary_analysis_ready") is True
            and status.get("publication_status") == "validated_primary"
            and status.get("spark_validation", {}).get("ok") is True
            and status.get("spark_validation", {}).get("mismatch_rows") == 0
            and quality.get("validation_status") == "passed"
            and quality.get("profile") == "validated_primary"
            and metrics.get("profile") == "validated_primary"
            and metrics.get("best_model") in PRIMARY_MODELS
            and metrics.get("analysis_type") == "post_audit_corrective_sensitivity"
            and {"gh", "research"}.issubset(set(metrics.get("excluded_feature_groups", [])))
            and quality.get("sources", {}).get("gharchive", {}).get("primary_eligible") is False
            and all(quality.get("sources", {}).get(source, {}).get("status") == "primary_enabled"
                    for source in ("pypi", "pypi_releases")))


def model_name(value):
    return MODEL_NAMES.get(str(value), str(value).replace("_", " "))


def date_label(value):
    try:
        return pd.Timestamp(value).strftime("%b %d, %Y") if pd.notna(value) else "Not reported"
    except (ValueError, TypeError):
        return str(value)


def number(value, decimals=0):
    try:
        return f"{float(value):,.{decimals}f}" if pd.notna(value) else "Unknown"
    except (ValueError, TypeError):
        return "Unknown"


def _first(mapping, keys, default=None):
    for key in keys:
        if mapping.get(key) is not None:
            return mapping[key]
    return default


def _signature(path):
    try:
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino, stat.st_dev
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False, max_entries=8 if WEB_CACHE_MODE else 12)
def _read_artifact(path, signature):
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("Status file is larger than the dashboard read limit")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def load_snapshot(path):
    root = Path(path).expanduser().resolve()
    signatures = {name: _signature(root / name) for name in FILES}
    artifacts, errors = {}, {}
    for name, signature in signatures.items():
        if signature is None:
            continue
        try:
            artifacts[name] = _read_artifact(str(root / name), signature)
        except Exception as error:
            errors[name] = f"{type(error).__name__}: {error}"
    if any(_signature(root / name) != signature for name, signature in signatures.items()):
        return root, {}, {"snapshot": "The snapshot changed while loading. Refresh after publication finishes."}
    return root, artifacts, errors


def _reader():
    from radar import data_access
    return data_access


def _bundle_binding(root):
    """Hash the immutable manifest; invalidate cached reads on payload changes."""
    root = Path(root).expanduser().resolve(strict=True)
    path = root / "bundle_manifest.json"
    raw = path.read_bytes()
    if len(raw) > 8 * 1024**2:
        raise ValueError("Integrated manifest exceeds the dashboard read limit")
    manifest = json.loads(raw)
    files = manifest.get("files", {})
    if not isinstance(files, dict):
        raise ValueError("Integrated manifest has no file bindings")
    signatures = []
    for name, entry in sorted(files.items()):
        target = (root / name).resolve(strict=True)
        if not target.is_relative_to(root):
            raise ValueError("Integrated artifact points outside its snapshot")
        expected = entry.get("sha256") if isinstance(entry, dict) else entry
        signatures.append((name, expected, _signature(target)))
    return str(root), hashlib.sha256(raw).hexdigest(), tuple(signatures)


_integrated_cache = st.cache_resource if WEB_CACHE_MODE else st.cache_data


@_integrated_cache(show_spinner=False, max_entries=1 if WEB_CACHE_MODE else 6)
def _cached_integrated(root, binding):
    # The web bundle is immutable shared input. Presentation helpers and public
    # getters copy their selected outputs before adding or changing columns.
    bundle = _reader().load_bundle(root)
    if _bundle_binding(root) != binding:
        raise ValueError("Integrated snapshot changed while loading; refresh after publication")
    return bundle


def load_integrated(path):
    binding = _bundle_binding(path)
    return _cached_integrated(binding[0], binding), binding


@st.cache_data(show_spinner=False, max_entries=8 if WEB_CACHE_MODE else 24)
def _composition_rows(root, binding, tool, dimension, start, end):
    bundle = _cached_integrated(root, binding)
    return _reader().get_request_composition(bundle, tool, dimension,
        start_week=start, end_week=end, max_rows=10000)


def load_dashboard(bundle_path, study_path, explicit_study=False):
    """A failed integrated publication can only fall back to the primary study."""
    bundle, binding, bundle_error = None, None, None
    if not explicit_study:
        try:
            bundle, binding = load_integrated(bundle_path)
        except Exception as error:
            bundle_error = f"{type(error).__name__}: {error}"
    if bundle is not None:
        artifacts = dict(bundle.get("files", {}))
        artifacts.update(bundle.get("frames", {}))
        state = bundle.get("status", {})
        metrics = dict(artifacts.get("metrics.json", {}))
        if state.get("selected_model"):
            metrics["best_model"] = state["selected_model"]
        artifacts["metrics.json"] = metrics
        return {"mode": "integrated", "root": Path(bundle["root"]), "artifacts": artifacts,
                "errors": {"integrated": bundle.get("errors")} if bundle.get("errors") else {},
                "bundle": bundle, "binding": binding, "bundle_error": None}
    root, artifacts, errors = load_snapshot(study_path)
    return {"mode": "primary", "root": root, "artifacts": artifacts, "errors": errors,
            "bundle": None, "binding": None, "bundle_error": bundle_error}


def load_web_dashboard(pointer, status_path=None, last_good=None):
    """Keep a validated prior web release if a replacement is unavailable."""
    try:
        release = resolve_web_release(pointer, status_path)
        context = load_dashboard(release["bundle_dir"], release["study_dir"])
        if context["mode"] != "integrated":
            raise ValueError("Current web data did not verify")
        return release, context, None
    except (OSError, ValueError, TypeError, RuntimeError):
        if last_good is None:
            raise
        release = resolve_web_release(last_good, status_path)
        context = load_dashboard(release["bundle_dir"], release["study_dir"])
        if context["mode"] != "integrated":
            raise ValueError("The previous web data are unavailable")
        release["pointer"] = Path(pointer).expanduser().absolute()
        return release, context, "The latest data update is unavailable. Showing the last verified results while updates recover."


def forecast_summary(frame, status=None, *, now=None, daily_data_through=None):
    from radar.forecast_freshness import summarize_forecast
    return summarize_forecast(frame, status, now=now, daily_data_through=daily_data_through)


def forecast_timing_notice(frame, status=None, *, now=None):
    """Explain the selected forecast's actual dates without inventing outcomes."""
    summary = forecast_summary(frame, status, now=now)
    start, end = summary["target_window_start"], summary["target_window_end_inclusive"]
    if start and end:
        timing = ("The target window has elapsed, but a verified outcome has not yet been attached to this saved forecast."
                  if summary["outcome_window_complete_by_clock"] else
                  "Its complete eight-week outcome is not yet verified. Observed outcomes stay unknown until the full window and reporting lag have passed.")
        st.info("This forecast covers " + date_label(start) + " – " + date_label(end) + ". " + timing)
    else:
        st.info("The complete outcome window is not yet verified. Unknown outcomes are not treated as zero.")
    first, last = summary["weekly_inputs_from"], summary["weekly_inputs_through"]
    if first and last:
        st.caption("Weekly forecast inputs: " + date_label(first) + " – " + date_label(last)
            + ". The model uses complete weeks with a two-day source-availability lag.")
    if summary["weekly_forecast_freshness"] == "latest_time_eligible_week":
        st.caption("This is the latest week eligible under that timing rule. The next weekly input window becomes eligible "
            + date_label(summary["next_week_available_after"]) + " UTC, once its required data are complete.")
    elif summary["weekly_forecast_freshness"] == "behind_time_eligible_week":
        if OFFLINE_DEMO:
            st.warning("At export, a newer forecast was due. This demo retains the last verified forecast.")
        else:
            st.warning("A newer weekly forecast is due, but its required data have not yet produced a verified update. The previous forecast remains visible.")
    elif summary["weekly_forecast_freshness"] == "origin_not_yet_eligible":
        st.warning("This input week has not yet reached its configured availability cutoff. Treat the displayed forecast as needing review.")
    return summary


def source_status_explanations(health):
    """Explain aggregate status using safe flags rather than raw worker errors."""
    if health["state"] == "unknown":
        return ["The monitoring record is missing or stale, so current collection status is unknown."]
    record = health.get("record", {})
    reasons = []
    model = record.get("model", {})
    snapshot = record.get("published_snapshot", {})
    fallback = record.get("fallback") is True or (isinstance(snapshot, dict) and snapshot.get("model_status") == "baseline_fallback")
    if fallback or (isinstance(model, dict) and (model.get("status") == "baseline_fallback" or model.get("model_status") == "baseline_fallback")):
        reasons.append("The validated baseline is being served because the detailed download inputs do not currently bind to the latest primary data. The weekly forecast remains available; the richer model has not been promoted.")
    for item in record.get("sources", []):
        if not isinstance(item, dict):
            continue
        labels = {"downloads": "Detailed download dimensions", "dependency": "Dependency graph",
                  "depsdev": "Package metadata", "github_api": "GitHub development activity"}
        name = labels.get(item.get("source"), str(item.get("source", "Source")).replace("_", " "))
        state, quality = item.get("status"), item.get("quality_status")
        name = name[:1].upper() + name[1:]
        # Complete/current/passed/validated/healthy/ok are not warning flags.
        # An unknown quality assessment alone does not imply bad coverage.
        flags = {flag for flag in (state, quality)
                 if flag in {"partial", "needs_review", "failed", "invalid"}}
        detail = []
        if "partial" in flags:
            detail.append("partial coverage")
        if "needs_review" in flags:
            detail.append("review required")
        if "failed" in flags:
            detail.append("validation failed")
        if "invalid" in flags:
            detail.append("validation did not pass")
        if state == "stale":
            detail.append("source updates are delayed")
        elif state == "unknown":
            detail.append("current source coverage is unknown")
        if flags == {"needs_review"} and state not in {"unknown", "stale"}:
            reasons.append(name + " needs review.")
        elif detail:
            reason = name + ": " + ", ".join(detail) + "."
            if "partial" in flags or state == "unknown":
                reason += " Missing records remain unknown."
            reasons.append(reason)
    for worker in record.get("workers", []):
        if isinstance(worker, dict) and worker.get("status") in {"cooldown", "blocked", "failed", "paused", "needs_attention"}:
            name = str(worker.get("name", "A collector")).replace("_", " ")
            condition = {"cooldown": "is waiting before retry", "needs_attention": "needs attention"}.get(worker["status"], "is " + worker["status"])
            reasons.append(name[:1].upper() + name[1:] + " " + condition + "; collection can lag behind the current date.")
    if health["state"] in {"degraded", "failed"} and not reasons:
        reasons.append("One or more collection or validation checks need attention. The site keeps the last verified results rather than filling gaps or presenting an unverified update.")
    return list(dict.fromkeys(reasons))


def daily_activity_panel(release, tool=None):
    """Display recent source observations separately from weekly predictions."""
    if release is None or not (release["root"] / "daily_activity.json").is_file():
        return
    try:
        from radar.daily_activity import load_daily_activity
        payload = load_daily_activity(release["root"] / "daily_activity.json")
    except (OSError, ValueError, TypeError, KeyError):
        st.info("Recent daily observations could not be verified. The weekly forecast is unchanged.")
        return
    with st.expander("Latest daily observations", expanded=False):
        st.caption("Source data available through " + date_label(payload["available_through"])
            + " UTC. This is context beside the weekly forecast, not a replacement model input.")
        tools = {row["tool_id"]: row.get("name", row["tool_id"]) for row in payload["tools"]}
        if tool is None:
            tool = st.selectbox("Daily activity tool", sorted(tools), format_func=lambda value: tools[value], key="daily_activity_tool")
        rows = pd.DataFrame([row for row in payload["rows"] if row["tool_id"] == tool])
        if rows.empty:
            st.info("No recent daily observations are available for this tool.")
            return
        rows["date"] = pd.to_datetime(rows["date"], utc=True)
        rows["downloads"] = pd.to_numeric(rows["downloads"], errors="coerce")
        rows = rows.sort_values("date")
        if go is not None:
            figure = go.Figure(go.Scatter(x=rows["date"], y=rows["downloads"], mode="lines+markers",
                connectgaps=False, line=dict(color=TEAL, width=2.6), marker=dict(size=5), name="Daily artifact requests"))
            figure.update_yaxes(title_text="Artifact requests")
            st.plotly_chart(_layout(figure, height=270), width="stretch", config={"displayModeBar": False})
        else:
            st.line_chart(rows.set_index("date")[["downloads"]], width="stretch")
        shown = rows[["date", "downloads", "observed"]].copy()
        shown["date"] = shown["date"].dt.strftime("%Y-%m-%d")
        _table(shown, {"date": "UTC date", "downloads": "Artifact requests", "observed": "Available"})
        st.caption("Missing daily observations stay unknown. Recent counts are provisional and may be revised as provider reporting settles. Coverage across all tools does not certify settled counts. Counts are requests, not unique users. A new day can appear here before a full new weekly forecast becomes eligible.")


def _flag(values):
    return values.fillna(False).astype(str).str.lower().isin(["true", "1"])


def _read_supplementary(root, kind, signatures):
    """Read the exact CSV bytes whose hash the separate collector records."""
    root=Path(root).resolve(strict=True)
    _,manifest_name,csv_name=SUPPLEMENTARY_SOURCES[kind]
    manifest_path=(root/manifest_name).resolve(strict=True)
    csv_path=(root/csv_name).resolve(strict=True)
    if not manifest_path.is_relative_to(root) or not csv_path.is_relative_to(root):
        raise ValueError("A supplementary artifact points outside its collection directory")
    if manifest_path.stat().st_size>8*1024**2 or csv_path.stat().st_size>32*1024**2:
        raise ValueError("Supplementary collection exceeds the dashboard read limit")
    manifest=json.loads(manifest_path.read_bytes())
    if not isinstance(manifest,dict):raise ValueError("Invalid supplementary manifest")
    raw=csv_path.read_bytes()
    if kind=="git":
        if manifest.get("source")!="github_git_default_branch" or manifest.get("status")!="complete":
            raise ValueError("The Git collection is not a completed independent source run")
        expected=manifest.get("files",{}).get(csv_name)
        completed_ids={row["tool_id"] for row in manifest.get("tools",[]) if row.get("status")=="complete"}
        requested=int(manifest.get("requested_tools",0));completed=int(manifest.get("completed_tools",0))
        if requested!=completed or len(manifest.get("tools",[]))!=requested:
            raise ValueError("The Git collection has incomplete tool coverage")
    else:
        if manifest.get("source")!="github_direct_stars" or manifest.get("status") not in {"passed","partial"}:
            raise ValueError("The direct-star collection has no usable collection status")
        expected=manifest.get("weekly_csv_sha256")
        completed_ids={tid for tid,row in manifest.get("tools",{}).items() if row.get("status")=="passed"}
        requested=len(manifest.get("tool_ids",[]));completed=int(manifest.get("tools_passed",0))
        if not completed_ids<=set(manifest.get("tool_ids",[])):
            raise ValueError("The direct-star manifest contains an unexpected tool")
    if not isinstance(expected,str) or not re.fullmatch(r"[0-9a-f]{64}",expected) or hashlib.sha256(raw).hexdigest()!=expected:
        raise ValueError("The supplementary CSV does not match its manifest hash")
    if requested<1 or completed<0 or completed>requested or len(completed_ids)!=completed:
        raise ValueError("Supplementary completion counts are inconsistent")
    frame=pd.read_csv(io.BytesIO(raw))
    if len(frame)>100000:raise ValueError("Supplementary table exceeds the dashboard row limit")
    required={"tool_id","primary_eligible"}
    required|={"week_start_utc","git_reachable_commit_count","git_first_parent_commit_count"} if kind=="git" else {"api_week_start_epoch","stars","historical_vintage"}
    if not required<=set(frame):raise ValueError("Supplementary CSV is missing required fields")
    if frame.tool_id.isna().any() or set(frame.tool_id.astype(str))!=completed_ids:
        raise ValueError("Supplementary CSV tool coverage differs from its manifest")
    if not frame.primary_eligible.astype(str).str.lower().isin(["false","0"]).all():
        raise ValueError("Supplementary data must remain excluded from primary models")
    if kind=="stars" and not frame.historical_vintage.astype(str).str.lower().isin(["false","0"]).all():
        raise ValueError("Direct stars cannot certify historical public vintages")
    date_column="week_start_utc" if kind=="git" else "api_week_start_epoch"
    if frame.duplicated(["tool_id",date_column]).any():raise ValueError("Duplicate supplementary tool/week keys")
    frame["week_start"]=pd.to_datetime(frame[date_column],utc=True,errors="raise",**({"unit":"s"} if kind=="stars" else {})).dt.tz_localize(None)
    if frame.week_start.isna().any():raise ValueError("Missing supplementary week anchor")
    count_columns=["git_reachable_commit_count","git_first_parent_commit_count"] if kind=="git" else ["stars"]
    for name in count_columns:
        values=pd.to_numeric(frame[name],errors="raise")
        valid=values.dropna()
        if ((valid<0)|(valid%1!=0)).any():raise ValueError("Invalid supplementary count")
        frame[name]=values
    if any(_signature(root/name)!=signature for name,signature in signatures):
        raise ValueError("The supplementary collection changed while loading; refresh after it finishes")
    return {"state":"ready","manifest":manifest,"frame":frame,"requested":requested,
            "completed":completed,"partial":completed<requested or manifest.get("status")=="partial"}


@st.cache_data(show_spinner=False,max_entries=4 if WEB_CACHE_MODE else 12)
def _cached_supplementary(root,kind,signatures):
    return _read_supplementary(root,kind,signatures)


def load_supplementary(base,kind):
    """Missing collections are optional and never become primary page errors."""
    try:
        base=Path(base).expanduser().resolve(strict=True)
        relative,manifest_name,csv_name=SUPPLEMENTARY_SOURCES[kind]
        root=(base/relative).resolve(strict=True)
        if not root.is_relative_to(base):raise ValueError("Collection points outside the configured source directory")
        signatures=tuple((name,_signature(root/name)) for name in (manifest_name,csv_name))
        if any(signature is None for _,signature in signatures):return {"state":"absent"}
        return _cached_supplementary(str(root),kind,signatures)
    except FileNotFoundError:return {"state":"absent"}
    except Exception as error:return {"state":"unverified","message":str(error)}


def _aliases(frame, aliases):
    frame = frame.copy()
    for canonical, candidates in aliases.items():
        if canonical not in frame:
            candidate = next((name for name in candidates if name in frame), None)
            if candidate:
                frame[canonical] = frame[candidate]
    for name in ("week_start", "feature_cutoff", "train_cutoff", "target_window_start",
                 "target_window_end_exclusive", "label_available_at", "generated_at"):
        if name in frame:
            frame[name] = pd.to_datetime(frame[name], errors="coerce", utc=True).dt.tz_localize(None)
    if "tool_id" in frame:
        frame["tool_id"] = frame["tool_id"].astype("string")
    return frame


def features_frame(frame):
    return _aliases(frame, {
        "tool_id": ["tool", "package"], "week_start": ["week", "week_start_utc"],
        "downloads": ["dl_downloads", "distribution_downloads"],
        "gh_event_count": ["gh_events", "github_events"],
        "gh_active_actors": ["github_active_actors"],
        "research_eligible_count": ["eligible_count"],
    })


def predictions_frame(frame):
    return _aliases(frame, {
        "tool_id": ["tool", "package"], "week_start": ["as_of_week", "forecast_origin", "origin_week"],
        "model": ["model_name"], "prediction": ["prediction_log_growth", "y_pred"],
        "actual": ["target_log_growth", "y_true"],
        "target_window_start": ["outcome_start"],
        "target_window_end_exclusive": ["outcome_end_exclusive"],
        "train_cutoff": ["training_cutoff"],
    })


def _usable(frame, columns):
    return not frame.empty and all(name in frame for name in columns)


def _numeric(frame, columns):
    frame = frame.copy()
    for name in columns:
        if name in frame:
            frame[name] = pd.to_numeric(frame[name], errors="coerce").replace([float("inf"), -float("inf")], float("nan"))
    return frame


def holdout_rows(frame):
    if frame.empty:
        return frame
    if "split" in frame:
        split = frame["split"].astype(str).str.lower()
        mask = split.str.contains("holdout|test|backtest|exploratory_2026", regex=True) & ~split.str.contains("train", regex=False)
        if mask.any():
            return frame[mask].copy()
        validation = split.str.contains("validation", regex=False)
        return frame[validation].copy()
    if "actual" in frame:
        return frame[pd.to_numeric(frame["actual"], errors="coerce").notna()].copy()
    return pd.DataFrame()


def forecast_rows(artifacts, predictions):
    for name in ("latest_forecasts.parquet", "forecasts.parquet"):
        if name in artifacts and not artifacts[name].empty:
            frame = predictions_frame(artifacts[name])
            if "actual" in frame and pd.to_numeric(frame["actual"], errors="coerce").notna().any():
                continue
            return frame
    if "split" in predictions:
        mask = predictions["split"].astype(str).str.lower().isin(["forecast", "future", "future_unobserved"])
        candidate = predictions[mask].copy()
        if not candidate.empty and ("actual" not in candidate or candidate["actual"].isna().all()):
            return candidate
    return pd.DataFrame()


def metric_rows(metrics):
    rows = _first(metrics, ["results", "models", "metrics"], [])
    if isinstance(rows, list):
        frame = pd.DataFrame(rows)
    elif isinstance(rows, dict):
        frame = pd.DataFrame([{"model": model, **value} for model, value in rows.items() if isinstance(value, dict)])
    else:
        frame = pd.DataFrame()
    return _numeric(frame, ["mae", "median_weekly_spearman", "spearman", "precision_at_5",
                            "precision_at_k", "n_predictions", "n_weeks", "n_tools"])


def _published_best(metrics):
    best = metrics.get("best_model")
    if isinstance(best, dict):
        best = _first(best, ["model", "name", "model_id", "selected_model"])
    return best


def best_model(metrics, options):
    best = _published_best(metrics)
    return best if best in options else options[0]


def _download(frame, label, key, filename):
    st.download_button(label, frame.to_csv(index=False).encode("utf-8"), filename,
                       "text/csv", key=key, width="content")


def _table(frame, names=None):
    display = frame.rename(columns=names or {})
    st.dataframe(display, hide_index=True, width="stretch",
                 height=min(560, max(110, len(frame) * 35 + 40)))


def _layout(figure, height=330, percent=False):
    figure.update_layout(height=height, margin=dict(l=12, r=16, t=16, b=12),
                         paper_bgcolor=PAPER, plot_bgcolor=PAPER,
                         font=dict(family="Optima, Candara, sans-serif", color=INK, size=13),
                         legend=dict(orientation="h", y=1.14, x=0), hovermode="x unified")
    figure.update_xaxes(showgrid=False, linecolor=RULE)
    figure.update_yaxes(gridcolor=RULE, zerolinecolor=RULE, ticksuffix="%" if percent else "")
    return figure


def _line_chart(frame, columns, labels=None, colors=None, normalized=False, x_label=None):
    labels, colors = labels or {}, colors or {}
    data = _numeric(frame, columns).sort_values("week_start")
    if normalized:
        for column in columns:
            valid = data.loc[data[column].notna() & data[column].gt(0), column]
            data[column] = data[column] / valid.iloc[0] * 100 if len(valid) else float("nan")
    if go is None:
        fallback=data.set_index("week_start")[columns].rename(columns=labels)
        if x_label:fallback.index.name=x_label
        st.line_chart(fallback, width="stretch")
        return
    figure = go.Figure()
    for index, column in enumerate(columns):
        figure.add_trace(go.Scatter(x=data["week_start"], y=data[column], name=labels.get(column, column),
                                   mode="lines", connectgaps=False,
                                   line=dict(color=colors.get(column, COLORS[index % len(COLORS)]), width=2.6)))
    figure.update_yaxes(title_text="Index · first positive observation = 100" if normalized else None)
    if x_label:figure.update_xaxes(title_text=x_label)
    st.plotly_chart(_layout(figure), width="stretch", config={"displayModeBar": False})


def _bar_chart(frame, value, label, category="tool_id", secondary=None):
    if go is None:
        columns = [value] + ([secondary] if secondary else [])
        st.bar_chart(frame.set_index(category)[columns], width="stretch")
        return
    figure = go.Figure()
    figure.add_trace(go.Bar(x=frame[category], y=frame[value], name=label, marker_color=TEAL))
    if secondary:
        figure.add_trace(go.Bar(x=frame[category], y=frame[secondary], name="Observed outcome", marker_color=INK))
    figure.update_layout(barmode="group")
    figure.update_yaxes(title_text=label)
    st.plotly_chart(_layout(figure, height=340), width="stretch", config={"displayModeBar": False})


def _model_select(frame, metrics, key):
    options = sorted(frame["model"].dropna().astype(str).unique())
    if not options:
        return None
    selected = best_model(metrics, options)
    return st.selectbox("Model", options, index=options.index(selected), format_func=model_name, key=key)


def _target_caption(metrics):
    semantics = metrics.get("target_semantics")
    if isinstance(semantics, str):
        st.caption(semantics)
    elif isinstance(semantics, dict):
        description = _first(semantics, ["description", "definition", "formula", "target"])
        if description:
            st.caption(str(description))
    st.caption("Log-growth target: ln(1 + future median downloads) − ln(1 + past eight-week median downloads). "
               "Download counts measure requests, not unique users.")
    st.caption("The target covers eight complete weeks after one skipped week following the feature week. "
               "Use the published feature cutoff and target-window dates when interpreting a forecast.")


def _rank_values(frame):
    frame = _numeric(frame, ["prediction", "actual", "baseline_median_downloads", "predicted_median_downloads", "observed_future_median_downloads"])
    frame["display_prediction"] = frame["prediction"]
    if "actual" in frame:
        frame["display_actual"] = frame["actual"]
    label = "Predicted eight-week log growth"
    if {"baseline_median_downloads", "predicted_median_downloads"}.issubset(frame.columns):
        baseline = frame["baseline_median_downloads"]
        if baseline.gt(0).all() and frame["predicted_median_downloads"].notna().all():
            frame["display_prediction"] = (frame["predicted_median_downloads"] / baseline - 1) * 100
            if "observed_future_median_downloads" in frame:
                frame["display_actual"] = (frame["observed_future_median_downloads"] / baseline - 1) * 100
            else:
                frame.drop(columns=["display_actual"], errors="ignore", inplace=True)
            label = "Change in median downloads (%)"
    return frame, label


def radar_page(features, predictions, forecasts, metrics, status=None, *, as_of=None):
    st.subheader("Which packages were forecast to grow over eight weeks?" if as_of is not None else
                 "Which packages are forecast to grow over the next eight weeks?")
    summary = st.container()
    ranking = st.container()
    backtests = holdout_rows(predictions)
    started = "outcome_period_has_started" in forecasts and forecasts["outcome_period_has_started"].fillna(False).astype(bool).any()
    future_label = "Current projection" if started else "Future forecast"
    if as_of is not None:
        future_label = "Saved forecast"
    modes = ([future_label] if not forecasts.empty else []) + (["Historical backtest"] if not backtests.empty else [])
    if not modes:
        st.info("Predictions have not been published yet. Check source coverage and monitoring for missing or delayed inputs.")
        return
    with st.expander("Ranking options"):
        mode = st.radio("Prediction view", modes, horizontal=True, label_visibility="collapsed", key="prediction_view")
        future = mode == future_label
        frame = forecasts if future else backtests
        if not _usable(frame, ["tool_id", "week_start", "model", "prediction"]):
            summary.warning("The published prediction file is missing a tool, origin week, model, or prediction column.")
            return
        controls = st.columns([2, 2, 1])
        with controls[0]:
            model = _model_select(frame, metrics, "radar_model")
        frame = frame[frame["model"].eq(model)].dropna(subset=["week_start"])
        if frame.empty:
            summary.info("This model has no valid published prediction origins.")
            return
        origins = sorted(frame["week_start"].unique(), reverse=True)
        with controls[1]:
            origin = st.selectbox("Feature week", origins, format_func=date_label, key="radar_origin_" + str(future))
        with controls[2]:
            top_n = st.selectbox("Show", [5, 10, 20, "All"], index=1, key="radar_topn")
    current = frame[frame["week_start"].eq(origin)].copy()
    current = _numeric(current, ["prediction"]).dropna(subset=["prediction"]).sort_values(
        ["prediction", "tool_id"], ascending=[False, True], kind="mergesort"
    )
    if top_n != "All":
        current = current.head(int(top_n))
    if current.empty:
        summary.info("No finite predictions are available for this origin.")
        return
    current, value_label = _rank_values(current)
    labels = [mode, model_name(model)]
    if future and "generated_at" in current:
        issued = pd.to_datetime(current["generated_at"], utc=True, errors="coerce").max()
        if pd.notna(issued):
            labels.append("Issued " + issued.strftime("%b %d, %Y at %H:%M UTC"))
    if {"target_window_start", "target_window_end_exclusive"}.issubset(current.columns):
        first = current["target_window_start"].min()
        last = current["target_window_end_exclusive"].max()
        if pd.notna(first) and pd.notna(last):
            labels.append("Covers " + date_label(first) + " – " + date_label(last - pd.Timedelta(days=1)))
    summary.caption(" · ".join(labels))
    if future and "outcome_period_has_started" in current and current["outcome_period_has_started"].fillna(False).astype(bool).any():
        summary.warning("The target period had already begun when this projection was issued.")
    if not future:
        summary.warning("Historical backtest · the outcomes shown have already occurred.")
    with ranking:
        _bar_chart(current, "display_prediction", value_label,
                   secondary="display_actual" if not future and "display_actual" in current else None)
    if future:
        forecast_timing_notice(current, status, now=as_of)
    with st.expander("How to read this ranking"):
        st.caption("Feature week: " + date_label(origin) + ". The feature week identifies the input window.")
        _target_caption(metrics)
    columns = [name for name in ["tool_id", "week_start", "display_prediction", "display_actual", "baseline_median_downloads",
                                "predicted_median_downloads", "observed_future_median_downloads", "target_sustained",
                                "feature_cutoff", "train_cutoff"] if name in current]
    if future:
        columns = [name for name in columns if name not in ("target_sustained", "display_actual", "observed_future_median_downloads")]
    _table(current[columns], {"tool_id": "Tool", "week_start": "Feature week", "display_prediction": value_label,
                             "display_actual": "Observed change (%)" if "%" in value_label else "Observed log growth",
                             "baseline_median_downloads": "Past median downloads", "predicted_median_downloads": "Predicted future median",
                             "observed_future_median_downloads": "Observed future median", "target_sustained": "Observed sustained growth",
                             "feature_cutoff": "Feature cutoff", "train_cutoff": "Training cutoff"})
    _download(current, "Download this ranking", "radar_csv", "radar_ranking.csv")


def tool_page(features, predictions, metrics):
    st.subheader("Follow a tool")
    if not _usable(features, ["tool_id", "week_start"]):
        st.info("Weekly feature history has not been published yet.")
        return
    options = sorted(features["tool_id"].dropna().unique())
    if not options:
        st.info("No tool histories are available in this snapshot.")
        return
    tool = st.selectbox("Tool", options, key="detail_tool")
    frame = features[features["tool_id"].eq(tool)].dropna(subset=["week_start"]).sort_values("week_start").copy()
    frame = frame[[name for name in frame if not name.startswith(("gh_", "observed_gh_", "research_"))]]
    if frame.empty:
        st.info("This tool has no dated weekly observations.")
        return
    minimum, maximum = frame["week_start"].min().date(), frame["week_start"].max().date()
    bounds = st.date_input("Observation weeks", (minimum, maximum), min_value=minimum, max_value=maximum, key="detail_dates")
    if isinstance(bounds, (tuple, list)) and len(bounds) == 2:
        frame = frame[frame["week_start"].between(pd.Timestamp(bounds[0]), pd.Timestamp(bounds[1]))]
    if frame.empty:
        st.info("There are no published observations in this date range.")
        return
    st.caption("Source: weekly_features.parquet · " + str(tool) + " · feature weeks "
               + date_label(frame["week_start"].min()) + " – " + date_label(frame["week_start"].max()) + ".")
    latest = frame.iloc[-1]
    tiles = st.columns(2)
    for tile, column in zip(tiles, ["downloads", "release_count"]):
        tile.metric(SIGNALS[column][0] + " · latest week", number(latest.get(column)))
    if "downloads" in frame:
        st.markdown("#### Downloads over time")
        _line_chart(frame, ["downloads"], {"downloads": "Distribution download requests"}, {"downloads": TEAL})
    extra = [name for name in ["release_count"] if name in frame]
    if extra:
        st.markdown("#### Package release events")
        _line_chart(frame, extra, {name: SIGNALS[name][0] for name in extra}, {name: SIGNALS[name][1] for name in extra})
        st.caption("Release dates come from retained distribution uploads in current PyPI metadata. This does not reconstruct deleted artifacts or earlier metadata versions.")
    else:
        st.caption("A historical release series has not been published for this view.")
    evidence_view = "Data spine" if st.session_state.get("navigation") == "Tool explorer" else "Data evidence"
    st.caption(f"See {evidence_view} for coverage limits. The primary models exclude GH Archive observations and unreviewed research candidates.")
    comparable = [name for name in ["downloads", "release_count"] if name in frame]
    if len(comparable) > 1 and st.checkbox("Compare normalized trends", value=False):
        _line_chart(frame, comparable, {name: SIGNALS[name][0] for name in comparable},
                    {name: SIGNALS[name][1] for name in comparable}, normalized=True)
        st.caption("Each series is divided by its own first positive observation in the selected range. Missing values remain gaps; this comparison does not show causality.")
    with st.expander("Inspect the weekly observations"):
        _table(frame)
    _download(frame, "Download this tool history", "tool_csv", re.sub(r"[^a-zA-Z0-9_-]", "_", str(tool)) + "_weekly.csv")
    test = holdout_rows(predictions)
    if _usable(test, ["tool_id", "model", "week_start", "prediction", "actual"]):
        test = test[test["tool_id"].eq(tool)]
        if not test.empty:
            st.markdown("#### Historical prediction check")
            model = _model_select(test, metrics, "detail_model")
            test = test[test["model"].eq(model)]
            _line_chart(test, ["prediction", "actual"], {"prediction": "Predicted log growth", "actual": "Observed log growth"},
                        {"prediction": TEAL, "actual": INK})
            st.caption("Source: predictions.parquet. Held-out predictions plotted by feature week; outcomes are known historical observations.")


DIMENSION_LABELS = {
    "operating_system": "Operating system", "python_major_minor": "Python version",
    "country_code": "Request country", "installer": "Installer", "artifact_type": "Artifact format",
    "package_version": "Package version", "python_implementation": "Python implementation",
    "ci_report": "Provider-reported CI", "http_status": "HTTP status",
}
CONTEXT_GROUPS = [
    ("Surviving Git history", ["git__git_first_parent_commit_count", "git__git_reachable_author_count_4w"],
     "Current-default-branch history and author identities; these do not certify unique people or historical public availability."),
    ("Direct GitHub activity", ["github_api__github_issue_opened_count", "github_api__github_pr_opened_count", "github_api__github_pr_merged_count"],
     "Published direct-API counts retain their individual completion flags. They are separate from the capture-limited GH Archive."),
    ("Declared dependencies", ["dependency__dep_outbound_unique_dependencies", "dependency__dep_outbound_unconditional_dependencies", "dependency__dep_latest_uploaded_release_declaring_packages"],
     "Outbound requirements and inbound declaring packages have separate quality masks. Declarations are not installed users or resolved historical environments."),
    ("Research candidates", ["research__strict_v1_candidate_count", "research__ambiguous_v1_candidate_count"],
     "Retrospective current-index text-match candidates require relevance review. A match is not a validated library citation or a certified historical discovery census."),
]


def _friendly_signal(name):
    return name.split("__", 1)[-1].replace("github_", "").replace("git_", "").replace("dep_", "").replace("_", " ")


def panel_frame(bundle, tool_id=None):
    frame = bundle.get("frames", {}).get("full_scope_weekly.parquet", pd.DataFrame())
    if tool_id is not None:
        if "tool_id" not in frame:
            return pd.DataFrame()
        # Filter before copying and normalizing this wide source panel. A tool
        # view needs only one tool, not a per-session copy of the full cohort.
        frame = frame.loc[frame.tool_id.eq(tool_id)]
    return features_frame(frame)


def _context_values(frame, columns):
    result = _numeric(frame[["week_start", *columns]], columns)
    for column in columns:
        flag = column + "_complete"
        if column.startswith("dependency__"):
            flag = "dependency__dep_outbound_event_time_eligible" if "dep_outbound_" in column else "dependency__dep_inbound_event_time_eligible"
        elif column.startswith("git__"):
            flag = "git__complete_utc_week"
        elif column.startswith("research__"):
            flag = "research__seed_v1_retrieval_complete"
        if flag in frame:
            result[column] = result[column].where(_flag(frame[flag]))
        else:
            result[column] = float("nan")
    return result


def composition_display(frame):
    """Keep unknown requests separate; tail grouping never changes the total."""
    current = frame.copy()
    current["downloads"] = pd.to_numeric(current.downloads, errors="raise")
    if current.downloads.isna().any() or current.downloads.lt(0).any():
        raise ValueError("Request composition contains invalid counts")
    unknown = _flag(current.dimension_unknown) | current.dimension_value.isna()
    current["category"] = current.dimension_value.astype("string").where(~unknown, "Unknown")
    current["dimension_unknown"] = unknown
    total = current.downloads.sum()
    current["request_share"] = current.downloads / total if total > 0 else float("nan")
    known = current.loc[~unknown].groupby("category", as_index=False).downloads.sum().sort_values("downloads", ascending=False)
    plotted = known.head(12).copy()
    if len(known) > 12:
        plotted = pd.concat([plotted, pd.DataFrame([{"category": "Other reported categories", "downloads": known.iloc[12:].downloads.sum()}])], ignore_index=True)
    if unknown.any():
        plotted = pd.concat([plotted, pd.DataFrame([{"category": "Unknown", "downloads": current.loc[unknown, "downloads"].sum()}])], ignore_index=True)
    plotted["request_share_pct"] = 100 * plotted.downloads / total if total > 0 else float("nan")
    return current, plotted, float(total), float(current.loc[unknown, "downloads"].sum() / total) if total > 0 else None


def integrated_tool_sections(context):
    tool = st.session_state.get("detail_tool")
    if not tool: return
    bundle = context["bundle"]; panel = panel_frame(bundle, tool)
    if not _usable(panel, ["tool_id", "week_start"]): return
    frame = panel.sort_values("week_start")
    bounds = st.session_state.get("detail_dates")
    if isinstance(bounds, (tuple, list)) and len(bounds) == 2:
        frame = frame[frame.week_start.between(pd.Timestamp(bounds[0]), pd.Timestamp(bounds[1]))]
    st.markdown("### Inspect the wider evidence")
    mix, sources = st.tabs(["Request distributions", "Development, dependencies & research"])
    with mix:
        st.caption("Request composition measures recorded artifact requests. Unknown categories remain visible; these distributions do not identify unique users or production installations.")
        if bundle.get("status", {}).get("composition_available") is False:
            st.info("Request distributions are absent from this published snapshot.")
        elif "downloads__rich_week_complete" not in frame:
            st.info("A complete-week quality mask is unavailable; request distributions are hidden.")
        else:
            valid = frame.loc[_flag(frame["downloads__rich_week_complete"]), "week_start"].dropna()
            if valid.empty:
                st.info("No complete request-distribution weeks are available in this range.")
            else:
                controls = st.columns(2)
                with controls[0]:
                    dimension = st.selectbox("Request dimension", list(DIMENSION_LABELS), format_func=DIMENSION_LABELS.get, key="mix_dimension")
                with controls[1]:
                    week = st.selectbox("Distribution week", sorted(valid.unique(), reverse=True), format_func=date_label, key="mix_week")
                try:
                    raw = _composition_rows(str(bundle["root"]), context["binding"], str(tool), dimension,
                        pd.Timestamp(week).date().isoformat(), (pd.Timestamp(week) + pd.Timedelta(days=7)).date().isoformat())
                    if raw.empty:
                        st.info("No request-distribution rows were published for this complete week and dimension.")
                    else:
                        current, plotted, total, unknown = composition_display(raw)
                        a, b, c = st.columns(3)
                        a.metric("Requests represented", number(total)); b.metric("Unknown share", f"{unknown:.1%}" if unknown is not None else "Unknown")
                        c.metric("Complete feature week", date_label(week))
                        if total > 0:
                            _bar_chart(plotted, "request_share_pct", "Share of recorded requests (%)", category="category")
                        if dimension == "ci_report":
                            st.caption("Unknown CI metadata is not evidence of non-CI or human use.")
                        _table(current[["dimension_value", "dimension_unknown", "downloads", "request_share"]],
                            {"dimension_value": "Provider category", "dimension_unknown": "Unknown", "downloads": "Requests", "request_share": "Request share"})
                        _download(current, "Download this distribution", "mix_csv", str(tool) + "_" + dimension + "_composition.csv")
                except Exception as error:
                    detail = "" if public_site() else " " + str(error)
                    st.warning("This request distribution could not be verified." + detail)
    with sources:
        for title, candidates, note in CONTEXT_GROUPS:
            with st.expander(title):
                st.caption(note)
                columns = [name for name in candidates if name in frame]
                if not columns:
                    st.info("This source is absent from the published panel."); continue
                selected = st.multiselect("Signals", columns, default=columns[:1], format_func=_friendly_signal, key="context_" + title)
                if selected:
                    values = _context_values(frame, selected)
                    if values[selected].notna().any().any():
                        _line_chart(values, selected, {name: _friendly_signal(name) for name in selected})
                    else:
                        st.info("These observations are unknown under the published source-quality masks.")
                    _table(values.rename(columns={name: _friendly_signal(name) for name in selected}))
                prefix = candidates[0].split("__")[0] + "__"
                flags = [name for name in frame if name.startswith(prefix) and (name.endswith(("eligible", "complete", "validated", "certified")))]
                if flags:
                    _table(pd.DataFrame([{"Published quality flag": name.removeprefix(prefix),
                        "True tool-weeks in range": int(_flag(frame[name]).sum()), "Weeks in range": len(frame)} for name in flags]))


def data_spine_page(context, features, predictions, metrics, status, quality, root, errors):
    panel = panel_frame(context["bundle"])
    st.subheader("The data spine")
    st.write("One tool-and-week panel connects the published sources. Collection success, usable observations and model eligibility remain separate.")
    if not _usable(panel, ["tool_id", "week_start"]):
        st.info("The integrated weekly panel is unavailable."); return
    a, b, c = st.columns(3)
    a.metric("Tools", number(panel.tool_id.nunique())); b.metric("Tool-weeks", number(len(panel)))
    c.metric("Latest full feature week", date_label(panel.week_start.max()))
    source_rows = []
    for prefix, label, eligibility in [
        ("downloads", "Request dimensions", "downloads__rich_week_complete"),
        ("git", "Surviving Git history", "git__complete_utc_week"),
        ("github_api", "Direct GitHub activity", "github_api__retrieval_complete"),
        ("dependency", "Inbound declarations", "dependency__dep_inbound_event_time_eligible"),
        ("dependency", "Outbound declarations", "dependency__dep_outbound_event_time_eligible"),
        ("research", "Research candidates", "research__seed_v1_retrieval_complete"),
        ("releases", "Repository releases", "releases__retrieval_complete")]:
        if not any(name.startswith(prefix + "__") for name in panel): continue
        captured = prefix + "__source_collection_complete"; historical = prefix + "__historical_primary_eligible"
        source_rows.append({"Source": label,
            "Collection-complete tool-weeks": int(_flag(panel[captured]).sum()) if captured in panel else None,
            "Flagged complete / eligible observations": int(_flag(panel[eligibility]).sum()) if eligibility in panel else None,
            "Historical-primary eligible": int(_flag(panel[historical]).sum()) if historical in panel else None})
    _table(pd.DataFrame(source_rows))
    st.caption("Rows use each source's own published flag; direct-API measures can have different individual completion flags. Unknown values remain gaps. Retrospective availability is not a certified historical public vintage.")
    files = context["bundle"].get("files", {})
    with st.expander("Integrated source catalog and provenance"):
        if not public_site():
            st.json(files.get("source_coverage.json", {}), expanded=False)
        else:
            st.caption("The coverage table above retains each source's published availability and eligibility flags.")
        st.caption("Verified bundle: " + str(context["bundle"].get("run_id", root.name)))
        st.code(str(context["bundle"].get("manifest_sha256", context["binding"][1])), language=None)
    if st.checkbox("Show frozen primary study evidence", key="spine_primary_evidence"):
        evidence_page(features, predictions, metrics, status, quality, root, errors, include_supplementary=False)


def read_health(path, now=None):
    """Read live status independently from the immutable snapshot cache."""
    current = pd.Timestamp(now or datetime.now(timezone.utc))
    try:
        path = Path(path).expanduser()
        if path.stat().st_size > 2 * 1024**2: raise ValueError("Health record exceeds the read limit")
        value = json.loads(path.read_text())
        if not isinstance(value, dict): raise ValueError("Health record must be an object")
        updated = pd.to_datetime(value.get("updated_at") or value.get("generated_at"), utc=True, errors="coerce")
        age = (current - updated).total_seconds() if pd.notna(updated) else None
        threshold = value.get("stale_after_seconds", 1800)
        if type(threshold) not in (int, float) or not 60 <= threshold <= 86400: raise ValueError("Invalid health freshness threshold")
        if age is None or age < -60 or age > threshold:
            return {"state": "unknown", "reason": "Monitoring is stale or its timestamp is unavailable.", "record": value, "age_seconds": age}
        reported = value.get("overall_status", "unknown")
        state = reported if reported in {"failed", "degraded", "running"} else "unknown"
        steps = value.get("steps")
        attempt, success = value.get("last_attempt"), value.get("last_success")
        attempt_time = pd.to_datetime(attempt.get("started_at"), utc=True, errors="coerce") if isinstance(attempt, dict) else pd.NaT
        success_time = pd.to_datetime(success.get("published_at"), utc=True, errors="coerce") if isinstance(success, dict) else pd.NaT
        complete = (pd.notna(attempt_time) and pd.notna(success_time)
            and attempt_time <= current + pd.Timedelta(seconds=60) and success_time <= current + pd.Timedelta(seconds=60)
            and isinstance(steps, list) and bool(steps)
            and all(isinstance(item, dict) and item.get("name") and item.get("status") for item in steps)
            and isinstance(value.get("published_snapshot"), dict) and bool(value["published_snapshot"].get("run_id")))
        if reported == "healthy" and complete:
            failed = any(item.get("status") in {"failed", "error"} for item in value["steps"] if isinstance(item, dict))
            state = "degraded" if failed else "healthy"
        return {"state": state, "reason": "Current monitoring record." if state != "unknown" else "Monitoring schema or completion evidence is incomplete.",
                "record": value, "age_seconds": age}
    except Exception as error:
        reason = "Monitoring is unavailable. The last verified forecast remains separate."
        if not public_site():
            reason = "Monitoring is unavailable: " + str(error)
        return {"state": "unknown", "reason": reason, "record": {}, "age_seconds": None}


@st.fragment(run_every=REFRESH_SECONDS)
def monitoring_page(health_path, web_root=None, *, recorded_at=None):
    st.subheader("Collection & publication health")
    if recorded_at is not None:
        st.caption("Status and record age are shown as they were when this demo was saved.")
    else:
        st.caption("This view rereads the live health record every 30 seconds. Refreshing it never starts collection or training.")
        st.button("Refresh monitoring", key="monitor_refresh")
    live_release = None
    if web_root is not None:
        try:
            # Live monitoring is independent of the static forecast snapshot.
            # Pin its own release once per fragment tick, never a mix of files.
            live_release = resolve_web_release(web_root)
            health_path = live_release["health_path"]
        except (OSError, ValueError, TypeError, RuntimeError):
            health_path = Path(web_root).parent / ".unavailable-web-health"
    health = read_health(health_path, now=recorded_at); record = health["record"]
    if health["state"] == "unknown": st.warning(health["reason"])
    elif health["state"] in {"failed", "degraded"}:
        detail = "Source freshness and quality flags are shown below." if public_site() else "Inspect the reported steps and recovery state."
        label = "Recorded pipeline status" if recorded_at is not None else "Pipeline status"
        st.warning(label + ": " + health["state"] + ". " + detail)
    a, b, c = st.columns(3)
    a.metric("Recorded pipeline status" if recorded_at is not None else "Pipeline status", health["state"].title())
    attempt = record.get("last_attempt", {}); success = record.get("last_success", {})
    b.metric("Last attempt", date_label(attempt.get("started_at")) if isinstance(attempt, dict) else "Unknown")
    c.metric("Last successful publication", date_label(success.get("published_at")) if isinstance(success, dict) else "Unknown")
    if health["age_seconds"] is not None:
        st.caption("Health record age: " + number(max(0, health["age_seconds"]) / 60, 1) + " minutes.")
    explanations = source_status_explanations(health)
    if explanations:
        st.markdown("#### What needs attention")
        for explanation in explanations:
            st.write("• " + explanation)
    if isinstance(attempt, dict):
        st.caption("Last attempt status: " + str(attempt.get("status", "Unknown")))
        if attempt.get("error") and not public_site(): st.error(str(attempt["error"]))
    for key, title, columns in [
        ("steps", "Pipeline steps", ["name", "status", "started_at", "finished_at", "message"]),
        ("sources", "Source freshness", ["source", "status", "quality_status", "observed_at", "history_end_exclusive", "age_hours", "required_for_forecast", "limits"]),
        ("workers", "Collection workers", ["name", "status", "last_seen_at", "retry_after", "historical_failed_cycles", "active_stream_cycles", "errors"])]:
        if public_site() and key != "sources":
            continue
        if public_site():
            columns = [name for name in columns if name != "limits"]
        st.markdown("#### " + title)
        rows = record.get(key)
        if isinstance(rows, list) and rows and all(isinstance(row, dict) for row in rows):
            frame = pd.DataFrame(rows); _table(frame[[name for name in columns if name in frame]])
        else: st.info("No published " + title.lower() + " record is available.")
    if public_site():
        if live_release is not None:
            from dashboard.research_views import research_monitoring
            research_monitoring(live_release["research_dir"], recorded_at=recorded_at)
        return
    st.markdown("#### Recovery, capacity & published model")
    disk, budget = record.get("disk", {}), record.get("budget", {})
    a, b = st.columns(2)
    a.metric("Free storage", number(disk.get("free_gib"), 1) + " GiB" if isinstance(disk, dict) and disk.get("free_gib") is not None else "Unknown")
    amount = budget.get("conservative_known_reserved_usd") if isinstance(budget, dict) else None
    b.metric("Conservative query reservation", "$" + number(amount, 2) if amount is not None else "Unknown")
    st.caption("A query reservation is an internal cost guard, not an invoice. Missing capacity or budget records remain unknown.")
    minimum = _first(disk, ["minimum_free_gib", "min_free_gib"]) if isinstance(disk, dict) else None
    if minimum is not None:
        st.caption("Storage guard: " + number(minimum, 1) + " GiB minimum free.")
    if isinstance(budget, dict) and budget.get("limit_usd") is not None:
        st.caption("Authorized query budget: $" + number(budget["limit_usd"], 2) + ".")
    for key in ["recovery", "published_snapshot", "model"]:
        value = record.get(key)
        if isinstance(value, dict) and value:
            with st.expander(key.replace("_", " ").title()): st.json(value)
    if live_release is not None:
        from dashboard.research_views import research_monitoring
        research_monitoring(live_release["research_dir"], recorded_at=recorded_at)


def evaluation_page(predictions, metrics, ablations):
    st.subheader("How do the published dashboard models compare?")
    st.write("Compare dashboard models on the same evaluation period.")
    st.caption("The final report presents a separate exploratory benchmark in Methods lab. "
               "CatBoost with request mix reached 0.104 MAE and 77.6% Precision@5 in that study.")
    frame = metric_rows(metrics)
    if not _usable(frame, ["model"]):
        st.info("Evaluation metrics have not been published yet.")
        return
    if "split" in frame:
        splits = sorted(frame["split"].dropna().astype(str).unique())
        if splits:
            default = next((value for value in splits if "holdout" in value.lower() or value.lower() == "exploratory_2026"), splits[0])
            split = st.selectbox("Evaluation period", splits, index=splits.index(default))
            frame = frame[frame["split"].eq(split)].copy()
    frame["Model"] = frame["model"].map(model_name)
    st.caption("Source: metrics.json · published evaluation results.")
    options = sorted(frame["model"].dropna().astype(str).unique())
    if options:
        selected = _published_best(metrics)
        if selected in options:
            st.caption("Published selection: " + model_name(selected) + ". Selection uses labels mature before 2026; the already-examined 2026 period is a corrective sensitivity analysis.")
        else:
            st.caption("A selected model has not been published for this view. Compare validation and holdout results separately.")
    columns = [name for name in ["mae", "median_weekly_spearman", "spearman", "precision_at_5"] if name in frame]
    for column in columns:
        names = {"mae": "Mean absolute error · lower is better", "median_weekly_spearman": "Median weekly Spearman rank correlation · higher is better",
                 "spearman": "Spearman rank correlation · higher is better", "precision_at_5": "Precision@5 · higher is better"}
        st.markdown("#### " + names[column])
        plotted = frame.dropna(subset=[column]).sort_values(column, ascending=column == "mae")
        if plotted.empty:
            st.caption("This metric is unavailable for the selected period.")
        else:
            _bar_chart(plotted, column, names[column], category="Model")
    _target_caption(metrics)
    st.caption("Precision@5 is the mean share of each eligible week’s five highest growth predictions that actually met the sustained-growth label. "
               "It is not overlap with the five highest realized growth rates. Sustained growth requires at least six of eight future weeks above 110% of the past eight-week median.")
    _table(frame, {"model": "Model ID", "mae": "MAE (log-growth units)", "median_weekly_spearman": "Median weekly Spearman",
                   "precision_at_5": "Precision@5", "n_predictions": "Predictions", "n_weeks": "Weeks", "n_tools": "Tools"})
    _download(frame, "Download these metrics", "metrics_csv", "evaluation_metrics.csv")
    matched = pd.DataFrame(ablations.get("results", []))
    if not matched.empty and ablations.get("profile") == "validated_primary":
        if "split" in matched and "split" in frame and not frame.empty:
            matched = matched[matched.split.eq(frame.split.iloc[0])]
        st.markdown("#### Matched release-source comparisons")
        st.caption("Each comparison holds the algorithm and download inputs fixed and adds release events. Negative MAE difference favors the release-augmented model. This separates a source comparison from a change of algorithm.")
        columns = [name for name in ["algorithm", "baseline_model", "augmented_model", "baseline_mae", "augmented_mae", "mae_difference", "relative_mae_change", "ci_low", "ci_high", "ci_status", "n_predictions", "n_weeks"] if name in matched]
        _table(matched[columns])
        st.caption("Confidence intervals use consecutive week blocks; see the saved comparison record for block length and status. These corrective comparisons use previously examined 2026 outcomes when that period is selected.")
        _download(matched, "Download matched comparisons", "matched_csv", "source_ablation_metrics.csv")
    if "best_model" in metrics:
        with st.expander("Selection record and target definition"):
            selection = metrics.get("selection", {})
            if isinstance(selection, dict):
                cutoff = selection.get("label_availability_cutoff")
                if cutoff:
                    st.caption("Selection freeze: only validation labels available by "
                               + date_label(cutoff) + " UTC are eligible. Full-year validation metrics are descriptive.")
                counts = [("n_rows_per_model", "rows per model"), ("n_weeks", "feature weeks"), ("n_tools", "tools")]
                details = [number(selection[key]) + " " + label for key, label in counts if selection.get(key) is not None]
                if details:
                    st.caption("Selection subset: " + ", ".join(details) + ".")
            st.json({key: metrics[key] for key in ["best_model", "selection", "target_semantics", "periods"] if key in metrics})


def _coverage_table(status):
    coverage = _first(status, ["source_coverage", "coverage", "sources"], {})
    if isinstance(coverage, list):
        return pd.json_normalize(coverage)
    if isinstance(coverage, dict):
        return pd.json_normalize([{"source": name, **(value if isinstance(value, dict) else {"status": value})}
                                  for name, value in coverage.items()])
    return pd.DataFrame()


def supplementary_github_section(base=None):
    st.markdown("#### Independent GitHub collections · supplementary")
    st.caption("These separately collected sources do not change the published study, its source-quality gate, model inputs or rankings. Viewing them makes no network requests and does not fit a model.")
    base=base or os.environ.get("RADAR_GITHUB_DATA_DIR",str(Path.home()/"6893/data/raw"))
    for kind,title in [("git","Surviving default-branch Git history"),("stars","Direct GitHub surviving-star history")]:
        with st.expander(title):
            result=load_supplementary(base,kind)
            if result["state"]=="absent":
                st.info("This optional collection has not been published here yet.")
                continue
            if result["state"]!="ready":
                detail = "The manifest and CSV could not be verified." if public_site() else result.get("message","The manifest and CSV could not be verified.")
                st.info("Unverified supplementary data are hidden. " + detail)
                continue
            manifest,frame=result["manifest"],result["frame"]
            st.metric("Tools completed / requested",str(result["completed"])+" / "+str(result["requested"]))
            if result["partial"]:
                st.warning("Partial collection: only the completed tools listed here are available. Missing tools have not been filled with zeros.")
            else:
                st.caption("Requested tool coverage is complete for this separate collection; historical public availability remains uncertified.")
            if kind=="git":
                st.write("Retrospective commits reachable from the current default-branch tip, with the surviving first-parent chain shown separately. These counts do not reconstruct GitHub PushEvents or certify when commits first became public.")
                st.caption("Current branch selection, rewritten history, deleted branches and creator-supplied commit dates limit interpretation. Nulls before the first retained commit remain unknown; a zero later is a count in this surviving graph, not proof of no development.")
                columns=["git_reachable_commit_count","git_first_parent_commit_count"]
                labels={columns[0]:"Surviving reachable commits",columns[1]:"Surviving first-parent commits"}
                axis="UTC committer-date week"
            else:
                st.write("Stars created in each API calendar week that still exist at collection time. Unstars remove historical records, so this is a surviving-star reconstruction rather than historical net star growth.")
                st.caption("GitHub does not guarantee UTC boundaries for these API weeks or their daily bins. The plotted epoch anchor is rendered as a date for display; it is not a certified UTC observation window. Current partial API weeks are excluded by the collector.")
                columns=["stars"];labels={"stars":"Surviving stars · API week"};axis="GitHub API calendar week · UTC boundaries uncertified"
            if not frame.empty:
                selected=st.selectbox("Supplementary tool",sorted(frame.tool_id.astype(str).unique()),key="supplementary_"+kind)
                current=frame[frame.tool_id.astype(str).eq(selected)].sort_values("week_start")
                _line_chart(current,columns,labels,{columns[0]:TEAL,**({columns[1]:ORANGE} if len(columns)>1 else {})},x_label=axis)
                st.caption("CSV hash verified against its collection manifest. This verifies artifact integrity, not a historical data vintage.")
                _download(current,"Download supplementary tool history","supplementary_csv_"+kind,selected+"_"+kind+"_supplementary.csv")
            else:
                st.info("No completed tool histories are available in the saved CSV yet.")
            st.caption("Separate collection record")
            st.json({key:manifest[key] for key in ["source","profile","status","created_at","as_of","history_start","history_end_exclusive","requested_tools","completed_tools","tools_passed","measurement","source_semantics","limitations","primary_eligible","historical_public_availability"] if key in manifest},expanded=False)


def evidence_page(features, predictions, metrics, status, quality, root, errors, include_supplementary=True,
                  supplementary_base=None):
    st.subheader("Data evidence")
    st.write("Coverage, timing, and the limits that determine what a forecast can support.")
    st.markdown("#### Source validity and model eligibility")
    st.caption("Retrieval coverage asks whether requested archive responses arrived and matched their hashes. Source validity asks what those responses can measure. Passing retrieval checks does not certify complete GitHub activity.")
    source_rows = []
    for source, detail in quality.get("sources", {}).items():
        if isinstance(detail, dict):
            source_rows.append({"Source": source, "Source assessment": detail.get("status", "not reported"),
                                "Primary models": "Enabled" if detail.get("status") == "primary_enabled" else "Excluded"})
    if source_rows:
        _table(pd.DataFrame(source_rows))
    else:
        st.warning("This snapshot predates semantic source-quality validation. Its saved coverage status is retrieval evidence only.")
    st.warning("GH Archive observations are capture-limited. All GitHub features are excluded from the primary study, including earlier periods whose capture completeness has not been independently established. An archived count of zero does not establish repository inactivity.")
    st.markdown("Source-project issue reports document a decline beginning **May 24, 2025** ([#310](https://github.com/igrigorik/gharchive.org/issues/310)), further WatchEvent capture problems ([#320](https://github.com/igrigorik/gharchive.org/issues/320)), and a sharp feed drop on **October 27, 2026** ([#326](https://github.com/igrigorik/gharchive.org/issues/326)). These reports support a source limitation; they do not supply a calibrated correction factor for this cohort.")
    st.caption("Research candidates remain quarantined pending relevance and version-availability review. Current paper text and dependency metadata cannot be backdated into historical features.")
    predecessor = status.get("supersedes")
    if predecessor:
        st.caption("This correction supersedes an earlier snapshot. The earlier artifacts remain unchanged for audit; their GitHub-based performance claim is not a validated primary result.")
        if not public_site():
            with st.expander("Correction lineage"):
                st.json(predecessor)
    coverage = _coverage_table(status)
    if not coverage.empty:
        st.markdown("#### Retrieved panel coverage")
        _table(coverage)
    else:
        st.info("Source coverage has not been published in study_status.json yet.")
    if _usable(features, ["tool_id", "week_start"]):
        st.markdown("#### The observed panel")
        a, b, c = st.columns(3)
        a.metric("Tools with weekly observations", str(features["tool_id"].nunique()))
        b.metric("Published tool-weeks", number(len(features)))
        c.metric("Latest feature week", date_label(features["week_start"].max()))
        signals = [name for name in ["downloads", "release_count"] if name in features]
        if signals:
            missing = pd.DataFrame({"Signal": [SIGNALS[name][0] for name in signals],
                                    "Missing tool-weeks": [int(features[name].isna().sum()) for name in signals],
                                    "Observed tool-weeks": [int(features[name].notna().sum()) for name in signals]})
            _table(missing)
        st.caption("A missing value is unknown. It is not automatically converted to zero. Counts shown here describe the published panel, not complete platform coverage.")
    if _usable(features, ["tool_id", "week_start"]):
        with st.expander("Capture-limited archived GitHub observations"):
            archive = features.copy()
            # Legacy snapshots used unqualified names for the same saved counts.
            # This alias is for this explicitly quarantined evidence view only.
            for observed in ARCHIVE_SIGNALS:
                legacy = observed.removeprefix("observed_")
                if observed not in archive and legacy in archive:
                    archive[observed] = archive[legacy]
            available = [name for name in ARCHIVE_SIGNALS if name in archive]
            if available:
                tool = st.selectbox("Archived tool", sorted(archive.tool_id.dropna().unique()), key="archive_tool")
                selected = st.multiselect("Archived observed counts", available, default=available[:1],
                                          format_func=lambda name: ARCHIVE_SIGNALS[name][0])
                if selected:
                    _line_chart(archive[archive.tool_id.eq(tool)].sort_values("week_start"), selected,
                                {name: ARCHIVE_SIGNALS[name][0] for name in selected},
                                {name: ARCHIVE_SIGNALS[name][1] for name in selected})
                st.caption("These are counts present in retained archive responses, not complete development activity. Gaps and zeros cannot distinguish inactivity from capture loss. Push events are not exact commits; actors are not necessarily humans. No correction multiplier is applied.")
            else:
                st.info("Archived observed GitHub counts are not included in this snapshot.")
    if include_supplementary:
        supplementary_github_section(supplementary_base)
    cohort = status.get("cohort")
    if cohort is not None:
        with st.expander("Published tool cohort"):
            if isinstance(cohort, list) and cohort and isinstance(cohort[0], dict):
                _table(pd.json_normalize(cohort))
            elif isinstance(cohort, (dict, list)):
                st.json(cohort)
            else:
                st.write(cohort)
    if not predictions.empty:
        timing = []
        for name, label in [("feature_cutoff", "Feature cutoff"), ("train_cutoff", "Training cutoff"), ("label_available_at", "Outcome available at")]:
            if name in predictions and predictions[name].notna().any():
                timing.append({"Timing field": label, "Earliest": date_label(predictions[name].min()), "Latest": date_label(predictions[name].max())})
        if timing:
            st.markdown("#### Backtest cutoffs")
            _table(pd.DataFrame(timing))
            st.caption("Cutoffs vary by prediction origin. Future outcomes become labels only after their full window has elapsed.")
    st.markdown("#### What the signals mean")
    st.markdown("- **Downloads:** distribution requests, affected by automation and caches; they are not unique users.\n"
                "- **Archived GitHub observations:** capture-limited saved counts, excluded from primary forecasting.\n"
                "- **Research:** candidate text matches; they require a relevance check before being treated as library citations.\n"
                "- **Dependencies:** current metadata cannot stand in for an earlier historical snapshot.")
    limits = _first(status, ["limitations", "limit_flags", "warnings"], [])
    if limits:
        st.markdown("#### Snapshot limitations")
        if isinstance(limits, list):
            for limit in limits:
                st.write(limit)
        elif isinstance(limits, dict):
            st.json(limits)
        else:
            st.write(limits)
    budget = _first(status, ["budget", "query_budget", "billing"])
    if budget is not None and not public_site():
        with st.expander("Published collection budget"):
            st.json(budget) if isinstance(budget, (dict, list)) else st.write(budget)
    if not public_site():
        with st.expander("Snapshot record"):
            st.caption("Read-only snapshot directory: " + str(root))
            st.json(status if status else {"status": "not_published_yet"})
            if errors:
                st.json({"read_errors": errors})
    if quality:
        with st.expander("Semantic source-quality checks"):
            st.json(quality)
    if status and not public_site():
        st.download_button("Download study status", json.dumps(status, indent=2, default=str).encode(),
                           "study_status.json", "application/json", key="status_json")


def _style():
    st.markdown("""<style>
      :root { --paper:#f5f3eb; --ink:#183438; --teal:#187c70; --rule:#d6dfd8; }
      .stApp { background:var(--paper); color:var(--ink); }
      [data-testid="stHeader"] { background:rgba(245,243,235,.94); }
      [data-testid="stMainBlockContainer"] { max-width:1280px; padding:1.65rem 2.6rem 3.5rem; }
      [data-testid="stSidebar"] { background:#17363a; border-right:1px solid #24484b; }
      [data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top:.5rem; }
      [data-testid="stSidebar"] * { color:#f2f0e6; }
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { line-height:1.5; }
      [data-testid="stSidebar"] [data-baseweb="select"] * { color:var(--ink); }
      [data-testid="stSidebar"] hr { border-color:#446064; margin:.7rem 0; }
      [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] { gap:.22rem; }
      [data-testid="stSidebar"] [data-testid="stRadio"] label { width:100%; padding:.45rem .6rem; border:1px solid transparent; border-radius:5px; transition:background .15s ease; }
      [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#22464a; }
      [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked),
      [data-testid="stSidebar"] [data-testid="stRadio"] label:has([aria-checked="true"]),
      [data-testid="stSidebar"] [data-testid="stRadio"] label[aria-checked="true"] { background:#2a5354; border-color:#426b66; box-shadow:inset 3px 0 #b6cfb9; }
      [data-testid="stSidebar"] [data-testid="stRadio"] label:focus-within { outline:2px solid #c0d7c5; outline-offset:2px; }
      [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color:#bed0c9; font-size:.75rem; }
      [data-testid="stSidebar"] pre,[data-testid="stSidebar"] pre *,
      [data-testid="stSidebar"] code,[data-testid="stSidebar"] code * { color:var(--ink); }
      [data-testid="stSidebar"] pre { border-radius:5px; font-size:.71rem; }
      [data-testid="stSidebar"] .stButton>button,[data-testid="stSidebar"] .stButton>button * { color:#155e56; }
      h1,h2,h3,h4 { color:var(--ink); font-family:Georgia,'Palatino Linotype',serif; letter-spacing:-.035em; }
      h1 { font-size:2.6rem !important; line-height:1.08 !important; font-weight:400 !important; max-width:850px; padding-bottom:.25rem !important; }
      h2 { font-size:1.8rem !important; font-weight:400 !important; }
      h3 { font-size:1.35rem !important; }
      p,div,label,button,input,select { font-family:Optima,Candara,'Segoe UI',sans-serif; }
      [data-testid="stMain"] [data-testid="stCaptionContainer"] p { color:#61746d; line-height:1.5; }
      [data-testid="stMetric"] { border:1px solid var(--rule); border-top:2px solid var(--teal); border-radius:5px; padding:.8rem 1rem .9rem; background:#faf9f4; }
      [data-testid="stMetricLabel"] { font-size:.73rem; text-transform:uppercase; letter-spacing:.065em; }
      [data-testid="stMetricValue"] { font-family:Georgia,serif; font-size:1.75rem; color:var(--ink); }
      [data-testid="stAlert"] { border-radius:5px; border:1px solid rgba(181,138,55,.18); border-left:3px solid #b58a37; padding:.75rem .95rem; }
      [data-testid="stAlert"] p { font-size:.91rem; line-height:1.5; }
      [data-testid="stPlotlyChart"] { margin:.2rem 0 .75rem; }
      .stButton>button,.stDownloadButton>button { min-height:2.55rem; border-radius:5px; border:1px solid var(--teal); color:#155e56; background:#faf9f4; font-weight:500; }
      .stButton>button:hover,.stDownloadButton>button:hover { border-color:#155e56; background:#e7eee5; color:#155e56; }
      button:focus-visible,input:focus-visible,[role="combobox"]:focus-visible { outline:2px solid var(--teal) !important; outline-offset:3px; }
      [data-testid="stDataFrame"] { border:1px solid var(--rule); border-radius:5px; overflow:hidden; }
      [data-testid="stExpander"] { border-color:var(--rule); border-radius:5px; }
      [data-testid="stTabs"] [role="tablist"] { gap:1.25rem; border-bottom:1px solid var(--rule); }
      [data-testid="stSelectbox"] input,[data-testid="stDateInput"] input,[data-testid="stMultiSelect"] input { font-size:.9rem; }
      .eyebrow { color:#586f65; font-size:.67rem; letter-spacing:.14em; text-transform:uppercase; margin-bottom:.4rem; }
      .hero-rule { border-top:1px solid #bac9bf; margin:.65rem 0 .8rem; }
      .brand { font-family:Georgia,serif; font-size:1.65rem; line-height:1.07; letter-spacing:-.04em; margin:.2rem 0 .55rem; }
      .brand-note { font-size:.62rem; text-transform:uppercase; letter-spacing:.13em; color:#bfd4c8 !important; }
      @media(max-width:800px) {
        [data-testid="stExpandSidebarButton"] { min-width:44px !important; min-height:44px !important; }
        [data-testid="stMainBlockContainer"] { padding:1.4rem 1rem 2.5rem; }
        h1 { font-size:2.05rem !important; }
        h2 { font-size:1.55rem !important; }
        h3 { font-size:1.2rem !important; }
        [data-testid="stMetric"] { padding:.7rem .75rem; }
        [data-testid="stMetricValue"] { font-size:1.5rem; }
        [data-testid="stAlert"] { padding:.65rem .75rem; }
        [data-testid="stTabs"] [role="tablist"] { gap:.8rem; }
      }
      @media(prefers-reduced-motion:reduce) { * { scroll-behavior:auto !important; transition:none !important; } }
    </style>""", unsafe_allow_html=True)
    if public_site():
        st.markdown('<style>#MainMenu{display:none !important}</style>', unsafe_allow_html=True)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--bundle-dir", default=os.environ.get("RADAR_BUNDLE_DIR", "~/6893/data/radar/latest"))
    parser.add_argument("--health-path", default=os.environ.get("RADAR_HEALTH_PATH", "~/6893/data/radar/health.json"))
    parser.add_argument("--research-dir", default=os.environ.get("RADAR_RESEARCH_DIR", "~/6893/data/research_lab/latest"))
    args, _ = parser.parse_known_args()
    st.set_page_config(page_title="AI Technology Radar", page_icon="◉", layout="wide",
                       initial_sidebar_state="auto" if public_site() else "expanded")
    _style()
    web_release = None
    web_notice = None
    demo_as_of = None
    web_root = os.environ.get("RADAR_WEB_ROOT") or (Path(PROJECT) / "demo/website" if OFFLINE_DEMO else None)
    if web_root:
        try:
            web_release, context, web_notice = load_web_dashboard(web_root,
                os.environ.get("RADAR_WEB_STATUS_PATH") or os.environ.get("RADAR_WEB_RECEIVE_STATUS"),
                st.session_state.get("last_good_web_release"))
            if OFFLINE_DEMO:
                demo_as_of = pd.to_datetime(web_release["exported_at"], utc=True)
                if not isinstance(demo_as_of, pd.Timestamp) or pd.isna(demo_as_of):
                    raise ValueError("Demo export time missing")
            st.session_state["last_good_web_release"] = str(web_release["root"])
        except (OSError, ValueError, TypeError, RuntimeError):
            st.error("Offline demo unavailable. Check the saved release in demo/website or RADAR_WEB_ROOT."
                     if OFFLINE_DEMO else "The website's saved results are unavailable. Please try again after the next update.")
            st.stop()
        bundle_dir, study_dir = web_release["bundle_dir"], web_release["study_dir"]
        args.research_dir, args.health_path = web_release["research_dir"], web_release["health_path"]
    else:
        bundle_dir = args.bundle_dir
        study_dir = args.data_dir or os.environ.get("RADAR_STUDY_DIR", "~/6893/data/study/latest")
    if web_release is None:
        context = load_dashboard(bundle_dir, study_dir, explicit_study=args.data_dir is not None)
    root, artifacts, errors = context["root"], context["artifacts"], context["errors"]
    features = features_frame(artifacts.get("weekly_features.parquet", pd.DataFrame()))
    predictions = predictions_frame(artifacts.get("predictions.parquet", pd.DataFrame()))
    forecasts = forecast_rows(artifacts, predictions)
    metrics, status = artifacts.get("metrics.json", {}), artifacts.get("study_status.json", {})
    quality = artifacts.get("data_quality.json", {})
    integrated = context["mode"] == "integrated"
    bundle_status = context["bundle"].get("status", {}) if integrated else {}
    ready = (bundle_status.get("model_available") is True and bundle_status.get("model_verified") is True) if integrated else primary_ready(status, metrics, quality)
    if not ready:
        # Preserve the immutable old snapshot, but do not present suspect models
        # as the current validated study while its correction is being built.
        predictions, forecasts, metrics = pd.DataFrame(), pd.DataFrame(), {}
    else:
        allowed = set(PRIMARY_MODELS)
        if integrated:
            allowed.update(INTEGRATED_MODELS.intersection(bundle_status.get("available_models", [])))
        if "model" in predictions:
            predictions = predictions.loc[predictions.model.isin(allowed)].copy()
        if "model" in forecasts:
            forecasts = forecasts.loc[forecasts.model.isin(allowed)].copy()
        if integrated and isinstance(metrics.get("results"), list):
            metrics = {**metrics, "results": [row for row in metrics["results"] if row.get("model") in allowed]}
    with st.sidebar:
        st.markdown('<p class="brand-note">Research · development · uptake</p><div class="brand">AI Technology<br>Radar</div>', unsafe_allow_html=True)
        st.markdown("A study of sustained package downloads.")
        st.divider()
        pages = ["Radar", "Tool explorer", "Research evidence", "Methods lab", "Evaluation", "Data spine", "Monitoring"] if integrated else ["Radar", "Tool details", "Research evidence", "Methods lab", "Evaluation", "Data evidence", "Monitoring"]
        page = st.radio("Explore", pages, label_visibility="collapsed", key="navigation")
        st.divider()
        summary_rows = forecasts
        selected_model = _published_best(metrics)
        if _usable(summary_rows, ["model"]) and selected_model in set(summary_rows.model):
            summary_rows = summary_rows.loc[summary_rows.model.eq(selected_model)]
        if _usable(summary_rows, ["week_start"]):
            summary_rows = summary_rows.loc[summary_rows.week_start.eq(summary_rows.week_start.max())]
        freshness = forecast_summary(summary_rows, status, now=demo_as_of,
            daily_data_through=(web_release or {}).get("daily_available_through"))
        st.caption("Daily source data available through")
        st.markdown("**" + date_label(freshness["daily_data_through"]) + " UTC**")
        if freshness["forecast_issued_at"]:
            issued = pd.Timestamp(freshness["forecast_issued_at"])
            st.caption("Forecast issued " + issued.strftime("%b %d, %Y %H:%M UTC"))
        if freshness["weekly_inputs_from"] and freshness["weekly_inputs_through"]:
            st.caption("Weekly inputs " + date_label(freshness["weekly_inputs_from"]) + " – " + date_label(freshness["weekly_inputs_through"]))
        published = _first(status, ["published_at", "generated_at", "created_at"])
        if published:
            st.caption("Results updated " + date_label(published))
        st.caption("Sources arrive in batches. Weekly forecasts use complete input weeks, not partial same-day totals.")
        if not public_site():
            with st.expander("Publication details"):
                snapshot = context["bundle"].get("run_id", root.name) if integrated else _first(status, ["snapshot_id", "run_id", "study_id"], root.name)
                st.code(str(snapshot), language=None)
        if web_release is not None and not OFFLINE_DEMO:
            website_sync_notice(web_release)
        if not OFFLINE_DEMO and st.button("Check for updates", width="stretch"):
            st.rerun()
    st.markdown('<div class="eyebrow">EECS 6893 · Multi-source adoption study</div>', unsafe_allow_html=True)
    st.title("AI Technology Radar")
    if demo_as_of is not None:
        st.caption("Offline demo · Saved " + demo_as_of.strftime("%b %d, %Y %H:%M UTC")
                   + " · Forecast timing and monitoring reflect that date. Live updates are off.")
    if web_notice:
        st.warning(web_notice)
    if context["bundle_error"]:
        st.warning("The integrated snapshot could not be verified. Displaying the frozen primary study when available.")
        if not public_site():
            with st.expander("Integrated snapshot read status"):
                st.write(context["bundle_error"])
    if not ready:
        st.warning("Verified model results are unavailable. You can still inspect source coverage and monitoring.")
    elif integrated:
        if bundle_status.get("model_status") == "candidate_ready":
            st.caption("Exploratory composition model · request patterns and version information may have been revised after the forecast date.")
        elif bundle_status.get("model_status") == "baseline_fallback":
            st.warning("Primary baseline fallback · the composition candidate is unavailable for this publication. The verified baseline remains available.")
        st.caption("Forecasts show their actual generation date. The 2026 results are exploratory because the team previously examined those outcomes.")
    else:
        st.caption("Primary models use download history, release events and an age control. GitHub archive counts and unreviewed research candidates are excluded.")
        st.warning("Post-audit corrective sensitivity study: the 2026 outcomes had already been examined before this correction. These results are not an untouched confirmatory test.")
    st.markdown('<div class="hero-rule"></div>', unsafe_allow_html=True)
    if not artifacts:
        st.info("The study snapshot has not been published yet. This dashboard will show the saved results when publication completes.")
        if not public_site():
            with st.expander("Expected publication location"):
                st.code(str(root), language=None)
                st.write("Expected files: weekly_features.parquet, predictions.parquet, metrics.json, study_status.json. Future forecasts are optional.")
    if errors:
        detail = "Available verified results remain visible."
        if not public_site():
            detail += " Check Data spine for read errors." if integrated else " Check Data evidence for read errors."
        st.warning("Some published files could not be read. " + detail)
    if page == "Radar":
        radar_page(features, predictions, forecasts, metrics, status, as_of=demo_as_of)
        daily_activity_panel(web_release)
    elif page in {"Tool details", "Tool explorer"}:
        tool_page(features, predictions, metrics)
        daily_activity_panel(web_release, st.session_state.get("detail_tool"))
        if integrated:
            integrated_tool_sections(context)
    elif page == "Evaluation":
        evaluation_page(predictions, metrics, artifacts.get("source_ablation_metrics.json", {}) if ready else {})
    elif page in {"Research evidence", "Methods lab"}:
        from dashboard.research_views import evidence_page as research_evidence_page, methods_page
        cohort = sorted(features.tool_id.dropna().astype(str).unique()) if "tool_id" in features and len(features) else None
        if page == "Research evidence":
            research_evidence_page(args.research_dir, cohort)
        else:
            methods_page(args.research_dir, cohort)
    elif page == "Data spine":
        data_spine_page(context, features, predictions, metrics, status, quality, root, errors)
    elif page == "Monitoring":
        monitoring_page(args.health_path,
            web_root=web_release["root" if OFFLINE_DEMO else "pointer"] if web_release is not None else None,
            recorded_at=demo_as_of)
        if web_release is None:
            from dashboard.research_views import research_monitoring
            research_monitoring(args.research_dir)
    else:
        evidence_page(features, predictions, metrics, status, quality, root, errors,
            supplementary_base=web_release["supplementary_dir"] if web_release is not None else None)


if __name__ == "__main__":
    main()
