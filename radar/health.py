"""Cheap operational observations. No provider calls or database writer connection."""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shutil

UTC = timezone.utc
MAX_JSON_BYTES = 16 * 1024**2


def stamp(value):
    value = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def read_json(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > MAX_JSON_BYTES:
        return {}
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def safe_error(value):
    text = str(value)
    text = re.sub(r"(?i)(bearer\s+)[^\s]+", r"\1[redacted]", text)
    text = re.sub(r"(?i)((?:access_token|refresh_token|private_key|client_secret|authorization)[\s\"':=]+)[^\s,}\"]+", r"\1[redacted]", text)
    return text[:1500]


def age_hours(value, now):
    try:
        age = (now - stamp(value)).total_seconds() / 3600
        return round(age, 3) if age >= 0 else None
    except (ValueError, TypeError, OverflowError):
        return None


def source_observations(project, source_catalog, now):
    result = []
    for name, item in sorted(source_catalog.items()):
        observed = item.get("observed_at")
        age = age_hours(observed, now)
        history = item.get("history_end_exclusive")
        history_age = age_hours(history, now)
        required = name in {"primary", "downloads"}
        # Weekly materialization has its own clock. A collector heartbeat is not
        # proof that new event dates have been materialized into this snapshot.
        threshold = 9 * 24 if required else 15 * 24
        state = "unknown" if age is None and history_age is None else "current"
        if (age is not None and age > threshold) or (history_age is not None and history_age > threshold):
            state = "stale"
        if not item.get("collection_complete", False):
            state = "partial" if state != "stale" else "stale_partial"
        quality_state = item.get("quality_status", "unknown")
        if quality_state in {"needs_review", "failed", "invalid"} and state == "current":
            state = "needs_review"
        result.append({"source": name, "observed_at": observed,
            "history_end_exclusive": history, "age_hours": age,
            "history_age_hours": history_age, "status": state,
            "required_for_forecast": required,
            "retrieval_status": item.get("retrieval_status", "unknown"),
            "quality_status": quality_state,
            "historical_primary_eligible": item.get("historical_primary_eligible", False),
            "limits": item.get("limits", [])})
    return result


def worker_observations(project, now):
    project = Path(project)
    data = project / "data"
    specs = [
        ("Core collection", data / "backfill-status.json", 1),
        ("Rich downloads", data / "full_scope_download_status.json", 1),
        ("Metadata declarations", data / "full_scope_metadata_status.json", 1),
        ("Spine materializer", data / "full_scope/materialize_state.json", 3),
        ("Public-source refresh", data / "full_scope/refresh_state.json", 2),
        ("GitHub issues and details", data / "raw/github_direct_incremental/activity_update_state.json", 2),
        ("GitHub native pull requests", data / "raw/github_direct_incremental/native_pr_update_state.json", 2),
        ("GitHub shared request dispatcher", data / "raw/github_direct_incremental/activity_dispatch_state.json", 2),
        ("GitHub releases", data / "raw/github_releases/refresh_state.json", 26),
    ]
    result = []
    for name, path, max_age in specs:
        body = read_json(path)
        seen = next((body.get(k) for k in ["updated_at", "last_checked_at", "last_refresh", "window_start"] if body.get(k)), None)
        age = age_hours(seen, now)
        states = body.get("states", [])
        errors = [dict(source=r.get("source"), state=r.get("state"), jobs=r.get("jobs"))
                  for r in states if r.get("state") in {"blocked", "retry", "failed"}]
        errors += [dict(key=r.get("key"), status=r.get("status"), exit_code=r.get("exit_code"))
                   for r in body.get("dispatch_results", [])
                   if r.get("exit_code", 0) or r.get("status") in {"failed", "blocked", "error"}]
        exit_code = body.get("exit_code")
        exit_failure = False
        if exit_code is not None:
            valid_exit = type(exit_code) is int or (type(exit_code) is float and math.isfinite(exit_code))
            if not valid_exit:
                errors.append({"state": "invalid", "reason": "invalid_worker_exit_code"})
                exit_failure = True
            elif exit_code != 0:
                errors.append({"state": "failed", "reason": "worker_exit_nonzero", "exit_code": exit_code})
                exit_failure = True
        source_limits = body.get("source_limits", {})
        permanent_limit = False
        if isinstance(source_limits, dict):
            for tool_id, item in list(source_limits.items())[:30]:
                if isinstance(item, dict) and item.get("reason") == "provider_release_pagination_limit":
                    page = item.get("page")
                    errors.append({"state": "partial", "reason": "provider_release_pagination_limit",
                        "tool_id": str(tool_id)[:100], "http_status": 422,
                        "page": page if type(page) is int and page > 0 else None,
                        "retrieval_complete": False})
                    permanent_limit = True
        raw_status = body.get("status", "observed" if seen else "unknown")
        state = "unknown" if age is None else "stale" if age > max_age else "observed"
        retry_after = body.get("not_before")
        try:
            if retry_after and stamp(retry_after) > now and state == "observed":
                state = "cooldown"
        except (ValueError, TypeError):
            state = "unknown"
        if state in {"observed", "cooldown"} and (exit_failure or permanent_limit):
            state = "needs_attention"
        elif state == "observed" and (errors or raw_status in {"partial", "failed", "blocked"}):
            state = "needs_attention"
        streams = body.get("streams", {})
        streams = list(streams.values()) if isinstance(streams, dict) else []
        result.append({"name": name, "last_seen_at": seen, "age_hours": age,
            "status": state, "reported_status": raw_status, "errors": errors,
            "retry_after": retry_after, "completed_cycles": len(body.get("completed_cycles", [])),
            "historical_failed_cycles": len(body.get("failed_cycles", [])),
            "active_stream_cycles": sum(bool(row.get("cycle")) for row in streams if isinstance(row, dict)),
            "history_end_exclusive": body.get("history_end_exclusive") or body.get("end_exclusive"),
            "state_counts": states,
            "note": "Saved checkpoint observation; freshness alone does not prove successful fetching."})
    return result


def budget_observation(project, config, backfill, now):
    """Display only a fresh, config-bound retained audit as a paid estimate."""
    project = Path(project)
    raw = backfill.get("reserved_query_bytes")
    result = {"limit_usd": config.get("query_budget_usd"),
        "conservative_known_reserved_usd": None, "reserved_query_bytes": raw,
        "paid_or_unknown_reserved_bytes": None, "provider_verified_free_reserved_bytes": None,
        "is_invoice": False, "observed_at": backfill.get("updated_at"),
        "accounting_status": "raw_total_only",
        "meaning": "Raw saved ledger bytes include free sandbox rows. A paid estimate requires a fresh retained audit."}
    audit_path = project / "data/collection_audit.json"
    audit = read_json(audit_path)
    budget = audit.get("budget") if isinstance(audit.get("budget"), dict) else {}
    classification = budget.get("free_classification") if isinstance(budget.get("free_classification"), dict) else {}
    try:
        age = age_hours(audit.get("finished_at"), now)
        paid, free = budget["paid_or_unknown_reserved_bytes"], budget["provider_verified_free_reserved_bytes"]
        cap, dollars = config["max_total_query_bytes"], config["query_budget_usd"]
        price = config.get("query_price_usd_per_TiB", 6.25)
        if (audit.get("ok") is not True or audit.get("status") != "passed" or age is None or age > 1
                or any(type(n) is not int or n < 0 for n in (raw, paid, free, cap))
                or type(price) not in (int, float) or not math.isfinite(price) or price <= 0
                or type(dollars) not in (int, float) or not math.isfinite(dollars) or dollars <= 0
                or paid + free != raw or budget.get("reserved_and_known_billed_bytes") != raw
                or budget.get("configured_scan_byte_cap") != cap or budget.get("limit_usd") != dollars
                or paid > cap or paid / 1024**4 * price > dollars
                or audit.get("config_sha256") != hashlib.sha256((project / "config/backfill.json").read_bytes()).hexdigest()
                or classification.get("total_reserved_bytes_all_rows") != raw
                or classification.get("paid_or_unknown_reserved_bytes") != paid
                or classification.get("verified_free_reserved_bytes") != free):
            return result
        verified = classification.get("verified_free_by_job", {})
        if (not isinstance(verified, dict) or any(type(n) is not int or n < 0 for n in verified.values())
                or sum(verified.values()) != free):
            return result
        if free and classification.get("route_registry_sha256") != hashlib.sha256((project / "data/full_scope_query_routes.json").read_bytes()).hexdigest():
            return result
        result.update(conservative_known_reserved_usd=round(paid / 1024**4 * price, 4),
            paid_or_unknown_reserved_bytes=paid, provider_verified_free_reserved_bytes=free,
            accounting_status="fresh_retained_audit", audit_observed_at=audit["finished_at"],
            audit_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest(),
            meaning="Fresh retained audit of paid or unclassified reservations only. Raw total also includes provider-verified free rows. Not an invoice.")
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        pass
    return result


def build_health(project, runtime, state=None, now=None):
    project, runtime = Path(project), Path(runtime)
    now = now or datetime.now(UTC)
    state = state or read_json(runtime / "state.json")
    config = read_json(project / "config/backfill.json")
    current = runtime / "latest"
    manifest = read_json(current / "bundle_manifest.json")
    status = read_json(current / "study_status.json")
    coverage = read_json(current / "source_coverage.json")
    sources = source_observations(project, coverage.get("source_catalog", {}), now)
    workers = worker_observations(project, now)
    backfill = read_json(project / "data/backfill-status.json")
    free = shutil.disk_usage(project).free / 1024**3
    minimum = max(15, config.get("minimum_free_GiB", 15))
    attempt = state.get("last_attempt", {})
    outcome = attempt.get("status", "unknown")
    overall = "unknown" if not manifest else "healthy"
    if outcome in {"running", "recovering"}:
        overall = "running"
    elif outcome in {"failed", "interrupted"}:
        overall = "degraded" if manifest else "failed"
    if manifest and (status.get("model_status") != "candidate_ready" or
        any(row["status"] not in {"current"} for row in sources) or
        any(row["status"] in {"stale", "unknown", "needs_attention"} for row in workers)):
        if overall != "running":
            overall = "degraded"
    if free < minimum:
        overall = "degraded" if manifest else "failed"
    if state.get("recovery_error"):
        overall = "degraded" if manifest else "failed"
    publication = {"run_id": manifest.get("run_id"), "created_at": manifest.get("created_at"),
        "profile": manifest.get("profile"), "model": status.get("selected_model"),
        "model_status": status.get("model_status"), "feature_week": status.get("latest_feature_week"),
        "snapshot_validated_at": state.get("last_success", {}).get("validated_at")}
    return {"schema_version": 1, "generated_at": now.isoformat(), "updated_at": now.isoformat(),
        "stale_after_seconds": 1800, "overall_status": overall,
        "last_attempt": attempt, "last_success": state.get("last_success", {}),
        "steps": state.get("steps", []), "sources": sources, "workers": workers,
        "disk": {"free_gib": round(free, 2), "minimum_free_gib": minimum},
        "budget": budget_observation(project, config, backfill, now),
        "recovery": {"consecutive_failures": state.get("consecutive_failures", 0),
            "next_retry_at": state.get("next_retry_at"), "preserved_snapshot": manifest.get("run_id"),
            "interrupted_run": state.get("interrupted_run"), "last_recovered_at": state.get("last_recovered_at")},
        "fallback": status.get("model_status") == "baseline_fallback",
        "published_snapshot": publication,
        "errors": ([safe_error(attempt["error"])] if attempt.get("error") else []) +
                  ([safe_error(state["recovery_error"])] if state.get("recovery_error") else []),
        "provider_requests": 0}
