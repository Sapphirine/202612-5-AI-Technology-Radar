"""Build and atomically publish a bounded local Radar serving bundle.

Collection remains in its existing resumable workers. This coordinator never
submits cloud queries. Failed or interrupted builds leave latest unchanged.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid

from radar.health import build_health, read_json, safe_error, stamp

UTC = timezone.utc
PROFILE = "exploratory_composition_v1"
INPUT_NAMES = {"spine": "manifest.json", "primary": "study_manifest.json", "downloads": "manifest.json"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, default=str, allow_nan=False, separators=(",", ":"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temp.open("w") as stream:
            os.chmod(temp, 0o600)
            stream.write(canonical(value) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_link(path, target):
    path, target = Path(path), Path(target).resolve(strict=True)
    if path.exists() and not path.is_symlink():
        raise ValueError("Publication pointer must be a symlink: " + str(path))
    temp = path.with_name("." + path.name + "." + uuid.uuid4().hex)
    try:
        temp.symlink_to(target, target_is_directory=True)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def local_path(project, path):
    path = Path(path).resolve(strict=True)
    if not path.is_relative_to((Path(project) / "data").resolve()):
        raise ValueError("Source leaves project data directory")
    return path


def verify_selected(root, manifest, names):
    root = Path(root).resolve()
    if not isinstance(manifest.get("files"), dict):
        raise ValueError("Source lacks a file hash manifest")
    for name in names:
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root) or path.stat().st_size > 256 * 1024**2:
            raise ValueError("Source path/size differs: " + name)
        expected = manifest["files"].get(name)
        expected = expected.get("sha256") if isinstance(expected, dict) else expected
        if not expected or sha(path) != expected:
            raise ValueError("Source file hash differs: " + name)


def pin_inputs(project):
    project = Path(project).resolve()
    spine = local_path(project, project / "data/full_scope/latest")
    manifest = read_json(spine / "manifest.json")
    names = ["full_scope_weekly.parquet", "source_coverage.json", "tools.study.json", "data_dictionary.json"]
    verify_selected(spine, manifest, names)
    coverage = read_json(spine / "source_coverage.json")
    catalog = coverage.get("source_catalog", {})
    primary_info = catalog.get("primary", {})
    primary = local_path(project, primary_info.get("path", project / "data/study/latest"))
    primary_manifest = read_json(primary / "study_manifest.json")
    primary_hash = sha(primary / "study_manifest.json")
    if (primary_manifest.get("profile") != "validated_primary" or
        primary_manifest.get("status") != "validated_primary" or
        manifest.get("primary_manifest_sha256") != primary_hash or
        primary_info.get("manifest_sha256") != primary_hash):
        raise ValueError("Spine does not bind the validated primary snapshot")
    verify_selected(primary, primary_manifest, ["weekly_features.parquet", "model_config.json", "data_quality.json", "study_status.json", "tools.study.json"])
    registry_hash = sha(project / "config/tools.study.json")
    if manifest.get("registry_sha256") != registry_hash or sha(spine / "tools.study.json") != registry_hash:
        raise ValueError("Serving cohort differs from the project registry")
    quality = read_json(primary / "data_quality.json")
    if (quality.get("validation_status") != "passed" or
        quality.get("input_hashes", {}).get("weekly_features.parquet") != sha(primary / "weekly_features.parquet")):
        raise ValueError("Primary weekly features lack passing bound source checks")
    rich = None
    rich_error = None
    rich_info = catalog.get("downloads", {})
    rich_hash = None
    try:
        rich_manifest_path = rich_info.get("manifest_file")
        candidate = local_path(project, Path(rich_manifest_path).parent if rich_manifest_path else rich_info["path"])
        rich_hash = sha(candidate / "manifest.json")
        if rich_hash != rich_info.get("manifest_sha256"):
            raise ValueError("Rich source checkpoint differs from the pinned spine")
        rich_manifest = read_json(candidate / "manifest.json")
        verify_selected(candidate, rich_manifest, ["weekly_download_dimension_features.parquet", "weekly_dimension_composition.parquet", "download_dimension_quality.json"])
        rich_quality = read_json(candidate / "download_dimension_quality.json")
        if rich_quality.get("frozen_primary_manifest_sha256") != primary_hash:
            raise ValueError("Rich source was not checked against the same frozen primary")
        rich = candidate
    except (OSError, ValueError, KeyError, TypeError) as error:
        rich_error = safe_error(error)
    return {"spine": spine, "primary": primary, "downloads": rich,
        "rich_error": rich_error, "coverage": coverage,
        "bindings": {"spine": {"path": str(spine), "manifest_sha256": sha(spine / "manifest.json")},
                     "primary": {"path": str(primary), "manifest_sha256": primary_hash},
                     "downloads": {"path": str(rich) if rich else None, "manifest_sha256": rich_hash, "error": rich_error}}}


def score_week(now):
    day = (now - timedelta(days=9)).replace(hour=0, minute=0, second=0, microsecond=0)
    return (day - timedelta(days=day.weekday())).date().isoformat()


def fingerprint(project, inputs, now):
    code = {}
    for path in sorted((project / "radar").glob("*.py")):
        if not path.name.startswith("tests_"):
            code[str(path.relative_to(project))] = sha(path)
    for name in ["study/model_study.py", "study/protocol_frozen.json"]:
        code[name] = sha(project / name)
    binding = {"sources": inputs["bindings"], "profile": PROFILE,
               "eligible_feature_week": score_week(now), "code": code}
    return hashlib.sha256(canonical(binding).encode()).hexdigest(), code


class Coordinator:
    def __init__(self, project, runtime):
        self.project, self.runtime = Path(project).resolve(), Path(runtime).resolve()
        self.runtime.mkdir(parents=True, exist_ok=True)
        self.state_path = self.runtime / "state.json"
        self.state = read_json(self.state_path)

    def save(self):
        write_json(self.state_path, self.state)
        write_json(self.runtime / "health.json", build_health(self.project, self.runtime, self.state))

    @contextmanager
    def step(self, name):
        record = {"name": name, "status": "running", "started_at": datetime.now(UTC).isoformat()}
        self.state.setdefault("steps", []).append(record)
        self.save()
        try:
            yield record
        except BaseException as error:
            record.update(status="failed", error=safe_error(error))
            raise
        else:
            record["status"] = "passed"
        finally:
            record["finished_at"] = datetime.now(UTC).isoformat()
            self.save()

    def command(self, command, name, timeout):
        log = self.runtime / "logs" / (self.state["last_attempt"]["run_id"] + "-" + name + ".log")
        log.parent.mkdir(exist_ok=True)
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "PYTHONPATH": str(self.project) + os.pathsep + str(self.project / "pipeline") + os.pathsep + str(self.project / "pipeline/full_scope")}
        with log.open("w") as stream:
            process = subprocess.Popen(command, cwd=self.project, stdout=stream, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            try:
                code = process.wait(timeout=timeout)
            except BaseException:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                raise
        if code:
            raise RuntimeError(f"{name} exited {code}; see {log.name}")

    def refresh_inputs(self, now):
        import pandas as pd
        import pyarrow.parquet as pq
        from radar.primary_freshness import retained_primary_signature
        evidence=retained_primary_signature(self.project)
        previous=self.state.get('last_primary_source_signature',{})
        current_primary_hash=sha(self.project/'data/study/latest/study_manifest.json')
        path = self.project / "data/study/latest/weekly_features.parquet"
        latest = pd.to_datetime(pq.read_table(path, columns=["week_start"]).column(0).to_pandas(), utc=True, errors="raise").max()
        if (str(latest.date()) < score_week(now)
                or evidence['sha256'] != previous.get('sha256')
                or score_week(now) != previous.get('eligible_feature_week')
                or current_primary_hash != previous.get('primary_manifest_sha256')):
            with self.step("Refresh primary weekly inputs"):
                # Exclude a simultaneous rich build while the primary pointer
                # advances. Release this lock before launching the materializer.
                with locked(self.project/'data/.full-scope-materialize.lock') as acquired:
                    if not acquired:
                        raise RuntimeError('Source materializer busy, keeping the prior verified publication')
                    self.command([sys.executable, str(self.project / "study/publish_study.py"), "--as-of", now.isoformat(),
                        "--completed-primary-only"], "primary", 3600)
                    primary=self.project/'data/study/latest'
                    manifest=read_json(primary/'study_manifest.json')
                    if manifest.get('status')!='validated_primary' or manifest.get('profile')!='validated_primary':
                        raise ValueError('Refreshed primary publication did not pass validation')
                    verify_selected(primary,manifest,['daily_normalized.parquet','weekly_features.parquet',
                        'data_quality.json','study_status.json','tools.study.json'])
                    # Save the evidence read before publication. If collection
                    # advances during the build, the next dispatch detects it.
                    self.state['last_primary_source_signature']={**evidence,
                        'eligible_feature_week':score_week(now),
                        'primary_manifest_sha256':sha(primary/'study_manifest.json')}
        primary_hash = sha(self.project / "data/study/latest/study_manifest.json")
        if read_json(self.project / "data/full_scope/latest/manifest.json").get("primary_manifest_sha256") == primary_hash:
            return
        # A previous attempt may have finished primary publication and stopped
        # before rich/spine materialization. Resume this handoff even when the
        # primary's week is already current; never report stale inputs unchanged.
        with self.step("Refresh rich features and spine"):
            self.command([sys.executable, str(self.project / "pipeline/full_scope/materialize_full_scope.py"), "--project", str(self.project), "--execute"], "materialize", 8400)
        # A just-published rich source must not wait for the hourly assembly gate.
        if read_json(self.project / "data/full_scope/latest/manifest.json").get("primary_manifest_sha256") != primary_hash:
            with self.step("Assemble refreshed source grid"):
                sys.path.insert(0, str(self.project / "pipeline/full_scope"))
                from assemble_full_scope import assemble
                from materialize_full_scope import sources
                target = self.project / "data/full_scope/runs" / (datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-radar-" + uuid.uuid4().hex[:6])
                with locked(self.project / "data/.full-scope-materialize.lock") as acquired:
                    if not acquired:
                        raise RuntimeError("Source materializer busy; retry keeps previous serving snapshot")
                    assemble(self.project / "data/study/latest", target, sources(self.project))
                    atomic_link(self.project / "data/full_scope/latest", target)

    def restore_previous_if_needed(self):
        from radar.data_access import validate_snapshot
        latest = self.runtime / "latest"
        if not latest.exists() and not latest.is_symlink():
            return True
        try:
            validate_snapshot(latest)
            return True
        except Exception as error:
            previous = self.runtime / "previous"
            try:
                validate_snapshot(previous)
            except Exception:
                # Preserve the bad run for diagnosis. Readers fail closed to
                # the frozen primary UI until a new bundle is fully validated.
                self.state["invalid_published_snapshot"] = {"path": str(latest.resolve()),
                    "at": datetime.now(UTC).isoformat(), "reason": safe_error(error)}
                self.state["recovery_error"] = "No valid previous bundle; rebuilding from validated sources"
                self.state.pop("last_input_fingerprint", None)
                return False
            atomic_link(latest, previous.resolve())
            restored = read_json(previous / "bundle_manifest.json")
            self.state["last_input_fingerprint"] = restored.get("input_fingerprint")
            self.state["last_success"] = {"run_id": restored.get("run_id"), "path": str(previous.resolve()),
                "published_at": restored.get("created_at"), "validated_at": datetime.now(UTC).isoformat()}
            self.state["restored_snapshot"] = {"at": datetime.now(UTC).isoformat(), "reason": safe_error(error), "path": str(previous.resolve())}
            self.state.pop("recovery_error", None)
            return True

    def run(self, force=False, refresh=False, failpoint=None):
        from radar.data_access import validate_snapshot
        from radar.modeling import build_artifacts
        with locked(self.runtime / ".pipeline.lock") as acquired:
            if not acquired:
                return {"status": "skipped_busy"}
            # Reload under the lock in case a monitor tick restored the prior release.
            self.state = read_json(self.state_path)
            now = datetime.now(UTC)
            if self.state.get("last_attempt", {}).get("status") == "running":
                self.state["interrupted_run"] = self.state["last_attempt"]
                self.state["last_recovered_at"] = now.isoformat()
            retry = self.state.get("next_retry_at")
            if retry and stamp(retry) > now and not force:
                # Recovery of a corrupt current pointer is cheap and must not
                # wait for the backoff on expensive feature/model rebuilding.
                if self.restore_previous_if_needed():
                    self.save()
                    return {"status": "backoff", "next_retry_at": retry}
            self.state.update(last_attempt={"run_id": now.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6],
                "started_at": now.isoformat(), "status": "running"}, steps=[])
            self.save()
            run = None
            try:
                with self.step("Validate last published snapshot"):
                    published_valid = self.restore_previous_if_needed()
                with self.step("Check disk guard"):
                    minimum = max(15, read_json(self.project / "config/backfill.json").get("minimum_free_GiB", 15))
                    if shutil.disk_usage(self.project).free < minimum * 1024**3:
                        raise RuntimeError("Free space is below the configured serving/publication guard")
                if refresh:
                    self.refresh_inputs(now)
                with self.step("Pin and validate completed source snapshots"):
                    inputs = pin_inputs(self.project)
                    signature, code = fingerprint(self.project, inputs, now)
                latest_manifest = read_json(self.runtime / "latest/bundle_manifest.json") if published_valid else {}
                pending = self.state.get("pending", {})
                if (latest_manifest.get("input_fingerprint") == signature and pending.get("run_id") == latest_manifest.get("run_id")):
                    # A prior process committed the atomic pointer and stopped
                    # before recording success. Adopt it without mutating it.
                    current = (self.runtime / "latest").resolve()
                    self.state.update(last_input_fingerprint=signature, consecutive_failures=0,
                        last_success={"run_id": current.name, "path": str(current),
                            "published_at": latest_manifest.get("created_at"), "validated_at": datetime.now(UTC).isoformat()})
                    self.state["last_attempt"].update(status="recovered_publication", finished_at=datetime.now(UTC).isoformat())
                    self.state.pop("pending", None)
                    self.state.pop("next_retry_at", None)
                    self.save()
                    return {"status": "recovered_publication", "run_id": current.name}
                if (not force and signature == self.state.get("last_input_fingerprint")
                    and latest_manifest.get("input_fingerprint") == signature and (self.runtime / "latest").exists()):
                    self.state["last_attempt"].update(status="unchanged", finished_at=datetime.now(UTC).isoformat())
                    self.state["consecutive_failures"] = 0
                    self.state.pop("next_retry_at", None)
                    self.save()
                    return {"status": "unchanged", "run_id": self.state.get("last_success", {}).get("run_id")}
                protected = {p.resolve() for p in [self.runtime / "latest", self.runtime / "previous"] if p.exists()}
                if (pending.get("input_fingerprint") == signature and (self.runtime / "runs" / pending["run_id"]).is_dir()
                    and (self.runtime / "runs" / pending["run_id"]).resolve() not in protected):
                    run = self.runtime / "runs" / pending["run_id"]
                else:
                    run = self.runtime / "runs" / self.state["last_attempt"]["run_id"]
                    run.mkdir(parents=True, exist_ok=False)
                self.state["pending"] = {"input_fingerprint": signature, "run_id": run.name}
                self.save()
                with self.step("Freeze compact serving inputs"):
                    freeze_bundle_inputs(run, inputs)
                if failpoint == "after_inputs":
                    raise RuntimeError("Recovery drill: interruption after input freeze")
                with self.step("Build or reuse model versions and score forecasts"):
                    output = run / "model_attempts" / self.state["last_attempt"]["run_id"]
                    result = build_artifacts(inputs["primary"], inputs["downloads"], output, now.isoformat(),
                        model_cache_dir=self.runtime / "model_cache")
                    freeze_model_outputs(run, output)
                if failpoint == "after_model":
                    raise RuntimeError("Recovery drill: interruption before publication")
                with self.step("Bind quality, provenance and serving schema"):
                    complete_bundle(run, inputs, result, signature, code, now)
                    validate_snapshot(run)
                if failpoint == "before_publish":
                    raise RuntimeError("Recovery drill: invalid publication was withheld")
                with self.step("Atomically publish validated bundle"):
                    latest = self.runtime / "latest"
                    if latest.exists():
                        try:
                            validate_snapshot(latest)
                        except Exception as error:
                            self.state["quarantined_snapshot"] = {"path": str(latest.resolve()),
                                "at": datetime.now(UTC).isoformat(), "reason": safe_error(error),
                                "files_preserved": True}
                        else:
                            atomic_link(self.runtime / "previous", latest.resolve())
                    atomic_link(latest, run)
                self.state.update(last_input_fingerprint=signature, consecutive_failures=0,
                    last_success={"run_id": run.name, "published_at": datetime.now(UTC).isoformat(),
                        "validated_at": datetime.now(UTC).isoformat(), "path": str(run)})
                self.state["last_attempt"].update(status="published", finished_at=datetime.now(UTC).isoformat())
                self.state.pop("next_retry_at", None)
                self.state.pop("pending", None)
                self.state.pop("recovery_error", None)
                self.state.pop("invalid_published_snapshot", None)
                self.save()
                prune_runs(self.runtime)
                return {"status": "published", "run_id": run.name, "model_status": result.get("status")}
            except BaseException as error:
                failures = self.state.get("consecutive_failures", 0) + 1
                self.state.update(consecutive_failures=failures,
                    next_retry_at=(datetime.now(UTC) + timedelta(minutes=min(360, 15 * 2**min(failures-1, 5)))).isoformat())
                self.state["last_attempt"].update(status="interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed",
                    finished_at=datetime.now(UTC).isoformat(), error=safe_error(error))
                if run and (self.runtime / "latest").resolve() != run.resolve():
                    write_json(run / "failure.json", self.state["last_attempt"])
                self.save()
                raise


def freeze_bundle_inputs(run, inputs):
    names = {"spine": ["full_scope_weekly.parquet", "source_coverage.json", "data_dictionary.json", "tools.study.json", "supplementary_star_api_calendar.csv", "supplementary_depsdev_current.csv"],
             "primary": ["weekly_features.parquet", "data_quality.json", "source_quality.json"],
             "downloads": ["weekly_dimension_composition.parquet", "download_dimension_quality.json"]}
    for kind, files in names.items():
        root = inputs.get(kind)
        if root is None:
            continue
        checkpoint = root / INPUT_NAMES[kind]
        if sha(checkpoint) != inputs["bindings"][kind]["manifest_sha256"]:
            raise ValueError("Pinned source changed while copying: " + kind)
        manifest = read_json(checkpoint)
        for name in files:
            if not (root / name).is_file():
                continue
            verify_selected(root, manifest, [name])
            shutil.copyfile(root / name, run / name)
        if sha(checkpoint) != inputs["bindings"][kind]["manifest_sha256"]:
            raise ValueError("Pinned source changed while copying: " + kind)


def freeze_model_outputs(run, output):
    allowed = ["predictions.parquet", "latest_forecasts.parquet", "metrics.json", "metrics.csv", "folds.json",
        "model_config.json", "feature_groups.json", "model_features.parquet", "model_status.json",
        "model_manifest.json", "protocol.json", "model_provenance.json"]
    for name in allowed:
        if (output / name).is_file():
            shutil.copyfile(output / name, run / name)
    if (output / "weekly_features.parquet").is_file() and not (run / "model_features.parquet").is_file():
        shutil.copyfile(output / "weekly_features.parquet", run / "model_features.parquet")
    for required in ["predictions.parquet", "metrics.json", "model_config.json"]:
        if not (run / required).is_file():
            raise ValueError("Model did not publish " + required)


def complete_bundle(run, inputs, result, signature, code, now):
    import pandas as pd
    model_status = result.get("status") or result.get("model_status")
    if model_status == "not_ready":
        model_status = "unavailable"
    if model_status not in {"candidate_ready", "baseline_fallback", "unavailable"}:
        raise ValueError("Unexpected model publication status: " + str(model_status))
    config = read_json(run / "model_config.json")
    metrics = read_json(run / "metrics.json")
    selected = result.get("selected_model") or config.get("selected_model") or metrics.get("best_model")
    if isinstance(selected, dict):
        selected = selected.get("model")
    if not selected:
        raise ValueError("Selected model missing")
    primary_status = read_json(inputs["primary"] / "study_status.json")
    frame = pd.read_parquet(run / "weekly_features.parquet")
    ids = sorted(frame.tool_id.astype(str).unique().tolist())
    weeks = frame.groupby("tool_id").size()
    if weeks.nunique() != 1:
        raise ValueError("Uneven serving calendar")
    forecasts = pd.read_parquet(run / "latest_forecasts.parquet") if (run / "latest_forecasts.parquet").is_file() else pd.DataFrame()
    latest = str(pd.to_datetime(forecasts.week_start, utc=True).max().date()) if len(forecasts) else None
    available = sorted(pd.read_parquet(run / "predictions.parquet").model.unique().tolist())
    status = {**primary_status, "snapshot_id": run.name, "profile": PROFILE,
        "published_at": datetime.now(UTC).isoformat(), "as_of": now.isoformat(),
        "primary_reference_as_of": primary_status.get("as_of"),
        "model_status": model_status, "selected_model": selected, "available_models": available,
        "model_available": model_status != "unavailable", "model_verified": True,
        "latest_feature_week": latest, "input_fingerprint": signature,
        "source_coverage": inputs["coverage"].get("source_catalog", {}),
        "forecast_profile": PROFILE, "previously_examined_2026": True,
        "candidate_limitations": ["Composition inputs were reconstructed retrospectively; public-availability vintage is unverified.",
            "The 2026 comparison was previously examined and is not an untouched confirmatory test.",
            "Download requests are not people, installations or a validated hype label."],
        "fallback_reason": result.get("fallback_reason") or inputs.get("rich_error") or result.get("reasons"),
        "model_output_relative_path": str(Path(result.get("output_dir", run / "model_attempts")).relative_to(run))}
    write_json(run / "study_status.json", status)
    write_json(run / "integrated_quality.json", {"status": "passed", "profile": PROFILE,
        "selected_model": selected, "model_status": model_status, "cohort_tools": len(ids),
        "input_fingerprint": signature, "primary_quality_unchanged": True,
        "primary_manifest_sha256": inputs["bindings"]["primary"]["manifest_sha256"],
        "rich_source_status": "validated" if inputs["downloads"] else "unavailable_baseline_fallback",
        "quality_scope": "Validated serving bundle, source bindings and model recipe; not a point-in-time certification or claim all supplementary sources are complete."})
    # Only known compact serving artifacts enter the browser-facing manifest.
    files = {p.name: {"sha256": sha(p), "bytes": p.stat().st_size} for p in run.iterdir()
             if p.is_file() and p.name not in {"bundle_manifest.json", "failure.json"}}
    write_json(run / "bundle_manifest.json", {"schema_version": 1, "run_id": run.name,
        "profile": PROFILE, "created_at": datetime.now(UTC).isoformat(), "selected_model": selected,
        "input_fingerprint": signature, "sources": inputs["bindings"], "code_sha256": code,
        "cohort": {"tool_ids": ids, "expected_weeks_per_tool": int(weeks.iloc[0])}, "files": files})


def prune_runs(runtime, retain=20):
    runtime = Path(runtime).resolve()
    protected = {p.resolve() for p in [runtime / "latest", runtime / "previous"] if p.exists()}
    pending = read_json(runtime / "state.json").get("pending", {}).get("run_id")
    if pending:
        protected.add((runtime / "runs" / pending).resolve())
    paths = sorted((p for p in (runtime / "runs").glob("*") if p.is_dir() and not p.is_symlink()),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    for path in paths[retain:]:
        if path.resolve() not in protected and path.stat().st_mtime < time.time() - 24 * 3600:
            shutil.rmtree(path)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.home() / "6893")
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--monitor-only", action="store_true")
    parser.add_argument("--refresh-inputs", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--rollback", help="Restore a validated run ID; no collection or fitting")
    args = parser.parse_args()
    project = args.project.resolve()
    runtime = (args.runtime_root or project / "data/radar").resolve()
    coordinator = Coordinator(project, runtime)
    if args.monitor_only:
        with locked(runtime / ".pipeline.lock") as acquired:
            if acquired:
                coordinator.state = read_json(coordinator.state_path)
                try:
                    if coordinator.restore_previous_if_needed():
                        coordinator.state.pop("recovery_error", None)
                except Exception as error:
                    coordinator.state["recovery_error"] = safe_error(error)
                coordinator.save()
            else:
                write_json(runtime / "health.json", build_health(project, runtime))
        print(canonical({"status": "health_updated"}))
        return 0
    if args.rollback:
        from radar.data_access import validate_snapshot
        if Path(args.rollback).name != args.rollback or args.rollback in {".", ".."}:
            parser.error("Rollback expects a run ID")
        with locked(runtime / ".pipeline.lock") as acquired:
            if not acquired:
                raise RuntimeError("Pipeline busy")
            target = runtime / "runs" / args.rollback
            validate_snapshot(target)
            if (runtime / "latest").exists():
                atomic_link(runtime / "previous", (runtime / "latest").resolve())
            atomic_link(runtime / "latest", target)
            restored = read_json(target / "bundle_manifest.json")
            coordinator.state["last_attempt"] = {"status": "rolled_back", "run_id": target.name,
                "started_at": datetime.now(UTC).isoformat(), "finished_at": datetime.now(UTC).isoformat()}
            coordinator.state["last_input_fingerprint"] = restored.get("input_fingerprint")
            coordinator.state["last_success"] = {"run_id": target.name, "path": str(target.resolve()),
                "published_at": restored.get("created_at"), "validated_at": datetime.now(UTC).isoformat()}
            coordinator.state.pop("pending", None)
            coordinator.state.pop("next_retry_at", None)
            coordinator.save()
        print(canonical({"status": "rolled_back", "run_id": target.name}))
        return 0
    if not args.execute:
        inputs = pin_inputs(project)
        sig, _ = fingerprint(project, inputs, datetime.now(UTC))
        print(canonical({"status": "plan", "inputs": inputs["bindings"], "input_fingerprint": sig,
            "model_profile": PROFILE, "provider_queries_submitted": 0, "runtime": str(runtime)}))
        return 0
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        result = coordinator.run(force=args.force, refresh=args.refresh_inputs)
        print(canonical(result))
        return 0
    except BaseException as error:
        print(canonical({"status": "failed", "error": safe_error(error)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
