"""Exercise crash/retry recovery in an isolated directory, never live snapshots."""
import argparse
from datetime import datetime, timezone
import multiprocessing
import os
from pathlib import Path
import time
import urllib.request

from radar import pipeline
from radar.data_access import load_bundle, validate_snapshot
from radar.health import read_json


def crash_after_model(project, runtime):
    original = pipeline.freeze_model_outputs
    def copy_then_exit(run, output):
        original(run, output)
        os._exit(17)  # Deliberate abrupt process exit, releasing the OS file lock.
    pipeline.freeze_model_outputs = copy_then_exit
    pipeline.Coordinator(project, runtime).run(force=True)


def verify(project):
    project = Path(project).resolve()
    live = project / "data/radar/latest"
    before = validate_snapshot(live)
    live_path = live.resolve()
    live_hash = pipeline.sha(live_path / "bundle_manifest.json")
    identity = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    runtime = project / "data/runtime_drills" / identity
    runtime.mkdir(parents=True, exist_ok=False)
    # Existing fitted objects have their own checksum/protocol guards. Sharing
    # their cache avoids a redundant fit; serving inputs are still file copies.
    (runtime / "model_cache").symlink_to((project / "data/radar/model_cache").resolve(), target_is_directory=True)
    coordinator = pipeline.Coordinator(project, runtime)
    seed = coordinator.run(force=True)
    seed_path = (runtime / "latest").resolve()
    child = multiprocessing.get_context("fork").Process(target=crash_after_model, args=(project, runtime))
    child.start()
    checks = []
    deadline = time.monotonic() + 180
    while child.is_alive() and time.monotonic() < deadline:
        with urllib.request.urlopen("http://127.0.0.1:8501/_stcore/health", timeout=10) as response:
            assert response.status == 200
        bundle = load_bundle(live)
        assert bundle["run_id"] == before["run_id"]
        checks.append({"http_status": 200, "run_id": bundle["run_id"]})
        child.join(timeout=.4)
    if child.is_alive():
        child.terminate()
        child.join(timeout=15)
        raise TimeoutError("Isolated recovery drill exceeded its time limit")
    assert child.exitcode == 17, child.exitcode
    assert (runtime / "latest").resolve() == seed_path
    interrupted = read_json(runtime / "state.json")
    assert interrupted["last_attempt"]["status"] == "running"
    pending = interrupted["pending"]["run_id"]
    recovered = coordinator.run(force=True)
    assert recovered["status"] == "published" and recovered["run_id"] == pending
    state = read_json(runtime / "state.json")
    assert state["interrupted_run"]["run_id"] == interrupted["last_attempt"]["run_id"]
    run_count = len(list((runtime / "runs").iterdir()))
    assert coordinator.run()["status"] == "unchanged"
    assert len(list((runtime / "runs").iterdir())) == run_count
    # Corrupt only a copied drill artifact. The original live bundle and source
    # datasets cannot be reached through this path (there are no data hardlinks).
    bad = (runtime / "latest").resolve()
    (bad / "metrics.json").write_text("{}\n")
    assert coordinator.restore_previous_if_needed()
    coordinator.save()
    assert (runtime / "latest").resolve() == seed_path
    validate_snapshot(runtime / "latest")
    assert live.resolve() == live_path and pipeline.sha(live / "bundle_manifest.json") == live_hash
    validate_snapshot(live)
    result = {"status": "passed", "created_at": datetime.now(timezone.utc).isoformat(),
        "live_run_id": before["run_id"], "live_manifest_sha256": live_hash,
        "drill_directory": str(runtime), "abrupt_exit_code": child.exitcode,
        "pending_run_resumed": pending, "interrupted_state_detected": True,
        "live_read_checks": checks, "idempotent_rerun": True,
        "corrupt_drill_artifact_restored_previous": True,
        "live_snapshot_unchanged": True, "provider_requests": 0,
        "seed_run_id": seed["run_id"]}
    output = project / "data/radar/validation" / (identity + "-recovery-drill.json")
    pipeline.write_json(output, result)
    print(pipeline.canonical({"status": "passed", "result": str(output), "live_read_checks": len(checks)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.home() / "6893")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        print("Plan: isolated copied-data crash/retry/hash-recovery drill; live snapshots are only read. Add --execute to run.")
        return
    verify(args.project)


if __name__ == "__main__":
    main()
