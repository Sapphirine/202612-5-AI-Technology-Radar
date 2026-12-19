"""Rerun frozen CPU experiments in a separate output tree. No data collection."""

import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

from reproduce import ROOT, TRANSFER, read, require, verify_inputs


def prepare(target):
    """The original workers write beside their scripts. Stage just their inputs."""
    require(not target.exists(), "Use a new directory to avoid reusing previous fits")
    target.mkdir(parents=True)
    for name in ("complex_benchmark.py", "estimator_factory.py", "protocol_frozen.json",
                 "runtime_install_report.json", "runtime_support_install_report.json",
                 "generalization-v1/generalization_protocol_v1.json",
                 "generalization-v1/run_generalization.py"):
        dst = target / name
        dst.parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / name, dst)
    shutil.copytree(ROOT / "frozen_code", target / "frozen_code",
                    ignore=shutil.ignore_patterns("__pycache__"))
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MPLCONFIGDIR"] = str(target / ".matplotlib")
    # On Apple Silicon the scikit-learn wheel can provide LightGBM's OpenMP
    # dependency privately. Leave system libraries and the parent process alone.
    if sys.platform == "darwin":
        spec = importlib.util.find_spec("sklearn")
        if spec and spec.origin:
            libs = Path(spec.origin).parent / ".dylibs"
            if (libs / "libomp.dylib").is_file():
                env.setdefault("DYLD_LIBRARY_PATH", str(libs))
    return env


def compare(new_file, frozen_dir):
    import pandas as pd

    keys = ["experiment", "tool_id", "week_start"]
    fresh = pd.read_csv(new_file).set_index(keys).sort_index()
    require(fresh.index.is_unique, "Duplicate predictions in rerun")
    saved = pd.read_csv(frozen_dir / "results/predictions.csv.gz")
    experiments = fresh.index.unique(level="experiment")
    saved = saved[saved.experiment.isin(experiments)].set_index(keys).sort_index()
    require(saved.index.equals(fresh.index) and len(fresh) == 2550 * len(experiments),
            "Rerun produced different evaluation keys")
    require(fresh.prediction_log_growth.notna().all(), "Missing predictions")
    delta = (fresh.prediction_log_growth - saved.prediction_log_growth).abs()
    print(f"Compared {len(fresh):,} predictions. Largest absolute change: {delta.max():.10g}")
    selected = fresh[fresh.index.get_level_values("week_start").str.startswith("2026")]
    errors = (selected.prediction_log_growth - selected.target_log_growth).abs()
    mae = errors.groupby(level="experiment").mean()
    print("Exploratory 2026 MAE")
    print(mae.to_string())
    if delta.max() > 1e-10:
        print("Refit differs from archived values. Check platform and library versions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["winner", "benchmark", "heldout"])
    parser.add_argument("output", type=Path, help="a new empty path for this experiment")
    args = parser.parse_args()
    require(__debug__, "Run Python without -O to keep the study's checks active")
    verify_inputs()
    target = args.output.resolve()
    env = prepare(target)

    def run(script, mode, *extra):
        subprocess.run([sys.executable, str(target / script), mode, "--root", str(target),
                        "--prior", str(ROOT / "prior"), *extra], cwd=target, env=env, check=True)

    runner = "complex_benchmark.py"
    if args.experiment == "winner":
        run(runner, "worker", "--family", "catboost_mae", "--view", "mix")
        compare(target / "recipes/catboost_mae__mix/predictions.csv", ROOT)
    elif args.experiment == "benchmark":
        run(runner, "preflight")
        checks = read(target / "preflight.json")["families"]
        require(all(v["importable"] for v in checks.values()), "Check imports in preflight.json")
        run(runner, "orchestrate")
        status = read(target / "execution_status.json")["recipes"]
        require(len(status) == 24 and all(row["status"] == "complete" for row in status),
                "Incomplete run. Check execution_status.json and logs/")
        run(runner, "summarize")
        require(read(target / "results/summary.json")["completed_fits"] == 480, "Expected 480 fits")
        compare(target / "results/predictions.csv", ROOT)
    else:
        run("generalization-v1/run_generalization.py", "run")
        folder = target / "generalization-v1"
        receipts = list((folder / "folds").glob("*/*/*.json"))
        require(len(receipts) == 240, "Expected 240 held-out fits")
        for receipt in receipts:
            row = read(receipt)
            train, held = set(row["training_tool_ids"]), set(row["heldout_tools"])
            require(len(train) == 25 and len(held) == 5 and not train.intersection(held),
                    f"Invalid tool partition in {receipt}")
            require(row["max_training_label"] <= row["fit_cutoff"], f"Immature label in {receipt}")
        compare(folder / "results/predictions.csv", TRANSFER)


if __name__ == "__main__":
    main()
