"""Public-recipe/runtime integrity tests. Never fit a model or call providers."""
import base64
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
from radar import native_preview_public as n

PROJECT = Path(os.environ.get("RADAR_TEST_PROJECT", Path(__file__).resolve().parents[1]))
RELEASE = Path(os.environ.get("PUBLIC_TEST_RELEASE", PROJECT / "study/complex_modeling"))


def contract():
    return (json.loads((RELEASE / "results/selected_public_recipe.json").read_text()),
            json.loads((RELEASE / "protocol_frozen.json").read_text()))


def runtime_fixture(root):
    runtime = root / "runtime"; runtime.mkdir()
    wheels, installs = [], []
    for name in ["catboost", "lightgbm", "graphviz", "six"]:
        wheel = {"name": name, "version": "1.0", "url": "https://public.invalid/" + name + ".whl",
                 "sha256": hashlib.sha256(name.encode()).hexdigest()}
        wheels.append(wheel)
        installs.append({"metadata": {"name": name, "version": "1.0"},
            "download_info": {"url": wheel["url"], "archive_info": {"hashes": {"sha256": wheel["sha256"]}}}})
        info = runtime / (name + "-1.0.dist-info"); info.mkdir()
        source = runtime / (name + ".py"); source.write_text("VALUE = 1\n")
        metadata = info / "METADATA"; metadata.write_text("Metadata-Version: 2.1\nName: " + name + "\nVersion: 1.0\n")
        entries = []
        for path in [source, metadata]:
            raw = path.read_bytes()
            digest = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip("=")
            entries.append([str(path.relative_to(runtime)), "sha256=" + digest, str(len(raw))])
        entries.append([str((info / "RECORD").relative_to(runtime)), "", ""])
        with (info / "RECORD").open("w") as stream:
            csv.writer(stream).writerows(entries)
    reports = [root / "runtime_install_report.json", root / "runtime_support_install_report.json"]
    reports[0].write_text(json.dumps({"install": installs[:2]}))
    reports[1].write_text(json.dumps({"install": installs[2:]}))
    return runtime, {"isolated_wheels": wheels}, reports


class PublicContract(unittest.TestCase):
    def test_exact_selected_public_contract(self):
        recipe, protocol = contract()
        n.validate_public_contract(recipe, protocol, protocol["views"]["mix"])
        self.assertEqual(n.sha(RELEASE / "estimator_factory.py"), n.PUBLIC_FACTORY_SHA)

    def test_2026_selection_context_or_changed_family_are_rejected(self):
        recipe, protocol = contract()
        for key, value in [("selected_by", "best2026"), ("view", "context"),
                           ("family", "median"), ("production_promoted", True),
                           ("factory_sha256", "0" * 64)]:
            changed = copy.deepcopy(recipe); changed[key] = value
            with self.assertRaises(ValueError): n.validate_public_contract(changed, protocol, recipe["features"])

    def test_feature_order_duplicates_and_outcomes_are_rejected(self):
        recipe, protocol = contract()
        for columns in [recipe["features"][::-1], recipe["features"][:-1] + [recipe["features"][0]],
                        recipe["features"][:-1] + ["target_log_growth"]]:
            with self.assertRaises(ValueError): n.validate_public_contract(recipe, protocol, columns)

    def test_changed_timing_or_estimator_parameters_are_rejected(self):
        recipe, protocol = contract()
        changed = copy.deepcopy(protocol); changed["label_available_days"] = 70
        with self.assertRaises(ValueError): n.validate_public_contract(recipe, changed, recipe["features"])
        for key, value in [("thread_count", 2), ("task_type", "GPU"), ("allow_writing_files", True)]:
            changed = copy.deepcopy(protocol); changed["families"]["catboost_mae"][key] = value
            with self.assertRaises(ValueError): n.validate_public_contract(recipe, changed, recipe["features"])

    def test_frozen_factory_hash_checked_before_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp); release = project / "data/models"; release.mkdir(parents=True)
            (release / "runtime").mkdir()
            (release / "estimator_factory.py").write_text("raise RuntimeError('must never execute')")
            (release / "protocol_frozen.json").write_text("{}")
            (release / "results").mkdir(); (release / "results/selected_public_recipe.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "release SHA"):
                n.load_public_release(project, [], release)

    def test_installed_record_and_wheel_provenance_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime, recipe, reports = runtime_fixture(Path(tmp))
            bindings, proof = n.installed_runtime_bindings(runtime, recipe, reports)
            self.assertEqual(len(proof["wheel_sources"]), 4)
            self.assertGreater(len(bindings), 8)
            self.assertFalse(proof["wheel_bytes_rehashed"])

    def test_installed_runtime_mutation_and_external_symlink_are_rejected(self):
        for symlink in [False, True]:
            with tempfile.TemporaryDirectory() as tmp:
                runtime, recipe, reports = runtime_fixture(Path(tmp))
                path = runtime / "catboost.py"
                if symlink:
                    path.unlink(); path.symlink_to("/etc/hosts")
                else: path.write_text("CHANGED = 2\n")
                with self.assertRaises(ValueError): n.installed_runtime_bindings(runtime, recipe, reports)

    def test_only_exact_catboost_target_data_relocation_is_accepted_and_hashed(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime, recipe, reports = runtime_fixture(Path(tmp))
            path = runtime / "etc/jupyter/nbconfig/notebook.d/catboost-widget.json"
            path.parent.mkdir(parents=True); path.write_text('{"fixture":true}')
            raw = path.read_bytes(); digest = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip("=")
            record = runtime / "catboost-1.0.dist-info/RECORD"
            with record.open("a") as stream:
                csv.writer(stream).writerow(["../../etc/jupyter/nbconfig/notebook.d/catboost-widget.json", "sha256="+digest, len(raw)])
            bindings, proof = n.installed_runtime_bindings(runtime, recipe, reports)
            self.assertEqual(len(proof["verified_pip_target_data_relocations"]), 1)
            self.assertIn("runtime/etc/jupyter/nbconfig/notebook.d/catboost-widget.json", bindings)
            path.write_text('{"changed":true}')
            with self.assertRaises(ValueError): n.installed_runtime_bindings(runtime, recipe, reports)

    def test_record_traversal_cannot_relocate_python_or_unrelated_data(self):
        for entry in ["../../catboost.py", "../../etc/unrelated.json", "../../../etc/jupyter/nbconfig/notebook.d/catboost-widget.json"]:
            with tempfile.TemporaryDirectory() as tmp:
                runtime, recipe, reports = runtime_fixture(Path(tmp))
                record = runtime / "catboost-1.0.dist-info/RECORD"
                with record.open("a") as stream:csv.writer(stream).writerow([entry, "sha256=invalid", 1])
                with self.assertRaises(ValueError): n.installed_runtime_bindings(runtime, recipe, reports)

    def test_wrong_wheel_hash_or_missing_support_package_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime, recipe, reports = runtime_fixture(Path(tmp))
            report = json.loads(reports[0].read_text()); report["install"][0]["download_info"]["archive_info"]["hashes"]["sha256"] = "0" * 64
            reports[0].write_text(json.dumps(report))
            with self.assertRaises(ValueError): n.installed_runtime_bindings(runtime, recipe, reports)
        with tempfile.TemporaryDirectory() as tmp:
            runtime, recipe, reports = runtime_fixture(Path(tmp))
            reports[1].write_text('{"install":[]}')
            with self.assertRaises(ValueError): n.installed_runtime_bindings(runtime, recipe, reports)

    def test_public_fields_floor_finite_and_group_schema(self):
        sensitivity = {"relative_history": .1, "request_mix": -.2, "category_controls": 0.}
        result = n.public_row_fields(-999., 100., sensitivity)
        self.assertEqual(result["selected_public_model"], n.PUBLIC_MODEL)
        self.assertAlmostEqual(result["public_predicted_median_requests"], 0.)
        self.assertAlmostEqual(result["public_prediction_log_growth"], -np.log1p(100))
        for value in [float("nan"), float("inf")]:
            with self.assertRaises(ValueError): n.public_row_fields(value, 100., sensitivity)
        with self.assertRaises(ValueError): n.public_row_fields(0., 100., {"wrong": 1.})

    def test_real_isolated_factory_constructor_and_runtime_no_fit(self):
        if not (RELEASE / "runtime").is_dir():
            self.skipTest("Isolated c0 model runtime unavailable")
        recipe, protocol = contract()
        project = PROJECT
        factory, loaded, selected, bindings, proof = n.load_public_release(project, recipe["features"], RELEASE)
        model = factory.build_estimator("catboost_mae", "mix", loaded)
        params = model.get_params()
        self.assertEqual(params["model__iterations"], 200)
        self.assertEqual(params["model__thread_count"], 1)
        self.assertFalse(params["model__allow_writing_files"])
        self.assertEqual(selected["selected"], n.PUBLIC_MODEL)
        self.assertIn("loaded/catboost_native", bindings)
        self.assertGreater(proof["verified_file_count"], 10)


if __name__ == "__main__":
    unittest.main()
