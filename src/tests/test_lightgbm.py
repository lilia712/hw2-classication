"""Regression checks for LightGBM's time policy and model selection boundary.

All inputs are synthetic. These checks assert data isolation and API behaviour,
never an expected model accuracy or a particular selected hyperparameter.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal
from scipy.sparse import isspmatrix_csr
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from classification.data import DataPart, ResolvedColumns
from classification.features import (
    aggregate_loginfo,
    aggregate_userupdate,
    assemble_features,
    build_preprocessor,
)


class HistoricalEventTests(unittest.TestCase):
    def test_login_aggregates_only_use_strictly_prior_valid_events(self):
        log = pd.DataFrame({
            "Idx": [10, 10, 10, 10, 10, 20, 20, 30],
            "ListingInfo1": ["2020-01-10"] * 6 + [None, "2020-01-10"],
            "LogInfo3": ["2020-01-01", "2020-01-08", "2020-01-10",
                         "2020-01-11", "invalid", "2019-12-01",
                         "2020-01-01", "2020-01-12"],
            "LogInfo1": [1, 2, 3, 4, 5, 1, 9, 6],
            "LogInfo2": [1, 1, 2, 3, 4, 2, 9, 6],
        })
        original = log.copy(deep=True)

        aggregated = aggregate_loginfo(log)

        self.assertEqual(aggregated.index.tolist(), [10, 20])
        row = aggregated.loc[10]
        self.assertEqual(row["log_events"], 2)
        self.assertEqual(row["log_codes"], 2)
        self.assertEqual(row["log_categories"], 1)
        self.assertEqual(row["log_days"], 2)
        self.assertEqual(row["log_span"], 7)
        self.assertEqual(row["log_last"], 2)
        self.assertEqual(row["log_first"], 9)
        self.assertEqual(row["log_n_7d"], 1)
        self.assertEqual(row["log_n_30d"], 2)
        self.assertEqual(row["log_share_7d"], 0.5)
        self.assertEqual(aggregated.loc[20, "log_n_7d"], 0)
        self.assertEqual(aggregated.loc[20, "log_n_30d"], 0)
        self.assertEqual(aggregated.loc[20, "log_n_90d"], 1)
        assert_frame_equal(log, original)

        # A different listing's history cannot affect the features for listing 10.
        changed = log.copy(deep=True)
        changed.loc[changed["Idx"] == 20, "LogInfo3"] = "2020-01-09"
        assert_series_equal(aggregate_loginfo(changed).loc[10], row)

    def test_profile_aggregates_only_use_strictly_prior_valid_events(self):
        update = pd.DataFrame({
            "Idx": [10, 10, 10, 10, 10, 20, 30],
            "ListingInfo1": ["2020/01/10"] * 6 + ["invalid"],
            "UserupdateInfo2": ["2020/01/01", "2020/01/08", "2020/01/10",
                                "2020/01/12", None, "2020/01/11", "2020/01/01"],
            "UserupdateInfo1": ["Name", " name ", "address", "phone",
                                "company", "name", "name"],
        })
        original = update.copy(deep=True)

        aggregated = aggregate_userupdate(update)

        self.assertEqual(aggregated.index.tolist(), [10])
        row = aggregated.loc[10]
        self.assertEqual(row["uu_events"], 2)
        self.assertEqual(row["uu_fields"], 1)
        self.assertEqual(row["uu_days"], 2)
        self.assertEqual(row["uu_span"], 7)
        self.assertEqual(row["uu_last"], 2)
        self.assertEqual(row["uu_first"], 9)
        self.assertEqual(row["uu_n_7d"], 1)
        self.assertEqual(row["uu_n_30d"], 2)
        assert_frame_equal(update, original)

    def test_no_observable_events_keeps_master_rows_and_feature_schema(self):
        master = pd.DataFrame({"amount": [30.0, 10.0, 20.0], "region": ["c", "a", "b"]})
        ids = np.array([30, 10, 20])
        log = pd.DataFrame({
            "Idx": [10, 20, 30],
            "ListingInfo1": ["2020-01-10", "2020-01-10", None],
            "LogInfo3": ["2020-01-10", "2020-01-11", "2020-01-01"],
            "LogInfo1": [1, 2, 3],
            "LogInfo2": [1, 2, 3],
        })
        update = pd.DataFrame({
            "Idx": [10, 20, 30],
            "ListingInfo1": ["2020/01/10"] * 3,
            "UserupdateInfo2": ["2020/01/10", "2020/01/11", "invalid"],
            "UserupdateInfo1": ["name", "address", "phone"],
        })
        originals = [frame.copy(deep=True) for frame in (master, log, update)]

        log_features = aggregate_loginfo(log)
        update_features = aggregate_userupdate(update)
        self.assertTrue(log_features.empty)
        self.assertTrue(update_features.empty)
        self.assertIn("log_n_7d", log_features.columns)
        self.assertIn("log_last", log_features.columns)
        self.assertIn("uu_events", update_features.columns)
        self.assertIn("uu_last", update_features.columns)

        assembled = assemble_features(master, ids, log=log, update=update)

        self.assertEqual(len(assembled), len(master))
        assert_frame_equal(assembled[list(master.columns)], master)
        self.assertTrue(assembled.index.equals(pd.RangeIndex(len(master))))
        event_columns = [*log_features.columns, *update_features.columns]
        self.assertTrue(assembled[event_columns].isna().all().all())
        self.assertNotIn("Idx", assembled.columns)
        for actual, original in zip((master, log, update), originals):
            assert_frame_equal(actual, original)


class PreprocessingIsolationTests(unittest.TestCase):
    def test_validation_values_never_change_training_imputation_or_categories(self):
        columns = ResolvedColumns(
            numerical=("amount",), categorical=("region",), dates=(),
            undeclared=(), mismatches=(),
        )
        train = pd.DataFrame({"amount": [1.0, 3.0, np.nan], "region": ["a", "b", "a"]})
        validation = pd.DataFrame({"amount": [1000.0, np.nan], "region": ["new", "a"]})
        original_train = train.copy(deep=True)
        original_validation = validation.copy(deep=True)
        preprocessor = build_preprocessor(columns, scale=False, min_frequency=1)
        with self.assertRaises(NotFittedError):
            check_is_fitted(preprocessor)

        training_matrix = preprocessor.fit_transform(train)
        fitted_imputer = preprocessor.named_transformers_["numeric"].named_steps["impute"]
        fitted_encoder = preprocessor.named_transformers_["categorical"].named_steps["onehot"]
        names = preprocessor.get_feature_names_out().copy()
        self.assertEqual(fitted_imputer.statistics_.tolist(), [2.0])
        self.assertEqual(fitted_encoder.categories_[0].tolist(), ["a", "b"])

        validation_matrix = preprocessor.transform(validation)

        self.assertEqual(training_matrix.shape[1], validation_matrix.shape[1])
        np.testing.assert_array_equal(preprocessor.get_feature_names_out(), names)
        self.assertEqual(fitted_imputer.statistics_.tolist(), [2.0])
        self.assertEqual(fitted_encoder.categories_[0].tolist(), ["a", "b"])
        dense = validation_matrix.toarray() if hasattr(validation_matrix, "toarray") else validation_matrix
        numeric_index = list(names).index("numeric__amount")
        self.assertEqual(dense[1, numeric_index], 2.0)
        self.assertTrue(np.isfinite(dense).all())
        assert_frame_equal(train, original_train)
        assert_frame_equal(validation, original_validation)


class CandidateModelContractTests(unittest.TestCase):
    def test_both_variants_are_fresh_unfitted_models_of_the_same_algorithm(self):
        from classification.experiments.lightgbm import model as module

        baseline = module.build_model(variant="baseline")
        optimized = module.build_model(None, variant="optimized")
        another = module.build_model(variant="baseline")
        for model in (baseline, optimized, another):
            self.assertIsInstance(model, Pipeline)
            self.assertEqual(list(model.named_steps), ["matrix", "classifier"])
            self.assertEqual(type(model.named_steps["classifier"]).__name__, "LGBMClassifier")
            self.assertTrue(callable(model.predict_proba))
            with self.assertRaises(NotFittedError):
                check_is_fitted(model.named_steps["classifier"])
        self.assertIsNot(baseline.named_steps["matrix"], another.named_steps["matrix"])
        self.assertIsNot(baseline.named_steps["classifier"], another.named_steps["classifier"])
        with self.assertRaises(ValueError):
            module.build_model(variant="not-a-variant")

    def test_raw_column_metadata_is_rejected_instead_of_preprocessed_twice(self):
        from classification.experiments.lightgbm.model import build_model

        columns = ResolvedColumns(
            numerical=("amount",), categorical=("region",), dates=(),
            undeclared=(), mismatches=(),
        )
        with self.assertRaisesRegex(ValueError, "processed|raw"):
            build_model(columns)

    def test_matrix_adapter_only_changes_storage_and_dtype(self):
        from classification.experiments.lightgbm.model import build_model

        frame = pd.DataFrame({"numeric__amount": [0.123456789, 2.5],
                              "categorical__region_a": [1.0, 0.0]})
        original = frame.copy(deep=True)
        matrix = build_model().named_steps["matrix"].fit_transform(frame)

        self.assertTrue(isspmatrix_csr(matrix))
        self.assertEqual(matrix.dtype, np.dtype("float32"))
        np.testing.assert_array_equal(matrix.toarray(), frame.to_numpy(dtype=np.float32))
        assert_frame_equal(frame, original)


class ProcessedExportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.tables = {}
        manifest = []
        for offset, part in enumerate(("train", "validation", "test"), start=1):
            table = pd.DataFrame({
                "Idx": offset * 100 + np.arange(1, 5),
                "target": [0, 1, 0, 1],
                "numeric__amount": [0.123456789 + offset, 1.23456789, 2.5, 3.5],
                "categorical__region_a": [1.0, 0.0, 1.0, 0.0],
            })
            self.tables[part] = table
            table.to_csv(self.directory / f"processed_{part}.csv", index=False)
            manifest.append(pd.DataFrame({
                "id": table["Idx"], "part": part,
                "row": (offset - 1) * len(table) + np.arange(1, len(table) + 1),
                "target": table["target"],
            }))
        self.manifest = pd.concat(manifest, ignore_index=True)
        self.manifest.to_csv(self.directory / "split.csv", index=False)

    def test_development_load_never_reads_test_or_unlabelled_exports(self):
        from classification import data

        forbidden = {"processed_test.csv", "processed_unlabelled.csv"}
        for filename in forbidden:
            (self.directory / filename).write_text("must not be read", encoding="utf-8")
        read_names = []
        original_read = pd.read_csv
        original_open = Path.open

        def guarded_read(path, *args, **kwargs):
            filename = Path(path).name
            if filename in forbidden:
                raise AssertionError(f"development loader read {filename}")
            read_names.append(filename)
            return original_read(path, *args, **kwargs)

        def guarded_open(path, *args, **kwargs):
            if path.name in forbidden:
                raise AssertionError(f"development loader opened {path.name}")
            return original_open(path, *args, **kwargs)

        with patch.object(data.pd, "read_csv", side_effect=guarded_read), \
                patch.object(Path, "open", new=guarded_open):
            prepared = data.load_processed(self.directory)
            with self.assertRaisesRegex(ValueError, "not loaded|include_test"):
                prepared.split.part("test")

        self.assertIsNone(prepared.columns)
        self.assertEqual(prepared.info["dtype"], "float32")
        self.assertEqual(prepared.info["input_kind"], "processed_export")
        self.assertEqual(set(prepared.info["loaded_parts"]), {"train", "validation"})
        self.assertEqual(set(read_names), {"processed_train.csv", "processed_validation.csv", "split.csv"})
        self.assertEqual(set(prepared.info["source_hashes"]),
                         {"processed_train.csv", "processed_validation.csv", "split.csv"})
        for part in ("train", "validation"):
            actual = prepared.split.part(part)
            expected = self.tables[part].drop(columns=["Idx", "target"]).astype(np.float32)
            assert_frame_equal(actual.frame, expected)
            np.testing.assert_array_equal(actual.ids, self.tables[part]["Idx"])
            np.testing.assert_array_equal(actual.target, self.tables[part]["target"])

    def test_explicit_test_load_preserves_export_values_as_float32(self):
        from classification.data import load_processed

        prepared = load_processed(self.directory, include_test=True)

        self.assertEqual(set(prepared.info["loaded_parts"]), {"train", "validation", "test"})
        for part in ("train", "validation", "test"):
            actual = prepared.split.part(part)
            expected = self.tables[part]
            assert_frame_equal(actual.frame, expected.drop(columns=["Idx", "target"]).astype(np.float32))
            self.assertTrue((actual.frame.dtypes == np.float32).all())
            np.testing.assert_array_equal(actual.ids, expected["Idx"])
            np.testing.assert_array_equal(actual.target, expected["target"])

    def test_lightgbm_entry_point_uses_the_public_loader(self):
        from classification.data import load_processed
        from classification.experiments.lightgbm import run as lightgbm

        self.assertIs(lightgbm.load_processed, load_processed)

    def test_schema_value_id_and_label_corruption_is_rejected(self):
        from classification.data import load_processed

        original = self.tables["validation"]
        cases = []
        cases.append(("missing target", original.drop(columns="target")))
        cases.append(("missing Idx", original.drop(columns="Idx")))
        cases.append(("missing feature", original.drop(columns="numeric__amount")))
        cases.append(("reordered features", original[["Idx", "target", "categorical__region_a", "numeric__amount"]]))
        for name, value in (("missing feature value", np.nan), ("infinite feature", np.inf),
                            ("text feature", "not numeric")):
            changed = original.copy(deep=True)
            if isinstance(value, str):
                changed["numeric__amount"] = changed["numeric__amount"].astype(object)
            changed.loc[0, "numeric__amount"] = value
            cases.append((name, changed))
        for name, column, value in (("nonbinary target", "target", 2),
                                     ("missing target value", "target", np.nan),
                                     ("missing id", "Idx", np.nan),
                                     ("unknown id", "Idx", 999),
                                     ("duplicate id", "Idx", original.loc[1, "Idx"]),
                                     ("cross-part overlap", "Idx", self.tables["train"].loc[0, "Idx"]),
                                     ("changed target", "target", 1 - original.loc[0, "target"])):
            changed = original.copy(deep=True)
            changed.loc[0, column] = value
            cases.append((name, changed))
        cases.append(("reordered rows", original.iloc[::-1].reset_index(drop=True)))

        for name, table in cases:
            with self.subTest(name=name):
                table.to_csv(self.directory / "processed_validation.csv", index=False)
                with self.assertRaises(ValueError):
                    load_processed(self.directory)

    def test_changed_frozen_manifest_assignments_are_rejected(self):
        from classification.data import load_processed

        changes = {"id": 999, "part": "validation", "target": 1}
        for column, value in changes.items():
            with self.subTest(column=column):
                changed = self.manifest.copy(deep=True)
                changed.loc[0, column] = value
                changed.to_csv(self.directory / "split.csv", index=False)
                with self.assertRaises(ValueError):
                    load_processed(self.directory)


class SelectionIsolationTests(unittest.TestCase):
    def test_selection_fits_complete_train_and_scores_only_validation(self):
        from classification.experiments.lightgbm import run

        ids = np.arange(100, 112)
        target = np.tile([0, 1], 6)
        train = DataPart("train", pd.DataFrame({"row_id": ids, "amount": np.arange(12.)}),
                         target, ids)
        validation = DataPart(
            "validation", pd.DataFrame({"row_id": [200, 201, 202, 203], "amount": [20., 21., 22., 23.]}),
            np.array([0, 0, 1, 1]), np.array([200, 201, 202, 203]),
        )
        accessed_parts, estimators = [], []

        class GuardedSplit:
            def part(self, name):
                accessed_parts.append(name)
                if name == "train":
                    return train
                if name == "validation":
                    return validation
                raise AssertionError(f"selection accessed forbidden part: {name}")

        class FakeEstimator:
            classes_ = [0, 1]

            def __init__(self):
                self.fitted_ids = set()
                self.predicted_ids = []
                estimators.append(self)

            def set_params(self, **parameters):
                self.parameters = parameters
                return self

            def fit(self, frame, target):
                if self.fitted_ids:
                    raise AssertionError("selection reused a fitted estimator")
                self.fitted_ids = set(frame["row_id"])
                assert_frame_equal(frame, train.frame)
                np.testing.assert_array_equal(target, [i % 2 for i in frame["row_id"]])
                return self

            def predict_proba(self, frame):
                predicted = set(frame["row_id"])
                if self.fitted_ids & predicted:
                    raise AssertionError("training rows were used for validation evaluation")
                assert_frame_equal(frame, validation.frame)
                self.predicted_ids.append(predicted)
                scores = np.array([0.1, 0.2, 0.8, 0.9])
                return np.column_stack([1 - scores, scores])

        parameters = [{"trial": 1}, {"trial": 2}]
        prepared = SimpleNamespace(split=GuardedSplit(), columns=None, info={})
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(run, "SEARCH_PARAMETERS", parameters), \
                    patch.object(run, "VARIANT_PARAMETERS", {"baseline": parameters[0]}), \
                    patch.object(run, "build_model", side_effect=lambda *a, **k: FakeEstimator()):
                run.search_parameters(prepared, directory)
            payload = json.loads((Path(directory) / "selection_grid.json").read_text(encoding="utf-8"))

        self.assertEqual(set(accessed_parts), {"train", "validation"})
        self.assertEqual(len(estimators), len(parameters))
        for estimator in estimators:
            self.assertEqual(estimator.fitted_ids, set(ids))
            self.assertEqual(len(estimator.predicted_ids), 1)
            held_out = estimator.predicted_ids[0]
            self.assertEqual(len(held_out), 4)
            self.assertFalse(estimator.fitted_ids & held_out)
            self.assertEqual(held_out, set(validation.ids))
        self.assertEqual(payload["stage"], "validation")
        self.assertEqual(payload["fit_parts"], ["train"])


class ReportOnlyEntryTests(unittest.TestCase):
    def test_lightgbm_report_only_skips_loading_and_training(self):
        from classification.experiments.lightgbm import run

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "saved-output"
            destination = Path(directory) / "analysis.md"
            argv = ["classification.experiments.lightgbm.run", "--report-only",
                    "--data-dir", "must-not-open-course-data", "--output", str(source),
                    "--report", str(destination)]
            with patch("sys.argv", argv), \
                    patch.object(run, "load_processed", side_effect=AssertionError("data loaded")) as loader, \
                    patch.object(run, "build_model", side_effect=AssertionError("model built")) as builder, \
                    patch.object(run, "write_report") as report:
                run.main()

            loader.assert_not_called()
            builder.assert_not_called()
            report.assert_called_once()
            self.assertEqual(Path(report.call_args.args[0]), source)
            self.assertEqual(Path(report.call_args.args[1]), destination)


class ThresholdSelectionTests(unittest.TestCase):
    def test_exact_observed_threshold_maximises_f1_deterministically(self):
        from classification.experiment import best_f1_threshold_exact

        truth = np.array([0, 1, 0, 1])
        scores = np.array([0.12, 0.1234, 0.121, 0.9])
        for _ in range(2):
            threshold, f1 = best_f1_threshold_exact(truth, scores)
            self.assertEqual(threshold, 0.1234)
            self.assertEqual(f1, 1.0)
            np.testing.assert_array_equal(scores >= threshold, truth)

    def test_equal_f1_prefers_higher_recall(self):
        from classification.experiment import best_f1_threshold_exact

        # Thresholds .9 and .6 both give F1=2/3; .6 recovers both positives.
        threshold, f1 = best_f1_threshold_exact([1, 0, 0, 1], [0.9, 0.8, 0.7, 0.6])
        self.assertEqual(threshold, 0.6)
        self.assertAlmostEqual(f1, 2 / 3)

    def test_invalid_probabilities_labels_and_single_class_are_rejected(self):
        from classification.experiment import best_f1_threshold_exact

        cases = [
            ([0, 1], [np.nan, 0.2]),
            ([0, 1], [np.inf, 0.2]),
            ([0, 1], [-0.01, 0.2]),
            ([0, 1], [0.1, 1.01]),
            ([0, 1], [0.2]),
            ([0, 0], [0.1, 0.2]),
            ([1, 1], [0.1, 0.2]),
            ([0, 2], [0.1, 0.2]),
            ([], []),
        ]
        for truth, scores in cases:
            with self.subTest(truth=truth, scores=scores):
                with self.assertRaises(ValueError):
                    best_f1_threshold_exact(truth, scores)


class FinalThresholdIntegrationTests(unittest.TestCase):
    def test_final_resolves_processed_loader_without_rebuilding_raw_features(self):
        from classification.experiments.final import run
        from classification import data
        from classification.experiments.lightgbm import model as lightgbm_model

        prepared = SimpleNamespace(columns=None, info={"input_kind": "processed_export"})
        args = SimpleNamespace(processed_dir=Path("synthetic-export"))
        self.assertEqual(lightgbm_model.INPUT_KIND, "processed_export")
        with patch.object(data, "load_processed", return_value=prepared) as loader:
            resolved = run._prepare("lightgbm", args)
        self.assertIs(resolved, prepared)
        loader.assert_called_once_with(args.processed_dir, include_test=True)

    def test_final_lightgbm_uses_its_exact_threshold_policy(self):
        from classification.experiments.final.run import _threshold_selector
        from classification.experiment import best_f1_threshold_exact

        selector = _threshold_selector("lightgbm")
        self.assertIs(selector, best_f1_threshold_exact)
        truth, scores = [0, 1, 0, 1], [0.12, 0.1234, 0.121, 0.9]
        self.assertEqual(selector(truth, scores), (0.1234, 1.0))
        self.assertEqual(selector(truth, scores), best_f1_threshold_exact(truth, scores))

    def test_final_non_lightgbm_keeps_original_threshold_grid(self):
        from classification.experiment import best_f1_threshold
        from classification.experiments.final.run import _threshold_selector

        self.assertIs(_threshold_selector("logistic"), best_f1_threshold)


class PredictionPrecisionTests(unittest.TestCase):
    def test_public_run_route_preserves_exact_selected_threshold_decisions(self):
        from classification import runner
        from classification.experiment import classification_metrics
        from classification.experiment import best_f1_threshold_exact

        boundary = 0.123456212345
        scores = np.array([boundary - 2e-15, boundary, boundary - 4e-15, 0.8])
        train = DataPart("train", pd.DataFrame({"amount": [1., 2.]}),
                         np.array([0, 1]), np.array([11, 12]))
        validation = DataPart("validation", pd.DataFrame({"amount": [3., 4., 5., 6.]}),
                              np.array([0, 1, 0, 1]), np.array([101, 102, 103, 104]))
        threshold, f1 = best_f1_threshold_exact(validation.target, scores)
        self.assertEqual(threshold, boundary)
        self.assertEqual(f1, 1.0)
        expected_predictions = (scores >= threshold).astype(np.int8)
        self.assertFalse(np.array_equal(np.round(scores, 6) >= threshold, expected_predictions))
        accessed, fitted = [], []

        class GuardedSplit:
            seed = 42

            def part(self, name):
                accessed.append(name)
                if name == "train":
                    return train
                if name == "validation":
                    return validation
                raise AssertionError(f"synthetic validation run accessed forbidden part: {name}")

        class FakeEstimator:
            classes_ = [0, 1]

            def fit(self, frame, target):
                fitted.append((frame.copy(deep=True), target.copy()))
                return self

            def predict_proba(self, frame):
                assert_frame_equal(frame, validation.frame)
                return np.column_stack([1 - scores, scores])

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runner, "plot_confusion") as plot:
                result = runner.run_route(
                    "lightgbm-public-precision", FakeEstimator(), GuardedSplit(),
                    variant="optimized", threshold=threshold, output_dir=directory,
                    metadata={"route": "lightgbm"},
                )
            plot.assert_called_once()
            saved = pd.read_csv(Path(directory) / "predictions.csv", float_precision="round_trip")
            payload = json.loads((Path(directory) / "metrics.json").read_text(encoding="utf-8"))

        self.assertEqual(set(accessed), {"train", "validation"})
        self.assertEqual(len(fitted), 1)
        assert_frame_equal(fitted[0][0], train.frame)
        np.testing.assert_array_equal(fitted[0][1], train.target)
        np.testing.assert_array_equal(saved["score"].to_numpy(), scores)
        np.testing.assert_array_equal(saved["y_pred"].to_numpy(), expected_predictions)
        np.testing.assert_array_equal((saved["score"].to_numpy() >= threshold).astype(np.int8),
                                      expected_predictions)
        np.testing.assert_array_equal(saved["id"].to_numpy(), validation.ids)
        reread_metrics = classification_metrics(saved["y_true"], saved["score"], threshold=threshold)
        self.assertEqual(reread_metrics, payload["metrics"])
        self.assertEqual(result.metrics, payload["metrics"])
        self.assertEqual(payload["threshold"], threshold)

    def test_saved_scores_round_trip_without_changing_threshold_decisions(self):
        from classification.experiments.lightgbm import run

        threshold = 0.123456789012345
        scores = np.array([threshold - 2e-15, threshold, threshold + 2e-15, 0.8])
        evaluated = DataPart(
            "validation", pd.DataFrame({"amount": [1., 2., 3., 4.]}),
            np.array([0, 1, 0, 1]), np.array([101, 102, 103, 104]),
        )
        expected_predictions = (scores >= threshold).astype(np.int8)
        # This fixture must distinguish the former six-decimal export behaviour.
        self.assertFalse(np.array_equal(np.round(scores, 6) >= threshold, expected_predictions))
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(run, "plot_confusion") as plot:
                result = run.write_result("lightgbm-precision", scores, evaluated, threshold,
                                          directory, {"route": "lightgbm"}, variant="optimized")
            plot.assert_called_once()
            saved = pd.read_csv(Path(directory) / "predictions.csv", float_precision="round_trip")
            payload = json.loads((Path(directory) / "metrics.json").read_text(encoding="utf-8"))

        np.testing.assert_array_equal(saved["score"].to_numpy(), scores)
        np.testing.assert_array_equal(saved["y_pred"].to_numpy(), expected_predictions)
        np.testing.assert_array_equal((saved["score"].to_numpy() >= threshold).astype(np.int8),
                                      expected_predictions)
        np.testing.assert_array_equal(saved["id"].to_numpy(), evaluated.ids)
        np.testing.assert_array_equal(saved["y_true"].to_numpy(), evaluated.target)
        self.assertEqual(payload["threshold"], threshold)
        self.assertEqual(payload["metrics"]["threshold"], threshold)
        self.assertEqual(result.threshold, threshold)


if __name__ == "__main__":
    unittest.main()
