"""Final-entry integration checks using synthetic partitions and substitute models.

No course file or real estimator is used. Temporary directories also isolate the
default relative output path, so these checks cannot create a real final result.
"""
from contextlib import chdir, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from classification.data import DataPart
from classification.experiment import classification_metrics


class FinalOutputTests(unittest.TestCase):
    @staticmethod
    def synthetic_prepared():
        parts = {
            "train": DataPart("train", pd.DataFrame({"row_id": [101, 102, 103, 104]}),
                              np.array([0, 1, 0, 1]), np.array([101, 102, 103, 104])),
            "validation": DataPart("validation", pd.DataFrame({"row_id": [201, 202, 203, 204]}),
                                   np.array([0, 1, 0, 1]), np.array([201, 202, 203, 204])),
            "test": DataPart("test", pd.DataFrame({"row_id": [301, 302, 303, 304]}),
                             np.array([0, 1, 0, 1]), np.array([301, 302, 303, 304])),
        }

        class SyntheticSplit:
            seed = 42

            def part(self, name):
                return parts[name]

            def summary(self):
                return {"seed": 42, "parts": {name: {"n_rows": len(part)}
                                               for name, part in parts.items()}}

        return SimpleNamespace(split=SyntheticSplit(), columns=None,
                               info={"input_kind": "processed_export", "source": "synthetic",
                                     "loaded_parts": list(parts), "feature_count": 1})

    def test_lightgbm_default_output_and_selected_validation_threshold(self):
        from classification import runner
        from classification.experiments.final import run

        validation_scores = np.array([0.12, 0.1234, 0.121, 0.9])
        test_scores = np.array([0.05, 0.7, 0.11, 0.8])
        prepared = self.synthetic_prepared()
        with tempfile.TemporaryDirectory() as directory, chdir(directory):
            summaries = {}
            for route in ("lightgbm",):
                with self.subTest(route=route):
                    fitted, scored = [], []

                    class FakeEstimator:
                        classes_ = [0, 1]

                        def fit(self, frame, target):
                            fitted.append(set(frame["row_id"]))
                            return self

                        def predict_proba(self, frame):
                            ids = set(frame["row_id"])
                            scored.append(ids)
                            if ids == set(prepared.split.part("validation").ids):
                                scores = validation_scores
                            elif ids == set(prepared.split.part("test").ids):
                                scores = test_scores
                            else:
                                raise AssertionError("final scored an unexpected partition")
                            return np.column_stack([1 - scores, scores])

                    argv = ["classification.experiments.final.run", "--route", route,
                            "--processed-dir", "must-not-open-course-data"]
                    with patch("sys.argv", argv), \
                            patch.object(run, "_prepare", return_value=prepared), \
                            patch.object(run, "_build", side_effect=lambda *a, **k: FakeEstimator()), \
                            patch.object(runner, "plot_confusion"), \
                            patch.object(run, "plot_confusion", create=True), \
                            redirect_stdout(io.StringIO()):
                        run.main()

                    output = Path("outputs/final") / route
                    summary_path = output / "summary.json"
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                    metrics = json.loads((output / "validation/metrics.json").read_text(encoding="utf-8"))
                    predictions = pd.read_csv(output / "validation/predictions.csv",
                                              float_precision="round_trip")
                    self.assertEqual(summary["threshold_from_validation"], 0.1234)
                    self.assertEqual(metrics["threshold"], 0.1234)
                    np.testing.assert_array_equal(predictions["score"].to_numpy(), validation_scores)
                    np.testing.assert_array_equal(predictions["y_pred"].to_numpy(),
                                                  (validation_scores >= 0.1234).astype(np.int8))
                    recomputed = classification_metrics(predictions["y_true"], predictions["score"],
                                                        threshold=0.1234)
                    self.assertEqual(metrics["metrics"], recomputed)
                    self.assertEqual(summary["validation"], recomputed)
                    self.assertEqual(summary["validation_f1_at_threshold"], recomputed["f1"])
                    self.assertEqual(fitted, [{101, 102, 103, 104},
                                              {101, 102, 103, 104, 201, 202, 203, 204}])
                    self.assertEqual(scored, [{201, 202, 203, 204}, {301, 302, 303, 304}])
                    summaries[route] = summary_path.read_bytes()

            self.assertFalse(Path("outputs/final/summary.json").exists())
            for route, content in summaries.items():
                self.assertEqual((Path("outputs/final") / route / "summary.json").read_bytes(), content)

    def test_existing_lightgbm_results_are_rejected_before_loading_or_fitting(self):
        from classification.experiments.final import run

        for route in ("lightgbm",):
            for artifact in ("summary.json", "test/metrics.json"):
                with self.subTest(route=route, artifact=artifact), \
                        tempfile.TemporaryDirectory() as directory, chdir(directory):
                    existing = Path("outputs/final") / route / artifact
                    existing.parent.mkdir(parents=True)
                    sentinel = b"existing final result must remain unchanged\n"
                    existing.write_bytes(sentinel)
                    argv = ["classification.experiments.final.run", "--route", route]
                    with patch("sys.argv", argv), \
                            patch.object(run, "_prepare", side_effect=AssertionError("loader called")) as loader, \
                            patch.object(run, "_build", side_effect=AssertionError("model built")) as builder, \
                            redirect_stderr(io.StringIO()):
                        with self.assertRaises(SystemExit) as error:
                            run.main()
                    self.assertEqual(error.exception.code, 2)
                    loader.assert_not_called()
                    builder.assert_not_called()
                    self.assertEqual(existing.read_bytes(), sentinel)

    def test_non_lightgbm_output_root_is_unchanged(self):
        from classification.experiments.final.run import _output_directory

        root = Path("outputs/final")
        self.assertEqual(_output_directory(root, "lightgbm"), root / "lightgbm")
        self.assertEqual(_output_directory(root, "logistic"), root)


if __name__ == "__main__":
    unittest.main()
