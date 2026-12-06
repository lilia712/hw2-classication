"""Fixed-model threshold diagnostics must stay on the processed train/validation data."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from classification.data import DataPart
from classification.experiment import classification_metrics


class RobustnessInputTests(unittest.TestCase):
    def test_lightgbm_fits_once_on_train_and_only_diagnoses_validation_thresholds(self):
        from classification.experiments.robustness import run
        from classification.experiments.lightgbm import model

        train = DataPart("train", pd.DataFrame({"amount": [1., 2., 3., 4.]}, dtype=np.float32),
                         np.array([0, 1, 0, 1]), np.array([101, 102, 103, 104]))
        validation = DataPart(
            "validation", pd.DataFrame({"amount": [11., 12., 13., 14.]}, dtype=np.float32),
            np.array([0, 1, 0, 1]), np.array([201, 202, 203, 204]),
        )
        boundary = 0.123456212345
        scores = np.array([boundary - 2e-15, boundary, boundary - 4e-15, .8])

        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory) / "diagnostics"
            saved_summaries = {}
            for route in ("lightgbm",):
                with self.subTest(route=route):
                    accessed, fitted, predicted = [], [], []

                    class GuardedSplit:
                        def part(self, name):
                            accessed.append(name)
                            if name == "train":
                                return train
                            if name == "validation":
                                return validation
                            raise AssertionError(f"threshold diagnostics accessed forbidden part: {name}")

                    class FakeEstimator:
                        classes_ = [0, 1]

                        def fit(self, frame, target):
                            assert_frame_equal(frame, train.frame)
                            np.testing.assert_array_equal(target, train.target)
                            fitted.append(frame.copy(deep=True))
                            return self

                        def predict_proba(self, frame):
                            assert_frame_equal(frame, validation.frame)
                            predicted.append(frame.copy(deep=True))
                            return np.column_stack([1 - scores, scores])

                    frozen = {"n_estimators": 400, "num_leaves": 15, "class_weight": "balanced"}
                    builder = Mock(return_value=FakeEstimator())
                    configured = {"optimized": frozen.copy()}
                    prepared = SimpleNamespace(
                        split=GuardedSplit(), columns=None,
                        info={"source": "synthetic", "input_kind": "processed_export",
                              "loaded_parts": ["train", "validation"], "feature_count": 1},
                    )
                    argv = ["classification.experiments.robustness.run", "--route", route,
                            "--processed-dir", "must-not-open-course-data", "--output", str(output_root)]
                    with patch("sys.argv", argv), \
                            patch.object(run, "load_processed", return_value=prepared) as loader, \
                            patch.object(model, "build_model", builder), \
                            patch.object(model, "VARIANT_PARAMETERS", configured), \
                            patch.object(run, "prepare_dataset", side_effect=AssertionError("original raw route used")) as raw_loader, \
                            patch.object(run, "plot_threshold_sweep") as plot, \
                            redirect_stdout(io.StringIO()):
                        run.main()

                    loader.assert_called_once_with("must-not-open-course-data")
                    raw_loader.assert_not_called()
                    builder.assert_called_once_with(None, variant="optimized")
                    self.assertEqual(configured["optimized"], frozen)
                    self.assertEqual(set(accessed), {"train", "validation"})
                    self.assertEqual(len(fitted), 1)
                    self.assertEqual(len(predicted), 1)
                    plot.assert_called_once()
                    self.assertEqual(plot.call_args.kwargs["chosen"], boundary)

                    output = output_root / route
                    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
                    predictions = pd.read_csv(output / "predictions.csv", float_precision="round_trip")
                    curve = pd.read_csv(output / "thresholds.csv", float_precision="round_trip")
                    self.assertEqual(summary["route"], route)
                    self.assertEqual(summary["stage"], "validation")
                    self.assertEqual(summary["fit_parts"], ["train"])
                    self.assertEqual(summary["parameters"], frozen)
                    self.assertEqual(summary["input"], prepared.info)
                    self.assertIs(summary["test_evaluated"], False)
                    self.assertEqual(summary["chosen_threshold"], boundary)
                    np.testing.assert_array_equal(predictions["id"].to_numpy(), validation.ids)
                    np.testing.assert_array_equal(predictions["score"].to_numpy(), scores)
                    np.testing.assert_array_equal(predictions["y_pred"].to_numpy(),
                                                  (scores >= boundary).astype(np.int8))
                    recomputed = classification_metrics(predictions["y_true"], predictions["score"],
                                                        threshold=boundary)
                    self.assertEqual(summary["metrics"], recomputed)
                    selected_curve = curve.loc[curve["threshold"].eq(boundary)]
                    self.assertEqual(len(selected_curve), 1)
                    self.assertEqual(selected_curve.iloc[0]["f1"], recomputed["f1"])
                    saved_summaries[route] = (output / "summary.json").read_bytes()

            self.assertFalse((output_root / "summary.json").exists())
            for route, content in saved_summaries.items():
                self.assertEqual((output_root / route / "summary.json").read_bytes(), content)


if __name__ == "__main__":
    unittest.main()
