from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

from prueba_PCA2.data_loader import load_official_split, prepare_features_and_targets
from prueba_PCA2.dimensionality_reduction import fit_full_pca, project_to_components, reconstruction_error_percent
from prueba_PCA2.evaluation import binary_metrics, choose_threshold, multiclass_metrics
from prueba_PCA2.preprocessing import build_preprocessor


class DataLoadingTests(unittest.TestCase):
    def test_swapped_official_filenames_are_assigned_by_row_count(self):
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            pd.DataFrame({"id": [1], "label": [0], "attack_cat": ["Normal"], "amount": [1]}).to_csv(
                data_dir / "UNSW_NB15_training-set.csv", index=False
            )
            pd.DataFrame({"id": [1, 2], "label": [0, 1], "attack_cat": ["Normal", "Generic"], "amount": [2, 3]}).to_csv(
                data_dir / "UNSW_NB15_testing-set.csv", index=False
            )
            with patch("prueba_PCA2.data_loader.OFFICIAL_TRAIN_ROWS", 2), patch(
                "prueba_PCA2.data_loader.OFFICIAL_TEST_ROWS", 1
            ):
                training, testing, metadata = load_official_split(data_dir)
            self.assertEqual(len(training), 2)
            self.assertEqual(len(testing), 1)
            self.assertTrue(metadata["input_files_swapped_by_row_count"])

    def test_targets_and_identifiers_are_not_features(self):
        frame = pd.DataFrame(
            {
                "id": [1, 2, 3, 4],
                "label": [0, 1, 1, 0],
                "attack_cat": ["Normal", "Generic", "DoS", "Normal"],
                "numeric": [1.0, 2.0, np.inf, 4.0],
                "nominal": ["tcp", "udp", "tcp", "tcp"],
                "constant": [7, 7, 7, 7],
            }
        )
        X_train, _, y_binary, _, y_multi, _, metadata = prepare_features_and_targets(frame, frame.copy())
        self.assertNotIn("id", X_train.columns)
        self.assertNotIn("label", X_train.columns)
        self.assertNotIn("attack_cat", X_train.columns)
        self.assertNotIn("constant", X_train.columns)
        self.assertTrue(np.isnan(X_train["numeric"].iloc[2]))
        self.assertEqual(y_binary.tolist(), [0, 1, 1, 0])
        self.assertEqual(y_multi.tolist(), ["Normal", "Generic", "DoS", "Normal"])
        self.assertEqual(metadata["raw_predictor_count"], 2)


class PreprocessingAndPcaTests(unittest.TestCase):
    def test_one_hot_ignores_unseen_categories_and_keeps_sparse_matrix(self):
        train = pd.DataFrame({"size": np.array([1, 2, 3, 4], dtype=np.float32), "proto": ["tcp", "udp", "tcp", "udp"]})
        test = pd.DataFrame({"size": np.array([5], dtype=np.float32), "proto": ["new-protocol"]})
        preprocessor = build_preprocessor(["size"], ["proto"])
        encoded_train = preprocessor.fit_transform(train)
        encoded_test = preprocessor.transform(test)
        self.assertTrue(sparse.issparse(encoded_train))
        self.assertEqual(encoded_test.shape[1], encoded_train.shape[1])
        self.assertTrue(np.isfinite(encoded_test.data).all())

    def test_pca_projection_and_reconstruction_error(self):
        values = np.array([[0, 1], [1, 0], [2, 1], [3, 0], [4, 1], [5, 0]], dtype=np.float32)
        pca = fit_full_pca(values, random_state=7)
        projected = project_to_components(values, pca, 1)
        error = reconstruction_error_percent(values, pca, projected, 1)
        self.assertEqual(projected.shape, (6, 1))
        self.assertGreaterEqual(error, 0)
        self.assertLessEqual(error, 100)


class SecurityMetricsTests(unittest.TestCase):
    def test_binary_far_uses_false_positive_rate(self):
        metrics, matrix = binary_metrics([0, 0, 1, 1], [1, 0, 1, 0], 0.5)
        self.assertEqual(metrics["false_positives"], 1)
        self.assertEqual(metrics["false_negatives"], 1)
        self.assertEqual(metrics["far_pct"], 50.0)
        self.assertEqual(matrix.tolist(), [[1, 1], [1, 1]])

    def test_multiclass_far_is_one_vs_rest_and_threshold_uses_constraint(self):
        metrics, _, per_class = multiclass_metrics(
            ["Normal", "Normal", "Generic", "Generic"],
            ["Generic", "Normal", "Generic", "Normal"],
        )
        generic = next(row for row in per_class if row["class"] == "Generic")
        self.assertEqual(generic["far_ovr_pct"], 50.0)
        self.assertIn("far_ovr_macro_pct", metrics)
        threshold, _ = choose_threshold([0, 0, 1, 1], np.array([0.1, 0.4, 0.6, 0.9]), max_far=0.0)
        self.assertGreaterEqual(threshold, 0.4)


if __name__ == "__main__":
    unittest.main()