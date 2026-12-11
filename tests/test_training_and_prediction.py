import json
import tempfile
import unittest
from pathlib import Path
from string import ascii_lowercase
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.artifacts import publish_latest_run, read_latest_run
from src.config import MAX_EMAIL_CHARS, MODEL_NAMES, RANDOM_STATE, TEST_FRACTION
from src.evaluation import binary_metrics
from src.predict import InvalidEmail, load_bundle, predict_email
from src.train import run_experiment


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        workspace = Path(directory.name)
        csv_path = workspace / "synthetic_fixture.csv"
        cls.models_dir = workspace / "models"
        cls.results_dir = workspace / "results"

        labels = np.tile([0, 1], 30)
        _, held_out = train_test_split(
            np.arange(len(labels)), test_size=TEST_FRACTION, stratify=labels, random_state=RANDOM_STATE
        )
        cls.expected_test_rows = set(held_out + 1)
        phrases = ("reunión equipo agenda proyecto calendario", "alarma urgencia credenciales cuenta bloqueo")
        texts = []
        for row_number, label in enumerate(labels):
            suffix = ascii_lowercase[row_number // 26] + ascii_lowercase[row_number % 26]
            split_word = "solopruebas" if row_number in held_out else "soloentrenamiento"
            texts.append(f"{phrases[label]} {split_word} registro{suffix}")
        pd.DataFrame({"text": texts, "label": labels}).to_csv(csv_path, index=False)

        cls.run_path = run_experiment(csv_path, cls.models_dir, cls.results_dir)
        cls.bundle = load_bundle(cls.models_dir / cls.run_path.name / "classifiers.joblib")
        cls.predictions = pd.read_csv(cls.run_path / "test_predictions.csv")

    def test_local_runs_preserve_the_archived_pointer(self):
        with tempfile.TemporaryDirectory() as directory:
            results_dir = Path(directory)
            archived = results_dir / "latest.json"
            archived_pointer = '{"run_id": "1-archive"}'
            archived.write_text(archived_pointer, encoding="utf-8")
            self.assertEqual(read_latest_run(results_dir), "1-archive")

            publish_latest_run(results_dir, "2-local")
            self.assertEqual(read_latest_run(results_dir), "2-local")
            self.assertEqual(archived.read_text(encoding="utf-8"), archived_pointer)

    def test_all_models_share_the_stratified_holdout_and_training_vocabulary(self):
        vocabulary = self.bundle["vectorizer"].vocabulary_
        self.assertIn("soloentrenamiento", vocabulary)
        self.assertNotIn("solopruebas", vocabulary)
        self.assertEqual(set(self.predictions["row_number"]), self.expected_test_rows)
        self.assertEqual(set(self.bundle["models"]), set(MODEL_NAMES))
        self.assertEqual(read_latest_run(self.results_dir), self.run_path.name)
        config = json.loads((self.run_path / "experiment.json").read_text(encoding="utf-8"))
        self.assertEqual(config["split"]["train_class_counts"], {"0": 24, "1": 24})
        self.assertEqual(config["split"]["test_class_counts"], {"0": 6, "1": 6})

    def test_saved_metrics_match_predictions_for_all_models(self):
        metrics = pd.read_csv(self.run_path / "metrics.csv").set_index("model_id")
        self.assertEqual(set(metrics.index), set(MODEL_NAMES))
        for model_id in MODEL_NAMES:
            with self.subTest(model=model_id):
                expected = binary_metrics(self.predictions["actual_label"], self.predictions[model_id])
                for key, value in expected.items():
                    self.assertAlmostEqual(metrics.loc[model_id, key], value)
                self.assertGreater(metrics.loc[model_id, "train_ms"], 0)
                self.assertGreater(metrics.loc[model_id, "predict_ms"], 0)
        audit = pd.read_csv(self.run_path / "similarity_audit.csv")
        self.assertTrue(audit.groupby("model_id")["test_rows"].sum().eq(len(self.predictions)).all())
        for chart in ("model_scores", "model_timings", "confusion_matrices", "class_distribution"):
            self.assertTrue((self.run_path / f"{chart}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_confusion_matrix_uses_phishing_as_positive_class(self):
        scores = binary_metrics([0, 0, 0, 1, 1, 1, 1], np.array([0, 0, 1, 0, 0, 0, 1]))
        self.assertEqual([scores[key] for key in ("tn", "fp", "fn", "tp")], [2, 1, 3, 1])
        self.assertAlmostEqual(scores["precision"], 0.5)
        self.assertAlmostEqual(scores["recall"], 0.25)

    def test_predicts_both_labels_locally_with_all_three_models(self):
        with patch("socket.create_connection", side_effect=AssertionError("Unexpected network call")):
            for model_id in MODEL_NAMES:
                with self.subTest(model=model_id):
                    self.assertEqual(predict_email(self.bundle, model_id, "Reunión equipo agenda proyecto"), 0)
                    message = '<p>alarma urgencia credenciales cuenta bloqueo</p> https://example.invalid'
                    self.assertEqual(predict_email(self.bundle, model_id, message), 1)

    def test_rejects_empty_unknown_and_oversized_input(self):
        texts = ("  \r\n", "https://example.invalid", "qzxwyjkpqpv", "a" * (MAX_EMAIL_CHARS + 1))
        for message in texts:
            with self.assertRaises(InvalidEmail):
                predict_email(self.bundle, "linear_svc", message)
