import json
import tempfile
import unittest
from pathlib import Path
from string import ascii_lowercase
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.config import CV_FOLDS, MODEL_NAMES, SCORE_NAMES
from src.evaluation import binary_metrics
from src.grouping import group_messages, merge_source_families
from src.predict import load_bundle, predict_models
from src.prepare_english import make_derivative, read_release_file, TEXT_FILE
from src.train import build_vectorizer
from src.train_grouped import run_grouped_experiment


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


class EnglishPreparationTests(unittest.TestCase):
    def setUp(self):
        self.message_csv = csv_bytes(pd.DataFrame([
            ("Weekly project update https://example.invalid/a", "Safe Email"),
            ("WEEKLY project update https://example.invalid/b", "Safe Email"),
            ("Simulated risk example", "Phishing Email"),
            ("Excluded source example", "Safe Email"),
        ], columns=["Email Text", "Email Type"]))
        self.metadata = pd.DataFrame([
            (1, "Safe Email", "generated_v3", "SAFE_A"),
            (2, "Safe Email", "generated_v3", "SAFE_B"),
            (3, "Phishing Email", "generated_v3", "PHISH_C"),
            (4, "Safe Email", "original_v1", "ORIGINAL"),
        ], columns=["record_id", "email_type", "source_category", "template_id"])

    def test_sanitizes_only_generated_messages_and_retains_opaque_groups(self):
        frame, stats = make_derivative(self.message_csv, csv_bytes(self.metadata))
        self.assertEqual(list(frame.columns), ["text", "label", "source_family"])
        self.assertEqual(frame["text"].tolist(), ["weekly project update", "weekly project update", "simulated risk example"])
        self.assertEqual(frame["source_family"].tolist(), [1, 1, 3])
        self.assertEqual(stats["sample_class_counts"], {"0": 2, "1": 1})
        self.assertEqual(stats["excluded_original_rows"], 1)

    def test_rejects_misaligned_metadata_and_unverified_file(self):
        with self.assertRaisesRegex(ValueError, "order"):
            make_derivative(self.message_csv, csv_bytes(self.metadata.iloc[::-1]))
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / TEXT_FILE).write_bytes(self.message_csv)
            with self.assertRaisesRegex(ValueError, "pinned Zenodo release"):
                read_release_file(TEXT_FILE, Path(directory))


class NearDuplicateTests(unittest.TestCase):
    def test_near_duplicate_edges_form_transitive_components(self):
        center = "apple pear melon berry banana cherry orange lemon plum lime fig date peach mango olive grape kiwi"
        words = center.split()
        variant_one = " ".join([*words[:-2], "apricot", "nectarine"])
        variant_two = " ".join(["papaya", "mulberry", *words[2:]])
        groups, pairs = group_messages([variant_one, center, variant_two, "different text elsewhere"])
        self.assertEqual(pairs, 2)
        self.assertEqual(groups.tolist(), [0, 0, 0, 3])

    def test_links_templates_before_removing_a_cross_template_duplicate(self):
        texts = ["one wording", "shared wording", "shared wording", "another wording"]
        templates = ["template-a", "template-a", "template-b", "template-b"]
        self.assertEqual(merge_source_families(texts, templates).tolist(), [1, 1, 1, 1])
        groups, pairs = group_messages(["one wording", "another wording"], ["1", "1"])
        self.assertEqual(pairs, 0)
        self.assertEqual(groups.tolist(), [0, 0])


class GroupedExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        root = Path(directory.name)
        model_root = root / "models"
        source = root / "fixture.csv"
        rows = []
        markers = [f"familyword{letter}" for letter in ascii_lowercase[:20]]
        for group_id, marker in enumerate(markers, start=1):
            label = group_id % 2
            cues = "meeting agenda schedule team" if label == 0 else "security alert account warning"
            for letter in ascii_lowercase[:4]:
                rows.append((f"{cues} {marker} sampleword{letter}", label, group_id))
        cls.markers = [row[0].split()[-2] for row in rows]
        pd.DataFrame([*rows, rows[0]], columns=["text", "label", "source_family"]).to_csv(source, index=False)

        cls.vectorizers = []

        def record_vectorizer():
            vectorizer = build_vectorizer()
            cls.vectorizers.append(vectorizer)
            return vectorizer

        with patch("src.train_grouped.build_vectorizer", side_effect=record_vectorizer):
            cls.path = run_grouped_experiment("en", source, models_dir=model_root, results_dir=root / "results")
        cls.predictions = pd.read_csv(cls.path / "cv_predictions.csv")
        cls.bundle = load_bundle(model_root / "en" / cls.path.name / "classifiers.joblib")

    def test_grouped_folds_use_fresh_training_only_vocabularies(self):
        self.assertEqual(len(self.vectorizers), CV_FOLDS)
        self.assertEqual(len({id(vectorizer) for vectorizer in self.vectorizers}), CV_FOLDS)
        self.assertEqual(len(self.predictions), len(self.markers))
        self.assertTrue(self.predictions["row_number"].is_unique)
        self.assertTrue(self.predictions.groupby("group_id")["fold"].nunique().eq(1).all())
        self.assertTrue(pd.read_csv(self.path / "folds.csv")["overlapping_groups"].eq(0).all())
        for fold, vectorizer in enumerate(self.vectorizers, start=1):
            test_rows = self.predictions.loc[self.predictions["fold"].eq(fold), "row_number"]
            held_out = {self.markers[row - 1] for row in test_rows}
            self.assertTrue(held_out.isdisjoint(vectorizer.vocabulary_))
            self.assertTrue(set(self.markers) - held_out <= set(vectorizer.vocabulary_))
        metadata = json.loads((self.path / "experiment.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["dataset"]["dropped_duplicate_rows"], 1)

    def test_cv_aggregates_match_the_fold_predictions_and_sample_sd(self):
        scores = pd.read_csv(self.path / "cv_metrics.csv")
        summary = pd.read_csv(self.path / "cv_summary.csv").set_index("model_id")
        for model in MODEL_NAMES:
            model_scores = scores.loc[scores["model_id"].eq(model)].set_index("fold")
            self.assertEqual(len(model_scores), CV_FOLDS)
            for fold, rows in self.predictions.groupby("fold"):
                measured = binary_metrics(rows["actual_label"], rows[model])
                for metric in SCORE_NAMES:
                    self.assertAlmostEqual(model_scores.loc[fold, metric], measured[metric])
            for metric in SCORE_NAMES:
                self.assertAlmostEqual(summary.loc[model, f"{metric}_mean"], model_scores[metric].mean())
                self.assertAlmostEqual(summary.loc[model, f"{metric}_std"], np.std(model_scores[metric], ddof=1))

    def test_all_models_reuse_the_same_single_email_vectorization(self):
        vectorizer = self.bundle["vectorizer"]
        with patch.object(vectorizer, "transform", wraps=vectorizer.transform) as transform:
            labels = predict_models(self.bundle, MODEL_NAMES, "Meeting agenda schedule team")
        self.assertEqual(labels, dict.fromkeys(MODEL_NAMES, 0))
        transform.assert_called_once()
