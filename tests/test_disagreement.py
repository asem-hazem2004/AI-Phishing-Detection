import csv
import json
import re
import unittest
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.artifacts import read_latest_run
from src.config import DATASET_PATH, DATA_LABELS, ENGLISH_DATASET_PATH, GROUPED_RESULTS_DIR, LANGUAGES, MODEL_NAMES, ROOT
from src.dashboard_charts import MODEL_COLORS, comparison_chart
from src.disagreement import (
    MAJORITY_VOTE,
    SAMPLE_SEED,
    SAMPLE_SIZE,
    RecordFilters,
    analyze_predictions,
    filter_records,
    read_disagreement_study,
    sample_records,
)
from src.disagreement_charts import (
    CLASSIFIER_COLORS,
    CLASSIFIER_NAMES,
    agreement_by_label_chart,
    agreement_donut,
    correctness_chart,
    error_chart,
    language_agreement_chart,
    language_f1_chart,
    pairwise_heatmap,
)
from src.email_previews import SPANISH_SUBJECTS, describe_email, read_spanish_subjects, redacted_subject
from src.prepare_preview_subjects import build_subjects
from src.text import normalize_text

_DATASETS = {"es": DATASET_PATH, "en": ENGLISH_DATASET_PATH}


class AgreementCalculationTests(unittest.TestCase):
    def setUp(self):
        self.predictions = pd.DataFrame(
            [
                (1, 0, 1, 0, 0, 0, 0),
                (2, 1, 1, 0, 1, 1, 1),
                (3, 2, 1, 1, 1, 0, 0),
                (4, 3, 2, 0, 0, 1, 0),
                (5, 4, 2, 1, 1, 1, 1),
                (6, 5, 2, 1, 1, 0, 1),
            ],
            columns=["row_number", "group_id", "fold", "actual_label", *MODEL_NAMES],
        )

    def test_counts_and_vote_metrics_on_known_binary_predictions(self):
        analysis = analyze_predictions(self.predictions)
        self.assertEqual((analysis.total, analysis.unanimous, analysis.disagreements), (6, 3, 3))
        self.assertEqual(analysis.correctness.to_dict(), {0: 1, 1: 1, 2: 2, 3: 2})
        self.assertEqual(analysis.agreement_by_label.to_numpy().tolist(), [[2, 1], [1, 2]])
        self.assertEqual(analysis.pairwise_counts.to_numpy().tolist(), [[6, 3, 5], [3, 6, 4], [5, 4, 6]])
        self.assertEqual(analysis.records[MAJORITY_VOTE].tolist(), [0, 1, 0, 0, 1, 1])
        self.assertEqual(
            analysis.scores.loc[MAJORITY_VOTE].to_dict(),
            {"accuracy": 4 / 6, "precision": 2 / 3, "recall": 2 / 3, "f1": 2 / 3,
             "tn": 2, "fp": 1, "fn": 1, "tp": 2},
        )

    def test_rejects_invalid_labels_and_duplicate_record_ids(self):
        wrong_label = self.predictions.assign(logistic_regression=2)
        repeated_id = pd.concat([self.predictions, self.predictions.iloc[[0]]])
        for invalid in (wrong_label, repeated_id):
            with self.assertRaises(ValueError):
                analyze_predictions(invalid)

    def test_filters_and_sampling_with_fewer_than_ten_matches(self):
        records = analyze_predictions(self.predictions).records
        subset = filter_records(records, False, RecordFilters(
            actual=1, correct_count=2, classifier="logistic_regression", classifier_correct=False, record_id=" 6 ",
        ))
        self.assertEqual(sample_records(subset)["row_number"].tolist(), [6])
        self.assertTrue(filter_records(records, True, RecordFilters(correct_count=1)).empty)
        self.assertTrue(filter_records(records, False, RecordFilters(record_id="16")).empty)
        self.assertTrue(sample_records(records.iloc[0:0]).empty)
        self.assertEqual(set(sample_records(records)["row_number"]), set(records["row_number"]))

    def test_legitimate_excerpt_preserves_words_and_removes_private_content(self):
        input_text = (
            "Dear Rose, your account update is available. The team meeting has moved to next week. "
            "Alice Qwerty, 004321, alice@example.invalid. Please review the updated agenda and meeting notes."
        )
        text = normalize_text(input_text)
        preview = describe_email(text, "en", 0)
        self.assertIsNone(preview.summary)
        self.assertIn("meeting has moved to next week", preview.excerpt)
        self.assertIn("updated agenda and meeting notes", preview.excerpt)
        self.assertEqual(preview.statistics.words, len(text.split()))
        self.assertEqual(preview.statistics.characters, len(text))
        self.assertEqual(preview.statistics.unique_words, len(set(text.split())))
        self.assertAlmostEqual(preview.statistics.average_word_length, sum(map(len, text.split())) / len(text.split()))
        for private in ("rose", "qwerty", "alice", "004321", "@", "example.invalid"):
            self.assertNotIn(private, preview.excerpt)

    def test_phishing_summary_explains_observed_cues_without_quoting(self):
        text = normalize_text("Urgent account notice. Verify your identity immediately at https://host.invalid/xyz.")
        preview = describe_email(text, "en", 1)
        self.assertIsNone(preview.excerpt)
        self.assertIn("account access", preview.summary)
        self.assertTrue(any("time pressure" in item for item in preview.indicators))
        self.assertTrue(any("sensitive information" in item for item in preview.indicators))
        self.assertNotIn("verify your identity", preview.summary.lower())
        self.assertNotIn("host", preview.summary.lower())
        spanish = describe_email(normalize_text("Aviso urgente. Verifique su identidad de inmediato."), "es", 1)
        self.assertTrue(any("sensitive information" in item for item in spanish.indicators))
        self.assertIsNone(spanish.excerpt)

    def test_hides_isolated_words_when_no_readable_excerpt_exists(self):
        preview = describe_email("message", "en", 0)
        self.assertIsNone(preview.excerpt)
        self.assertIsNone(preview.summary)
        self.assertEqual((preview.statistics.words, preview.statistics.characters), (1, 7))

    def test_subject_redaction_and_release_alignment(self):
        self.assertEqual(redacted_subject("Agenda de la reunión", "es", 0), "agenda de la reunión")
        subject = redacted_subject("Cita con Alicia Pérez https://host.invalid/xyz", "es", 0)
        self.assertIn("cita", subject)
        self.assertNotIn("alicia", subject)
        self.assertNotIn("host", subject)
        release = (
            "Subject,Body,Label\nAgenda de la reunión,materiales para los estudiantes,0\n"
            "Aviso de seguridad,tiempo limitado,1\n"
        ).encode()
        archive = (
            "text,label\nagenda de la reunión materiales para los estudiantes,0\n"
            "aviso de seguridad tiempo limitado,1\n"
        ).encode()
        self.assertEqual(build_subjects(release, archive)["subjects"]["1"], "agenda de la reunión")
        with self.assertRaises(ValueError):
            build_subjects(release, archive.replace(b",0", b",1", 1))


class ArchivedDisagreementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs, cls.studies, cls.saved = {}, {}, {}
        for language, dataset in _DATASETS.items():
            root = GROUPED_RESULTS_DIR / language
            run = root / read_latest_run(root)
            cls.runs[language] = run
            cls.studies[language] = read_disagreement_study(language, run, dataset)
            with (run / "cv_predictions.csv").open(encoding="utf-8", newline="") as source:
                cls.saved[language] = {
                    int(row["row_number"]): {col: int(value) for col, value in row.items()}
                    for row in csv.DictReader(source)
                }

    def test_archive_totals_pairs_and_all_scores_match_a_direct_tally(self):
        for language, study in self.studies.items():
            with self.subTest(language=language):
                analysis = study.analysis
                archived = self.saved[language]
                correct_counts, class_counts, pairs = Counter(), Counter(), Counter()
                errors = {model: Counter() for model in CLASSIFIER_NAMES}
                for row in archived.values():
                    actual = row["actual_label"]
                    votes = {key: row[key] for key in MODEL_NAMES}
                    count = sum(value == actual for value in votes.values())
                    agreement = len(set(votes.values())) == 1
                    correct_counts[count] += 1
                    class_counts[actual, agreement] += 1
                    for first, second in combinations(MODEL_NAMES, 2):
                        pairs[first, second] += votes[first] == votes[second]
                    votes[MAJORITY_VOTE] = Counter(votes.values()).most_common(1)[0][0]
                    for key, label in votes.items():
                        errors[key][actual, label] += 1
                self.assertEqual(analysis.total, len(archived))
                self.assertEqual(analysis.unanimous, sum(class_counts[label, True] for label in (0, 1)))
                self.assertEqual(analysis.disagreements, sum(class_counts[label, False] for label in (0, 1)))
                for count in range(4):
                    self.assertEqual(analysis.correctness[count], correct_counts[count])
                for (label, agreement), count in class_counts.items():
                    self.assertEqual(analysis.agreement_by_label.at[label, agreement], count)
                for (first, second), count in pairs.items():
                    self.assertEqual(analysis.pairwise_counts.at[first, second], count)
                    self.assertEqual(analysis.pairwise_counts.at[second, first], count)
                for key, counts in errors.items():
                    tn, fp, fn, tp = (counts[0, 0], counts[0, 1], counts[1, 0], counts[1, 1])
                    expected = {
                        "tn": tn, "fp": fp, "fn": fn, "tp": tp, "accuracy": (tp + tn) / len(archived),
                        "precision": tp / (tp + fp), "recall": tp / (tp + fn), "f1": 2 * tp / (2 * tp + fp + fn),
                    }
                    for metric, value in expected.items():
                        self.assertAlmostEqual(analysis.scores.at[key, metric], value)

    def test_default_samples_have_ten_records_and_maximize_available_patterns(self):
        if not all(path.is_file() for path in _DATASETS.values()):
            self.skipTest("Local email corpora are required to compare original text.")
        for language, study in self.studies.items():
            self.assertIsNotNone(study.previews)
            source = pd.read_csv(_DATASETS[language], usecols=["text"], keep_default_na=False)
            for unanimous in (True, False):
                with self.subTest(language=language, unanimous=unanimous):
                    eligible = filter_records(study.analysis.records, unanimous, RecordFilters())
                    original = sample_records(eligible, SAMPLE_SEED, previews=study.previews)
                    reordered = sample_records(eligible.iloc[::-1], SAMPLE_SEED, previews=study.previews)
                    refreshed = sample_records(eligible, SAMPLE_SEED + 1, previews=study.previews)
                    self.assertEqual(original["row_number"].tolist(), reordered["row_number"].tolist())
                    self.assertNotEqual(original["row_number"].tolist(), refreshed["row_number"].tolist())
                    self.assertEqual(original["row_number"].nunique(), SAMPLE_SIZE)
                    self.assertEqual(set(original["actual_label"]), {0, 1})
                    self.assertEqual(set(original["correctness_pattern"]), set(eligible["correctness_pattern"]))
                    for row in original.itertuples(index=False):
                        saved = self.saved[language][row.row_number]
                        self.assertEqual((row.fold, row.actual_label), (saved["fold"], saved["actual_label"]))
                        self.assertEqual({model: getattr(row, model) for model in MODEL_NAMES},
                                         {model: saved[model] for model in MODEL_NAMES})
                        self.assertEqual(len(set(saved[model] for model in MODEL_NAMES)) == 1, unanimous)
                        preview = study.previews[row.row_number]
                        archived = normalize_text(source.iloc[row.row_number - 1]["text"])
                        self.assertEqual(preview.statistics.words, len(archived.split()))
                        self.assertEqual(preview.statistics.characters, len(archived))
                        if saved["actual_label"] == 0:
                            self.assertTrue(preview.excerpt)
                            self.assertIsNone(preview.summary)
                            self.assertTrue(all(ch.isalpha() or ch in " …" for ch in preview.excerpt))
                            archived_words = iter(archived.split())
                            self.assertTrue(all(any(word == original_word for original_word in archived_words)
                                                for word in preview.excerpt.split() if word != "…"))
                        else:
                            self.assertTrue(preview.summary)
                            self.assertIsNone(preview.excerpt)

    def test_missing_or_changed_derivative_suppresses_previews_without_losing_metrics(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "unverified.csv"
            study = read_disagreement_study("es", self.runs["es"], path)
            self.assertIsNone(study.previews)
            self.assertEqual(study.analysis.total, len(self.saved["es"]))
            self.assertEqual(study.subjects, self.studies["es"].subjects)
            if DATASET_PATH.is_file():
                contents = DATASET_PATH.read_bytes().replace(b"text,label", b'"text",label', 1)
            else:
                contents = b"text,label\nmeeting notes,0\n"
            path.write_bytes(contents)
            study = read_disagreement_study("es", self.runs["es"], path)
            self.assertIsNone(study.previews)
            self.assertEqual(study.analysis.total, len(self.saved["es"]))

    def test_verified_spanish_subjects_and_english_body_only_metadata(self):
        experiment = json.loads((self.runs["es"] / "experiment.json").read_text(encoding="utf-8"))
        subjects = read_spanish_subjects(experiment["dataset"]["sha256"])
        self.assertTrue(SPANISH_SUBJECTS.is_file())
        self.assertGreater(len(subjects), 500)
        self.assertEqual(read_spanish_subjects("other-dataset"), {})
        self.assertEqual(self.studies["es"].subjects, subjects)
        self.assertEqual(self.studies["en"].subjects, {})
        for study in self.studies.values():
            for row_id, preview in (study.previews or {}).items():
                self.assertEqual(preview.subject, study.subjects.get(row_id))

    def test_chart_values_use_archived_counts_and_consistent_model_colors(self):
        analyses = {language: study.analysis for language, study in self.studies.items()}
        for analysis in analyses.values():
            self.assertEqual(tuple(agreement_donut(analysis).data[0].values), (analysis.unanimous, analysis.disagreements))
            self.assertEqual(pairwise_heatmap(analysis).data[0].z.tolist(),
                             (analysis.pairwise_counts / analysis.total).to_numpy().tolist())
            self.assertEqual(tuple(correctness_chart(analysis).data[0].x), tuple(analysis.correctness.loc[[3, 2, 1, 0]]))
            counts = analysis.agreement_by_label
            tooltip_counts = agreement_by_label_chart(analysis).data[0].customdata
            self.assertEqual(
                [tuple(row) for row in tooltip_counts], list(zip(counts[True], counts.sum(axis=1), strict=True)),
            )
            scores = comparison_chart(analysis.scores.reset_index(), models=CLASSIFIER_NAMES, colors=CLASSIFIER_COLORS)
            for model, score, error in zip(CLASSIFIER_NAMES, scores.data, error_chart(analysis).data, strict=True):
                self.assertEqual(tuple(score.x), tuple(analysis.scores.loc[model, ["accuracy", "precision", "recall", "f1"]]))
                self.assertEqual(tuple(error.x), tuple(analysis.scores.loc[model, ["fp", "fn"]]))
                self.assertEqual(score.marker.color, error.marker.color)
                self.assertEqual(score.marker.color, MODEL_COLORS.get(model, CLASSIFIER_COLORS[model]))
        self.assertEqual(tuple(language_agreement_chart(analyses).data[0].x),
                         tuple(item.unanimous / item.total for item in analyses.values()))
        self.assertEqual(tuple(language_f1_chart(analyses).data[-1].x),
                         tuple(item.scores.at[MAJORITY_VOTE, "f1"] for item in analyses.values()))

    def _open_explorer(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        app.switch_page("src/disagreement_page.py").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Model Disagreement Analysis")
        app.session_state["analysis-tabs"] = "Email explorer"
        app.run()
        self.assertFalse(app.exception)
        return app

    def test_all_forty_rendered_cards_match_the_saved_predictions_and_previews(self):
        app = self._open_explorer()
        seen = set()
        for language, study in self.studies.items():
            app.segmented_control(key="disagreement_language").set_value(language).run()
            for group, tab in (("agree", "All Models Agree"), ("split", "Models Disagree")):
                with self.subTest(language=language, tab=tab):
                    app.session_state["case-agreement-tab"] = tab
                    app.run()
                    for page in range(2):
                        prefix = f"case-{language}-{group}"
                        app.button(key=f"{prefix}-expand").click().run()
                        self.assertFalse(app.exception)
                        self.assertEqual(len(app.expander), 5)
                        for card in app.expander:
                            record_id = int(card.key.rsplit("-", 1)[1])
                            self.assertNotIn((language, record_id), seen)
                            seen.add((language, record_id))
                            saved = self.saved[language][record_id]
                            label = saved["actual_label"]
                            votes = [saved[model] for model in MODEL_NAMES]
                            count = sum(value == label for value in votes)
                            self.assertIn(f"{count}/3 correct", card.label)
                            self.assertIn(DATA_LABELS[label], card.label)
                            self.assertIn(f"{LANGUAGES[language]} · Test fold {saved['fold']}", card.caption[0].value)
                            preview = (study.previews or {}).get(record_id)
                            blocks = [item.proto.body for item in card.get("html")]
                            if preview is not None:
                                self.assertEqual(card.text[0].value, preview.excerpt or preview.summary)
                                self.assertEqual(card.toggle[0].label, "Show email characteristics")
                                self.assertTrue(any("<dt>Words</dt>" in body and "<dt>Characters</dt>" in body for body in blocks))
                                expected_kind = "Generated safety summary" if label else "Redacted original excerpt"
                                self.assertTrue(any(expected_kind in body for body in blocks))
                            else:
                                self.assertFalse(card.text)
                                self.assertTrue(any("matching local corpus" in note.value for note in card.caption))
                            subject = next(body for body in blocks if "case-subject" in body)
                            if record_id in study.subjects:
                                self.assertIn(study.subjects[record_id], subject)
                            elif language == "en":
                                self.assertIn("email bodies only", subject)
                            markup = next(body for body in blocks if "case-prediction-grid" in body)
                            displayed = re.findall(
                                r'data-correct="(true|false)"><div class="case-model-name">([^<]+)</div><strong>([^<]+)</strong>',
                                markup,
                            )
                            self.assertEqual(displayed, [(str(value == label).lower(), name, DATA_LABELS[value])
                                                         for value, name in zip(votes, MODEL_NAMES.values(), strict=True)])
                            vote = Counter(votes).most_common(1)[0][0]
                            message = card.markdown[-1].value
                            self.assertIn(f"**Majority vote** · {DATA_LABELS[vote]} · {'Correct' if vote == label else 'Incorrect'}",
                                          message)
                            self.assertIn("**Unanimous**" if group == "agree" else "**Disagreement**", message)
                        if page == 0:
                            app.button(key=f"{prefix}-next").click().run()
                        else:
                            self.assertTrue(app.button(key=f"{prefix}-next").disabled)
        self.assertEqual(len(seen), 40)

    def test_explorer_filters_paging_reset_and_refresh(self):
        app = self._open_explorer()
        initial = [card.key for card in app.expander]
        app.button(key="case-es-agree-next").click().run()
        self.assertTrue(set(initial).isdisjoint(card.key for card in app.expander))
        app.button(key="case-es-agree-previous").click().run()
        self.assertEqual(initial, [card.key for card in app.expander])
        app.button(key="case-es-agree-refresh").click().run()
        self.assertNotEqual(initial, [card.key for card in app.expander])
        self.assertTrue(any(f"seed {SAMPLE_SEED + 1}" in caption.value for caption in app.caption))
        app.session_state["case-agreement-tab"] = "Models Disagree"
        app.run()
        source = self.studies["es"].analysis.records
        eligible = filter_records(source, False, RecordFilters(1, 1, "linear_svc"))
        record_id = int(eligible["row_number"].iloc[0])
        app.selectbox(key="case-actual").set_value(1)
        app.selectbox(key="case-correctness").set_value(1)
        app.selectbox(key="case-classifier").set_value("linear_svc")
        app.text_input(key="case-id").set_value(str(record_id)).run()
        self.assertFalse(app.exception)
        self.assertEqual([card.key for card in app.expander], [f"case-es-split-open-{record_id}"])
        self.assertTrue(any("Showing all 1 matching record" in info.value for info in app.info))
        self.assertTrue(app.button(key="case-es-split-previous").disabled)
        self.assertTrue(app.button(key="case-es-split-next").disabled)
        app.button(key="case-es-split-expand").click().run()
        self.assertTrue(any("Actual class Phishing" in note.value for note in app.expander[0].caption))
        if self.studies["es"].previews is not None:
            self.assertEqual(len(app.text), 1)
            app.toggle[0].set_value(True).run()
            self.assertTrue(any("Character count includes spaces" in element.proto.body for element in app.get("html")))
            app.toggle[0].set_value(False).run()
            self.assertFalse(any("Character count includes spaces" in element.proto.body for element in app.get("html")))
        app.button(key="case-es-split-collapse").click().run()
        self.assertFalse(app.expander[0].caption)
        self.assertFalse(app.text)
        app.segmented_control(key="case-classifier-outcome").set_value(False).run()
        self.assertEqual(len(app.expander), 0)
        self.assertTrue(any("No saved records" in info.value for info in app.info))
        next(button for button in app.button if button.label == "Reset Filters").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.expander), 5)
        self.assertEqual(app.text_input(key="case-id").value, "")


if __name__ == "__main__":
    unittest.main()
