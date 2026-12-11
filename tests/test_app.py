import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.artifacts import read_latest_run
from src.config import DATASET_PATH, MODEL_NAMES, RESULTS_DIR, ROOT


class StreamlitTests(unittest.TestCase):
    def start_app(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=25).run()
        self.assertFalse(app.exception)
        return app

    def start_with_model(self):
        app = self.start_app()
        if app.button[0].disabled:
            self.skipTest("Local Spanish model bundle is required.")
        return app

    def test_app_starts_and_renders_the_dashboard(self):
        app = self.start_app()
        self.assertEqual(app.title[0].value, "AI-Based Phishing Email Detection System")
        self.assertEqual(
            [tab.label for tab in app.tabs], ["Analyze email", "Model performance", "Dataset", "Safety & limitations"]
        )
        self.assertEqual(app.selectbox(key="email_model").options, list(MODEL_NAMES.values()))
        self.assertEqual(len(app.dataframe), 2)

    def test_empty_input_shows_guidance(self):
        app = self.start_with_model()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.info[0].value, "Enter the text of an email before analyzing it.")

    def test_analyze_submits_to_each_saved_model(self):
        app = self.start_with_model()
        message = "Hola equipo, confirmo la reunión del proyecto el jueves. Revisaremos las notas y el calendario."
        for model_id in MODEL_NAMES:
            with self.subTest(model=model_id):
                app.selectbox(key="email_model").select(model_id)
                app.text_area(key="email_text").set_value(message)
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertEqual(app.success[0].value, "Legitimate")

    def test_analyze_shows_the_potential_phishing_label(self):
        if not DATASET_PATH.is_file():
            self.skipTest("Local Spanish corpus is required.")
        app = self.start_with_model()
        predictions = pd.read_csv(RESULTS_DIR / read_latest_run() / "test_predictions.csv")
        matched = predictions.loc[predictions["actual_label"].eq(1) & predictions["linear_svc"].eq(1)]
        row_index = int(matched.iloc[0]["row_number"]) - 1
        sanitized_text = pd.read_csv(DATASET_PATH)["text"].iloc[row_index]

        app.selectbox(key="email_model").select("linear_svc")
        app.text_area(key="email_text").set_value(sanitized_text)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.warning[0].value, "Potential Phishing")

    def test_research_views_work_with_models_kept_local(self):
        with TemporaryDirectory() as directory, patch(
            "src.study_dashboard.GROUPED_MODELS_DIR", Path(directory),
        ), patch("src.study_dashboard.MODELS_DIR", Path(directory)):
            app = self.start_app()
        self.assertTrue(app.button[0].disabled)
        self.assertTrue(any("train local classifiers" in message.value for message in app.info))
        self.assertTrue(any("Model comparison" in message.value for message in app.markdown))

    def test_missing_artifacts_display_the_training_command(self):
        with patch("src.artifacts.read_latest_run", side_effect=FileNotFoundError):
            app = self.start_app()
        self.assertIn("-m src.train", app.code[0].value)
