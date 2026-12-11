import unittest

from streamlit.testing.v1 import AppTest

from src.config import MODEL_NAMES, ROOT


class BilingualAppTests(unittest.TestCase):
    def start(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=25).run()
        self.assertFalse(app.exception)
        return app

    def test_english_supports_all_models_and_cv(self):
        app = self.start()
        app.radio(key="study_language").set_value("en").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio(key="evaluation_en").value, "Cross-validation")
        self.assertTrue(any(heading.value == "Stratified 5-fold cross-validation" for heading in app.subheader))

        if app.button[0].disabled:
            self.skipTest("Local English model bundle is required.")
        app.checkbox(key="all_models").check()
        app.text_area(key="email_text").set_value("Please review the minutes and agenda for the team meeting.")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.success) + len(app.warning), len(MODEL_NAMES))
        self.assertTrue(any(heading.value == "English model predictions" for heading in app.subheader))

    def test_spanish_performance_tabs_and_comparison_data(self):
        app = self.start()
        table = app.dataframe[-1].value
        self.assertEqual(set(table["Language"]), {"Spanish", "English"})
        app.radio(key="evaluation_es").set_value("Cross-validation").run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Original holdout" in table.value.columns for table in app.dataframe))
        app.radio(key="evaluation_es").set_value("Original Spanish baseline").run()
        self.assertFalse(app.exception)
        self.assertTrue(any(heading.value == "Original held-out test results" for heading in app.subheader))

    def test_about_page(self):
        app = self.start().switch_page("src/about_page.py").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "About the Project")
        headings = {heading.value for heading in app.subheader}
        self.assertTrue({"Research problem", "Research question", "Research objectives", "Research methodology",
                         "Machine learning algorithms", "Technologies used", "Scientific contributions",
                         "Limitations and future work"} <= headings)
