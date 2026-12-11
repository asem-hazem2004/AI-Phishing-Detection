import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.config import MODEL_NAMES, ROOT, SCORE_NAMES
from src.dashboard_charts import MODEL_COLORS, comparison_chart, cross_validation_chart, distribution_donut
from src.overview_page import coverage_statistics
from src.study_dashboard import read_available_runs


class MeasuredDashboardTests(unittest.TestCase):
    def test_plotly_traces_use_the_published_scores_and_class_counts(self):
        _, runs = read_available_runs()
        for language, run in runs.items():
            with self.subTest(language=language):
                by_model = run.scores.set_index("model_id")
                bars = comparison_chart(run.scores).data
                summary = pd.read_csv(run.path / "cv_summary.csv")
                points = cross_validation_chart(summary, "f1").data
                for model_id, bar, point in zip(MODEL_NAMES, bars, points, strict=True):
                    row = summary.loc[summary["model_id"].eq(model_id)].iloc[0]
                    self.assertEqual(tuple(bar.x), tuple(by_model.loc[model_id, list(SCORE_NAMES)]))
                    self.assertEqual(bar.marker.color, MODEL_COLORS[model_id])
                    self.assertEqual(point.marker.color, MODEL_COLORS[model_id])
                    self.assertEqual(point.x[0], row["f1_mean"])
                    self.assertEqual(point.error_x.array[0], row["f1_std"])
                counts = run.experiment["dataset"]["cleaned_class_counts"]
                self.assertEqual(tuple(distribution_donut(counts).data[0].values), (counts["0"], counts["1"]))

    def test_overview_displays_measured_coverage_and_changes_the_score_scope(self):
        baseline, grouped = read_available_runs()
        stats = coverage_statistics({"es": baseline, **grouped})
        self.assertEqual(stats[0].value, stats[1].value + stats[2].value)
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=25).run()
        app.switch_page("src/overview_page.py").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Research overview")
        markup = "".join(element.proto.body for element in app.get("html"))
        self.assertIn(f"{stats[0].value:,}", markup)
        app.radio(key="overview_language").set_value("en").run()
        self.assertFalse(app.exception)
        english_summary = pd.read_csv(grouped["en"].path / "cv_summary.csv")
        markup = "".join(element.proto.body for element in app.get("html"))
        self.assertIn(f"{english_summary['f1_mean'].max():.2%}", markup)
