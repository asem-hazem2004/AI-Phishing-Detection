"""Paths, label definitions, and fixed experiment settings."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "dataset" / "spaphish_v5_sanitized.csv"
ENGLISH_DATASET_PATH = ROOT / "dataset" / "english_validation_v3_sanitized.csv"
ENGLISH_METADATA_PATH = ROOT / "dataset" / "english_validation_v3_metadata.json"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
GROUPED_MODELS_DIR = MODELS_DIR / "grouped"
GROUPED_RESULTS_DIR = RESULTS_DIR / "grouped"
LANGUAGES = {"es": "Spanish", "en": "English"}
BASELINE_RUN_ID = "20261129T160501Z-9ff9db7b"

LEGITIMATE = 0
PHISHING = 1
CLASS_NAMES = {LEGITIMATE: "Legitimate", PHISHING: "Potential Phishing"}
DATA_LABELS = ("Legitimate", "Phishing")
MODEL_NAMES = {
    "naive_bayes": "Multinomial Naive Bayes",
    "logistic_regression": "Logistic Regression",
    "linear_svc": "Linear SVM (LinearSVC)",
}
SCORE_NAMES = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-score"}

DATASET_NAME = "SpaPhish v5"
DATASET_URL = "https://data.mendeley.com/datasets/hz2d6gz7pc/5"
DATASET_DOI = "10.17632/hz2d6gz7pc.5"
DATASET_LICENSE = "CC BY 4.0"
ENGLISH_DATASET_NAME = "Phishing Validation Emails v3"
ENGLISH_DATASET_URL = "https://zenodo.org/records/23954793"
ENGLISH_DATASET_DOI = "10.5281/zenodo.23954793"
RANDOM_STATE = 42
TEST_FRACTION = 0.2
CV_FOLDS = 5
MAX_EMAIL_CHARS = 100_000
