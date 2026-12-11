"""Binary evaluation with phishing as the positive class."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.config import LEGITIMATE, MODEL_NAMES, PHISHING


def binary_metrics(actual, predicted: np.ndarray) -> dict[str, float | int]:
    """Measure quality on predicted labels and return fixed-order error counts."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, average="binary", pos_label=PHISHING, zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[LEGITIMATE, PHISHING]).ravel()
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def similarity_metrics(predictions: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Describe performance above and below the training-neighbor threshold."""
    groups = predictions["max_train_cosine"].ge(threshold)
    records = []
    for close_neighbor, rows in predictions.groupby(groups):
        for model_id in MODEL_NAMES:
            records.append({
                "close_training_neighbor": bool(close_neighbor),
                "test_rows": len(rows),
                "model_id": model_id,
                **binary_metrics(rows["actual_label"], rows[model_id]),
            })
    return pd.DataFrame(records)
