"""IDS metrics, validation-only threshold selection, and resource sampling."""

from __future__ import annotations

import threading
import time

import numpy as np
import psutil
from sklearn.metrics import confusion_matrix

from .data_loader import CLASS_LABELS


class MemorySampler:
    def __init__(self, interval_seconds: float = 0.1):
        self.interval_seconds = interval_seconds
        self.process = psutil.Process()
        self.peak_bytes = self.process.memory_info().rss
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self._stop.wait(self.interval_seconds):
            self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._stop.set()
        self._thread.join()
        self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)

    @property
    def peak_mb(self) -> float:
        return self.peak_bytes / (1024**2)


def binary_metrics(y_true, y_pred, threshold: float) -> tuple[dict, np.ndarray]:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    far = fp / (fp + tn) if fp + tn else 0.0
    accuracy = (tp + tn) / max(tn + fp + fn + tp, 1)
    return (
        {
            "accuracy_pct": accuracy * 100,
            "precision_pct": precision * 100,
            "recall_pct": recall * 100,
            "f1_pct": f1 * 100,
            "far_pct": far * 100,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
            "true_negatives": tn,
            "threshold": float(threshold),
        },
        matrix,
    )


def multiclass_metrics(y_true, y_pred) -> tuple[dict, np.ndarray, list[dict]]:
    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
    total = int(matrix.sum())
    per_class = []
    for index, label in enumerate(CLASS_LABELS):
        tp = int(matrix[index, index])
        fn = int(matrix[index, :].sum() - tp)
        fp = int(matrix[:, index].sum() - tp)
        tn = total - tp - fn - fp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        far = fp / (fp + tn) if fp + tn else 0.0
        per_class.append(
            {
                "class": label,
                "support": int(matrix[index, :].sum()),
                "precision_pct": precision * 100,
                "recall_pct": recall * 100,
                "f1_pct": f1 * 100,
                "far_ovr_pct": far * 100,
                "false_positives_ovr": fp,
                "false_negatives_ovr": fn,
            }
        )
    accuracy = float(np.trace(matrix) / total) if total else 0.0
    macro = {metric: float(np.mean([row[metric] for row in per_class])) for metric in ("precision_pct", "recall_pct", "f1_pct", "far_ovr_pct")}
    weighted = {
        metric: float(np.average([row[metric] for row in per_class], weights=[row["support"] for row in per_class]))
        for metric in ("precision_pct", "recall_pct", "f1_pct", "far_ovr_pct")
    }
    return (
        {
            "accuracy_pct": accuracy * 100,
            "precision_macro_pct": macro["precision_pct"],
            "recall_macro_pct": macro["recall_pct"],
            "f1_macro_pct": macro["f1_pct"],
            "far_ovr_macro_pct": macro["far_ovr_pct"],
            "precision_weighted_pct": weighted["precision_pct"],
            "recall_weighted_pct": weighted["recall_pct"],
            "f1_weighted_pct": weighted["f1_pct"],
            "far_ovr_weighted_pct": weighted["far_ovr_pct"],
        },
        matrix,
        per_class,
    )


def choose_threshold(y_true, attack_probability, max_far: float) -> tuple[float, list[dict]]:
    thresholds = np.linspace(0.0, 1.0, 101)
    rows = []
    for threshold in thresholds:
        prediction = (attack_probability >= threshold).astype(np.int8)
        metrics, _ = binary_metrics(y_true, prediction, threshold)
        rows.append(metrics)
    eligible = [row for row in rows if row["far_pct"] <= max_far * 100]
    if eligible:
        best = max(eligible, key=lambda row: (row["recall_pct"], row["f1_pct"], row["threshold"]))
    else:
        best = min(rows, key=lambda row: (row["far_pct"], -row["recall_pct"], -row["threshold"]))
    return float(best["threshold"]), rows


def threshold_sweep(y_true, attack_probability) -> list[dict]:
    """Evaluate a fixed grid without selecting an operating point from these labels."""
    rows = []
    for threshold in np.linspace(0.0, 1.0, 101):
        prediction = (attack_probability >= threshold).astype(np.int8)
        metrics, _ = binary_metrics(y_true, prediction, threshold)
        rows.append(metrics)
    return rows


def timed_call(function, repeats: int) -> tuple[object, float]:
    elapsed = []
    result = None
    for _ in range(max(repeats, 1)):
        started = time.perf_counter()
        result = function()
        elapsed.append(time.perf_counter() - started)
    return result, float(np.mean(elapsed))