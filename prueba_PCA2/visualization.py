"""Generate plots directly from measured experimental outputs."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_variance(pca, path: Path):
    individual = pca.explained_variance_ratio_ * 100
    cumulative = np.cumsum(individual)
    components = np.arange(1, len(individual) + 1)
    fig, axis = plt.subplots(figsize=(10, 5.5))
    axis.bar(components, individual, color="#397C8A", alpha=0.65, label="Varianza individual")
    axis.plot(components, cumulative, color="#D67548", linewidth=2, label="Varianza acumulada")
    for level in (90, 95, 99):
        axis.axhline(level, color="#777777", linestyle="--", linewidth=0.8, label=f"Objetivo {level}%")
    axis.set(title="Varianza explicada por PCA", xlabel="Componentes principales", ylabel="Varianza explicada (%)")
    axis.legend()
    axis.grid(alpha=0.2)
    _save(fig, path)


def plot_sensitivity(results: pd.DataFrame, output_dir: Path):
    fixed = results[results["configuration"].str.startswith("k_")].copy()
    fixed = fixed.sort_values("components")
    metrics = [
        ({"binary": "accuracy_pct", "multiclass": "accuracy_pct"}, "Accuracy frente a componentes", "Accuracy (%)", "accuracy_vs_components.png"),
        ({"binary": "far_pct", "multiclass": "far_ovr_macro_pct"}, "FAR frente a componentes", "FAR (%)", "far_vs_components.png"),
        ({"binary": "f1_pct", "multiclass": "f1_macro_pct"}, "F1-score frente a componentes", "F1-score (%)", "f1_vs_components.png"),
    ]
    for columns, title, ylabel, filename in metrics:
        fig, axis = plt.subplots(figsize=(8, 5))
        for task, group in fixed.groupby("task"):
            axis.plot(group["components"], group[columns[task]], marker="o", label=task)
        axis.set(title=title, xlabel="Componentes principales (k)", ylabel=ylabel)
        axis.grid(alpha=0.25)
        axis.legend()
        _save(fig, output_dir / filename)

    fig, axis = plt.subplots(figsize=(8, 5))
    for task, group in fixed.groupby("task"):
        precision_column = "precision_pct" if task == "binary" else "precision_macro_pct"
        recall_column = "recall_pct" if task == "binary" else "recall_macro_pct"
        axis.plot(group["components"], group[precision_column], marker="o", label=f"Precisión, {task}")
        axis.plot(group["components"], group[recall_column], marker="s", linestyle="--", label=f"Recall, {task}")
    axis.set(title="Precision y recall frente a componentes", xlabel="Componentes principales (k)", ylabel="Puntuación (%)")
    axis.grid(alpha=0.25)
    axis.legend(ncol=2)
    _save(fig, output_dir / "precision_recall_vs_components.png")


def plot_model_comparison(comparison: pd.DataFrame, output_dir: Path):
    binary = comparison[comparison["task"].eq("binary")]
    for column, title, ylabel, filename in (
        ("inference_total_seconds", "Tiempo completo de inferencia", "Segundos por conjunto de prueba", "inference_time.png"),
        ("process_peak_rss_mb", "Memoria residente durante evaluación", "RAM máxima del proceso (MiB)", "memory_usage.png"),
    ):
        pivot = binary.pivot(index="model", columns="representation", values=column)
        fig, axis = plt.subplots(figsize=(9, 5))
        pivot.plot(kind="bar", ax=axis, color=["#397C8A", "#D67548"])
        axis.set(title=title, xlabel="Clasificador", ylabel=ylabel)
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", alpha=0.25)
        _save(fig, output_dir / filename)


def plot_confusion(matrix, labels, path: Path, title: str):
    display_labels = ["Normal", "Ataque"] if list(labels) == [0, 1] else labels
    fig, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=axis, label="Registros")
    axis.set(title=title, xlabel="Predicción", ylabel="Clase real")
    axis.set_xticks(np.arange(len(display_labels)), labels=display_labels, rotation=45, ha="right")
    axis.set_yticks(np.arange(len(display_labels)), labels=display_labels)
    if len(labels) <= 10:
        midpoint = matrix.max() / 2 if matrix.size else 0
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                axis.text(column, row, f"{matrix[row, column]:,}", ha="center", va="center",
                          color="white" if matrix[row, column] > midpoint else "black", fontsize=8)
    _save(fig, path)


def plot_binary_curves(curves: list[dict], output_dir: Path):
    roc_fig, roc_axis = plt.subplots(figsize=(7, 6))
    pr_fig, pr_axis = plt.subplots(figsize=(7, 6))
    for curve in curves:
        fpr, tpr, _ = roc_curve(curve["y_true"], curve["scores"])
        precision, recall, _ = precision_recall_curve(curve["y_true"], curve["scores"])
        roc_axis.plot(fpr, tpr, label=curve["label"])
        pr_axis.plot(recall, precision, label=curve["label"])
    roc_axis.plot([0, 1], [0, 1], color="#777777", linestyle="--", linewidth=0.8)
    roc_axis.set(title="Curvas ROC en el test oficial", xlabel="False Positive Rate", ylabel="True Positive Rate")
    pr_axis.set(title="Curvas Precision-Recall en el test oficial", xlabel="Recall", ylabel="Precision")
    for axis in (roc_axis, pr_axis):
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    _save(roc_fig, output_dir / "roc_curves.png")
    _save(pr_fig, output_dir / "precision_recall_curves.png")


def safe_filename(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_").lower()