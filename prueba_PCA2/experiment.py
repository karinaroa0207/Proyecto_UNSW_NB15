"""Run validation-selected, official-split UNSW-NB15 experiments."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .classifiers import EncodedTargetClassifier, build_classifiers
from .data_loader import CLASS_LABELS, data_quality_report, load_official_split, prepare_features_and_targets
from .dimensionality_reduction import (
    FIXED_COMPONENTS,
    component_configurations,
    explained_variance_percent,
    fit_full_pca,
    project_to_components,
    reconstruction_error_percent,
    PCAProjection,
)
from .evaluation import MemorySampler, binary_metrics, choose_threshold, multiclass_metrics, threshold_sweep, timed_call
from .preprocessing import build_preprocessor
from .visualization import (
    plot_binary_curves,
    plot_confusion,
    plot_model_comparison,
    plot_sensitivity,
    plot_variance,
    safe_filename,
)

LOGGER = logging.getLogger(__name__)


def _encoded_dimension_count(preprocessor) -> int:
    return int(preprocessor.transformers_[0][1].get_feature_names_out().size +
               preprocessor.transformers_[1][1].named_steps["one_hot"].get_feature_names_out().size)


def _projected_cache(X, pca, component_counts: set[int]) -> dict[int, np.ndarray]:
    maximum = max(component_counts)
    complete_projection = project_to_components(X, pca, maximum)
    return {count: complete_projection[:, :count] for count in sorted(component_counts)}


def _positive_probability(estimator, probabilities: np.ndarray) -> np.ndarray:
    positive = np.flatnonzero(np.asarray(estimator.classes_) == 1)
    if positive.size != 1:
        raise ValueError(f"Binary classifier classes do not include exactly one positive class: {estimator.classes_}")
    return probabilities[:, int(positive[0])]


def _fit_estimator(prototype, model_name: str, task: str, X, y):
    estimator = clone(prototype)
    if model_name == "XGBoost" and task == "multiclass":
        estimator = EncodedTargetClassifier(estimator)
    estimator.fit(X, y)
    return estimator


def _candidate_records(
    X_train,
    X_valid,
    y_train_binary,
    y_valid_binary,
    y_train_multi,
    y_valid_multi,
    validation_pca,
    validation_train_encoded,
    validation_encoded,
    max_far: float,
    random_state: int,
) -> tuple[list[dict], dict, dict]:
    configurations = component_configurations(validation_pca)
    counts = {config["components"] for config in configurations}
    train_projections = _projected_cache(validation_train_encoded, validation_pca, counts)
    valid_projections = _projected_cache(validation_encoded, validation_pca, counts)
    tree = build_classifiers(random_state, ["DecisionTree"])[0]["DecisionTree"]
    rows = []
    threshold_lookup = {}
    for config in configurations:
        count = config["components"]
        for task, y_train, y_valid in (
            ("binary", y_train_binary, y_valid_binary),
            ("multiclass", y_train_multi, y_valid_multi),
        ):
            estimator = clone(tree).fit(train_projections[count], y_train)
            probabilities = estimator.predict_proba(valid_projections[count])
            if task == "binary":
                attack_probability = _positive_probability(estimator, probabilities)
                threshold, _ = choose_threshold(y_valid, attack_probability, max_far)
                predicted = (attack_probability >= threshold).astype(np.int8)
                metrics, _ = binary_metrics(y_valid, predicted, threshold)
                threshold_lookup[config["configuration"]] = threshold
            else:
                predicted = np.asarray(estimator.classes_)[np.argmax(probabilities, axis=1)]
                metrics, _, _ = multiclass_metrics(y_valid, predicted)
                threshold = None
            rows.append(
                {
                    **config,
                    **metrics,
                    "task": task,
                    "validation_rows": int(len(y_valid)),
                    "classifier": "DecisionTree",
                }
            )

    eligible = [
        row for row in rows
        if row["task"] == "binary" and row["variance_pct"] >= 90
        and row["far_pct"] <= max_far * 100
    ]
    if not eligible:
        eligible = [row for row in rows if row["task"] == "binary" and row["variance_pct"] >= 90]
    if not eligible:
        eligible = [row for row in rows if row["task"] == "binary"]
    selected = max(eligible, key=lambda row: (row["f1_pct"], row["recall_pct"], -row["components"]))
    return rows, selected, threshold_lookup


def _validation_thresholds(
    prototypes: dict,
    X_train_raw,
    X_valid_raw,
    X_train_encoded,
    X_valid_encoded,
    train_projection,
    valid_projection,
    y_train,
    y_valid,
    selected_k: int,
    max_far: float,
) -> tuple[dict, list[dict]]:
    thresholds = {}
    records = []
    matrices = {
        "original": (X_train_encoded, X_valid_encoded),
        "pca": (train_projection, valid_projection),
    }
    for model_name, prototype in prototypes.items():
        for representation, (train_matrix, valid_matrix) in matrices.items():
            estimator = _fit_estimator(prototype, model_name, "binary", train_matrix, y_train)
            probabilities = estimator.predict_proba(valid_matrix)
            attack_probability = _positive_probability(estimator, probabilities)
            threshold, _ = choose_threshold(y_valid, attack_probability, max_far)
            metrics, _ = binary_metrics(y_valid, attack_probability >= threshold, threshold)
            thresholds[(model_name, representation)] = threshold
            records.append(
                {
                    "model": model_name,
                    "representation": representation,
                    "components": selected_k if representation == "pca" else 0,
                    "threshold_selected_on_validation": threshold,
                    "target_far_pct": max_far * 100,
                    **metrics,
                }
            )
    return thresholds, records


def _evaluate_estimator(
    *,
    model_name: str,
    representation: str,
    task: str,
    estimator,
    train_matrix,
    test_matrix,
    y_train,
    y_test,
    raw_test: pd.DataFrame,
    preprocessor,
    pca,
    component_count: int | None,
    threshold: float | None,
    shared_preprocessing_fit_seconds: float,
    pca_fit_seconds: float,
    repeats: int,
) -> tuple[dict, np.ndarray, np.ndarray | None, object]:
    process_cpu_start = time.process_time()
    with MemorySampler() as sampler:
        started = time.perf_counter()
        estimator.fit(train_matrix, y_train)
        classifier_fit_seconds = time.perf_counter() - started

        probabilities = estimator.predict_proba(test_matrix)
        if task == "binary":
            scores = _positive_probability(estimator, probabilities)
            prediction = (scores >= float(threshold)).astype(np.int8)
            metrics, matrix = binary_metrics(y_test, prediction, float(threshold))
        else:
            scores = None
            prediction = np.asarray(estimator.classes_)[np.argmax(probabilities, axis=1)]
            metrics, matrix, _ = multiclass_metrics(y_test, prediction)

        def transformed_test():
            encoded = preprocessor.transform(raw_test)
            return project_to_components(encoded, pca, component_count) if representation == "pca" else encoded

        _, transform_seconds = timed_call(transformed_test, repeats)
        _, classifier_inference_seconds = timed_call(lambda: estimator.predict_proba(test_matrix), repeats)

        def full_pipeline_inference():
            transformed = transformed_test()
            return estimator.predict_proba(transformed)

        _, inference_total_seconds = timed_call(full_pipeline_inference, repeats)

    cpu_seconds = time.process_time() - process_cpu_start
    total_training = classifier_fit_seconds + shared_preprocessing_fit_seconds
    if representation == "pca":
        total_training += pca_fit_seconds
    result = {
        "model": model_name,
        "representation": representation,
        "task": task,
        "components": int(component_count or 0),
        "threshold": threshold,
        "classifier_training_seconds": classifier_fit_seconds,
        "training_total_seconds": total_training,
        "transformation_seconds": transform_seconds,
        "classifier_inference_seconds": classifier_inference_seconds,
        "inference_total_seconds": inference_total_seconds,
        "process_peak_rss_mb": sampler.peak_mb,
        "cpu_time_seconds": cpu_seconds,
        "test_rows": int(len(y_test)),
        **metrics,
    }
    return result, matrix, scores, estimator


def run_experiment(
    data_dir: Path,
    output_dir: Path,
    random_state: int = 42,
    validation_size: float = 0.2,
    target_far: float = 0.05,
    model_names: list[str] | None = None,
    inference_repeats: int = 3,
) -> dict:
    """Run tuning on the official training partition and report once on official test."""
    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    models_dir = output_dir / "models"
    figures_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    train_df, test_df, split_metadata = load_official_split(Path(data_dir))
    quality = data_quality_report(train_df, test_df)
    (
        X_train_raw,
        X_test_raw,
        y_train_binary,
        y_test_binary,
        y_train_multi,
        y_test_multi,
        feature_metadata,
    ) = prepare_features_and_targets(train_df, test_df)
    quality["split_metadata"] = split_metadata
    quality["feature_metadata"] = feature_metadata
    with (output_dir / "data_quality.json").open("w", encoding="utf-8") as file:
        json.dump(quality, file, indent=2, ensure_ascii=False)

    indices = np.arange(len(X_train_raw))
    train_indices, validation_indices = train_test_split(
        indices,
        test_size=validation_size,
        random_state=random_state,
        stratify=y_train_binary,
    )
    X_fit_raw = X_train_raw.iloc[train_indices]
    X_valid_raw = X_train_raw.iloc[validation_indices]
    y_fit_binary = y_train_binary.iloc[train_indices]
    y_valid_binary = y_train_binary.iloc[validation_indices]
    y_fit_multi = y_train_multi.iloc[train_indices]
    y_valid_multi = y_train_multi.iloc[validation_indices]

    numeric_columns = [str(column) for column in X_train_raw.select_dtypes(include=[np.number]).columns]
    categorical_columns = [
        str(column)
        for column in X_train_raw.select_dtypes(include=["object", "category", "string"]).columns
    ]
    validation_preprocessor = build_preprocessor(numeric_columns, categorical_columns)
    start = time.perf_counter()
    validation_train_encoded = validation_preprocessor.fit_transform(X_fit_raw)
    validation_preprocessing_fit_seconds = time.perf_counter() - start
    validation_encoded = validation_preprocessor.transform(X_valid_raw)
    start = time.perf_counter()
    validation_pca = fit_full_pca(validation_train_encoded, random_state)
    validation_pca_fit_seconds = time.perf_counter() - start

    validation_configs = component_configurations(validation_pca)
    validation_counts = {config["components"] for config in validation_configs}
    validation_train_projections = _projected_cache(validation_train_encoded, validation_pca, validation_counts)
    validation_projections = _projected_cache(validation_encoded, validation_pca, validation_counts)
    validation_sensitivity, selected_config, tree_thresholds = _candidate_records(
        validation_train_encoded,
        validation_encoded,
        y_fit_binary,
        y_valid_binary,
        y_fit_multi,
        y_valid_multi,
        validation_pca,
        validation_train_encoded,
        validation_encoded,
        target_far,
        random_state,
    )
    selected_k = int(selected_config["components"])
    selected_name = str(selected_config["configuration"])
    selected_threshold = float(tree_thresholds[selected_name])

    prototypes, skipped_models = build_classifiers(random_state, model_names)
    selected_train_projection = validation_train_projections.get(selected_k)
    if selected_train_projection is None:
        selected_train_projection = project_to_components(validation_train_encoded, validation_pca, selected_k)
    selected_valid_projection = validation_projections.get(selected_k)
    if selected_valid_projection is None:
        selected_valid_projection = project_to_components(validation_encoded, validation_pca, selected_k)
    model_thresholds, validation_model_records = _validation_thresholds(
        prototypes,
        X_fit_raw,
        X_valid_raw,
        validation_train_encoded,
        validation_encoded,
        selected_train_projection,
        selected_valid_projection,
        y_fit_binary,
        y_valid_binary,
        selected_k,
        target_far,
    )

    pd.DataFrame(validation_sensitivity).to_csv(output_dir / "validation_sensitivity.csv", index=False)
    pd.DataFrame(validation_model_records).to_csv(output_dir / "validation_thresholds.csv", index=False)
    with (output_dir / "model_status.json").open("w", encoding="utf-8") as file:
        json.dump({"omitted_optional_models": skipped_models}, file, indent=2, ensure_ascii=False)

    preprocessor = build_preprocessor(numeric_columns, categorical_columns)
    start = time.perf_counter()
    train_encoded = preprocessor.fit_transform(X_train_raw)
    preprocessing_fit_seconds = time.perf_counter() - start
    test_encoded = preprocessor.transform(X_test_raw)
    start = time.perf_counter()
    pca = fit_full_pca(train_encoded, random_state)
    pca_fit_seconds = time.perf_counter() - start

    configurations = component_configurations(pca)
    if all(config["components"] != selected_k for config in configurations):
        configurations.append(
            {
                "configuration": f"selected_validation_k_{selected_k}",
                "components": selected_k,
                "target_variance_pct": None,
            }
        )
    component_counts = {config["components"] for config in configurations}
    max_components = max(component_counts)
    train_projections = _projected_cache(train_encoded, pca, component_counts)
    test_projections = _projected_cache(test_encoded, pca, component_counts)
    encoded_feature_count = _encoded_dimension_count(preprocessor)
    train_targets = {"binary": y_train_binary, "multiclass": y_train_multi}
    test_targets = {"binary": y_test_binary, "multiclass": y_test_multi}
    shared_training_fit_seconds = preprocessing_fit_seconds

    sensitivity_rows = []
    per_class_rows = []
    model_comparison_rows = []
    threshold_rows = []
    confusion_records = []
    binary_curves = []
    saved_pipelines = {}
    sensitivity_estimators = {}

    fixed_or_auto = configurations
    for config in fixed_or_auto:
        count = int(config["components"])
        variance_pct = explained_variance_percent(pca, count)
        reconstruction_pct = reconstruction_error_percent(test_encoded, pca, test_projections[count], count)
        for task in ("binary", "multiclass"):
            prototype = build_classifiers(random_state, ["DecisionTree"])[0]["DecisionTree"]
            estimator = clone(prototype)
            threshold = tree_thresholds.get(config["configuration"], selected_threshold) if task == "binary" else None
            result, matrix, scores, estimator = _evaluate_estimator(
                model_name="DecisionTree",
                representation="pca",
                task=task,
                estimator=estimator,
                train_matrix=train_projections[count],
                test_matrix=test_projections[count],
                y_train=train_targets[task],
                y_test=test_targets[task],
                raw_test=X_test_raw,
                preprocessor=preprocessor,
                pca=pca,
                component_count=count,
                threshold=threshold,
                shared_preprocessing_fit_seconds=shared_training_fit_seconds,
                pca_fit_seconds=pca_fit_seconds,
                repeats=inference_repeats,
            )
            result.update(
                {
                    **config,
                    "task": task,
                    "classifier": "DecisionTree",
                    "variance_pct": variance_pct,
                    "reconstruction_error_pct": reconstruction_pct,
                    "raw_feature_count": feature_metadata["raw_predictor_count"],
                    "encoded_feature_count": encoded_feature_count,
                }
            )
            sensitivity_rows.append(result)
            sensitivity_estimators[(task, count)] = (estimator, scores, matrix, result)
            labels = [0, 1] if task == "binary" else list(CLASS_LABELS)
            confusion_records.append((f"DecisionTree_pca_{task}_{config['configuration']}", matrix, labels, task))
            if task == "multiclass":
                _, _, details = multiclass_metrics(test_targets[task], np.asarray(estimator.classes_)[np.argmax(estimator.predict_proba(test_projections[count]), axis=1)])
                for row in details:
                    per_class_rows.append(
                        {
                            "model": "DecisionTree",
                            "representation": "pca",
                            "task": task,
                            "configuration": config["configuration"],
                            "components": count,
                            **row,
                        }
                    )

    selected_sensitivity = sensitivity_estimators[("binary", selected_k)]
    selected_tree_threshold = model_thresholds[("DecisionTree", "pca")]
    if selected_name not in {config["configuration"] for config in configurations}:
        selected_tree_threshold = selected_threshold

    for model_name, prototype in prototypes.items():
        for representation in ("original", "pca"):
            count = None if representation == "original" else selected_k
            train_matrix = train_encoded if representation == "original" else train_projections[selected_k]
            test_matrix = test_encoded if representation == "original" else test_projections[selected_k]
            for task in ("binary", "multiclass"):
                if model_name == "DecisionTree" and representation == "pca" and (task, selected_k) in sensitivity_estimators:
                    estimator, scores, matrix, base_result = sensitivity_estimators[(task, selected_k)]
                    if task == "binary":
                        threshold = model_thresholds[(model_name, representation)]
                        prediction = (scores >= threshold).astype(np.int8)
                        metrics, matrix = binary_metrics(test_targets[task], prediction, threshold)
                    else:
                        prediction = np.asarray(estimator.classes_)[np.argmax(estimator.predict_proba(test_matrix), axis=1)]
                        metrics, matrix, details = multiclass_metrics(test_targets[task], prediction)
                        for row in details:
                            per_class_rows.append(
                                {
                                    "model": model_name,
                                    "representation": representation,
                                    "task": task,
                                    "configuration": f"selected_validation_k_{selected_k}",
                                    "components": selected_k,
                                    **row,
                                }
                            )
                    result = {
                        **base_result,
                        **metrics,
                        "representation": representation,
                        "task": task,
                        "model": model_name,
                        "configuration": f"selected_validation_k_{selected_k}",
                        "components": selected_k,
                        "threshold": model_thresholds.get((model_name, representation)) if task == "binary" else None,
                    }
                    estimator_for_save = estimator
                else:
                    threshold = model_thresholds.get((model_name, representation)) if task == "binary" else None
                    estimator = _fit_estimator(prototype, model_name, task, train_matrix, train_targets[task])
                    result, matrix, scores, estimator_for_save = _evaluate_estimator(
                        model_name=model_name,
                        representation=representation,
                        task=task,
                        estimator=estimator,
                        train_matrix=train_matrix,
                        test_matrix=test_matrix,
                        y_train=train_targets[task],
                        y_test=test_targets[task],
                        raw_test=X_test_raw,
                        preprocessor=preprocessor,
                        pca=pca,
                        component_count=count,
                        threshold=threshold,
                        shared_preprocessing_fit_seconds=shared_training_fit_seconds,
                        pca_fit_seconds=pca_fit_seconds,
                        repeats=inference_repeats,
                    )

                result.update(
                    {
                        "model": model_name,
                        "representation": representation,
                        "task": task,
                        "configuration": "original" if representation == "original" else f"selected_validation_k_{selected_k}",
                        "raw_feature_count": feature_metadata["raw_predictor_count"],
                        "encoded_feature_count": encoded_feature_count,
                        "components": int(count or 0),
                        "variance_pct": explained_variance_percent(pca, count) if count else None,
                        "reconstruction_error_pct": reconstruction_error_percent(test_encoded, pca, test_projections[count], count) if count else None,
                    }
                )
                model_comparison_rows.append(result)
                labels = [0, 1] if task == "binary" else list(CLASS_LABELS)
                confusion_records.append((f"{model_name}_{representation}_{task}", matrix, labels, task))
                if task == "binary":
                    if scores is None:
                        scores = _positive_probability(estimator_for_save, estimator_for_save.predict_proba(test_matrix))
                    sweep = threshold_sweep(test_targets[task], scores)
                    for row in sweep:
                        threshold_rows.append(
                            {
                                "model": model_name,
                                "representation": representation,
                                "components": int(count or 0),
                                "threshold": row["threshold"],
                                "selected_on_validation": row["threshold"] == result.get("threshold"),
                                **row,
                            }
                        )
                    binary_curves.append(
                        {
                            "label": f"{model_name} / {representation}",
                            "y_true": test_targets[task],
                            "scores": scores,
                        }
                    )
                else:
                    prediction = np.asarray(estimator_for_save.classes_)[np.argmax(estimator_for_save.predict_proba(test_matrix), axis=1)]
                    _, _, details = multiclass_metrics(test_targets[task], prediction)
                    for row in details:
                        per_class_rows.append(
                            {
                                "model": model_name,
                                "representation": representation,
                                "task": task,
                                "configuration": result["configuration"],
                                "components": int(count or 0),
                                **row,
                            }
                        )

                pipeline_steps = [("preprocessing", preprocessor)]
                if representation == "pca":
                    pipeline_steps.append(("pca_projection", PCAProjection(pca, selected_k)))
                pipeline_steps.append(("classifier", estimator_for_save))
                saved_pipelines[f"{task}/{model_name}/{representation}"] = Pipeline(pipeline_steps)

    sensitivity_frame = pd.DataFrame(sensitivity_rows)
    comparison_frame = pd.DataFrame(model_comparison_rows)
    sensitivity_frame.to_csv(output_dir / "pca_sensitivity.csv", index=False)
    comparison_frame.to_csv(output_dir / "model_comparison.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(output_dir / "per_class_metrics.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(output_dir / "threshold_sweep_test.csv", index=False)
    pd.DataFrame(
        [
            {
                "model": model,
                "reason": reason,
            }
            for model, reason in skipped_models.items()
        ]
    ).to_csv(output_dir / "omitted_models.csv", index=False)

    confusion_dir = figures_dir / "confusion_matrices"
    confusion_dir.mkdir(exist_ok=True)
    for name, matrix, labels, task in confusion_records:
        plot_confusion(matrix, labels, confusion_dir / f"{safe_filename(name)}.png", name.replace("_", " "))
        pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
            output_dir / f"confusion_{safe_filename(name)}.csv", index=True
        )

    plot_variance(pca, figures_dir / "cumulative_explained_variance.png")
    plot_sensitivity(sensitivity_frame, figures_dir)
    plot_model_comparison(comparison_frame, figures_dir)
    plot_binary_curves(binary_curves, figures_dir)

    metadata = {
        **split_metadata,
        **feature_metadata,
        "random_seed": random_state,
        "validation_size": validation_size,
        "inference_repeats": inference_repeats,
        "encoded_feature_count": encoded_feature_count,
        "selected_configuration_on_validation": selected_name,
        "selected_components_on_validation": selected_k,
        "selected_validation_f1_pct": selected_config["f1_pct"],
        "selected_validation_far_pct": selected_config["far_pct"],
        "selected_binary_threshold": selected_threshold,
        "target_far_pct": target_far * 100,
        "preprocessing_fit_seconds_full_training": preprocessing_fit_seconds,
        "pca_fit_seconds_full_training": pca_fit_seconds,
        "validation_preprocessing_fit_seconds": validation_preprocessing_fit_seconds,
        "validation_pca_fit_seconds": validation_pca_fit_seconds,
        "classifier_names": list(prototypes),
        "omitted_models": skipped_models,
        "pca_density_note": "One-hot output remains sparse for original-feature models; only PCA input is densified to float32 because centered sklearn PCA requires dense input.",
        "records_removed": 0,
    }
    with (output_dir / "experiment_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)
    joblib.dump(saved_pipelines, models_dir / "unsw_nb15_pipelines.joblib", compress=3)

    return {
        "metadata": metadata,
        "sensitivity": sensitivity_frame,
        "model_comparison": comparison_frame,
        "output_dir": output_dir,
    }