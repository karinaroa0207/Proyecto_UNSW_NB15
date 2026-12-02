"""Load and validate the official UNSW-NB15 train/test files."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)
OFFICIAL_TRAIN_ROWS = 175_341
OFFICIAL_TEST_ROWS = 82_332
CLASS_LABELS = (
    "Normal",
    "Generic",
    "Exploits",
    "Fuzzers",
    "DoS",
    "Reconnaissance",
    "Analysis",
    "Backdoor",
    "Shellcode",
    "Worms",
)
IDENTIFIER_COLUMNS = {
    "id",
    "srcip",
    "dstip",
    "sport",
    "dsport",
    "stime",
    "ltime",
    "timestamp",
}
TARGET_COLUMNS = {"label", "attack_cat"}


def load_official_split(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load the official split, correcting the two known swapped filenames."""
    train_path = data_dir / "UNSW_NB15_training-set.csv"
    test_path = data_dir / "UNSW_NB15_testing-set.csv"
    missing = [str(path) for path in (train_path, test_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required UNSW-NB15 CSV file(s) not found: " + ", ".join(missing))

    first = pd.read_csv(train_path, encoding="utf-8-sig", low_memory=False)
    second = pd.read_csv(test_path, encoding="utf-8-sig", low_memory=False)
    first.columns = first.columns.astype(str).str.strip()
    second.columns = second.columns.astype(str).str.strip()
    if set(first.columns) != set(second.columns):
        raise ValueError("Training and testing CSV files have different columns.")

    sizes = {len(first): "training-set", len(second): "testing-set"}
    if len(first) == OFFICIAL_TEST_ROWS and len(second) == OFFICIAL_TRAIN_ROWS:
        LOGGER.warning("The CSV contents are named in reverse; assigning rows by official UNSW-NB15 split sizes.")
        train_df, test_df = second, first
        swapped = True
    elif len(first) == OFFICIAL_TRAIN_ROWS and len(second) == OFFICIAL_TEST_ROWS:
        train_df, test_df = first, second
        swapped = False
    else:
        raise ValueError(
            "Expected official UNSW-NB15 row counts (training=175341, testing=82332); "
            f"found {len(first)} and {len(second)}. Refusing to infer a split from filenames."
        )

    metadata = {
        "official_split": True,
        "input_files_swapped_by_row_count": swapped,
        "input_row_counts": {train_path.name: len(first), test_path.name: len(second)},
        "training_rows": len(train_df),
        "testing_rows": len(test_df),
        "predictor_count_before_encoding": int(len(train_df.columns) - len(TARGET_COLUMNS) - 1),
        "identifier_columns_present": sorted(IDENTIFIER_COLUMNS.intersection(train_df.columns.str.lower())),
    }
    return train_df, test_df, metadata


def data_quality_report(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Report data-quality issues without dropping observations."""
    report = {}
    for split_name, frame in (("training", train_df), ("testing", test_df)):
        numeric = frame.select_dtypes(include=[np.number])
        non_target = [
            column
            for column in frame.columns
            if column.lower() not in TARGET_COLUMNS | IDENTIFIER_COLUMNS
        ]
        report[split_name] = {
            "rows": int(len(frame)),
            "columns": int(frame.shape[1]),
            "missing_values_by_column": {
                str(column): int(count)
                for column, count in frame.isna().sum().items()
                if count
            },
            "infinite_numeric_values": int(np.isinf(numeric.to_numpy(dtype=np.float64, na_value=np.nan)).sum()),
            "exact_duplicate_rows": int(frame.duplicated().sum()),
            "constant_predictor_columns": [
                str(column)
                for column in non_target
                if frame[column].nunique(dropna=False) <= 1
            ],
            "numeric_columns": [str(column) for column in numeric.columns],
            "categorical_columns": [
                str(column)
                for column in frame.select_dtypes(include=["object", "category", "string"]).columns
                if column.lower() not in TARGET_COLUMNS
            ],
        }
    return report


def prepare_features_and_targets(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series, dict]:
    """Remove identifiers/labels from X and validate binary/multiclass targets."""
    train_df = train_df.copy()
    test_df = test_df.copy()
    required = TARGET_COLUMNS
    if not required.issubset(train_df.columns) or not required.issubset(test_df.columns):
        raise ValueError("Both CSV files must contain 'label' and 'attack_cat'.")

    def targets(frame: pd.DataFrame, split_name: str) -> tuple[pd.Series, pd.Series]:
        binary = pd.to_numeric(frame["label"], errors="coerce")
        if binary.isna().any() or not set(binary.unique()).issubset({0, 1}):
            raise ValueError(f"{split_name} label must contain only 0 (Normal) and 1 (Attack).")
        binary = binary.astype("int8")
        categories = frame["attack_cat"].astype("string").str.strip()
        categories = categories.mask(categories.eq(""))
        categories = categories.mask(binary.eq(0), "Normal")
        if categories.isna().any():
            raise ValueError(f"{split_name} has attack rows without an attack_cat value.")
        normalized = categories.str.lower().map({label.lower(): label for label in CLASS_LABELS})
        if normalized.isna().any():
            unknown = sorted(categories[normalized.isna()].dropna().unique().tolist())
            raise ValueError(f"Unknown {split_name} attack categories: {unknown}")
        mismatch = binary.ne(normalized.ne("Normal").astype("int8"))
        if mismatch.any():
            raise ValueError(f"{split_name} label and attack_cat disagree about Normal vs Attack.")
        return binary, normalized.astype(str)

    y_train_binary, y_train_multi = targets(train_df, "training")
    y_test_binary, y_test_multi = targets(test_df, "testing")

    excluded = {
        column
        for column in train_df.columns
        if column.lower() in TARGET_COLUMNS | IDENTIFIER_COLUMNS
    }
    train_features = train_df.drop(columns=list(excluded))
    test_features = test_df.drop(columns=list(excluded))
    if set(train_features.columns) != set(test_features.columns):
        raise ValueError("Predictor columns do not match between official training and testing files.")
    test_features = test_features.loc[:, train_features.columns]

    constant_columns = [
        column for column in train_features.columns if train_features[column].nunique(dropna=False) <= 1
    ]
    train_features = train_features.drop(columns=constant_columns)
    test_features = test_features.drop(columns=constant_columns)

    numeric_columns = train_features.select_dtypes(include=[np.number]).columns
    for column in numeric_columns:
        train_features[column] = train_features[column].replace([np.inf, -np.inf], np.nan).astype(np.float32)
        test_features[column] = test_features[column].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    train_features = train_features.replace({pd.NA: np.nan})
    test_features = test_features.replace({pd.NA: np.nan})

    metadata = {
        "excluded_columns": sorted(excluded),
        "constant_columns_removed_using_training_only": [str(column) for column in constant_columns],
        "raw_predictor_count": int(train_features.shape[1]),
        "numeric_predictors": [str(column) for column in train_features.select_dtypes(include=[np.number]).columns],
        "categorical_predictors": [
            str(column) for column in train_features.select_dtypes(include=["object", "category", "string"]).columns
        ],
    }
    return (
        train_features,
        test_features,
        y_train_binary,
        y_test_binary,
        y_train_multi,
        y_test_multi,
        metadata,
    )