"""Command-line entry point for the UNSW-NB15 experiment."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .experiment import run_experiment


def build_parser() -> argparse.ArgumentParser:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Leakage-safe PCA IDS experiment on the official UNSW-NB15 split.")
    parser.add_argument("--data-dir", type=Path, default=project_dir, help="Directory containing both official CSV files.")
    parser.add_argument("--output-dir", type=Path, default=project_dir / "results", help="Directory for CSV, figures, and models.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for validation and estimators.")
    parser.add_argument("--validation-size", type=float, default=0.2, help="Fraction of official training rows reserved for validation.")
    parser.add_argument("--target-far", type=float, default=0.05, help="Maximum validation FAR used for threshold selection (0-1).")
    parser.add_argument("--models", nargs="+", choices=["DecisionTree", "RandomForest", "KNN", "XGBoost"], default=None,
                        help="Models to run. Default: all installed models; XGBoost is optional.")
    parser.add_argument("--inference-repeats", type=int, default=3, help="Repeated full-pipeline inference measurements.")
    parser.add_argument("--verbose", action="store_true", help="Show informational logs.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0 < args.validation_size < 1:
        parser.error("--validation-size must be between 0 and 1.")
    if not 0 <= args.target_far <= 1:
        parser.error("--target-far must be between 0 and 1.")
    if args.inference_repeats < 1:
        parser.error("--inference-repeats must be at least 1.")

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        result = run_experiment(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            random_state=args.seed,
            validation_size=args.validation_size,
            target_far=args.target_far,
            model_names=args.models,
            inference_repeats=args.inference_repeats,
        )
    except Exception as error:
        logging.exception("Experiment failed: %s", error)
        return 1

    metadata = result["metadata"]
    print(f"Official rows: train={metadata['training_rows']:,}, test={metadata['testing_rows']:,}")
    print(f"Validation-selected PCA: k={metadata['selected_components_on_validation']} ({metadata['selected_configuration_on_validation']})")
    print(f"Validation-selected binary threshold: {metadata['selected_binary_threshold']:.3f}")
    print(f"Results written to: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())