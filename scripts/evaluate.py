#!/usr/bin/env python3
"""
Run the regression model evaluation pipeline.

Loads a configuration file, evaluates a regression model using Yellowbrick
visual diagnostics, and saves the resulting plots.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --config config/default.yaml
    python scripts/evaluate.py --config config/default.yaml --model RidgeCV --alpha-selection
    python scripts/evaluate.py --dataset concrete --model Lasso --output-dir results/
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.pipeline import run_evaluation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "config" / "default.yaml"),
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Override dataset name (bikeshare, concrete, energy)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override model type (LinearRegression, Ridge, RidgeCV, Lasso, LassoCV, ElasticNet, ElasticNetCV)",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=None,
        help="Override test set fraction (0.0 - 1.0)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output directory for saved plots",
    )
    parser.add_argument(
        "--alpha-selection",
        action="store_true",
        default=None,
        help="Enable alpha selection visualization (requires CV model)",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Disable saving plots to disk",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display plots interactively (requires GUI)",
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["png", "pdf", "svg"],
        default=None,
        help="Output image format",
    )
    return parser.parse_args()


def load_config(path: str) -> dict:
    """Load YAML configuration file."""
    config_path = Path(path)
    if not config_path.exists():
        logger.warning("Config file not found: %s. Using defaults.", path)
        return {}
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    """Apply command-line overrides to the configuration."""
    if args.dataset:
        config.setdefault("data", {})["dataset"] = args.dataset
    if args.model:
        config.setdefault("model", {})["type"] = args.model
    if args.test_size is not None:
        config.setdefault("data", {})["test_size"] = args.test_size
    if args.output_dir:
        config.setdefault("output", {})["output_dir"] = args.output_dir
    if args.alpha_selection:
        config.setdefault("visualizations", {})["alpha_selection"] = True
    if args.no_save:
        config.setdefault("output", {})["save_plots"] = False
    if args.show:
        config.setdefault("output", {})["show_plots"] = True
    if args.format:
        config.setdefault("output", {})["format"] = args.format
    return config


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    config = apply_overrides(config, args)

    logger.info("Starting regression model evaluation")
    logger.info("Config: dataset=%s, model=%s",
                config.get("data", {}).get("dataset", "bikeshare"),
                config.get("model", {}).get("type", "LinearRegression"))

    results = run_evaluation(config)

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    if "residuals_plot" in results:
        r = results["residuals_plot"]
        print(f"  Residuals Plot   — Train R²: {r['train_r2']:.4f}, Test R²: {r['test_r2']:.4f}")

    if "prediction_error" in results:
        r = results["prediction_error"]
        print(f"  Prediction Error — R²: {r['r2']:.4f}")

    if "alpha_selection" in results:
        r = results["alpha_selection"]
        print(f"  Alpha Selection  — Optimal alpha: {r['optimal_alpha']}")

    if "cooks_distance" in results:
        r = results["cooks_distance"]
        print(f"  Cook's Distance  — {r['outlier_percentage']:.1f}% influential outliers")

    print("=" * 60)
    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
