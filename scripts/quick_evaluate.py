#!/usr/bin/env python3
"""
Quick one-liner evaluation using Yellowbrick's quick methods.

Demonstrates the simplest way to generate regression diagnostics using
Yellowbrick's functional API (residuals_plot, prediction_error, cooks_distance).

Usage:
    python scripts/quick_evaluate.py
    python scripts/quick_evaluate.py --output-dir outputs/quick
"""

import argparse
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from sklearn.linear_model import LinearRegression, RidgeCV
from yellowbrick.datasets import load_bikeshare
from sklearn.model_selection import train_test_split
from yellowbrick.regressor import (
    residuals_plot,
    prediction_error,
    cooks_distance,
    alphas,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to save plots (default: outputs/)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    logger.info("Loading bikeshare dataset...")
    X, y = load_bikeshare()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 1. Residuals plot
    logger.info("Generating residuals plot...")
    viz = residuals_plot(
        LinearRegression(),
        X_train, y_train,
        X_test, y_test,
        show=False,
    )
    viz.show(outpath=str(output_dir / "quick_residuals.png"))
    logger.info("  Train R²: %.4f", viz.train_score_)

    # 2. Prediction error plot
    logger.info("Generating prediction error plot...")
    viz = prediction_error(
        LinearRegression(),
        X_train, y_train,
        X_test, y_test,
        show=False,
    )
    viz.show(outpath=str(output_dir / "quick_prediction_error.png"))
    logger.info("  R²: %.4f", viz.score_)

    # 3. Alpha selection (RidgeCV)
    logger.info("Generating alpha selection plot...")
    viz = alphas(
        RidgeCV(),
        X_train, y_train,
        show=False,
    )
    viz.show(outpath=str(output_dir / "quick_alpha_selection.png"))

    # 4. Cook's distance
    logger.info("Generating Cook's distance plot...")
    viz = cooks_distance(
        X, y,
        show=False,
    )
    viz.show(outpath=str(output_dir / "quick_cooks_distance.png"))
    logger.info("  Outlier %%: %.1f%%", viz.outlier_percentage_)

    logger.info("All plots saved to %s/", output_dir)


if __name__ == "__main__":
    main()
