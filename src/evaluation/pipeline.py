"""
Evaluation pipeline that orchestrates data loading, model creation,
and visual diagnostic generation.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
from sklearn.base import clone

from src.data.loader import load_dataset, split_data
from src.evaluation.models import create_model, is_cv_model
from src.visualizers.residuals import create_residuals_plot
from src.visualizers.prediction import create_prediction_error_plot
from src.visualizers.alpha import create_alpha_selection_plot
from src.visualizers.cooks import create_cooks_distance_plot

logger = logging.getLogger(__name__)


def run_evaluation(config: Dict[str, Any]) -> Dict[str, Any]:
    """Run the full regression model evaluation pipeline.

    Executes these steps in order:
      1. Load and split data
      2. Analyze residuals (ResidualsPlot)
      3. Evaluate prediction error (PredictionError)
      4. Tune regularization alpha (AlphaSelection) — if applicable
      5. Detect influential outliers (CooksDistance)

    Args:
        config: Configuration dictionary (see config/default.yaml).

    Returns:
        Dictionary of results including visualizer instances and metrics.
    """
    # Use non-interactive backend when not showing plots
    if not config.get("output", {}).get("show_plots", False):
        matplotlib.use("Agg")

    results: Dict[str, Any] = {}

    # --- Step 1: Load and Split Data ---
    data_cfg = config.get("data", {})
    dataset_name = data_cfg.get("dataset", "bikeshare")
    test_size = data_cfg.get("test_size", 0.2)
    random_state = data_cfg.get("random_state", 42)

    logger.info("Step 1: Loading and splitting data")
    X, y = load_dataset(dataset_name)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size, random_state)

    # --- Prepare model ---
    model_cfg = config.get("model", {})
    model_type = model_cfg.get("type", "LinearRegression")
    model_params = model_cfg.get("params", {})

    # --- Prepare output ---
    output_cfg = config.get("output", {})
    save_plots = output_cfg.get("save_plots", True)
    output_dir = Path(output_cfg.get("output_dir", "outputs"))
    fmt = output_cfg.get("format", "png")
    show = output_cfg.get("show_plots", False)

    if save_plots:
        output_dir.mkdir(parents=True, exist_ok=True)

    viz_cfg = config.get("visualizations", {})

    # --- Step 2: Analyze Residuals ---
    if viz_cfg.get("residuals_plot", True):
        logger.info("Step 2: Analyzing residuals")
        res_cfg = config.get("residuals_plot", {})
        estimator = create_model(model_type, model_params)
        outpath = str(output_dir / f"residuals_plot.{fmt}") if save_plots else None

        viz = create_residuals_plot(
            estimator=estimator,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            hist=res_cfg.get("hist", True),
            qqplot=res_cfg.get("qqplot", False),
            train_color=res_cfg.get("train_color", "b"),
            test_color=res_cfg.get("test_color", "g"),
            train_alpha=res_cfg.get("train_alpha", 0.75),
            test_alpha=res_cfg.get("test_alpha", 0.75),
            outpath=outpath,
            show=show,
        )
        results["residuals_plot"] = {
            "visualizer": viz,
            "train_r2": getattr(viz, "train_score_", None),
            "test_r2": getattr(viz, "test_score_", None),
        }

    # --- Step 3: Evaluate Prediction Error ---
    if viz_cfg.get("prediction_error", True):
        logger.info("Step 3: Evaluating prediction error")
        pe_cfg = config.get("prediction_error", {})
        estimator = create_model(model_type, model_params)
        outpath = str(output_dir / f"prediction_error.{fmt}") if save_plots else None

        viz = create_prediction_error_plot(
            estimator=estimator,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            shared_limits=pe_cfg.get("shared_limits", True),
            bestfit=pe_cfg.get("bestfit", True),
            identity=pe_cfg.get("identity", True),
            alpha=pe_cfg.get("alpha", 0.75),
            outpath=outpath,
            show=show,
        )
        results["prediction_error"] = {
            "visualizer": viz,
            "r2": viz.score_,
        }

    # --- Step 4: Tune Regularization (optional) ---
    if viz_cfg.get("alpha_selection", False) and is_cv_model(model_type):
        logger.info("Step 4: Tuning regularization alpha")
        estimator = create_model(model_type, model_params)
        outpath = str(output_dir / f"alpha_selection.{fmt}") if save_plots else None

        viz = create_alpha_selection_plot(
            estimator=estimator,
            X_train=X_train,
            y_train=y_train,
            outpath=outpath,
            show=show,
        )
        results["alpha_selection"] = {
            "visualizer": viz,
            "optimal_alpha": getattr(estimator, "alpha_", None),
        }
    elif viz_cfg.get("alpha_selection", False):
        logger.warning(
            "Alpha selection requested but model '%s' is not a CV model. Skipping.",
            model_type,
        )

    # --- Step 5: Detect Influential Outliers ---
    if viz_cfg.get("cooks_distance", True):
        logger.info("Step 5: Detecting influential outliers")
        cd_cfg = config.get("cooks_distance", {})
        outpath = str(output_dir / f"cooks_distance.{fmt}") if save_plots else None

        viz = create_cooks_distance_plot(
            X=X,
            y=y,
            draw_threshold=cd_cfg.get("draw_threshold", True),
            outpath=outpath,
            show=show,
        )
        results["cooks_distance"] = {
            "visualizer": viz,
            "outlier_percentage": viz.outlier_percentage_,
            "influence_threshold": viz.influence_threshold_,
        }

    # --- Summary ---
    logger.info("Evaluation complete. Visualizations generated:")
    for name in results:
        logger.info("  - %s", name)
    if save_plots:
        logger.info("Plots saved to: %s/", output_dir)

    return results
