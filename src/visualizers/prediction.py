"""
Prediction error visualization.

Creates a scatter plot of actual vs. predicted values with a 45-degree
identity line representing perfect predictions.
"""

import logging
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import RegressorMixin
from yellowbrick.regressor import PredictionError

logger = logging.getLogger(__name__)


def create_prediction_error_plot(
    estimator: RegressorMixin,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    shared_limits: bool = True,
    bestfit: bool = True,
    identity: bool = True,
    alpha: float = 0.75,
    outpath: Optional[str] = None,
    show: bool = False,
) -> PredictionError:
    """Create and render a prediction error plot.

    Plots actual target values against model predictions. Points on the
    identity line represent perfect predictions.

    Args:
        estimator: A scikit-learn regressor instance (unfitted).
        X_train: Training feature matrix.
        y_train: Training target vector.
        X_test: Test feature matrix.
        y_test: Test target vector.
        shared_limits: Enforce identical axis limits for actual and predicted.
        bestfit: Draw a linear best-fit line through the scatter.
        identity: Draw the y=x identity line.
        alpha: Opacity for scatter points.
        outpath: File path to save the figure. None skips saving.
        show: Whether to display the plot interactively.

    Returns:
        Fitted PredictionError visualizer instance.
    """
    fig, ax = plt.subplots()

    viz = PredictionError(
        estimator,
        ax=ax,
        shared_limits=shared_limits,
        bestfit=bestfit,
        identity=identity,
        alpha=alpha,
        is_fitted=False,
    )

    viz.fit(X_train, y_train)
    viz.score(X_test, y_test)

    if outpath:
        viz.show(outpath=outpath, clear_figure=not show)
        logger.info("Prediction error plot saved to %s", outpath)
    elif show:
        viz.show()
    else:
        viz.finalize()

    logger.info("Prediction error plot — R²: %.4f", viz.score_)

    plt.close(fig)
    return viz
