"""
Residuals plot visualization.

Creates a scatter plot of residuals (predicted - actual) against predicted values,
with an optional histogram showing the distribution of residuals.
"""

import logging
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import RegressorMixin
from yellowbrick.regressor import ResidualsPlot

logger = logging.getLogger(__name__)


def create_residuals_plot(
    estimator: RegressorMixin,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    hist: bool = True,
    qqplot: bool = False,
    train_color: str = "b",
    test_color: str = "g",
    train_alpha: float = 0.75,
    test_alpha: float = 0.75,
    outpath: Optional[str] = None,
    show: bool = False,
) -> ResidualsPlot:
    """Create and render a residuals plot for a regression model.

    Fits the model on training data, scores on test data, and produces a
    scatter plot of residuals vs. predicted values.

    Args:
        estimator: A scikit-learn regressor instance (unfitted).
        X_train: Training feature matrix.
        y_train: Training target vector.
        X_test: Test feature matrix.
        y_test: Test target vector.
        hist: Show histogram of residuals. Options: True, False, 'density', 'frequency'.
        qqplot: Show Q-Q plot of residuals.
        train_color: Color for training data points.
        test_color: Color for test data points.
        train_alpha: Opacity for training data points.
        test_alpha: Opacity for test data points.
        outpath: File path to save the figure. None skips saving.
        show: Whether to display the plot interactively.

    Returns:
        Fitted ResidualsPlot visualizer instance.
    """
    fig, ax = plt.subplots()

    viz = ResidualsPlot(
        estimator,
        ax=ax,
        hist=hist,
        qqplot=qqplot,
        train_color=train_color,
        test_color=test_color,
        train_alpha=train_alpha,
        test_alpha=test_alpha,
        is_fitted=False,
    )

    viz.fit(X_train, y_train)
    viz.score(X_test, y_test)

    if outpath:
        viz.show(outpath=outpath, clear_figure=not show)
        logger.info("Residuals plot saved to %s", outpath)
    elif show:
        viz.show()
    else:
        viz.finalize()

    train_r2 = getattr(viz, "train_score_", None)
    test_r2 = getattr(viz, "test_score_", None)
    logger.info("Residuals plot — Train R²: %.4f, Test R²: %.4f", train_r2 or 0, test_r2 or 0)

    plt.close(fig)
    return viz
