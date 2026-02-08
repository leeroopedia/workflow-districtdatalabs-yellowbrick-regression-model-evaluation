"""
Alpha selection visualization.

Plots the error metric across a range of regularization alpha values for
cross-validated estimators like RidgeCV, LassoCV, and ElasticNetCV.
"""

import logging
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import RegressorMixin
from yellowbrick.regressor import AlphaSelection

logger = logging.getLogger(__name__)


def create_alpha_selection_plot(
    estimator: RegressorMixin,
    X_train: np.ndarray,
    y_train: np.ndarray,
    outpath: Optional[str] = None,
    show: bool = False,
) -> AlphaSelection:
    """Create and render an alpha selection plot for a regularized model.

    The estimator must be a cross-validated regressor (RidgeCV, LassoCV,
    ElasticNetCV) that computes error across alpha values during fitting.

    Args:
        estimator: A cross-validated sklearn regressor (e.g., RidgeCV()).
        X_train: Training feature matrix.
        y_train: Training target vector.
        outpath: File path to save the figure. None skips saving.
        show: Whether to display the plot interactively.

    Returns:
        Fitted AlphaSelection visualizer instance.
    """
    fig, ax = plt.subplots()

    viz = AlphaSelection(estimator, ax=ax)

    viz.fit(X_train, y_train)

    if outpath:
        viz.show(outpath=outpath, clear_figure=not show)
        logger.info("Alpha selection plot saved to %s", outpath)
    elif show:
        viz.show()
    else:
        viz.finalize()

    logger.info("Alpha selection plot — optimal alpha: %s", getattr(estimator, "alpha_", "N/A"))

    plt.close(fig)
    return viz
