"""
Cook's distance visualization.

Identifies influential data points by computing Cook's distance for each
observation using an internal OLS regression.
"""

import logging
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from yellowbrick.regressor import CooksDistance

logger = logging.getLogger(__name__)


def create_cooks_distance_plot(
    X: np.ndarray,
    y: np.ndarray,
    draw_threshold: bool = True,
    outpath: Optional[str] = None,
    show: bool = False,
) -> CooksDistance:
    """Create and render a Cook's distance stem plot.

    Cook's distance measures the influence of each observation on the
    fitted regression model. Points above the threshold (4/n) are
    considered influential.

    Args:
        X: Feature matrix (full dataset, not split).
        y: Target vector (full dataset, not split).
        draw_threshold: Whether to draw the 4/n significance threshold line.
        outpath: File path to save the figure. None skips saving.
        show: Whether to display the plot interactively.

    Returns:
        Fitted CooksDistance visualizer instance.
    """
    fig, ax = plt.subplots()

    viz = CooksDistance(
        ax=ax,
        draw_threshold=draw_threshold,
    )

    viz.fit(X, y)

    if outpath:
        viz.show(outpath=outpath, clear_figure=not show)
        logger.info("Cook's distance plot saved to %s", outpath)
    elif show:
        viz.show()
    else:
        viz.finalize()

    logger.info(
        "Cook's distance — %.1f%% of observations exceed influence threshold",
        viz.outlier_percentage_,
    )

    plt.close(fig)
    return viz
