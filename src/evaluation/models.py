"""
Model factory for creating scikit-learn regression estimators.

Provides a simple registry-based approach to instantiate models from
configuration strings.
"""

import logging
from typing import Any, Dict

from sklearn.base import RegressorMixin
from sklearn.linear_model import (
    ElasticNet,
    ElasticNetCV,
    Lasso,
    LassoCV,
    LinearRegression,
    Ridge,
    RidgeCV,
)

logger = logging.getLogger(__name__)

MODEL_REGISTRY: Dict[str, type] = {
    "LinearRegression": LinearRegression,
    "Ridge": Ridge,
    "RidgeCV": RidgeCV,
    "Lasso": Lasso,
    "LassoCV": LassoCV,
    "ElasticNet": ElasticNet,
    "ElasticNetCV": ElasticNetCV,
}

# Models whose names end with "CV" support AlphaSelection
CV_MODELS = {"RidgeCV", "LassoCV", "ElasticNetCV"}


def create_model(model_type: str, params: Dict[str, Any] = None) -> RegressorMixin:
    """Create a scikit-learn regression estimator by name.

    Args:
        model_type: Model class name from MODEL_REGISTRY.
        params: Keyword arguments passed to the model constructor.

    Returns:
        An unfitted scikit-learn regressor instance.

    Raises:
        ValueError: If model_type is not recognized.
    """
    if model_type not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY.keys()))
        raise ValueError(
            f"Unknown model type '{model_type}'. Available: {available}"
        )

    cls = MODEL_REGISTRY[model_type]
    params = params or {}
    estimator = cls(**params)
    logger.info("Created model: %s(%s)", model_type, params if params else "")
    return estimator


def is_cv_model(model_type: str) -> bool:
    """Check if a model type supports alpha selection (cross-validated)."""
    return model_type in CV_MODELS
