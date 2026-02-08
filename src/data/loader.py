"""
Dataset loading and train/test splitting for regression evaluation.

Wraps Yellowbrick's built-in dataset loaders and scikit-learn's train_test_split
to prepare data for the evaluation pipeline.
"""

import logging
from typing import Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from yellowbrick.datasets import load_bikeshare, load_concrete, load_energy

logger = logging.getLogger(__name__)

# Registry of available dataset loaders
DATASET_LOADERS = {
    "bikeshare": load_bikeshare,
    "concrete": load_concrete,
    "energy": load_energy,
}


def load_dataset(name: str = "bikeshare") -> Tuple[np.ndarray, np.ndarray]:
    """Load a built-in Yellowbrick regression dataset.

    Args:
        name: Dataset name. One of 'bikeshare', 'concrete', 'energy'.

    Returns:
        Tuple of (X, y) where X is the feature matrix and y is the target vector.

    Raises:
        ValueError: If the dataset name is not recognized.
    """
    if name not in DATASET_LOADERS:
        available = ", ".join(sorted(DATASET_LOADERS.keys()))
        raise ValueError(
            f"Unknown dataset '{name}'. Available datasets: {available}"
        )

    loader = DATASET_LOADERS[name]
    X, y = loader()
    logger.info("Loaded '%s' dataset: %d samples, %d features", name, X.shape[0], X.shape[1])
    return X, y


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data into training and test sets.

    Args:
        X: Feature matrix.
        y: Target vector.
        test_size: Fraction of data to reserve for testing.
        random_state: Seed for reproducibility.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    logger.info(
        "Split data: %d train samples, %d test samples (test_size=%.2f)",
        X_train.shape[0],
        X_test.shape[0],
        test_size,
    )
    return X_train, X_test, y_train, y_test
