"""
Tests for the regression model evaluation pipeline.

Verifies that each step of the pipeline produces expected outputs
without requiring interactive display.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import pytest

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import load_dataset, split_data
from src.evaluation.models import create_model, is_cv_model
from src.evaluation.pipeline import run_evaluation


class TestDataLoader:
    def test_load_bikeshare(self):
        X, y = load_dataset("bikeshare")
        assert X.shape[0] > 0
        assert X.shape[0] == y.shape[0]

    def test_load_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown dataset"):
            load_dataset("nonexistent")

    def test_split_data(self):
        X, y = load_dataset("bikeshare")
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)
        assert X_train.shape[0] + X_test.shape[0] == X.shape[0]
        assert y_train.shape[0] + y_test.shape[0] == y.shape[0]


class TestModelFactory:
    def test_create_linear_regression(self):
        model = create_model("LinearRegression")
        assert model is not None

    def test_create_ridge_cv(self):
        model = create_model("RidgeCV")
        assert model is not None

    def test_unknown_model_raises(self):
        with pytest.raises(ValueError, match="Unknown model type"):
            create_model("NonexistentModel")

    def test_is_cv_model(self):
        assert is_cv_model("RidgeCV") is True
        assert is_cv_model("LassoCV") is True
        assert is_cv_model("LinearRegression") is False


class TestPipeline:
    def test_default_pipeline(self, tmp_path):
        config = {
            "data": {"dataset": "bikeshare", "test_size": 0.2, "random_state": 42},
            "model": {"type": "LinearRegression", "params": {}},
            "visualizations": {
                "residuals_plot": True,
                "prediction_error": True,
                "alpha_selection": False,
                "cooks_distance": True,
            },
            "output": {
                "save_plots": True,
                "output_dir": str(tmp_path),
                "format": "png",
                "show_plots": False,
            },
        }
        results = run_evaluation(config)

        assert "residuals_plot" in results
        assert "prediction_error" in results
        assert "cooks_distance" in results
        assert (tmp_path / "residuals_plot.png").exists()
        assert (tmp_path / "prediction_error.png").exists()
        assert (tmp_path / "cooks_distance.png").exists()

    def test_cv_model_with_alpha(self, tmp_path):
        config = {
            "data": {"dataset": "bikeshare", "test_size": 0.2, "random_state": 42},
            "model": {"type": "RidgeCV", "params": {}},
            "visualizations": {
                "residuals_plot": False,
                "prediction_error": False,
                "alpha_selection": True,
                "cooks_distance": False,
            },
            "output": {
                "save_plots": True,
                "output_dir": str(tmp_path),
                "format": "png",
                "show_plots": False,
            },
        }
        results = run_evaluation(config)
        assert "alpha_selection" in results
        assert (tmp_path / "alpha_selection.png").exists()
