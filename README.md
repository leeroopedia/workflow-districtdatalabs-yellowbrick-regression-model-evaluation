# Regression Model Evaluation with Yellowbrick

> Visual diagnostics for scikit-learn regression models — residual analysis, prediction error plotting, regularization tuning, and outlier detection in one pipeline.

## Overview

### What is this?

A ready-to-run pipeline that evaluates regression models through four visual diagnostic techniques. It uses [Yellowbrick](https://www.scikit-yb.org/) visualizers on top of scikit-learn to produce publication-quality diagnostic plots that reveal whether a model fits well, where it fails, and which data points are problematic.

### Why use this?

Evaluating regression models by R-squared alone hides important failure modes — heteroskedasticity, systematic prediction bias, outlier sensitivity, and over/under-regularization. This workflow generates the standard set of diagnostic plots that practitioners use to catch these issues, packaged as a single configurable pipeline instead of scattered notebook cells.

### When to use this?

Use this when you have a continuous-target dataset and a scikit-learn regression model, and you need to:

- Diagnose residual patterns before deploying a model
- Compare actual vs. predicted values visually
- Select the right regularization strength for Ridge/Lasso/ElasticNet
- Identify high-influence data points that distort model fitting

**Example use cases:**
- Validating a linear regression on housing price data before a stakeholder presentation
- Checking if residuals show non-linear patterns that suggest a model upgrade
- Tuning RidgeCV alpha on a new dataset and verifying the selection visually
- Screening for outliers in sensor data before training a production model

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-districtdatalabs-yellowbrick-regression-model-evaluation.git
cd workflow-districtdatalabs-yellowbrick-regression-model-evaluation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full evaluation with default settings (LinearRegression on bikeshare data)
python scripts/evaluate.py

# Use a different model and dataset
python scripts/evaluate.py --model Ridge --dataset concrete

# Enable alpha selection for cross-validated models
python scripts/evaluate.py --model RidgeCV --alpha-selection

# Quick one-liner evaluation using Yellowbrick's functional API
python scripts/quick_evaluate.py
```

Plots are saved to the `outputs/` directory by default.

---

## Project Structure

```
workflow-districtdatalabs-yellowbrick-regression-model-evaluation/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Pipeline configuration
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── loader.py             # Dataset loading and train/test splitting
│   ├── visualizers/
│   │   ├── __init__.py
│   │   ├── residuals.py          # ResidualsPlot wrapper
│   │   ├── prediction.py         # PredictionError wrapper
│   │   ├── alpha.py              # AlphaSelection wrapper
│   │   └── cooks.py              # CooksDistance wrapper
│   └── evaluation/
│       ├── __init__.py
│       ├── models.py             # Model factory
│       └── pipeline.py           # Orchestrates the full evaluation
├── scripts/
│   ├── evaluate.py               # Main entry point (configurable)
│   └── quick_evaluate.py         # One-liner quick evaluation
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py          # Pipeline integration tests
├── outputs/                      # Generated plots (gitignored except .gitkeep)
│   └── .gitkeep
└── .gitignore
```

**Why this structure?** The workflow is an evaluation/benchmarking pipeline, so the code is organized by responsibility: `data/` handles loading, `visualizers/` wraps each Yellowbrick diagnostic, `evaluation/` orchestrates the pipeline. The `scripts/` directory provides two entry points — a configurable one and a quick-start one — so users can choose their level of control.

---

## Configuration

All settings live in `config/default.yaml`. Command-line flags override config file values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `data.dataset` | Built-in dataset name | `bikeshare` |
| `data.test_size` | Fraction reserved for test set | `0.2` |
| `model.type` | Scikit-learn model class name | `LinearRegression` |
| `visualizations.residuals_plot` | Generate residuals scatter | `true` |
| `visualizations.prediction_error` | Generate actual-vs-predicted plot | `true` |
| `visualizations.alpha_selection` | Generate alpha tuning curve | `false` |
| `visualizations.cooks_distance` | Generate Cook's distance stem plot | `true` |
| `output.format` | Image format for saved plots | `png` |
| `output.output_dir` | Directory for saved plots | `outputs` |

### Available Models

| Model | Supports Alpha Selection |
|-------|--------------------------|
| `LinearRegression` | No |
| `Ridge` | No |
| `RidgeCV` | Yes |
| `Lasso` | No |
| `LassoCV` | Yes |
| `ElasticNet` | No |
| `ElasticNetCV` | Yes |

---

## Detailed Usage

### Step-by-Step Guide

**Step 1 — Load and split data.** The pipeline loads a Yellowbrick built-in dataset (bikeshare by default: 17,379 samples, 12 features, continuous target) and splits it into training and test sets.

**Step 2 — Analyze residuals.** A `ResidualsPlot` visualizer fits the model on training data and plots residuals (predicted - actual) against predicted values. Look for random scatter around zero; patterns indicate model misspecification.

**Step 3 — Evaluate prediction error.** A `PredictionError` visualizer plots actual vs. predicted values. Points should cluster along the 45-degree identity line.

**Step 4 — Tune regularization (optional).** For CV models like `RidgeCV`, an `AlphaSelection` visualizer shows how error varies across alpha values and marks the optimal choice.

**Step 5 — Detect influential outliers.** A `CooksDistance` visualizer computes Cook's distance for each observation and flags those exceeding the 4/n threshold.

### Advanced Options

```bash
# Save plots as PDF instead of PNG
python scripts/evaluate.py --format pdf

# Custom output directory
python scripts/evaluate.py --output-dir results/experiment_01

# Skip saving, just display (requires GUI)
python scripts/evaluate.py --no-save --show

# Override test split ratio
python scripts/evaluate.py --test-size 0.3
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project follows standard Python conventions with type hints on all function signatures. Linting with `flake8` or `ruff` is recommended.

---

## References

- [Yellowbrick Documentation — Regressor Visualizers](https://www.scikit-yb.org/en/latest/api/regressor/index.html)
- [Yellowbrick GitHub Repository](https://github.com/DistrictDataLabs/yellowbrick)
- [scikit-learn Regression Models](https://scikit-learn.org/stable/supervised_learning.html#supervised-learning)

---

## License

This project is released under the Apache 2.0 License, consistent with the Yellowbrick library.
