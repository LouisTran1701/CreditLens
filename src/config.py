"""Shared paths, split settings and MLP search space."""
from pathlib import Path
from typing import Any

DEFAULT_FOLDS = 5
HOLDOUT_SIZE = 0.20
RANDOM_STATE = 42

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

DEFAULT_LABELED_PATH = DATA_DIR / "loan_dataset.csv"
DEFAULT_UNLABELED_PATH = DATA_DIR / "loan_unlabeled.csv"


MODEL_SLUG = "neural_network"
MODEL_LABEL = "Neural Network (MLP)"
MODEL_GROUP = "Core Model"
FEATURE_MODE = "risk_indicators_19"

MODELS_DIR = BASE_DIR / "models"
DEFAULT_ARTIFACT_PATH = MODELS_DIR / "mlp_pipeline.joblib"

BEST_MLP_PARAMS: dict[str, Any] = {
    "hidden_layer_sizes": (2,),
    "activation": "tanh",
    "solver": "lbfgs",
    "alpha": 0.04,
    "tol": 1e-5,
    "max_iter": 2000,
}

MLP_PARAM_GRID: list[dict[str, Any]] = [
    BEST_MLP_PARAMS,
    {"hidden_layer_sizes": (4,), "activation": "tanh", "solver": "lbfgs", "alpha": 0.2, "tol": 1e-5, "max_iter": 2000},
    {"hidden_layer_sizes": (8, 4), "activation": "tanh", "solver": "lbfgs", "alpha": 0.2, "tol": 1e-5, "max_iter": 2000},
    {"hidden_layer_sizes": (64, 32), "activation": "relu", "solver": "adam", "alpha": 0.5, "early_stopping": True, "max_iter": 300},
    {"hidden_layer_sizes": (128, 64), "activation": "relu", "solver": "adam", "alpha": 0.5, "early_stopping": True, "max_iter": 300},
    {"hidden_layer_sizes": (64, 32), "activation": "relu", "solver": "adam", "alpha": 1.0, "early_stopping": True, "max_iter": 300},
]

# Identify the original labeled CSV without shipping it to the serving host.
ORIGINAL_DATASET = ("c66fa281960c39d932ff6ed163b9b1843f174aa85051424ede47153b9f303ef1", 20_000)
