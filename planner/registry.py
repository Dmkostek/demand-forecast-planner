"""A small model registry: save a trained model with a "model card", load the latest later.

Each version gets a folder holding the fitted models (joblib) and a ``model_card.json`` that
records what a reviewer needs to know: the training window, a fingerprint of the training data,
the features, library versions and backtest accuracy. Scoring jobs load the latest version, so
retraining and serving are separate steps.
"""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from .forecast import FEATURES, Panel


def data_fingerprint(panel: Panel, trained_through: int) -> str:
    """Short hash of the sales history the model was trained on (weeks up to ``trained_through``)."""
    return hashlib.sha256(np.ascontiguousarray(panel.y[:, : trained_through + 1]).tobytes()).hexdigest()[:12]


def save_model(models: dict, panel: Panel, trained_through: int, metrics: dict, out_dir: Path) -> dict:
    """Write the models and model card for this version, and return the card."""
    fingerprint = data_fingerprint(panel, trained_through)
    version = f"week{trained_through:03d}-{fingerprint}"
    folder = out_dir / version
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, folder / "models.joblib")
    card = {
        "version": version,
        "trained_through_week": int(trained_through),
        "trained_through_date": str(panel.weeks[trained_through]),
        "training_data_fingerprint": fingerprint,
        "products": int(len(panel.sku)),
        "features": FEATURES,
        "models": sorted(models),
        "backtest": metrics,
        "libraries": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    (folder / "model_card.json").write_text(json.dumps(card, indent=2))
    return card


def versions(out_dir: Path) -> list[str]:
    return sorted(p.name for p in out_dir.glob("week*") if (p / "model_card.json").exists())


def load_latest(out_dir: Path) -> tuple[dict, dict]:
    """The most recently trained models and their model card."""
    found = versions(out_dir)
    if not found:
        raise FileNotFoundError(f"no saved model in {out_dir}")
    folder = out_dir / found[-1]
    return joblib.load(folder / "models.joblib"), json.loads((folder / "model_card.json").read_text())
