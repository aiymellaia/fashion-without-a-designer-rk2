"""Central configuration, seeds, paths, and domain constants for Variant 7."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

# Student & Project Metadata
STUDENT_NAME = "Daurenkyzy Aiym"
STUDENT_ID = 38083
VARIANT = 7
PROJECT_TITLE = "Fashion Without a Designer (Generative Style)"
THESIS = "A generator's creativity is interpolation inside its training set."

# Reproducibility: 5 fixed seeds derived from Student ID (38083)
BASE_SEED = 38083
SEEDS = [BASE_SEED + i for i in range(5)]  # [38083, 38084, 38085, 38086, 38087]

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
DOCS_DIR = ROOT_DIR / "docs"

for _d in (DATA_DIR, ARTIFACTS_DIR, FIGURES_DIR, MODELS_DIR, METRICS_DIR, DOCS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Fashion-MNIST class names
CLASS_NAMES = [
    "T-shirt/top",  # 0
    "Trouser",      # 1
    "Pullover",     # 2
    "Dress",        # 3
    "Coat",         # 4
    "Sandal",       # 5
    "Shirt",        # 6
    "Sneaker",      # 7
    "Bag",          # 8
    "Ankle boot",   # 9
]

# High-level style archetypes for business interpretation & fairness audit
# Gender-coded / silhouette archetypes in Zalando's catalog:
# Feminine-coded / Niche-silhouette styles: Dress (3), Sandal (5), Bag (8)
# Unisex / Structured-apparel styles: T-shirt (0), Trouser (1), Pullover (2), Coat (4), Shirt (6), Sneaker (7), Ankle boot (9)
FEMININE_CODED_CLASSES = {3, 5, 8}
FOOTWEAR_CLASSES = {5, 7, 9}
UPPERWEAR_CLASSES = {0, 2, 4, 6}
WINTER_CLASSES = {2, 4, 9}  # Used in Stage 4 seasonal drift simulation
SUMMER_CLASSES = {0, 3, 5}


def set_seed(seed: int = BASE_SEED) -> None:
    """Fix all relevant random seeds for deterministic reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
