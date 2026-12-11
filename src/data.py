"""Data loading and engineered geometric/visual feature utilities for Fashion-MNIST."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from torchvision import datasets, transforms

from src.config import (
    CLASS_NAMES,
    DATA_DIR,
    FEMININE_CODED_CLASSES,
    FOOTWEAR_CLASSES,
    UPPERWEAR_CLASSES,
)


def load_fashion_mnist(
    download: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load Fashion-MNIST as float32 arrays in [0, 1] with shape (N, 28, 28)."""
    tf = transforms.ToTensor()
    train_ds = datasets.FashionMNIST(root=str(DATA_DIR), train=True, download=download, transform=tf)
    test_ds = datasets.FashionMNIST(root=str(DATA_DIR), train=False, download=download, transform=tf)

    x_train = train_ds.data.numpy().astype(np.float32) / 255.0
    y_train = train_ds.targets.numpy().astype(np.int64)
    x_test = test_ds.data.numpy().astype(np.float32) / 255.0
    y_test = test_ds.targets.numpy().astype(np.int64)
    return x_train, y_train, x_test, y_test


def extract_silhouette_features(images: np.ndarray) -> pd.DataFrame:
    """Extract interpretable geometric/visual attributes from 28x28 garment images.

    These features are used in Stage 1 (EDA / cluster profiling), Stage 3 (proxy
    feature and intersectional subgroup analysis), and Stage 4 (drift monitoring).
    """
    n = images.shape[0]
    mask = images > 0.1  # Active garment foreground pixels

    fill_density = mask.mean(axis=(1, 2))
    mean_intensity = images.mean(axis=(1, 2))
    std_intensity = images.std(axis=(1, 2))

    # Bounding box width, height, aspect ratio
    row_has = mask.any(axis=2)  # (N, 28)
    col_has = mask.any(axis=1)  # (N, 28)
    heights = row_has.sum(axis=1).astype(np.float32)
    widths = col_has.sum(axis=1).astype(np.float32)
    aspect_ratio = widths / np.maximum(heights, 1.0)

    # Horizontal symmetry (correlation / 1 - MAE between left & flipped right half)
    flipped = images[:, :, ::-1]
    horiz_symmetry = 1.0 - np.abs(images - flipped).mean(axis=(1, 2))

    # Vertical center of mass (upper vs lower garment distribution)
    y_coords = np.linspace(0.0, 1.0, 28, dtype=np.float32)[None, :, None]
    total_mass = images.sum(axis=(1, 2)) + 1e-6
    vertical_com = (images * y_coords).sum(axis=(1, 2)) / total_mass

    # Edge complexity (mean absolute horizontal + vertical gradient)
    grad_x = np.abs(np.diff(images, axis=2)).mean(axis=(1, 2))
    grad_y = np.abs(np.diff(images, axis=1)).mean(axis=(1, 2))
    edge_complexity = grad_x + grad_y

    # Top-vs-bottom fill ratio (distinguishes dresses/tops/footwear)
    top_fill = mask[:, :14, :].mean(axis=(1, 2))
    bottom_fill = mask[:, 14:, :].mean(axis=(1, 2))
    top_bottom_diff = top_fill - bottom_fill

    return pd.DataFrame(
        {
            "fill_density": fill_density,
            "mean_intensity": mean_intensity,
            "std_intensity": std_intensity,
            "bbox_width": widths / 28.0,
            "bbox_height": heights / 28.0,
            "aspect_ratio": aspect_ratio,
            "horiz_symmetry": horiz_symmetry,
            "vertical_com": vertical_com,
            "edge_complexity": edge_complexity,
            "top_bottom_diff": top_bottom_diff,
        },
        index=np.arange(n),
    )


def get_style_group(y: np.ndarray) -> np.ndarray:
    """Map class IDs to sensitive style group: 1 = Feminine-coded/Niche, 0 = Unisex/Core."""
    return np.array([1 if int(lbl) in FEMININE_CODED_CLASSES else 0 for lbl in y], dtype=np.int64)


def get_macro_category(y: np.ndarray) -> np.ndarray:
    """Map class IDs to coarse business macro-categories."""
    cats = []
    for lbl in y:
        lbl = int(lbl)
        if lbl in FOOTWEAR_CLASSES:
            cats.append("Footwear")
        elif lbl in UPPERWEAR_CLASSES:
            cats.append("Upperwear")
        elif lbl == 1:
            cats.append("Bottomwear")
        elif lbl == 3:
            cats.append("Dress")
        else:
            cats.append("Accessories")
    return np.array(cats)


def class_name(idx: int) -> str:
    return CLASS_NAMES[int(idx)]
