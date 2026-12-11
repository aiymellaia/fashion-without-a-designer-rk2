"""Pydantic schemas for the Fashion Style-Recommender API."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    """Input garment image flattened to 784 floats in [0.0, 1.0]."""

    pixels: List[float] = Field(
        ...,
        min_length=784,
        max_length=784,
        description="Flattened 28x28 grayscale garment image with pixel values in [0.0, 1.0].",
    )

    @field_validator("pixels")
    @classmethod
    def check_pixel_range(cls, values: List[float]) -> List[float]:
        for v in values:
            if not (0.0 <= v <= 1.0):
                raise ValueError("All pixel values must be between 0.0 and 1.0.")
        return values


class PredictResponse(BaseModel):
    predicted_category: str
    category_confidence: float
    style_cluster_id: int
    style_cluster_name: str
    featured_listing_score: float
    recommended_for_homepage: bool
    complementary_styles: List[str]
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_version: str
    models_loaded: bool
    student: str
    variant: int
