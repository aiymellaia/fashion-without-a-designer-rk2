"""Unit and integration tests for Variant 7 (FastAPI, Pydantic validation, Drift, Models)."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import app, load_service_artifacts
from src.config import BASE_SEED, MODELS_DIR, set_seed
from src.data import extract_silhouette_features
from src.stage4_drift import classify_psi_alert, compute_ks_test, compute_psi

client = TestClient(app)


def test_health_endpoint_returns_200_and_metadata() -> None:
    """Test 1: /health endpoint responds with HTTP 200 and required metadata."""
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["student"] == "Daurenkyzy Aiym"
    assert body["variant"] == 7
    assert "model_version" in body
    assert body["status"] in {"ok", "degraded_models_missing"}


def test_predict_rejects_wrong_length_payload() -> None:
    """Test 2: Pydantic validation rejects input vectors whose length != 784."""
    resp = client.post("/predict", json={"pixels": [0.1, 0.2, 0.3]})
    assert resp.status_code == 422


def test_predict_rejects_out_of_range_pixels() -> None:
    """Test 3: Pydantic validation rejects pixel values outside [0.0, 1.0]."""
    bad_pixels = [0.5] * 783 + [1.5]
    resp = client.post("/predict", json={"pixels": bad_pixels})
    assert resp.status_code == 422


def test_predict_valid_garment_end_to_end() -> None:
    """Test 4: /predict returns valid category, style cluster, and recommendation when models exist."""
    load_service_artifacts.cache_clear()
    has_models = (
        (MODELS_DIR / "stage1_clusterer.joblib").exists()
        and (MODELS_DIR / "fashion_cnn.pt").exists()
        and (MODELS_DIR / "stage3_recommender.joblib").exists()
    )
    if not has_models:
        pytest.skip("Model artifacts not present in CI without training; validated locally after training.")

    set_seed(BASE_SEED)
    # Construct a clean vertical trouser-like synthetic silhouette in [0, 1]
    img = np.zeros((28, 28), dtype=np.float32)
    img[3:25, 9:13] = 0.85
    img[3:25, 15:19] = 0.85
    img[3:10, 9:19] = 0.85

    resp = client.post("/predict", json={"pixels": img.ravel().tolist()})
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data["predicted_category"], str)
    assert 0.0 <= data["category_confidence"] <= 1.0
    assert isinstance(data["style_cluster_id"], int)
    assert 0.0 <= data["featured_listing_score"] <= 1.0
    assert isinstance(data["recommended_for_homepage"], bool)
    assert len(data["complementary_styles"]) >= 1


def test_predict_is_deterministic() -> None:
    """Test 5: Repeated identical calls to /predict yield identical outputs."""
    has_models = (MODELS_DIR / "fashion_cnn.pt").exists()
    if not has_models:
        pytest.skip("Model artifacts not present.")

    pixels = np.linspace(0.0, 1.0, 784, dtype=np.float32).tolist()
    r1 = client.post("/predict", json={"pixels": pixels}).json()
    r2 = client.post("/predict", json={"pixels": pixels}).json()
    assert r1 == r2


def test_silhouette_feature_extractor_shapes_and_bounds() -> None:
    """Test 6: Engineered silhouette geometry features have valid columns and finite values."""
    imgs = np.zeros((4, 28, 28), dtype=np.float32)
    imgs[:, 4:24, 6:22] = 0.8
    df = extract_silhouette_features(imgs)
    assert len(df) == 4
    assert {"fill_density", "aspect_ratio", "horiz_symmetry", "edge_complexity"}.issubset(df.columns)
    assert np.isfinite(df.values).all()
    assert (df["horiz_symmetry"] > 0.99).all()


def test_psi_and_ks_detect_drift_accurately() -> None:
    """Test 7: PSI & KS stay low on identical distributions and trigger CRITICAL on shifted data."""
    rng = np.random.default_rng(BASE_SEED)
    ref = rng.normal(0.0, 1.0, size=2000)
    same = rng.normal(0.0, 1.0, size=2000)
    shifted = rng.normal(1.2, 1.0, size=2000)

    psi_ok = compute_psi(ref, same)
    psi_bad = compute_psi(ref, shifted)
    _, p_ok = compute_ks_test(ref, same)
    _, p_bad = compute_ks_test(ref, shifted)

    assert classify_psi_alert(psi_ok) == "OK"
    assert classify_psi_alert(psi_bad) == "CRITICAL"
    assert p_ok > 0.01
    assert p_bad < 1e-10
