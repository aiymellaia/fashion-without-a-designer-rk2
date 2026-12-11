"""FastAPI Style-Recommender Service for Fashion Without a Designer (Variant 7).

Endpoints:
  - GET  /health  : liveness/readiness probe & model version
  - POST /predict : predicts garment category, unsupervised style cluster,
                    fairness-mitigated homepage recommendation score, and complementary styles
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List

import joblib
import numpy as np
import torch
from fastapi import FastAPI, HTTPException

from src.api.schemas import HealthResponse, PredictRequest, PredictResponse
from src.config import CLASS_NAMES, FEMININE_CODED_CLASSES, MODELS_DIR, STUDENT_NAME, VARIANT
from src.data import extract_silhouette_features
from src.stage2_generative import FashionFeatureCNN

MODEL_VERSION = "v1.0.0-seed38083"

COMPLEMENTARY_MAP: Dict[str, List[str]] = {
    "T-shirt/top": ["Trouser", "Sneaker", "Bag"],
    "Trouser": ["Shirt", "Pullover", "Ankle boot"],
    "Pullover": ["Trouser", "Coat", "Ankle boot"],
    "Dress": ["Sandal", "Bag", "Coat"],
    "Coat": ["Pullover", "Trouser", "Ankle boot"],
    "Sandal": ["Dress", "T-shirt/top", "Bag"],
    "Shirt": ["Trouser", "Coat", "Bag"],
    "Sneaker": ["T-shirt/top", "Trouser", "Pullover"],
    "Bag": ["Dress", "Coat", "Sandal"],
    "Ankle boot": ["Coat", "Trouser", "Pullover"],
}

app = FastAPI(
    title="Fashion Without a Designer — Style Recommender API",
    description=(
        "MLOps deployment for Variant 7 (Daurenkyzy Aiym, ID: 38083). "
        "Combines Stage 1 style clustering, Stage 2 CNN style recognition, and Stage 3 fairness-mitigated scoring."
    ),
    version=MODEL_VERSION,
)


@lru_cache(maxsize=1)
def load_service_artifacts() -> Dict[str, Any]:
    """Lazy-load trained artifacts from disk; gracefully handle missing files during dry tests."""
    bundle: Dict[str, Any] = {"loaded": False}
    s1_path = MODELS_DIR / "stage1_clusterer.joblib"
    s2_path = MODELS_DIR / "fashion_cnn.pt"
    s3_path = MODELS_DIR / "stage3_recommender.joblib"

    if s1_path.exists() and s2_path.exists() and s3_path.exists():
        s1 = joblib.load(s1_path)
        s3 = joblib.load(s3_path)
        cnn = FashionFeatureCNN()
        cnn.load_state_dict(torch.load(s2_path, map_location="cpu", weights_only=True))
        cnn.eval()
        bundle.update({"loaded": True, "stage1": s1, "cnn": cnn, "stage3": s3})
    return bundle


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    artifacts = load_service_artifacts()
    return HealthResponse(
        status="ok" if artifacts["loaded"] else "degraded_models_missing",
        model_version=MODEL_VERSION,
        models_loaded=bool(artifacts["loaded"]),
        student=STUDENT_NAME,
        variant=VARIANT,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    artifacts = load_service_artifacts()
    if not artifacts["loaded"]:
        raise HTTPException(
            status_code=503,
            detail="Trained model artifacts not found. Run Stage 1-3 training scripts first.",
        )

    img = np.asarray(req.pixels, dtype=np.float32).reshape(1, 28, 28)
    img_flat = img.reshape(1, 784)

    # 1. Stage 2 CNN garment classification
    with torch.no_grad():
        logits = artifacts["cnn"](torch.from_numpy(img[:, None, :, :]))
        probs = torch.softmax(logits, dim=1).numpy()[0]
    cat_idx = int(np.argmax(probs))
    cat_name = CLASS_NAMES[cat_idx]
    cat_conf = float(probs[cat_idx])

    # 2. Stage 1 unsupervised style cluster assignment
    s1 = artifacts["stage1"]
    z_pca = s1["pca"].transform(img_flat)
    cluster_id = int(s1["kmeans"].predict(z_pca)[0])
    cluster_name = next(
        (p["plain_name"] for p in s1["cluster_profiles"] if p["cluster_id"] == cluster_id),
        f"Style Cluster {cluster_id}",
    )

    # 3. Stage 3 fairness-mitigated featured listing recommendation
    s3 = artifacts["stage3"]
    df_feat = extract_silhouette_features(img)
    z_rec = s3["pca"].transform(img_flat)
    X_rec = s3["scaler"].transform(np.hstack([df_feat.values, z_rec]))
    feat_score = float(s3["model"].predict_proba(X_rec)[0, 1])

    is_fem_niche = cat_idx in FEMININE_CODED_CLASSES
    threshold = float(s3["threshold_g1"] if is_fem_niche else s3["threshold_g0"])
    recommended = bool(feat_score >= threshold)

    return PredictResponse(
        predicted_category=cat_name,
        category_confidence=round(cat_conf, 4),
        style_cluster_id=cluster_id,
        style_cluster_name=cluster_name,
        featured_listing_score=round(feat_score, 4),
        recommended_for_homepage=recommended,
        complementary_styles=COMPLEMENTARY_MAP.get(cat_name, ["Bag", "Trouser"]),
        model_version=MODEL_VERSION,
    )
