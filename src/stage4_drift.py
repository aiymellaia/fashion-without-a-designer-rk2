"""Stage 4: Production Drift Simulation using PSI (Population Stability Index) & KS Test.

Simulates two real e-commerce drift scenarios for Fashion Without a Designer:
1) Seasonal Catalog Shift (Winter arrival: 75% Coat/Pullover/Ankle boot + lighting brightness shift)
2) Severe Data Corruption / Orientation Shift (90-degree rotated + noisy catalog uploads)
"""

from __future__ import annotations

import json
from typing import Any, Dict, Tuple

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.stats import ks_2samp

from src.config import BASE_SEED, FIGURES_DIR, METRICS_DIR, MODELS_DIR, WINTER_CLASSES, set_seed
from src.data import extract_silhouette_features, load_fashion_mnist

matplotlib.use("Agg")
sns.set_theme(style="whitegrid", context="notebook")


def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and current 1D arrays.

    Standard thresholds:
      PSI < 0.10: No significant drift (OK)
      0.10 <= PSI < 0.25: Moderate drift (WARNING / MONITOR)
      PSI >= 0.25: Significant drift (CRITICAL / ALERT)
    """
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(ref, quantiles)
    edges[0] = -np.inf
    edges[-1] = np.inf
    # Deduplicate bin edges in case of ties
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, 1.0)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, 1.0)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return max(psi, 0.0)


def compute_ks_test(reference: np.ndarray, current: np.ndarray) -> Tuple[float, float]:
    """Run two-sample Kolmogorov-Smirnov test and return (ks_stat, p_value)."""
    res = ks_2samp(reference, current)
    return float(res.statistic), float(res.pvalue)


def classify_psi_alert(psi_value: float) -> str:
    if psi_value >= 0.25:
        return "CRITICAL"
    if psi_value >= 0.10:
        return "WARNING"
    return "OK"


def evaluate_drift(
    ref_features: Dict[str, np.ndarray], cur_features: Dict[str, np.ndarray]
) -> Dict[str, Any]:
    """Evaluate PSI and KS test across all monitored features and model score."""
    per_feature = {}
    max_psi = 0.0
    for name in ref_features:
        psi = compute_psi(ref_features[name], cur_features[name])
        ks_stat, ks_p = compute_ks_test(ref_features[name], cur_features[name])
        per_feature[name] = {
            "psi": round(psi, 4),
            "alert": classify_psi_alert(psi),
            "ks_statistic": round(ks_stat, 4),
            "ks_pvalue": float(f"{ks_p:.3e}"),
            "ks_drift_detected_p05": bool(ks_p < 0.05),
        }
        max_psi = max(max_psi, psi)
    return {
        "overall_alert": classify_psi_alert(max_psi),
        "max_psi": round(max_psi, 4),
        "features": per_feature,
    }


def _score_images(images: np.ndarray, rec_bundle: Dict[str, Any]) -> Dict[str, np.ndarray]:
    df = extract_silhouette_features(images)
    z = rec_bundle["pca"].transform(images.reshape(len(images), -1))
    X = np.hstack([df.values, z])
    X_s = rec_bundle["scaler"].transform(X)
    probs = rec_bundle["model"].predict_proba(X_s)[:, 1]
    return {
        "fill_density": df["fill_density"].values,
        "mean_intensity": df["mean_intensity"].values,
        "aspect_ratio": df["aspect_ratio"].values,
        "edge_complexity": df["edge_complexity"].values,
        "recommender_score": probs,
    }


def main() -> Dict[str, Any]:
    set_seed(BASE_SEED)
    print("[Stage 4] Running Drift Simulation (PSI & KS test)...")
    _, _, x_test, y_test = load_fashion_mnist(download=True)
    rec_bundle = joblib.load(MODELS_DIR / "stage3_recommender.joblib")

    rng = np.random.default_rng(BASE_SEED)
    # Reference window: first 3,000 balanced test images
    x_ref = x_test[:3000]
    ref_mon = _score_images(x_ref, rec_bundle)

    # Control window (no drift): next 3,000 balanced test images
    x_ok = x_test[3000:6000]
    ok_mon = _score_images(x_ok, rec_bundle)
    control_report = evaluate_drift(ref_mon, ok_mon)

    # Drift Scenario 1: Winter Seasonal Shift (75% Winter garments + mild camera exposure shift)
    winter_mask = np.isin(y_test, list(WINTER_CLASSES))
    winter_pool = x_test[winter_mask]
    other_pool = x_test[~winter_mask]
    n_win = 2250
    n_oth = 750
    x_winter = np.concatenate(
        [
            winter_pool[rng.choice(len(winter_pool), n_win, replace=True)],
            other_pool[rng.choice(len(other_pool), n_oth, replace=True)],
        ],
        axis=0,
    )
    x_winter = np.clip(x_winter * 1.12 + 0.05, 0.0, 1.0).astype(np.float32)
    winter_mon = _score_images(x_winter, rec_bundle)
    winter_report = evaluate_drift(ref_mon, winter_mon)

    # Drift Scenario 2: Severe Corruption / 90-degree rotated mobile uploads
    x_rot = np.rot90(x_ok, k=1, axes=(1, 2)).copy()
    x_rot = np.clip(x_rot + rng.normal(0, 0.08, size=x_rot.shape), 0.0, 1.0).astype(np.float32)
    rot_mon = _score_images(x_rot, rec_bundle)
    rot_report = evaluate_drift(ref_mon, rot_mon)

    # Plot drift comparison
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    sns.kdeplot(ref_mon["fill_density"], ax=axes[0], label="Reference (Balanced)", fill=True, alpha=0.25)
    sns.kdeplot(ok_mon["fill_density"], ax=axes[0], label="Control (No Drift)", linestyle="--")
    sns.kdeplot(winter_mon["fill_density"], ax=axes[0], label="Winter Shift", fill=True, alpha=0.25)
    axes[0].set_title("Feature Drift: Silhouette Fill Density")
    axes[0].legend(fontsize=8)

    sns.kdeplot(ref_mon["recommender_score"], ax=axes[1], label="Reference", fill=True, alpha=0.25)
    sns.kdeplot(winter_mon["recommender_score"], ax=axes[1], label="Winter Shift", fill=True, alpha=0.25)
    sns.kdeplot(rot_mon["recommender_score"], ax=axes[1], label="Rotated Uploads", fill=True, alpha=0.25)
    axes[1].set_title("Model Output Score Distribution Shift")
    axes[1].legend(fontsize=8)

    feat_names = list(ref_mon.keys())
    x_pos = np.arange(len(feat_names))
    w = 0.25
    psi_ok = [control_report["features"][f]["psi"] for f in feat_names]
    psi_win = [winter_report["features"][f]["psi"] for f in feat_names]
    psi_rot = [rot_report["features"][f]["psi"] for f in feat_names]

    axes[2].bar(x_pos - w, psi_ok, width=w, label="Control (OK)", color="#55A868")
    axes[2].bar(x_pos, psi_win, width=w, label="Winter Shift", color="#DD8452")
    axes[2].bar(x_pos + w, psi_rot, width=w, label="Rotated Uploads", color="#C44E52")
    axes[2].axhline(0.10, color="orange", linestyle="--", linewidth=1, label="Warn (0.10)")
    axes[2].axhline(0.25, color="red", linestyle="--", linewidth=1, label="Alert (0.25)")
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels([f.replace("_", "\n") for f in feat_names], fontsize=7.5)
    axes[2].set_ylabel("PSI Value")
    axes[2].set_title("Population Stability Index (PSI) by Feature")
    axes[2].legend(fontsize=7)

    fig.suptitle("Stage 4: Production Drift Simulation (PSI & KS Test)", fontsize=13)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "stage4_drift_simulation.png", dpi=150)
    plt.close(fig)

    results = {
        "student": "Daurenkyzy Aiym",
        "student_id": 38083,
        "stage": 4,
        "thresholds": {"ok": "< 0.10", "warning": "0.10 - 0.25", "critical": ">= 0.25"},
        "control_no_drift": control_report,
        "scenario_1_winter_seasonal_shift": winter_report,
        "scenario_2_rotated_noisy_uploads": rot_report,
    }
    out_path = METRICS_DIR / "stage4_drift_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[Stage 4] Complete! Saved drift metrics to {out_path}")
    return results


if __name__ == "__main__":
    main()
