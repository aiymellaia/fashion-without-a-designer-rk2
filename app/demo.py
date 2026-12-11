"""Interactive Streamlit Demo for Variant 7: Fashion Without a Designer.

Run locally with:
    streamlit run app/demo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

from src.api.main import COMPLEMENTARY_MAP
from src.config import (
    CLASS_NAMES,
    FEMININE_CODED_CLASSES,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PROJECT_TITLE,
    STUDENT_ID,
    STUDENT_NAME,
    THESIS,
)
from src.data import extract_silhouette_features, load_fashion_mnist
from src.stage2_generative import ConditionalGenerator, ConvBetaVAE, FashionFeatureCNN

st.set_page_config(page_title="Fashion Without a Designer", layout="wide")


@st.cache_resource
def load_assets():
    s1 = joblib.load(MODELS_DIR / "stage1_clusterer.joblib")
    s3 = joblib.load(MODELS_DIR / "stage3_recommender.joblib")

    cnn = FashionFeatureCNN()
    cnn.load_state_dict(torch.load(MODELS_DIR / "fashion_cnn.pt", map_location="cpu", weights_only=True))
    cnn.eval()

    vae = ConvBetaVAE(latent_dim=16)
    vae.load_state_dict(torch.load(MODELS_DIR / "vae_best.pt", map_location="cpu", weights_only=True))
    vae.eval()

    cgan = ConditionalGenerator(z_dim=64)
    cgan.load_state_dict(torch.load(MODELS_DIR / "cgan_best.pt", map_location="cpu", weights_only=True))
    cgan.eval()

    _, _, x_test, y_test = load_fashion_mnist(download=True)
    return s1, s3, cnn, vae, cgan, x_test, y_test


st.title(f"👗 {PROJECT_TITLE}")
st.caption(f"Student: **{STUDENT_NAME}** (ID: `{STUDENT_ID}`) | Variant 7 | Thesis: *\"{THESIS}\"*")

tabs = st.tabs(["1. Style Recommender", "2. Generate & Interpolate (cGAN / VAE)", "3. Fairness & Drift Dashboard"])

try:
    s1, s3, cnn, vae, cgan, x_test, y_test = load_assets()
except Exception as exc:
    st.error(f"Models not loaded yet ({exc}). Please run Stage 1–3 scripts first.")
    st.stop()

with tabs[0]:
    st.subheader("Live Style Cluster & Fairness-Mitigated Homepage Recommender")
    col1, col2 = st.columns([1, 2])
    with col1:
        cat_pick = st.selectbox("Pick a garment category from real test catalog:", CLASS_NAMES)
        cat_id = CLASS_NAMES.index(cat_pick)
        cat_indices = np.where(y_test == cat_id)[0]
        sample_slot = st.slider("Catalog item index", 0, min(50, len(cat_indices) - 1), 0)
        img = x_test[cat_indices[sample_slot]]

        fig, ax = plt.subplots(figsize=(3, 3))
        ax.imshow(img, cmap="gray_r")
        ax.axis("off")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        img_flat = img.reshape(1, 784)
        with torch.no_grad():
            probs = torch.softmax(cnn(torch.from_numpy(img[None, None, :, :])), dim=1).numpy()[0]
        pred_id = int(np.argmax(probs))
        pred_name = CLASS_NAMES[pred_id]

        cluster_id = int(s1["kmeans"].predict(s1["pca"].transform(img_flat))[0])
        cluster_name = next(
            (p["plain_name"] for p in s1["cluster_profiles"] if p["cluster_id"] == cluster_id),
            f"Cluster {cluster_id}",
        )

        df_f = extract_silhouette_features(img[None, :, :])
        X_rec = s3["scaler"].transform(np.hstack([df_f.values, s3["pca"].transform(img_flat)]))
        score = float(s3["model"].predict_proba(X_rec)[0, 1])
        thr = float(s3["threshold_g1"] if pred_id in FEMININE_CODED_CLASSES else s3["threshold_g0"])

        st.metric("Predicted Garment Category", f"{pred_name} ({probs[pred_id]*100:.1f}%)")
        st.metric("Unsupervised Style Cluster (Stage 1)", f"C{cluster_id}: {cluster_name}")
        st.metric(
            "Fairness-Mitigated Homepage Score (Stage 3)",
            f"{score:.3f} (threshold={thr:.2f})",
            delta="Recommended" if score >= thr else "Standard Catalog",
        )
        st.write("**Complementary Outfit Recommendations:**", ", ".join(COMPLEMENTARY_MAP[pred_name]))

with tabs[1]:
    st.subheader("Interactive Garment Interpolation (Proving Our Thesis)")
    c1, c2 = st.columns(2)
    with c1:
        garment_a = st.selectbox("Start Garment (α = 0.0)", CLASS_NAMES, index=3)
    with c2:
        garment_b = st.selectbox("End Garment (α = 1.0)", CLASS_NAMES, index=4)

    alpha = st.slider("Interpolation factor α", 0.0, 1.0, 0.5, 0.05)
    img_a = x_test[y_test == CLASS_NAMES.index(garment_a)][0]
    img_b = x_test[y_test == CLASS_NAMES.index(garment_b)][0]
    with torch.no_grad():
        za, _ = vae.encode(torch.from_numpy(img_a[None, None, :, :]))
        zb, _ = vae.encode(torch.from_numpy(img_b[None, None, :, :]))
        z_mix = (1.0 - alpha) * za + alpha * zb
        rec_mix = vae.decode(z_mix).squeeze().numpy()

    g1, g2, g3 = st.columns(3)
    for col, im, title in [(g1, img_a, f"Real {garment_a}"), (g2, rec_mix, f"VAE Blend (α={alpha:.2f})"), (g3, img_b, f"Real {garment_b}")]:
        with col:
            fig, ax = plt.subplots(figsize=(2.6, 2.6))
            ax.imshow(im, cmap="gray_r")
            ax.set_title(title, fontsize=9)
            ax.axis("off")
            st.pyplot(fig)
            plt.close(fig)

    st.divider()
    st.subheader("Generate New Design Ideas with Conditional GAN (cGAN)")
    gen_cat = st.selectbox("Target Category for cGAN", CLASS_NAMES, index=3, key="cgan_cat")
    seed_val = st.number_input("Random Seed", min_value=1, max_value=99999, value=38083)
    torch.manual_seed(int(seed_val))
    with torch.no_grad():
        z = torch.randn(6, 64)
        lbl = torch.full((6,), CLASS_NAMES.index(gen_cat), dtype=torch.long)
        fakes = cgan(z, lbl).squeeze(1).numpy()
    fig, axes = plt.subplots(1, 6, figsize=(10, 2.0))
    for i in range(6):
        axes[i].imshow(fakes[i], cmap="gray_r")
        axes[i].axis("off")
    st.pyplot(fig)
    plt.close(fig)

with tabs[2]:
    st.subheader("Saved Audit Figures & Monitoring Summary")
    for title, fname in [
        ("Stage 3: Fairness Trade-Off & Proxy Proof", "stage3_fairness_tradeoff.png"),
        ("Stage 4: Production Drift Simulation (PSI & KS)", "stage4_drift_simulation.png"),
        ("Stage 2: Nearest-Neighbour Memorization Check", "stage2_nn_privacy.png"),
    ]:
        fpath = FIGURES_DIR / fname
        if fpath.exists():
            st.markdown(f"**{title}**")
            st.image(str(fpath), use_container_width=True)

    drift_file = METRICS_DIR / "stage4_drift_results.json"
    if drift_file.exists():
        st.json(json.loads(drift_file.read_text(encoding="utf-8")))
