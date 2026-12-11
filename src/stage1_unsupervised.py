"""Stage 1: Unsupervised Learning — EDA, Dimensionality Reduction, Clustering & Null-Model Trap.

Variant 7: Fashion Without a Designer (Daurenkyzy Aiym, ID: 38083).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import umap
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

from src.config import (
    BASE_SEED,
    CLASS_NAMES,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    SEEDS,
    set_seed,
)
from src.data import extract_silhouette_features, load_fashion_mnist

matplotlib.use("Agg")
sns.set_theme(style="whitegrid", context="notebook")


def _stratified_subsample(
    x: np.ndarray, y: np.ndarray, n_per_class: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx_list = []
    for c in range(10):
        c_idx = np.where(y == c)[0]
        chosen = rng.choice(c_idx, size=min(n_per_class, len(c_idx)), replace=False)
        idx_list.append(chosen)
    idx = np.concatenate(idx_list)
    rng.shuffle(idx)
    return x[idx], y[idx]


def run_eda(x_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Any]:
    """Generate EDA figures and dataset summary statistics."""
    feats = extract_silhouette_features(x_train[:10000])
    feats["label"] = y_train[:10000]
    feats["class_name"] = [CLASS_NAMES[i] for i in y_train[:10000]]

    # 1. Sample grid + mean class prototypes
    fig, axes = plt.subplots(2, 10, figsize=(15, 3.6))
    for c in range(10):
        c_imgs = x_train[y_train == c]
        axes[0, c].imshow(c_imgs[0], cmap="gray_r")
        axes[0, c].set_title(CLASS_NAMES[c], fontsize=8)
        axes[0, c].axis("off")

        axes[1, c].imshow(c_imgs.mean(axis=0), cmap="magma")
        axes[1, c].axis("off")
    axes[0, 0].set_ylabel("Sample", fontsize=9)
    axes[1, 0].set_ylabel("Mean", fontsize=9)
    fig.suptitle("Fashion-MNIST EDA: Example Garments (Top) & Mean Silhouettes (Bottom)", fontsize=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "stage1_eda_prototypes.png", dpi=150)
    plt.close(fig)

    # 2. Geometric silhouette feature distributions by category
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    sns.boxplot(data=feats, x="class_name", y="fill_density", ax=axes[0], color="#4C72B0")
    axes[0].set_title("Pixel Fill Density by Class")
    axes[0].tick_params(axis="x", rotation=45)

    sns.boxplot(data=feats, x="class_name", y="aspect_ratio", ax=axes[1], color="#55A868")
    axes[1].set_title("Silhouette Aspect Ratio (Width / Height)")
    axes[1].tick_params(axis="x", rotation=45)

    sns.boxplot(data=feats, x="class_name", y="edge_complexity", ax=axes[2], color="#C44E52")
    axes[2].set_title("Visual Edge Complexity by Class")
    axes[2].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "stage1_eda_features.png", dpi=150)
    plt.close(fig)

    # Compute pairwise cosine similarity between mean class prototypes
    means = np.array([x_train[y_train == c].mean(axis=0).ravel() for c in range(10)])
    norms = np.linalg.norm(means, axis=1, keepdims=True) + 1e-8
    cos_sim = (means @ means.T) / (norms @ norms.T)

    # Find top confusing non-identical pairs
    pairs = []
    for i in range(10):
        for j in range(i + 1, 10):
            pairs.append((float(cos_sim[i, j]), CLASS_NAMES[i], CLASS_NAMES[j]))
    pairs.sort(reverse=True)

    counts = {CLASS_NAMES[c]: int((y_train == c).sum()) for c in range(10)}
    return {
        "n_train": int(len(x_train)),
        "image_shape": [28, 28],
        "class_counts_train": counts,
        "global_pixel_mean": float(x_train.mean()),
        "global_pixel_std": float(x_train.std()),
        "top_similar_class_pairs": [
            {"pair": f"{a} vs {b}", "prototype_cosine_sim": round(sim, 4)}
            for sim, a, b in pairs[:5]
        ],
    }


def run_dimensionality_reduction(
    x_sub: np.ndarray, y_sub: np.ndarray
) -> tuple[np.ndarray, PCA, Dict[str, Any]]:
    """Run PCA, t-SNE (perplexity sweep: 5, 30, 100), and UMAP."""
    x_flat = x_sub.reshape(len(x_sub), -1)

    # Fit PCA (50 components for clustering, 2D for visualization)
    pca_50 = PCA(n_components=50, random_state=BASE_SEED)
    z_pca50 = pca_50.fit_transform(x_flat)
    cum_var = np.cumsum(pca_50.explained_variance_ratio_)

    # 1. t-SNE perplexity comparison (Variant 7 explicit requirement!)
    perplexities = [5, 30, 100]
    tsne_embeddings = {}
    for perp in perplexities:
        tsne = TSNE(
            n_components=2,
            perplexity=perp,
            init="pca",
            learning_rate="auto",
            random_state=BASE_SEED,
        )
        tsne_embeddings[perp] = tsne.fit_transform(z_pca50)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    palette = sns.color_palette("tab10", 10)
    for ax, perp in zip(axes, perplexities):
        emb = tsne_embeddings[perp]
        for c in range(10):
            m = y_sub == c
            ax.scatter(emb[m, 0], emb[m, 1], s=8, alpha=0.65, color=palette[c], label=CLASS_NAMES[c])
        ax.set_title(f"t-SNE (perplexity = {perp})")
        ax.set_xticks([])
        ax.set_yticks([])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02), markerscale=2)
    fig.suptitle("Stage 1: How t-SNE Perplexity Changes the Style Landscape", fontsize=13)
    plt.tight_layout(rect=[0, 0.08, 1, 0.95])
    plt.savefig(FIGURES_DIR / "stage1_tsne_perplexity.png", dpi=150)
    plt.close(fig)

    # 2. UMAP
    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=BASE_SEED)
    z_umap = reducer.fit_transform(z_pca50)

    # Side-by-side comparison: PCA vs t-SNE (30) vs UMAP
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    methods = [
        ("PCA (2D)", z_pca50[:, :2]),
        ("t-SNE (perplexity=30)", tsne_embeddings[30]),
        ("UMAP (n_neighbors=15)", z_umap),
    ]
    for ax, (title, emb) in zip(axes, methods):
        for c in range(10):
            m = y_sub == c
            ax.scatter(emb[m, 0], emb[m, 1], s=8, alpha=0.65, color=palette[c], label=CLASS_NAMES[c])
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02), markerscale=2)
    fig.suptitle("Stage 1: Dimensionality Reduction Comparison (PCA vs t-SNE vs UMAP)", fontsize=13)
    plt.tight_layout(rect=[0, 0.08, 1, 0.95])
    plt.savefig(FIGURES_DIR / "stage1_dr_comparison.png", dpi=150)
    plt.close(fig)

    # Trustworthiness / neighborhood preservation (2D vs PCA-50)
    from sklearn.manifold import trustworthiness

    sub_n = 1500
    trust_scores = {
        "pca_2d": float(trustworthiness(z_pca50[:sub_n], z_pca50[:sub_n, :2], n_neighbors=15)),
        "tsne_perp5": float(trustworthiness(z_pca50[:sub_n], tsne_embeddings[5][:sub_n], n_neighbors=15)),
        "tsne_perp30": float(trustworthiness(z_pca50[:sub_n], tsne_embeddings[30][:sub_n], n_neighbors=15)),
        "tsne_perp100": float(trustworthiness(z_pca50[:sub_n], tsne_embeddings[100][:sub_n], n_neighbors=15)),
        "umap_2d": float(trustworthiness(z_pca50[:sub_n], z_umap[:sub_n], n_neighbors=15)),
    }

    dr_stats = {
        "pca_var_explained_2d": float(cum_var[1]),
        "pca_var_explained_10d": float(cum_var[9]),
        "pca_var_explained_50d": float(cum_var[-1]),
        "trustworthiness_k15": trust_scores,
    }
    return z_pca50, pca_50, dr_stats


def select_k_and_cluster(
    z_pca50: np.ndarray, x_sub: np.ndarray, y_sub: np.ndarray
) -> tuple[KMeans, int, Dict[str, Any]]:
    """Select k using 4 criteria (5 seeds), compare K-Means/GMM/Agglomerative/DBSCAN, run 20-bootstrap ARI."""
    k_values = [3, 4, 5, 6, 7, 8, 9, 10, 12]
    criteria_records: List[Dict[str, Any]] = []

    for k in k_values:
        inertias, sils, dbs, chs = [], [], [], []
        for s in SEEDS:
            km = KMeans(n_clusters=k, n_init=10, random_state=s)
            preds = km.fit_predict(z_pca50)
            inertias.append(float(km.inertia_))
            sils.append(float(silhouette_score(z_pca50, preds)))
            dbs.append(float(davies_bouldin_score(z_pca50, preds)))
            chs.append(float(calinski_harabasz_score(z_pca50, preds)))
        criteria_records.append(
            {
                "k": k,
                "inertia_mean": float(np.mean(inertias)),
                "inertia_std": float(np.std(inertias)),
                "silhouette_mean": float(np.mean(sils)),
                "silhouette_std": float(np.std(sils)),
                "davies_bouldin_mean": float(np.mean(dbs)),
                "davies_bouldin_std": float(np.std(dbs)),
                "calinski_harabasz_mean": float(np.mean(chs)),
                "calinski_harabasz_std": float(np.std(chs)),
            }
        )

    df_k = pd.DataFrame(criteria_records)

    # Plot 4 criteria for choosing k
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].errorbar(df_k["k"], df_k["inertia_mean"], yerr=df_k["inertia_std"], marker="o")
    axes[0, 0].set_title("1. Elbow Method (Inertia, lower=tighter)")
    axes[0, 0].set_xlabel("k")

    axes[0, 1].errorbar(df_k["k"], df_k["silhouette_mean"], yerr=df_k["silhouette_std"], marker="o", color="#55A868")
    axes[0, 1].set_title("2. Silhouette Score (higher=better)")
    axes[0, 1].set_xlabel("k")

    axes[1, 0].errorbar(df_k["k"], df_k["davies_bouldin_mean"], yerr=df_k["davies_bouldin_std"], marker="o", color="#C44E52")
    axes[1, 0].set_title("3. Davies-Bouldin Index (lower=better)")
    axes[1, 0].set_xlabel("k")

    axes[1, 1].errorbar(df_k["k"], df_k["calinski_harabasz_mean"], yerr=df_k["calinski_harabasz_std"], marker="o", color="#8172B2")
    axes[1, 1].set_title("4. Calinski-Harabasz Index (higher=better)")
    axes[1, 1].set_xlabel("k")

    fig.suptitle("Stage 1: Choosing Number of Style Clusters (5 runs, mean ± std)", fontsize=13)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "stage1_k_selection.png", dpi=150)
    plt.close(fig)

    # Select k=6 (or best trade-off between Silhouette, Davies-Bouldin, Elbow and business interpretability)
    # Note: on Fashion-MNIST, k=5..7 typically maximizes Silhouette/DB while separating major style archetypes
    # (Trouser, Dress/Top, Heavy Outerwear, Sneakers/Sandals, Ankle Boots, Bags).
    # Let's pick best_k cleanly from composite rank of Silhouette & Davies-Bouldin in [5..8]
    cand = df_k[df_k["k"].between(5, 8)].copy()
    cand["rank_sil"] = cand["silhouette_mean"].rank(ascending=False)
    cand["rank_db"] = cand["davies_bouldin_mean"].rank(ascending=True)
    cand["rank_ch"] = cand["calinski_harabasz_mean"].rank(ascending=False)
    cand["composite"] = cand["rank_sil"] + cand["rank_db"] + cand["rank_ch"]
    best_k = int(cand.sort_values("composite").iloc[0]["k"])

    # Compare clustering algorithms at best_k across 5 seeds (mean ± std)
    method_results: Dict[str, Any] = {}

    # 1. K-Means (5 seeds)
    km_sils, km_dbs, km_aris, km_nmis = [], [], [], []
    for s in SEEDS:
        km = KMeans(n_clusters=best_k, n_init=10, random_state=s)
        p = km.fit_predict(z_pca50)
        km_sils.append(silhouette_score(z_pca50, p))
        km_dbs.append(davies_bouldin_score(z_pca50, p))
        km_aris.append(adjusted_rand_score(y_sub, p))
        km_nmis.append(normalized_mutual_info_score(y_sub, p))
    method_results["kmeans"] = {
        "silhouette_mean": float(np.mean(km_sils)),
        "silhouette_std": float(np.std(km_sils)),
        "davies_bouldin_mean": float(np.mean(km_dbs)),
        "davies_bouldin_std": float(np.std(km_dbs)),
        "ari_vs_true_mean": float(np.mean(km_aris)),
        "ari_vs_true_std": float(np.std(km_aris)),
        "nmi_vs_true_mean": float(np.mean(km_nmis)),
        "nmi_vs_true_std": float(np.std(km_nmis)),
    }

    # 2. Gaussian Mixture Model (5 seeds on PCA-30 for numerical stability)
    z_pca30 = z_pca50[:, :30]
    gmm_sils, gmm_dbs, gmm_aris, gmm_nmis, gmm_bics = [], [], [], [], []
    for s in SEEDS:
        gmm = GaussianMixture(n_components=best_k, covariance_type="diag", random_state=s, n_init=3)
        p = gmm.fit_predict(z_pca30)
        gmm_sils.append(silhouette_score(z_pca50, p))
        gmm_dbs.append(davies_bouldin_score(z_pca50, p))
        gmm_aris.append(adjusted_rand_score(y_sub, p))
        gmm_nmis.append(normalized_mutual_info_score(y_sub, p))
        gmm_bics.append(gmm.bic(z_pca30))
    method_results["gmm_diag"] = {
        "silhouette_mean": float(np.mean(gmm_sils)),
        "silhouette_std": float(np.std(gmm_sils)),
        "davies_bouldin_mean": float(np.mean(gmm_dbs)),
        "davies_bouldin_std": float(np.std(gmm_dbs)),
        "ari_vs_true_mean": float(np.mean(gmm_aris)),
        "ari_vs_true_std": float(np.std(gmm_aris)),
        "nmi_vs_true_mean": float(np.mean(gmm_nmis)),
        "nmi_vs_true_std": float(np.std(gmm_nmis)),
        "bic_mean": float(np.mean(gmm_bics)),
    }

    # 3. Agglomerative Clustering (Ward linkage, deterministic)
    agg = AgglomerativeClustering(n_clusters=best_k, linkage="ward")
    p_agg = agg.fit_predict(z_pca50)
    method_results["agglomerative_ward"] = {
        "silhouette": float(silhouette_score(z_pca50, p_agg)),
        "davies_bouldin": float(davies_bouldin_score(z_pca50, p_agg)),
        "ari_vs_true": float(adjusted_rand_score(y_sub, p_agg)),
        "nmi_vs_true": float(normalized_mutual_info_score(y_sub, p_agg)),
    }

    # 4. DBSCAN diagnostic (why DBSCAN struggles on high-D fashion image embeddings — Viva Q2!)
    dbscan_diag = []
    for eps in [2.5, 4.0, 5.5, 7.0]:
        db = DBSCAN(eps=eps, min_samples=15)
        p_db = db.fit_predict(z_pca50)
        n_noise = int((p_db == -1).sum())
        n_clusters = len(set(p_db) - {-1})
        dbscan_diag.append(
            {
                "eps": eps,
                "n_clusters": n_clusters,
                "noise_fraction": round(n_noise / len(p_db), 4),
            }
        )
    method_results["dbscan_diagnostic"] = dbscan_diag

    # Fit reference K-Means model at best_k
    ref_km = KMeans(n_clusters=best_k, n_init=20, random_state=BASE_SEED)
    ref_labels = ref_km.fit_predict(z_pca50)

    # 5. Stability over 20 bootstrap samples (Adjusted Rand Index)
    rng = np.random.default_rng(BASE_SEED)
    n = len(z_pca50)
    boot_aris = []
    for b in range(20):
        boot_idx = rng.integers(0, n, size=n)
        km_b = KMeans(n_clusters=best_k, n_init=10, random_state=BASE_SEED + 100 + b)
        boot_labels = km_b.fit_predict(z_pca50[boot_idx])
        ari_b = adjusted_rand_score(ref_labels[boot_idx], boot_labels)
        boot_aris.append(float(ari_b))

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.hist(boot_aris, bins=10, color="#4C72B0", edgecolor="white", alpha=0.85)
    ax.axvline(np.mean(boot_aris), color="#C44E52", linestyle="--", linewidth=2,
               label=f"Mean ARI = {np.mean(boot_aris):.3f} ± {np.std(boot_aris):.3f}")
    ax.set_title(f"Stage 1: Cluster Stability over 20 Bootstrap Samples (K-Means, k={best_k})")
    ax.set_xlabel("Adjusted Rand Index (ARI) vs Reference Clustering")
    ax.set_ylabel("Count")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "stage1_bootstrap_ari.png", dpi=150)
    plt.close(fig)

    # 6. Plain-language cluster profiles
    feats_sub = extract_silhouette_features(x_sub)
    profiles = []
    fig, axes = plt.subplots(1, best_k, figsize=(2.6 * best_k, 3.6))
    if best_k == 1:
        axes = [axes]

    for c_id in range(best_k):
        mask = ref_labels == c_id
        c_imgs = x_sub[mask]
        c_y = y_sub[mask]
        c_feats = feats_sub[mask]
        counts = pd.Series(c_y).value_counts()
        top_classes = [
            {"class": CLASS_NAMES[int(idx)], "share": round(float(cnt / len(c_y)), 3)}
            for idx, cnt in counts.head(3).items()
        ]
        dominant = top_classes[0]["class"]
        second = top_classes[1]["class"] if len(top_classes) > 1 else ""

        # Plain-language archetype label based on dominant classes
        dom_set = {t["class"] for t in top_classes[:2]}
        if dom_set & {"Sneaker", "Sandal"} and "Ankle boot" not in dom_set:
            plain_name = "Casual Low-Top Footwear"
        elif "Ankle boot" in dom_set:
            plain_name = "Structured Boots & Heavy Footwear"
        elif "Trouser" in dom_set:
            plain_name = "Trousers & Vertical Bottoms"
        elif "Bag" in dom_set:
            plain_name = "Bags & Square Accessories"
        elif dom_set & {"Coat", "Pullover"}:
            plain_name = "Layered Outerwear & Knitwear"
        elif dom_set & {"Dress", "T-shirt/top"}:
            plain_name = "Lightweight Tops & Dresses"
        else:
            plain_name = f"{dominant} & {second} Group"

        plain_desc = (
            f"Contains {int(mask.sum())} garments ({mask.mean()*100:.1f}% of catalog). "
            f"Dominated by {top_classes[0]['class']} ({top_classes[0]['share']*100:.0f}%)"
            + (f" and {top_classes[1]['class']} ({top_classes[1]['share']*100:.0f}%)." if len(top_classes) > 1 else ".")
            + f" Mean fill density={c_feats['fill_density'].mean():.2f}, aspect ratio={c_feats['aspect_ratio'].mean():.2f}."
        )
        profiles.append(
            {
                "cluster_id": c_id,
                "plain_name": plain_name,
                "size": int(mask.sum()),
                "share": round(float(mask.mean()), 4),
                "top_classes": top_classes,
                "mean_fill_density": round(float(c_feats["fill_density"].mean()), 3),
                "mean_aspect_ratio": round(float(c_feats["aspect_ratio"].mean()), 3),
                "mean_edge_complexity": round(float(c_feats["edge_complexity"].mean()), 3),
                "description": plain_desc,
            }
        )

        axes[c_id].imshow(c_imgs.mean(axis=0), cmap="magma")
        axes[c_id].set_title(
            f"C{c_id}: {plain_name}\n({top_classes[0]['class']} {top_classes[0]['share']*100:.0f}%)",
            fontsize=8,
        )
        axes[c_id].axis("off")

    fig.suptitle(f"Stage 1: Discovered Style Cluster Prototypes (K-Means, k={best_k})", fontsize=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "stage1_cluster_profiles.png", dpi=150)
    plt.close(fig)

    summary = {
        "k_selection_table": criteria_records,
        "selected_k": best_k,
        "method_comparison": method_results,
        "bootstrap_20_ari": {
            "mean": float(np.mean(boot_aris)),
            "std": float(np.std(boot_aris)),
            "min": float(np.min(boot_aris)),
            "max": float(np.max(boot_aris)),
        },
        "cluster_profiles": profiles,
    }
    return ref_km, best_k, summary


def run_null_model_trap(z_pca50: np.ndarray, best_k: int) -> Dict[str, Any]:
    """Trap experiment: demonstrate when good-looking clusters mean nothing.

    1) Isotropic Gaussian noise with matched dimensionality & variance (zero true clusters).
    2) Elongated 1D unimodal Gaussian blob (no discrete clusters, yet k=2 yields high Silhouette!).
    Shows t-SNE at perplexity=5 hallucinating 'islands' from pure noise AND k=2 yielding
    deceptively high Silhouette on unimodal continuous data.
    """
    rng = np.random.default_rng(BASE_SEED)
    n = 2000
    real_sample = z_pca50[:n]

    # Null 1: Feature-wise permuted data (destroys all correlations / cluster structure)
    null_perm = real_sample.copy()
    for col in range(null_perm.shape[1]):
        rng.shuffle(null_perm[:, col])

    # Null 2: Single unimodal elongated Gaussian (zero clusters, just 1 continuous axis)
    unimodal_2d = rng.normal(loc=0.0, scale=[5.0, 0.5], size=(n, 2))
    km_uni = KMeans(n_clusters=2, n_init=10, random_state=BASE_SEED)
    p_uni = km_uni.fit_predict(unimodal_2d)
    sil_uni_k2 = float(silhouette_score(unimodal_2d, p_uni))

    # Compare real vs permuted-null K-Means at best_k and bootstrap stability
    km_real = KMeans(n_clusters=best_k, n_init=10, random_state=BASE_SEED)
    p_real = km_real.fit_predict(real_sample)
    sil_real = float(silhouette_score(real_sample, p_real))

    km_null = KMeans(n_clusters=best_k, n_init=10, random_state=BASE_SEED)
    p_null = km_null.fit_predict(null_perm)
    sil_null = float(silhouette_score(null_perm, p_null))

    # Bootstrap stability on null vs real (10 resamples for speed)
    null_boot_aris = []
    for b in range(10):
        idx = rng.integers(0, n, size=n)
        pb = KMeans(n_clusters=best_k, n_init=5, random_state=BASE_SEED + 500 + b).fit_predict(null_perm[idx])
        null_boot_aris.append(float(adjusted_rand_score(p_null[idx], pb)))

    # t-SNE on pure permuted noise at low perplexity=5 (creates fake islands!)
    tsne_null_p5 = TSNE(n_components=2, perplexity=5, init="pca", learning_rate="auto", random_state=BASE_SEED).fit_transform(null_perm[:1200])
    p_null_sub = p_null[:1200]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].scatter(tsne_null_p5[:, 0], tsne_null_p5[:, 1], c=p_null_sub, cmap="tab10", s=10, alpha=0.7)
    axes[0].set_title(f"TRAP 1: t-SNE (perp=5) on Pure Permuted Noise\nLooks like islands! (Null Sil={sil_null:.3f})")
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    axes[1].scatter(unimodal_2d[:, 0], unimodal_2d[:, 1], c=p_uni, cmap="coolwarm", s=10, alpha=0.7)
    axes[1].set_title(f"TRAP 2: Single Unimodal Gaussian Split (k=2)\nHigh Silhouette = {sil_uni_k2:.3f}, yet 0 real clusters!")

    bars = ["Real Fashion\n(k=" + str(best_k) + ")", "Permuted Null\n(k=" + str(best_k) + ")", "Unimodal Blob\n(k=2 Trap)"]
    vals = [sil_real, sil_null, sil_uni_k2]
    colors = ["#4C72B0", "#999999", "#C44E52"]
    axes[2].bar(bars, vals, color=colors)
    axes[2].set_ylim(0, max(vals) + 0.12)
    axes[2].set_ylabel("Silhouette Score")
    axes[2].set_title("Why Silhouette Alone Can Mislead")
    for i, v in enumerate(vals):
        axes[2].text(i, v + 0.015, f"{v:.3f}", ha="center", fontweight="bold")

    fig.suptitle("Stage 1 Trap Experiment: When Good-Looking Clusters Mean Nothing", fontsize=13)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "stage1_null_model_trap.png", dpi=150)
    plt.close(fig)

    return {
        "real_silhouette": round(sil_real, 4),
        "permuted_null_silhouette": round(sil_null, 4),
        "permuted_null_bootstrap_ari_mean": round(float(np.mean(null_boot_aris)), 4),
        "permuted_null_bootstrap_ari_std": round(float(np.std(null_boot_aris)), 4),
        "unimodal_gaussian_k2_silhouette": round(sil_uni_k2, 4),
        "takeaway": (
            "Low-perplexity t-SNE hallucinates visually clean islands from permuted noise, "
            "and a single unimodal elongated Gaussian achieves Silhouette > 0.50 when cut in half (k=2). "
            "Therefore, visual plots and Silhouette alone never prove clusters are real without null checks and bootstrap ARI."
        ),
    }


def main() -> Dict[str, Any]:
    set_seed(BASE_SEED)
    print("[Stage 1] Loading Fashion-MNIST...")
    x_train, y_train, _, _ = load_fashion_mnist(download=True)

    print("[Stage 1] Running EDA...")
    eda_stats = run_eda(x_train, y_train)

    # Stratified subsample of 5,000 garments (500 per class) for fast, reproducible DR + clustering
    x_sub, y_sub = _stratified_subsample(x_train, y_train, n_per_class=500, seed=BASE_SEED)

    print("[Stage 1] Running PCA, t-SNE (perplexity sweep), and UMAP...")
    z_pca50, pca_50, dr_stats = run_dimensionality_reduction(x_sub, y_sub)

    print("[Stage 1] Running k-selection (4 criteria x 5 seeds), clustering comparison, and 20-bootstrap ARI...")
    ref_km, best_k, cluster_stats = select_k_and_cluster(z_pca50, x_sub, y_sub)

    print("[Stage 1] Running null-model trap experiment...")
    trap_stats = run_null_model_trap(z_pca50, best_k)

    # Save fitted Stage 1 pipeline for API & Demo
    artifact_bundle = {
        "pca": pca_50,
        "kmeans": ref_km,
        "selected_k": best_k,
        "cluster_profiles": cluster_stats["cluster_profiles"],
    }
    joblib.dump(artifact_bundle, MODELS_DIR / "stage1_clusterer.joblib")

    results = {
        "student": "Daurenkyzy Aiym",
        "student_id": 38083,
        "stage": 1,
        "subsample_size": int(len(x_sub)),
        "eda": eda_stats,
        "dimensionality_reduction": dr_stats,
        "clustering": cluster_stats,
        "null_model_trap": trap_stats,
    }
    out_path = METRICS_DIR / "stage1_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[Stage 1] Complete! Saved metrics to {out_path}")
    return results


if __name__ == "__main__":
    main()
