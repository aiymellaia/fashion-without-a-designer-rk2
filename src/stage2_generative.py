"""Stage 2: Generative Models — Convolutional β-VAE vs Conditional GAN (cGAN).

Covers every requirement for Variant 7 (Fashion Without a Designer):
- One β-VAE and one Conditional GAN (cGAN)
- Latent space visualization and interpolation between two garments
- Beta sweep for the VAE (beta in [0.1, 0.5, 1.0, 2.0, 4.0, 10.0])
- Concrete mode-collapse tests (intra-class diversity, classifier entropy, unique NN rate)
- Quantitative quality metric (Fashion-FID via CNN feature extractor, 5 seeds mean ± std)
- Train on Synthetic, Test on Real (TSTR vs TRTR & real+synthetic augmentation, 5 seeds mean ± std)
- Nearest-neighbour privacy / memorization check (generated->train vs real-test->train)
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import sqrtm
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    BASE_SEED,
    CLASS_NAMES,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    SEEDS,
    get_device,
    set_seed,
)
from src.data import load_fashion_mnist

matplotlib.use("Agg")
sns.set_theme(style="whitegrid", context="notebook")


# ---------------------------------------------------------------------------
# 1. Fashion-MNIST Feature Extractor (for Fashion-FID, Mode Coverage & API)
# ---------------------------------------------------------------------------
class FashionFeatureCNN(nn.Module):
    """Lightweight CNN classifier & 128-d embedding extractor for Fashion-MNIST."""

    def __init__(self, emb_dim: int = 128, num_classes: int = 10) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 7x7
        )
        self.fc_emb = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, emb_dim),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Linear(emb_dim, num_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_emb(self.conv(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))


def train_feature_cnn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    device: torch.device,
    epochs: int = 6,
    seed: int = BASE_SEED,
) -> Tuple[FashionFeatureCNN, float]:
    set_seed(seed)
    model = FashionFeatureCNN().to(device)
    ds = TensorDataset(torch.from_numpy(x_train[:, None, :, :]), torch.from_numpy(y_train))
    loader = DataLoader(ds, batch_size=256, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = []
        for i in range(0, len(x_test), 512):
            xb = torch.from_numpy(x_test[i : i + 512, None, :, :]).to(device)
            logits.append(model(xb).cpu())
        preds = torch.cat(logits).argmax(dim=1).numpy()
    acc = float(accuracy_score(y_test, preds))
    return model, acc


@torch.no_grad()
def extract_cnn_embeddings(
    model: FashionFeatureCNN, images: np.ndarray, device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    embs, preds = [], []
    for i in range(0, len(images), 512):
        xb = torch.from_numpy(images[i : i + 512, None, :, :].astype(np.float32)).to(device)
        e = model.embed(xb)
        p = model.head(e).argmax(dim=1)
        embs.append(e.cpu().numpy())
        preds.append(p.cpu().numpy())
    return np.concatenate(embs, axis=0), np.concatenate(preds, axis=0)


def compute_frechet_distance(emb_real: np.ndarray, emb_gen: np.ndarray) -> float:
    """Compute Fréchet Distance (Fashion-FID) between two embedding distributions."""
    mu1, mu2 = emb_real.mean(axis=0), emb_gen.mean(axis=0)
    cov1 = np.cov(emb_real, rowvar=False) + np.eye(emb_real.shape[1]) * 1e-5
    cov2 = np.cov(emb_gen, rowvar=False) + np.eye(emb_gen.shape[1]) * 1e-5
    diff = mu1 - mu2
    covmean = sqrtm(cov1 @ cov2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = float(diff @ diff + np.trace(cov1 + cov2 - 2.0 * covmean))
    return max(fid, 0.0)


# ---------------------------------------------------------------------------
# 2. Convolutional β-VAE
# ---------------------------------------------------------------------------
class ConvBetaVAE(nn.Module):
    """Convolutional β-VAE for 28x28 grayscale fashion garments."""

    def __init__(self, latent_dim: int = 16) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.enc_conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=4, stride=2, padding=1),  # 14x14
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1),  # 7x7
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        self.enc_fc = nn.Linear(32 * 7 * 7, 128)
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)

        self.dec_fc = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 32 * 7 * 7),
            nn.ReLU(inplace=True),
        )
        self.dec_conv = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),  # 14x14
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, 1, kernel_size=4, stride=2, padding=1),  # 28x28
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.relu(self.enc_fc(self.enc_conv(x)))
        return self.fc_mu(h), self.fc_logvar(h).clamp(-10, 10)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.dec_fc(z).view(-1, 32, 7, 7)
        return self.dec_conv(h)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def train_vae(
    x_train: np.ndarray,
    beta: float,
    device: torch.device,
    latent_dim: int = 16,
    epochs: int = 10,
    seed: int = BASE_SEED,
) -> Tuple[ConvBetaVAE, Dict[str, float]]:
    set_seed(seed)
    model = ConvBetaVAE(latent_dim=latent_dim).to(device)
    ds = TensorDataset(torch.from_numpy(x_train[:, None, :, :]))
    loader = DataLoader(ds, batch_size=256, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=1.5e-3)

    last_recon, last_kl = 0.0, 0.0
    model.train()
    for _ in range(epochs):
        total_recon, total_kl, n_seen = 0.0, 0.0, 0
        for (xb,) in loader:
            xb = xb.to(device)
            opt.zero_grad()
            recon, mu, logvar = model(xb)
            recon_loss = F.binary_cross_entropy(recon, xb, reduction="sum") / len(xb)
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / len(xb)
            loss = recon_loss + beta * kl_loss
            loss.backward()
            opt.step()
            total_recon += float(recon_loss.item()) * len(xb)
            total_kl += float(kl_loss.item()) * len(xb)
            n_seen += len(xb)
        last_recon = total_recon / n_seen
        last_kl = total_kl / n_seen

    return model, {"recon_bce": last_recon, "kl_div": last_kl}


# ---------------------------------------------------------------------------
# 3. Conditional GAN (cGAN)
# ---------------------------------------------------------------------------
class ConditionalGenerator(nn.Module):
    def __init__(self, z_dim: int = 64, num_classes: int = 10, emb_dim: int = 16) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.label_emb = nn.Embedding(num_classes, emb_dim)
        self.fc = nn.Sequential(
            nn.Linear(z_dim + emb_dim, 64 * 7 * 7),
            nn.BatchNorm1d(64 * 7 * 7),
            nn.ReLU(inplace=True),
        )
        self.conv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 14x14
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),  # 28x28
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        h = torch.cat([z, self.label_emb(labels)], dim=1)
        h = self.fc(h).view(-1, 64, 7, 7)
        return self.conv(h)


class ConditionalDiscriminator(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Conv2d(1 + num_classes, 32, kernel_size=4, stride=2, padding=1),  # 14x14
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.2),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 7x7
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 1),
        )

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        oh = F.one_hot(labels, num_classes=self.num_classes).float()
        oh = oh[:, :, None, None].expand(-1, -1, 28, 28)
        return self.net(torch.cat([x, oh], dim=1)).squeeze(1)


def train_cgan(
    x_train: np.ndarray,
    y_train: np.ndarray,
    device: torch.device,
    z_dim: int = 64,
    epochs: int = 12,
    seed: int = BASE_SEED,
) -> Tuple[ConditionalGenerator, Dict[str, float]]:
    set_seed(seed)
    gen = ConditionalGenerator(z_dim=z_dim).to(device)
    disc = ConditionalDiscriminator().to(device)
    ds = TensorDataset(torch.from_numpy(x_train[:, None, :, :]), torch.from_numpy(y_train))
    loader = DataLoader(ds, batch_size=256, shuffle=True, drop_last=True)

    opt_g = torch.optim.Adam(gen.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=2e-4, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()

    d_loss_val, g_loss_val = 0.0, 0.0
    for _ in range(epochs):
        d_acc_loss, g_acc_loss, steps = 0.0, 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            bs = len(xb)

            # Train Discriminator with one-sided label smoothing (0.9) for stability
            opt_d.zero_grad()
            real_targets = torch.full((bs,), 0.9, device=device)
            fake_targets = torch.zeros(bs, device=device)
            loss_real = bce(disc(xb, yb), real_targets)

            z = torch.randn(bs, z_dim, device=device)
            fake_imgs = gen(z, yb)
            loss_fake = bce(disc(fake_imgs.detach(), yb), fake_targets)
            loss_d = 0.5 * (loss_real + loss_fake)
            loss_d.backward()
            opt_d.step()

            # Train Generator
            opt_g.zero_grad()
            z = torch.randn(bs, z_dim, device=device)
            fake_imgs = gen(z, yb)
            loss_g = bce(disc(fake_imgs, yb), torch.ones(bs, device=device))
            loss_g.backward()
            opt_g.step()

            d_acc_loss += float(loss_d.item())
            g_acc_loss += float(loss_g.item())
            steps += 1
        d_loss_val = d_acc_loss / max(steps, 1)
        g_loss_val = g_acc_loss / max(steps, 1)

    gen.eval()
    return gen, {"final_d_loss": d_loss_val, "final_g_loss": g_loss_val}


@torch.no_grad()
def sample_from_vae(
    vae: ConvBetaVAE, n_samples: int, device: torch.device, seed: int
) -> np.ndarray:
    set_seed(seed)
    vae.eval()
    out = []
    for i in range(0, n_samples, 512):
        bs = min(512, n_samples - i)
        z = torch.randn(bs, vae.latent_dim, device=device)
        imgs = vae.decode(z).squeeze(1).cpu().numpy()
        out.append(imgs)
    return np.concatenate(out, axis=0)


@torch.no_grad()
def sample_class_conditional_from_vae(
    vae: ConvBetaVAE,
    x_ref: np.ndarray,
    y_ref: np.ndarray,
    n_per_class: int,
    device: torch.device,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample class-labeled synthetic garments from VAE by sampling around per-class latent Gaussians."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    vae.eval()
    mus = []
    for i in range(0, len(x_ref), 512):
        xb = torch.from_numpy(x_ref[i : i + 512, None, :, :]).to(device)
        mu, _ = vae.encode(xb)
        mus.append(mu.cpu().numpy())
    mus_all = np.concatenate(mus, axis=0)

    imgs_all, labels_all = [], []
    for c in range(10):
        c_mu = mus_all[y_ref == c]
        mean_c = c_mu.mean(axis=0)
        cov_c = np.cov(c_mu, rowvar=False) + np.eye(vae.latent_dim) * 1e-4
        z_c = rng.multivariate_normal(mean_c, cov_c, size=n_per_class).astype(np.float32)
        z_t = torch.from_numpy(z_c).to(device)
        imgs_c = vae.decode(z_t).squeeze(1).cpu().numpy()
        imgs_all.append(imgs_c)
        labels_all.append(np.full(n_per_class, c, dtype=np.int64))
    return np.concatenate(imgs_all, axis=0), np.concatenate(labels_all, axis=0)


@torch.no_grad()
def sample_from_cgan(
    gen: ConditionalGenerator, n_per_class: int, device: torch.device, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    set_seed(seed)
    gen.eval()
    labels = np.repeat(np.arange(10, dtype=np.int64), n_per_class)
    imgs_all = []
    for i in range(0, len(labels), 512):
        lb = torch.from_numpy(labels[i : i + 512]).to(device)
        z = torch.randn(len(lb), gen.z_dim, device=device)
        imgs_all.append(gen(z, lb).squeeze(1).cpu().numpy())
    return np.concatenate(imgs_all, axis=0), labels


# ---------------------------------------------------------------------------
# 4. Mode Collapse, TSTR, Nearest-Neighbour Privacy & Visualizations
# ---------------------------------------------------------------------------
def evaluate_mode_collapse(
    cnn: FashionFeatureCNN,
    x_real: np.ndarray,
    y_real: np.ndarray,
    x_cgan: np.ndarray,
    y_cgan: np.ndarray,
    x_vae: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """Concrete tests for mode collapse:
    1) Intra-class feature diversity (mean pairwise L2 distance within each class vs real)
    2) Predicted class entropy & class coverage (via independent FashionFeatureCNN)
    3) Unique nearest-neighbour prototype coverage rate
    """
    emb_real, _ = extract_cnn_embeddings(cnn, x_real[:3000], device)
    y_r = y_real[:3000]
    emb_cgan, pred_cgan = extract_cnn_embeddings(cnn, x_cgan, device)
    emb_vae, pred_vae = extract_cnn_embeddings(cnn, x_vae, device)

    def _mean_pairwise_l2(arr: np.ndarray, max_n: int = 150) -> float:
        sub = arr[:max_n]
        dists = np.linalg.norm(sub[:, None, :] - sub[None, :, :], axis=-1)
        tri = dists[np.triu_indices(len(sub), k=1)]
        return float(tri.mean()) if len(tri) else 0.0

    real_div_per_class, cgan_div_per_class = [], []
    for c in range(10):
        real_div_per_class.append(_mean_pairwise_l2(emb_real[y_r == c]))
        cgan_div_per_class.append(_mean_pairwise_l2(emb_cgan[y_cgan == c]))

    # Class entropy (max = ln(10) = 2.3026)
    def _class_entropy(preds: np.ndarray) -> Tuple[float, int]:
        counts = np.bincount(preds, minlength=10).astype(np.float64)
        probs = counts / max(counts.sum(), 1.0)
        ent = -float(np.sum(probs * np.log(probs + 1e-12)))
        covered = int((counts >= 0.02 * len(preds)).sum())
        return ent, covered

    cgan_ent, cgan_cov = _class_entropy(pred_cgan)
    vae_ent, vae_cov = _class_entropy(pred_vae)
    cgan_cond_acc = float(accuracy_score(y_cgan, pred_cgan))

    # Unique nearest-neighbour rate (out of 1000 generated samples matching 3000 real items)
    nn_idx = NearestNeighbors(n_neighbors=1).fit(emb_real)
    _, idx_cgan = nn_idx.kneighbors(emb_cgan[:1000])
    _, idx_vae = nn_idx.kneighbors(emb_vae[:1000])
    unnr_cgan = float(len(np.unique(idx_cgan)) / 1000.0)
    unnr_vae = float(len(np.unique(idx_vae)) / 1000.0)

    # Plot mode collapse diagnostics
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    x_pos = np.arange(10)
    w = 0.38
    axes[0].bar(x_pos - w / 2, real_div_per_class, width=w, label="Real Test", color="#4C72B0")
    axes[0].bar(x_pos + w / 2, cgan_div_per_class, width=w, label="cGAN Generated", color="#DD8452")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=8)
    axes[0].set_ylabel("Mean Intra-Class Feature L2 Distance")
    axes[0].set_title("Mode Collapse Test 1: Intra-Class Diversity (cGAN vs Real)")
    axes[0].legend()

    cgan_counts = np.bincount(pred_cgan, minlength=10) / len(pred_cgan)
    vae_counts = np.bincount(pred_vae, minlength=10) / len(pred_vae)
    axes[1].bar(x_pos - w / 2, cgan_counts, width=w, label=f"cGAN (H={cgan_ent:.2f})", color="#DD8452")
    axes[1].bar(x_pos + w / 2, vae_counts, width=w, label=f"VAE (H={vae_ent:.2f})", color="#55A868")
    axes[1].axhline(0.10, color="black", linestyle="--", linewidth=1, label="Ideal Uniform (0.10)")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=8)
    axes[1].set_ylabel("Predicted Class Share")
    axes[1].set_title("Mode Collapse Test 2: Generated Class Coverage")
    axes[1].legend(fontsize=8)

    fig.suptitle("Stage 2: Quantitative Mode Collapse Verification", fontsize=13)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "stage2_mode_collapse_check.png", dpi=150)
    plt.close(fig)

    diversity_ratio = float(np.mean(cgan_div_per_class) / (np.mean(real_div_per_class) + 1e-8))
    return {
        "real_mean_intra_class_l2": round(float(np.mean(real_div_per_class)), 4),
        "cgan_mean_intra_class_l2": round(float(np.mean(cgan_div_per_class)), 4),
        "cgan_to_real_diversity_ratio": round(diversity_ratio, 4),
        "cgan_class_entropy": round(cgan_ent, 4),
        "vae_class_entropy": round(vae_ent, 4),
        "max_entropy_ln10": round(float(np.log(10)), 4),
        "cgan_modes_covered_of_10": cgan_cov,
        "vae_modes_covered_of_10": vae_cov,
        "cgan_label_conditioning_accuracy": round(cgan_cond_acc, 4),
        "cgan_unique_nn_rate": round(unnr_cgan, 4),
        "vae_unique_nn_rate": round(unnr_vae, 4),
    }


def evaluate_nn_privacy(
    x_train: np.ndarray,
    x_test: np.ndarray,
    x_vae: np.ndarray,
    x_cgan: np.ndarray,
    cnn: FashionFeatureCNN,
    device: torch.device,
) -> Dict[str, Any]:
    """Nearest-neighbour memorization / privacy check in pixel space and CNN feature space."""
    # Use 10,000 train reference garments for fast, exact NN search
    ref_imgs = x_train[:10000]
    ref_flat = ref_imgs.reshape(len(ref_imgs), -1)
    test_flat = x_test[:1000].reshape(1000, -1)
    vae_flat = x_vae[:1000].reshape(1000, -1)
    cgan_flat = x_cgan[:1000].reshape(1000, -1)

    nn_pix = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(ref_flat)
    d_test_pix, _ = nn_pix.kneighbors(test_flat)
    d_vae_pix, idx_vae_pix = nn_pix.kneighbors(vae_flat)
    d_cgan_pix, idx_cgan_pix = nn_pix.kneighbors(cgan_flat)

    # Feature-space NN distance
    emb_ref, _ = extract_cnn_embeddings(cnn, ref_imgs, device)
    emb_test, _ = extract_cnn_embeddings(cnn, x_test[:1000], device)
    emb_vae, _ = extract_cnn_embeddings(cnn, x_vae[:1000], device)
    emb_cgan, _ = extract_cnn_embeddings(cnn, x_cgan[:1000], device)

    nn_feat = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(emb_ref)
    d_test_f, _ = nn_feat.kneighbors(emb_test)
    d_vae_f, _ = nn_feat.kneighbors(emb_vae)
    d_cgan_f, _ = nn_feat.kneighbors(emb_cgan)

    # Plot distance distributions + visual nearest neighbours
    fig = plt.figure(figsize=(14, 6.2))
    gs = fig.add_gridspec(2, 10, height_ratios=[1.3, 1.0], hspace=0.45)

    ax_dist1 = fig.add_subplot(gs[0, :5])
    sns.kdeplot(d_test_pix.ravel(), ax=ax_dist1, label="Real Test → Train", fill=True, alpha=0.25)
    sns.kdeplot(d_vae_pix.ravel(), ax=ax_dist1, label="VAE Gen → Train", fill=True, alpha=0.25)
    sns.kdeplot(d_cgan_pix.ravel(), ax=ax_dist1, label="cGAN Gen → Train", fill=True, alpha=0.25)
    ax_dist1.set_title("Nearest-Neighbour L2 Distance (Pixel Space)")
    ax_dist1.set_xlabel("Euclidean Distance to Closest Training Garment")
    ax_dist1.legend(fontsize=8)

    ax_dist2 = fig.add_subplot(gs[0, 5:])
    sns.kdeplot(d_test_f.ravel(), ax=ax_dist2, label="Real Test → Train", fill=True, alpha=0.25)
    sns.kdeplot(d_vae_f.ravel(), ax=ax_dist2, label="VAE Gen → Train", fill=True, alpha=0.25)
    sns.kdeplot(d_cgan_f.ravel(), ax=ax_dist2, label="cGAN Gen → Train", fill=True, alpha=0.25)
    ax_dist2.set_title("Nearest-Neighbour L2 Distance (CNN Feature Space)")
    ax_dist2.set_xlabel("Feature Distance to Closest Training Garment")
    ax_dist2.legend(fontsize=8)

    # Bottom row: 5 cGAN generated garments paired with their closest real training neighbour
    closest_order = np.argsort(d_cgan_pix.ravel())[:5]
    for i, gen_idx in enumerate(closest_order):
        ax_g = fig.add_subplot(gs[1, 2 * i])
        ax_r = fig.add_subplot(gs[1, 2 * i + 1])
        ax_g.imshow(x_cgan[gen_idx], cmap="gray_r")
        ax_g.set_title(f"cGAN #{i+1}", fontsize=8)
        ax_g.axis("off")

        train_idx = int(idx_cgan_pix[gen_idx, 0])
        ax_r.imshow(ref_imgs[train_idx], cmap="gray_r")
        ax_r.set_title(f"NN d={d_cgan_pix[gen_idx, 0]:.2f}", fontsize=8)
        ax_r.axis("off")

    fig.suptitle("Stage 2: Nearest-Neighbour Privacy & Memorization Check (Closest cGAN Samples Shown)", fontsize=12)
    plt.savefig(FIGURES_DIR / "stage2_nn_privacy.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Memorization flag: fraction of generated items closer to train than the 1st percentile of real test->train
    thresh_1pct = float(np.percentile(d_test_pix, 1))
    return {
        "pixel_nn_dist_real_test_mean": round(float(d_test_pix.mean()), 4),
        "pixel_nn_dist_vae_mean": round(float(d_vae_pix.mean()), 4),
        "pixel_nn_dist_cgan_mean": round(float(d_cgan_pix.mean()), 4),
        "pixel_nn_dist_cgan_min": round(float(d_cgan_pix.min()), 4),
        "feature_nn_dist_real_test_mean": round(float(d_test_f.mean()), 4),
        "feature_nn_dist_vae_mean": round(float(d_vae_f.mean()), 4),
        "feature_nn_dist_cgan_mean": round(float(d_cgan_f.mean()), 4),
        "near_duplicate_threshold_1pct_real": round(thresh_1pct, 4),
        "vae_below_1pct_rate": round(float((d_vae_pix.ravel() < thresh_1pct).mean()), 4),
        "cgan_below_1pct_rate": round(float((d_cgan_pix.ravel() < thresh_1pct).mean()), 4),
    }


def _train_eval_downstream_clf(
    x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray, seed: int
) -> float:
    """Train a fast, reproducible linear/PCA classifier on flattened images (for TSTR)."""
    pca = PCA(n_components=50, random_state=seed)
    z_tr = pca.fit_transform(x_tr.reshape(len(x_tr), -1))
    z_te = pca.transform(x_te.reshape(len(x_te), -1))
    clf = LogisticRegression(max_iter=300, random_state=seed)
    clf.fit(z_tr, y_tr)
    return float(accuracy_score(y_te, clf.predict(z_te)))


def plot_latent_and_interpolation(
    vae: ConvBetaVAE,
    cgan: ConditionalGenerator,
    x_test: np.ndarray,
    y_test: np.ndarray,
    device: torch.device,
) -> None:
    """Create 2D latent space map and garment-to-garment interpolation visual."""
    vae.eval()
    with torch.no_grad():
        xb = torch.from_numpy(x_test[:3000, None, :, :]).to(device)
        mu, _ = vae.encode(xb)
        z_all = mu.cpu().numpy()

    z_2d = PCA(n_components=2, random_state=BASE_SEED).fit_transform(z_all)
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    palette = sns.color_palette("tab10", 10)
    for c in range(10):
        m = y_test[:3000] == c
        ax.scatter(z_2d[m, 0], z_2d[m, 1], s=10, alpha=0.65, color=palette[c], label=CLASS_NAMES[c])
    ax.set_title("Stage 2: β-VAE Latent Space (PCA-2D Projection of 16D μ)")
    ax.set_xlabel("Latent PC 1")
    ax.set_ylabel("Latent PC 2")
    ax.legend(ncol=2, fontsize=8, markerscale=1.8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "stage2_latent_space.png", dpi=150)
    plt.close(fig)

    # Interpolation between pairs of garments (supports the Thesis!)
    pairs = [
        (3, 4, "Dress → Coat"),
        (7, 9, "Sneaker → Ankle boot"),
        (0, 2, "T-shirt → Pullover"),
        (5, 7, "Sandal → Sneaker"),
        (8, 1, "Bag → Trouser"),
    ]
    n_steps = 9
    alphas = np.linspace(0.0, 1.0, n_steps)

    fig, axes = plt.subplots(len(pairs), n_steps, figsize=(12, 6.6))
    with torch.no_grad():
        for row, (c1, c2, title) in enumerate(pairs):
            img1 = x_test[y_test == c1][0]
            img2 = x_test[y_test == c2][0]
            t1 = torch.from_numpy(img1[None, None, :, :]).to(device)
            t2 = torch.from_numpy(img2[None, None, :, :]).to(device)
            z1, _ = vae.encode(t1)
            z2, _ = vae.encode(t2)
            for col, a in enumerate(alphas):
                z_interp = (1.0 - a) * z1 + a * z2
                rec = vae.decode(z_interp).squeeze().cpu().numpy()
                axes[row, col].imshow(rec, cmap="gray_r")
                axes[row, col].set_xticks([])
                axes[row, col].set_yticks([])
                if row == 0:
                    axes[row, col].set_title(f"α={a:.2f}", fontsize=8)
                if col == 0:
                    axes[row, col].set_ylabel(title, fontsize=8, rotation=0, labelpad=58, va="center")

    fig.suptitle(
        "Stage 2: VAE Latent Interpolation Between Garments — Evidence for Thesis\n"
        "('A generator's creativity is interpolation inside its training set')",
        fontsize=12,
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "stage2_interpolations.png", dpi=150)
    plt.close(fig)

    # Also plot cGAN class-conditional samples grid (10 classes x 6 samples)
    fig, axes = plt.subplots(10, 6, figsize=(8, 12))
    set_seed(BASE_SEED)
    with torch.no_grad():
        for c in range(10):
            z = torch.randn(6, cgan.z_dim, device=device)
            lbls = torch.full((6,), c, dtype=torch.long, device=device)
            imgs = cgan(z, lbls).squeeze(1).cpu().numpy()
            for j in range(6):
                axes[c, j].imshow(imgs[j], cmap="gray_r")
                axes[c, j].axis("off")
            axes[c, 0].set_title(CLASS_NAMES[c], fontsize=8, loc="left")
    fig.suptitle("Stage 2: Conditional GAN (cGAN) Generated Garments by Style Category", fontsize=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "stage2_cgan_samples.png", dpi=150)
    plt.close(fig)


def main() -> Dict[str, Any]:
    set_seed(BASE_SEED)
    device = get_device()
    print(f"[Stage 2] Running on device: {device}")
    x_train, y_train, x_test, y_test = load_fashion_mnist(download=True)

    # Use 10,000 stratified train subset (1,000/class) for fast, crisp multi-seed CPU/GPU runs
    rng = np.random.default_rng(BASE_SEED)
    tr_idx = np.concatenate([rng.choice(np.where(y_train == c)[0], 1000, replace=False) for c in range(10)])
    rng.shuffle(tr_idx)
    x_tr_sub, y_tr_sub = x_train[tr_idx], y_train[tr_idx]

    cnn_idx = np.concatenate([rng.choice(np.where(y_train == c)[0], 1800, replace=False) for c in range(10)])
    rng.shuffle(cnn_idx)

    # 1. Train independent FashionFeatureCNN for FID, mode coverage & downstream API
    print("[Stage 2] Training FashionFeatureCNN evaluator...", flush=True)
    cnn, cnn_acc = train_feature_cnn(
        x_train[cnn_idx], y_train[cnn_idx], x_test, y_test, device, epochs=6, seed=BASE_SEED
    )
    torch.save(cnn.state_dict(), MODELS_DIR / "fashion_cnn.pt")
    emb_real_test, _ = extract_cnn_embeddings(cnn, x_test[:3000], device)
    print(f"[Stage 2] FashionFeatureCNN test accuracy: {cnn_acc:.4f}", flush=True)

    # 2. Beta sweep for β-VAE
    betas = [0.1, 0.5, 1.0, 2.0, 4.0, 10.0]
    beta_records: List[Dict[str, Any]] = []
    beta_recons_vis = []
    sample_fixed = torch.from_numpy(x_test[:8, None, :, :]).to(device)
    best_vae: ConvBetaVAE | None = None

    print("[Stage 2] Running β-VAE beta sweep...", flush=True)
    for beta in betas:
        vae_b, losses_b = train_vae(x_tr_sub, beta=beta, device=device, latent_dim=16, epochs=7, seed=BASE_SEED)
        gen_b = sample_from_vae(vae_b, n_samples=2000, device=device, seed=BASE_SEED)
        emb_gen_b, _ = extract_cnn_embeddings(cnn, gen_b, device)
        fid_b = compute_frechet_distance(emb_real_test, emb_gen_b)

        # Latent linear separability (does beta hurt/help class structure in mu?)
        vae_b.eval()
        with torch.no_grad():
            mu_te, _ = vae_b.encode(torch.from_numpy(x_test[:2000, None, :, :]).to(device))
            rec_vis = vae_b(sample_fixed)[0].squeeze(1).cpu().numpy()
        beta_recons_vis.append((beta, rec_vis))

        clf_lat = LogisticRegression(max_iter=300, random_state=BASE_SEED).fit(mu_te[:1200].cpu().numpy(), y_test[:1200])
        lat_acc = float(accuracy_score(y_test[1200:2000], clf_lat.predict(mu_te[1200:2000].cpu().numpy())))

        beta_records.append(
            {
                "beta": beta,
                "recon_bce": round(losses_b["recon_bce"], 2),
                "kl_div": round(losses_b["kl_div"], 2),
                "fashion_fid": round(fid_b, 2),
                "latent_linear_acc": round(lat_acc, 4),
            }
        )
        print(f"  beta={beta:>4} | recon={losses_b['recon_bce']:.1f} | kl={losses_b['kl_div']:.2f} | FID={fid_b:.2f} | lat_acc={lat_acc:.3f}")
        if beta == 1.0:
            best_vae = vae_b

    assert best_vae is not None
    torch.save(best_vae.state_dict(), MODELS_DIR / "vae_best.pt")

    # Plot Beta Sweep
    fig = plt.figure(figsize=(14, 7.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.3], hspace=0.4)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    df_b = pd.DataFrame(beta_records)
    ax1.plot(df_b["beta"], df_b["recon_bce"], marker="o", color="#C44E52")
    ax1.set_xscale("log")
    ax1.set_title("Reconstruction Loss (BCE) vs β")
    ax1.set_xlabel("β (log scale)")

    ax2.plot(df_b["beta"], df_b["kl_div"], marker="o", color="#4C72B0")
    ax2.set_xscale("log")
    ax2.set_title("KL Divergence vs β")
    ax2.set_xlabel("β (log scale)")

    ax3.plot(df_b["beta"], df_b["fashion_fid"], marker="o", color="#55A868")
    ax3.set_xscale("log")
    ax3.set_title("Generation Quality (Fashion-FID, lower=better)")
    ax3.set_xlabel("β (log scale)")

    # Bottom: visual reconstruction grid across betas
    ax_img = fig.add_subplot(gs[1, :])
    rows = [x_test[:8]] + [rv for _, rv in beta_recons_vis]
    row_labels = ["Original"] + [f"β={b}" for b, _ in beta_recons_vis]
    mosaic = np.concatenate([np.concatenate([img for img in row], axis=1) for row in rows], axis=0)
    ax_img.imshow(mosaic, cmap="gray_r")
    ax_img.set_yticks([14 + 28 * i for i in range(len(row_labels))])
    ax_img.set_yticklabels(row_labels, fontsize=9)
    ax_img.set_xticks([])
    ax_img.set_title("Effect of β on Reconstruction Sharpness (Higher β = Smoother Prior, More Blurriness)")
    fig.suptitle("Stage 2: β-VAE Beta Sweep Analysis", fontsize=13)
    plt.savefig(FIGURES_DIR / "stage2_vae_beta_sweep.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Train cGAN + 5-seed multi-run comparison (FID & TSTR)
    print("[Stage 2] Running 5-seed VAE vs cGAN evaluation (FID + TSTR + Real+Synthetic augmentation)...")
    vae_fids, cgan_fids = [], []
    trtr_accs, tstr_vae_accs, tstr_cgan_accs = [], [], []
    low_real_only_accs, low_real_plus_cgan_accs = [], []
    best_cgan: ConditionalGenerator | None = None

    for idx_s, s in enumerate(SEEDS):
        if idx_s == 0:
            vae_s = best_vae
        else:
            vae_s, _ = train_vae(x_tr_sub, beta=1.0, device=device, latent_dim=16, epochs=7, seed=s)

        cgan_s, _ = train_cgan(x_tr_sub, y_tr_sub, device=device, z_dim=64, epochs=10, seed=s)
        if idx_s == 0:
            best_cgan = cgan_s
            torch.save(best_cgan.state_dict(), MODELS_DIR / "cgan_best.pt")

        # Sample synthetic datasets (300 per class = 3,000 total per run)
        x_syn_vae, y_syn_vae = sample_class_conditional_from_vae(vae_s, x_tr_sub[:5000], y_tr_sub[:5000], 300, device, seed=s)
        x_syn_cgan, y_syn_cgan = sample_from_cgan(cgan_s, 300, device, seed=s)

        # FID
        emb_v, _ = extract_cnn_embeddings(cnn, x_syn_vae, device)
        emb_g, _ = extract_cnn_embeddings(cnn, x_syn_cgan, device)
        vae_fids.append(compute_frechet_distance(emb_real_test, emb_v))
        cgan_fids.append(compute_frechet_distance(emb_real_test, emb_g))

        # TSTR vs TRTR (all evaluated on real test set)
        rng_s = np.random.default_rng(s)
        real_3k_idx = rng_s.choice(len(x_tr_sub), size=3000, replace=False)
        trtr_accs.append(_train_eval_downstream_clf(x_tr_sub[real_3k_idx], y_tr_sub[real_3k_idx], x_test, y_test, seed=s))
        tstr_vae_accs.append(_train_eval_downstream_clf(x_syn_vae, y_syn_vae, x_test, y_test, seed=s))
        tstr_cgan_accs.append(_train_eval_downstream_clf(x_syn_cgan, y_syn_cgan, x_test, y_test, seed=s))

        # Low-data augmentation test (500 real vs 500 real + 2000 cGAN) -> answers Viva Q6 directly!
        low_idx = rng_s.choice(len(x_tr_sub), size=500, replace=False)
        low_real_only_accs.append(_train_eval_downstream_clf(x_tr_sub[low_idx], y_tr_sub[low_idx], x_test, y_test, seed=s))
        x_aug = np.concatenate([x_tr_sub[low_idx], x_syn_cgan[:2000]], axis=0)
        y_aug = np.concatenate([y_tr_sub[low_idx], y_syn_cgan[:2000]], axis=0)
        low_real_plus_cgan_accs.append(_train_eval_downstream_clf(x_aug, y_aug, x_test, y_test, seed=s))
        print(
            f"  Seed {s} | FID VAE={vae_fids[-1]:.2f}, cGAN={cgan_fids[-1]:.2f} | "
            f"TRTR={trtr_accs[-1]:.3f}, TSTR_VAE={tstr_vae_accs[-1]:.3f}, TSTR_cGAN={tstr_cgan_accs[-1]:.3f}"
        )

    assert best_cgan is not None

    # Plot TSTR comparison
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    labels = [
        "TRTR\n(3k Real)",
        "TSTR\n(3k VAE)",
        "TSTR\n(3k cGAN)",
        "Low-Data\n(500 Real)",
        "Augmented\n(500 Real + 2k cGAN)",
    ]
    means = [
        np.mean(trtr_accs),
        np.mean(tstr_vae_accs),
        np.mean(tstr_cgan_accs),
        np.mean(low_real_only_accs),
        np.mean(low_real_plus_cgan_accs),
    ]
    stds = [
        np.std(trtr_accs),
        np.std(tstr_vae_accs),
        np.std(tstr_cgan_accs),
        np.std(low_real_only_accs),
        np.std(low_real_plus_cgan_accs),
    ]
    colors = ["#4C72B0", "#55A868", "#DD8452", "#8C8C8C", "#8172B2"]
    ax.bar(labels, means, yerr=stds, capsize=5, color=colors, alpha=0.9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Real Test Set Accuracy")
    ax.set_title("Stage 2: Train on Synthetic, Test on Real (TSTR) & Augmentation (5 runs, mean ± std)")
    for i, (m, sd) in enumerate(zip(means, stds)):
        ax.text(i, m + sd + 0.02, f"{m:.3f}±{sd:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "stage2_tstr_comparison.png", dpi=150)
    plt.close(fig)

    # 4. Latent space plot & garment-to-garment interpolation
    print("[Stage 2] Plotting latent space & garment interpolations...")
    plot_latent_and_interpolation(best_vae, best_cgan, x_test, y_test, device)

    # 5. Mode collapse test
    print("[Stage 2] Running mode collapse tests...")
    x_cgan_eval, y_cgan_eval = sample_from_cgan(best_cgan, 300, device, seed=BASE_SEED)
    x_vae_eval = sample_from_vae(best_vae, 3000, device, seed=BASE_SEED)
    mode_stats = evaluate_mode_collapse(cnn, x_test, y_test, x_cgan_eval, y_cgan_eval, x_vae_eval, device)

    # 6. Nearest-neighbour privacy & memorization check
    print("[Stage 2] Running nearest-neighbour privacy/memorization check...")
    nn_privacy = evaluate_nn_privacy(x_train, x_test, x_vae_eval, x_cgan_eval, cnn, device)

    results = {
        "student": "Daurenkyzy Aiym",
        "student_id": 38083,
        "stage": 2,
        "device_used": str(device),
        "feature_cnn_test_accuracy": round(cnn_acc, 4),
        "beta_sweep": beta_records,
        "quality_5runs_fid": {
            "vae_beta1_mean": round(float(np.mean(vae_fids)), 3),
            "vae_beta1_std": round(float(np.std(vae_fids)), 3),
            "cgan_mean": round(float(np.mean(cgan_fids)), 3),
            "cgan_std": round(float(np.std(cgan_fids)), 3),
        },
        "tstr_5runs_accuracy": {
            "trtr_real3k_mean": round(float(np.mean(trtr_accs)), 4),
            "trtr_real3k_std": round(float(np.std(trtr_accs)), 4),
            "tstr_vae_mean": round(float(np.mean(tstr_vae_accs)), 4),
            "tstr_vae_std": round(float(np.std(tstr_vae_accs)), 4),
            "tstr_cgan_mean": round(float(np.mean(tstr_cgan_accs)), 4),
            "tstr_cgan_std": round(float(np.std(tstr_cgan_accs)), 4),
            "low_data_500real_mean": round(float(np.mean(low_real_only_accs)), 4),
            "low_data_500real_std": round(float(np.std(low_real_only_accs)), 4),
            "augmented_500real_2kcgan_mean": round(float(np.mean(low_real_plus_cgan_accs)), 4),
            "augmented_500real_2kcgan_std": round(float(np.std(low_real_plus_cgan_accs)), 4),
        },
        "mode_collapse": mode_stats,
        "nn_privacy_check": nn_privacy,
    }
    out_path = METRICS_DIR / "stage2_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[Stage 2] Complete! Saved metrics to {out_path}")
    return results


if __name__ == "__main__":
    main()
