# Model Card: Fashion Style-Recommender & Generative Design Suite

**Author:** Daurenkyzy Aiym (Student ID: `38083`) · **Variant 7:** *Fashion Without a Designer*  
**Version:** `v1.0.0-seed38083` · **Date:** December 2026 · **License / Data:** Public Fashion-MNIST (Zalando Research, MIT)

---

## 1. Model Details
This system combines four lightweight, reproducible components trained on public Fashion-MNIST (28×28 grayscale silhouettes, 10 garment categories, fixed seeds `38083–38087`):
* **Stage 1 — Style Clusterer:** PCA (50 components, 86.5% variance) + K-Means ($k=5$ style groups; 20-bootstrap ARI = `0.943 ± 0.090`).
* **Stage 2 — Generative Designers:** Convolutional $\beta$-VAE (latent dim 16, $\beta=1.0$; Fashion-FID `292.9 ± 17.1`) and Conditional GAN (cGAN, $z=64$; Fashion-FID `81.7 ± 6.4`), plus an independent `FashionFeatureCNN` classifier (`88.8%` test accuracy).
* **Stage 3 — Fairness-Mitigated Recommender:** Logistic Regression over 10 silhouette geometry features + PCA-20 embeddings with Kamiran–Calders sample reweighing and per-group threshold calibration ($\alpha=1.07$: threshold `0.50` for Core/Unisex, `0.33` for Feminine-coded/Niche).

## 2. Intended Use & Out-of-Scope Uses
* **Intended Use:** Internal exploratory merchandising, style clustering, low-resolution silhouette mood-boarding, and fairness-audited homepage listing triage for online apparel catalogs.
* **Out-of-Scope / Prohibited Uses:**
  * Automated commercial fashion design without human designer review or copyright clearance.
  * Deployment on non-Western, modest, adaptive, or color/texture-dependent fashion catalogs without retraining.
  * Replacing real training data with synthetic garments for production classification (TSTR drops accuracy by 14–17 percentage points).

## 3. Quantitative Performance & Fairness Audit (95% Bootstrap CIs)
| Evaluation Metric | Baseline (Unmitigated) | Mitigated ($\alpha=1.07$) | Uncertainty / Notes |
| :--- | :---: | :---: | :--- |
| **CNN Category Accuracy** | `0.8878` | — | Worst recall: `Shirt` (`0.709`) vs `Sneaker` (`0.980`), gap = `0.271` |
| **Recommender Accuracy** | `0.8903` `[0.884, 0.896]` | **`0.9224`** `[0.917, 0.928]` | Removing historical under-reporting improves true test accuracy |
| **Demographic Parity Diff (DPD)** | `0.1464` `[0.126, 0.168]` | **`0.0098`** `[0.001, 0.031]` | Gap between Core/Unisex vs Feminine-coded/Niche selection rates |
| **Equalized Odds Diff (EOD)** | `0.2492` `[0.222, 0.276]` | **`0.0175`** `[0.005, 0.034]` | Worst of TPR gap (`0.0021`) and FPR gap (`0.0175`) |
| **TSTR Accuracy (5 runs)** | `0.669 ± 0.010` (VAE) | `0.641 ± 0.020` (cGAN) | vs TRTR `0.809 ± 0.002`; synthetic data does **not** beat real data |
| **Near-Duplicate Rate (<1% real)** | `0.0%` (VAE) | `0.0%` (cGAN) | Min cGAN pixel L2 to train = `3.556` vs real 1st pct `1.830` |

* **Intersectional Subgroup Weakness (Baseline):** `Feminine/Niche × Dense Silhouette` suffered the lowest baseline accuracy (`79.2%`), while `Feminine/Niche × Sparse Silhouette` had the lowest selection rate (`28.7%`) and TPR (`63.4%`) versus `Core/Unisex × Dense Silhouette` (`93.0%` TPR).
* **Proxy Feature Warning:** Even with category/group columns removed, 5 geometric silhouette features predict the sensitive group with `ROC-AUC = 0.719` (`fill_density` alone `0.656`), and full label-free visual features (geometry + PCA-20) reach **`ROC-AUC = 0.947`**.

## 4. Ethical Considerations, Limitations & Monitoring
* **Who Is Missing?** Fashion-MNIST reflects Zalando's 2017 European fast-fashion catalog: non-Western/cultural/modest clothing (hijab, kimono, sari, shapan), plus-size & adaptive silhouettes, and color/fabric/skin-tone context are completely absent.
* **Intellectual Property & Interpolation Risk:** Our Stage 2 interpolations confirm the thesis *"A generator's creativity is interpolation inside its training set."* Even with `0.0%` exact pixel memorization, commercial generators trained on copyrighted designs risk stylistic derivative infringement (see Stability AI / Getty Images case study).
* **Production Safeguards:** Monitored via PSI and two-sample KS tests (`PSI >= 0.25` triggers `CRITICAL` alert; validated against Winter seasonal shift `PSI = 0.923` and rotated uploads `PSI = 11.65`) with a documented rollback plan in `README.md`.
* **Sign-Off Conditions:** I would sign off this Model Card **only for internal prototype/research use** — never for autonomous production merchandising without human-in-the-loop review, multicultural dataset expansion, and legal IP audit of training data.
