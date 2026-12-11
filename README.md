# Fashion Without a Designer (Variant 7)

**Student:** Daurenkyzy Aiym · **ID:** `38083` · **Course:** Machine Learning II (RK2)  
**Thesis to defend:** *"A generator's creativity is interpolation inside its training set."*

---

## 1. Project Overview & Key Reproducible Results

An online fashion shop wants to discover unsupervised style groups, generate new garment design ideas, audit representation bias, and deploy a monitored style-recommender API. All stochastic experiments use **5 fixed seeds derived from Student ID (`38083–38087`)** and report **mean ± standard deviation** (or **95% bootstrap confidence intervals**).

| Stage | Focus | Key Verified Results (Reproducible from Code) |
| :--- | :--- | :--- |
| **Stage 1** | Unsupervised Learning (EDA, PCA/t-SNE/UMAP, Clustering, Null Trap) | Selected **$k=5$** via 4 criteria (Elbow, Silhouette `0.202`, Davies-Bouldin `1.664`, Calinski-Harabasz `1221.7`); **20-bootstrap ARI = `0.943 ± 0.090`**; DBSCAN breaks on 50D images (`80.6%` noise at `eps=2.5` or `1` cluster at `eps≥4.0`); Null trap gives **Silhouette `0.550`** on a single unimodal Gaussian! |
| **Stage 2** | Generative Models ($\beta$-VAE vs cGAN) | **5-run Fashion-FID:** cGAN `81.7 ± 6.4` vs $\beta$-VAE `292.9 ± 17.1`; **$\beta$-sweep (`0.1–10.0`)** shows recon/KL trade-off; **Mode Collapse test:** `65.4%` real intra-class diversity, entropy `2.17/2.30`; **5-run TSTR:** TRTR `0.809 ± 0.002` vs TSTR-VAE `0.669 ± 0.010` & TSTR-cGAN `0.641 ± 0.020`; **NN Privacy:** `0.0%` near-duplicates. |
| **Stage 3** | Ethics, Fairness & Model Card | Balanced CNN worst recall: **`Shirt` (`70.9%`)** vs `Sneaker` (`98.0%`), gap `27.1%`; **Proxy proof:** 5 geometry features predict group A with `AUC=0.719`, label-free visual features reach **`AUC=0.947`**; **Mitigation ($\alpha=1.07$):** DPD `0.146 → 0.010`, EOD `0.249 → 0.018`, Accuracy `89.0% → 92.2%`. See [`MODEL_CARD.md`](MODEL_CARD.md). |
| **Stage 4** | MLOps (FastAPI, Docker, CI, MLflow, Drift, Rollback) | FastAPI `/health` + `/predict` with Pydantic validation; **7/7 `pytest` tests passing**; `ruff` lint clean; GitHub Actions CI (`lint → test → docker build`); MLflow SQLite tracking; **Drift simulation:** Control `PSI=0.007 (OK)`, Winter shift `PSI=0.923 (CRITICAL)`, Rotated uploads `PSI=11.65 (CRITICAL)`. |
| **Stage 5** | Capstone & 2030 Essay | Case study (*Artists & Getty Images vs. Stability AI*) + essay (*My project in 2030*) in [`docs/stage5_capstone.md`](docs/stage5_capstone.md) (and PDF). |

---

## 2. Repository Structure

```text
mlproject/
├── notebooks/
│   ├── 01_stage1_unsupervised.ipynb          # Executed Stage 1 notebook
│   ├── 02_stage2_generative.ipynb            # Executed Stage 2 notebook
│   └── 03_stage3_fairness_and_drift.ipynb    # Executed Stage 3 & 4 notebook
├── src/
│   ├── config.py                             # Seeds (38083-38087), paths, constants
│   ├── data.py                               # Fashion-MNIST loader & silhouette features
│   ├── stage1_unsupervised.py                # EDA, PCA/t-SNE/UMAP, KMeans/GMM/Agg/DBSCAN, null trap
│   ├── stage2_generative.py                  # FashionCNN, β-VAE, cGAN, beta sweep, FID, TSTR, privacy
│   ├── stage3_fairness.py                    # Fairness + 95% CIs, intersectional, proxy, mitigation
│   ├── stage4_drift.py                       # Seasonal & corruption drift simulation (PSI & KS)
│   ├── tracking.py                           # MLflow SQLite experiment logging
│   └── api/
│       ├── main.py                           # FastAPI app (/health, /predict)
│       └── schemas.py                        # Pydantic validation schemas
├── app/
│   └── demo.py                               # Interactive Streamlit demo (for live demo / bonus)
├── tests/
│   └── test_api_and_ml.py                    # 7 pytest tests (API, validation, determinism, drift)
├── .github/workflows/ci.yml                  # GitHub Actions CI: lint, test, docker build
├── artifacts/                                # Reproducible figures, metrics JSONs, trained models
├── docs/
│   ├── stage5_capstone.md / .pdf             # Stability AI case study + 2030 essay
│   ├── theory_and_practice_guide.md          # Complete theory explained through our practice
│   └── viva_speech_ru_en.md                  # Easy RU + EN Viva speech & Q&A prep
├── MODEL_CARD.md / MODEL_CARD.pdf            # 1-page Model Card
├── Dockerfile                                # Production API container
├── pyproject.toml                            # Pytest & Ruff config
├── requirements.txt                          # Pinned dependencies
└── run_all.py                                # End-to-end reproducible runner (Stages 1–4 + MLflow)
```

---

## 3. Quick Start & Reproducibility

### 3.1 Environment Setup
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3.2 Reproduce Every Experiment, Plot, and Metric
```bash
# Run full end-to-end pipeline (Stages 1 -> 4 + MLflow logging)
python run_all.py

# Or run individual stages:
python -m src.stage1_unsupervised
python -m src.stage2_generative
python -m src.stage3_fairness
python -m src.stage4_drift
python -m src.tracking
```

### 3.3 View MLflow Experiment Dashboard
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

### 3.4 Run Tests & Linter
```bash
ruff check src tests app
pytest -v tests/
```

### 3.5 Run the FastAPI Style-Recommender API
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
# Check health:
curl http://localhost:8000/health
# Interactive Swagger docs: http://localhost:8000/docs
```

### 3.6 Run via Docker
```bash
docker build -t fashion-style-recommender:v1.0.0 .
docker run -p 8000:8000 fashion-style-recommender:v1.0.0
```

### 3.7 Run the Interactive Streamlit Demo (Live Demo / Bonus)
```bash
streamlit run app/demo.py
```

---

## 4. Production Rollback Plan

If live monitoring detects degradation or severe data/concept drift, follow this deterministic rollback procedure:

### 4.1 Automatic Rollback Triggers
| Signal | Threshold | Action |
| :--- | :--- | :--- |
| **Input / Score PSI** (`stage4_drift.py`) | `PSI >= 0.25` (`CRITICAL`) on `recommender_score` or `>= 2` core features | Pause auto-promotion updates; page on-call ML engineer |
| **KS Test Drift** | `ks_pvalue < 0.01` sustained across 2 consecutive hourly windows | Trigger data-quality & orientation check |
| **API Health / Latency** | `/health` returns non-200 or `models_loaded=false` or p99 > 500 ms | Immediate container rollback |
| **Fairness Guardrail** | Rolling 24h `DPD > 0.05` or `EOD > 0.08` between style groups | Revert to previous fairness-calibrated bundle |

### 4.2 Step-by-Step Rollback Procedure (Target RTO < 5 Minutes)
1. **Freeze Current Deployment & Switch Traffic to Last Known-Good Docker Image:**
   ```bash
   # Tag every release by version & Git SHA (e.g., v1.0.0-seed38083 -> v0.9.0-stable)
   docker stop fashion-api-current
   docker run -d --name fashion-api-stable -p 8000:8000 fashion-style-recommender:v0.9.0-stable
   ```
2. **Verify Liveness & Determinism Immediately After Rollback:**
   ```bash
   curl -f http://localhost:8000/health
   pytest -q tests/test_api_and_ml.py
   ```
3. **Revert Model Registry & Git Code Reference:**
   ```bash
   # Restore previous stable model artifact pointer in MLflow / Git
   git revert --no-commit <bad_commit_sha>
   git commit -m "Rollback: revert model due to PSI/fairness alert"
   ```
4. **Root-Cause Triage Before Re-Deploying:**
   * Separate **data drift** (e.g., camera rotation / brightness / seasonal winter shift) from **concept drift** (customers changing preferences for what counts as a featured style) by auditing a labeled sample of recent catalog uploads.
   * Re-train on refreshed seasonal data, re-run `stage3_fairness.py` to confirm `DPD < 0.05`, verify all CI checks pass, and roll out via a 10% canary before full traffic cutover.

---

## 5. AI Tools Disclosure
In accordance with course policy (*"If you use AI tools, state where and how"*): an AI coding assistant was used to help scaffold modular Python code, pytest templates, Dockerfile/CI boilerplate, and study guides. Every experiment, model training run, metric, figure, and test in this repository was executed locally on Fashion-MNIST with fixed seeds (`38083–38087`) and verified end-to-end.
