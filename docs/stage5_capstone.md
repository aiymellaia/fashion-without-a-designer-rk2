# Stage 5 — Capstone: Case Study & Future Trends (2030)

**Student:** Daurenkyzy Aiym (ID: `38083`) · **Variant 7:** *Fashion Without a Designer*  
**Thesis Defended:** *"A generator's creativity is interpolation inside its training set."*

---

## Part 1. Real Case Study: Artists & Getty Images vs. Stability AI

### Background of the Case
In January 2023, visual artists (Sarah Andersen, Kelly McKernan, Karla Ortiz — *Andersen v. Stability AI*) and shortly afterward **Getty Images** (*Getty Images v. Stability AI* in the US and UK) filed landmark lawsuits against Stability AI, the creator of Stable Diffusion. The plaintiffs alleged that Stability AI scraped millions of copyrighted artworks and stock photographs (via LAION-5B) without consent or compensation to train a latent diffusion model, and that the resulting generator could reproduce recognizable visual styles—and in Getty Images' case, even distorted versions of the **Getty Images watermark**.

The core legal and technical question mirrors the exact thesis of this project: **does a generative model "learn abstract artistic concepts" like a human designer, or does it perform statistical interpolation (and occasionally memorization) inside the convex hull of its training set?**

### Direct Connection to Our Project 7 Results
Our controlled Fashion-MNIST experiments provide concrete, reproducible evidence on both sides of this debate:

1. **Evidence Supporting "Interpolation, Not Independent Invention" (Supporting the Plaintiffs' Structural Concern):**
   * In **Stage 2 (`stage2_interpolations.png`)**, moving linearly between two latent codes (`Dress → Coat`, `Sneaker → Ankle boot`, `T-shirt → Pullover`) produces smooth, realistic hybrid garments—yet every intermediate design remains strictly a weighted blend of silhouettes already present in Zalando's training distribution. The generator never invents a garment outside its training support (e.g., it cannot spontaneously generate a kimono, hijab, or asymmetric couture silhouette because none exist in Fashion-MNIST).
   * In **Stage 2 Mode Collapse & Diversity Testing**, our cGAN achieved only **65.4% of real intra-class feature diversity** (`10.36` vs `15.85` L2) and a Unique Nearest-Neighbour Rate of **18.8%** (`4.2%` for VAE). Generators concentrate probability mass around high-density training prototypes—amplifying dominant mainstream styles while compressing creative tails.
2. **Evidence Against "Exact Copying" on Small, Balanced Datasets (Nuance Against Simple Plagiarism Claims):**
   * In our **Nearest-Neighbour Privacy & Memorization Check (`stage2_nn_privacy.png`)**, **0.0%** of VAE and cGAN samples fell below the 1st-percentile nearest-neighbour distance of real test items (`1.830` pixel L2; minimum cGAN distance was `3.556`).
   * However, *why* did Getty Images see watermarks while our Fashion-MNIST cGAN showed 0% exact copying? Because memorization scales sharply with **model over-parameterization and training-set duplication**: when a specific stock photo or watermark appears thousands of times in a billion-parameter diffusion model, the model memorizes it verbatim. Our compact cGAN on 10,000 non-duplicated silhouettes interpolates instead of memorizing, yet its nearest real training neighbours remain visually close enough to raise **derivative-style ownership questions**.
3. **Representation Bias Compounding IP Risk (Stage 3 Connection):**
   * Our **Stage 3 audit** proved that even balanced catalogs suffer a **27.1% recall gap** (`Shirt` `70.9%` vs `Sneaker` `98.0%`) and completely omit non-Western, modest, and adaptive fashion. Scraping web-scale fashion catalogs without curation simultaneously **exploits over-represented Western designers without consent** while **erasing under-represented cultural styles** from AI-generated fashion.

### Practical Governance Takeaway
For an online fashion retailer, the lesson from *Getty Images v. Stability AI* is clear: **technical non-memorization (`0%` near-duplicates) is not legal immunity.** A responsible generative fashion pipeline must (a) train only on licensed, proprietary, or opt-in catalogs with verifiable provenance, (b) run automated nearest-neighbour similarity checks before publishing generated designs, and (c) treat generative outputs as designer mood-board interpolations rather than autonomous "AI-designed" products.

---

## Part 2. Essay: *My Project in 2030*

By 2030, a simple 28×28 grayscale pipeline like *Fashion Without a Designer* will look like an early classroom sketch—yet the five scientific tensions we uncovered in 2026 (clustering instability, generative interpolation vs. originality, representation bias, drift, and IP accountability) will be even more decisive in production retail AI.

### 1. Foundation Models Replace Task-Specific Generators
In 2026, we trained separate models for each task: PCA + K-Means for style discovery, a convolutional $\beta$-VAE and cGAN for generation, and a CNN + Logistic Regression for catalog triage. By 2030, online fashion platforms will rely on **multimodal fashion foundation models** trained jointly on high-resolution imagery, 3D garment meshes, fabric physics, customer reviews, and purchase graphs. Instead of a fixed $k=5$ silhouette clustering or 10 rigid Zalando classes, zero-shot vision-language embeddings will dynamically cluster micro-trends across color, fabric drape, and cultural context. Crucially, however, our thesis will still hold at a larger scale: even trillion-parameter diffusion and autoregressive models remain bounded by the statistical manifold of their pretraining corpora unless paired with external physical simulators or human creative direction.

### 2. Regulation, Provenance, and Copyright Compliance
By 2030, frameworks like the **EU AI Act** (full enforcement of transparency obligations for general-purpose AI and synthetic content watermarking) and post-*Stability AI* copyright precedents will make **dataset provenance mandatory**. Every generated garment sketch will carry cryptographic provenance metadata (such as C2PA content credentials) declaring that it is AI-generated, along with automated training-data attribution scores showing which licensed catalog collections influenced the design. Model Cards like `MODEL_CARD.md` and automated fairness audits (with 95% confidence intervals and proxy-feature checks) will no longer be optional research artifacts—they will be audited compliance gates in CI/CD pipelines before any merchandising model can deploy.

### 3. Edge AI and Private On-Device Try-On
Today our FastAPI style-recommender runs centrally inside a Docker container. By 2030, quantized generative and recommendation models will execute directly on **edge AI hardware** (smartphones, AR glasses, and in-store smart mirrors). Shoppers will run real-time virtual try-on and style matching locally without uploading body photos to retailer clouds—eliminating a major privacy hazard while forcing MLOps teams to solve **federated drift monitoring**. Detecting a seasonal shift (like our Stage 4 Winter shift with `PSI = 0.923`) on millions of edge devices will require privacy-preserving aggregated PSI/KS telemetry and automated over-the-air model rollbacks.

### 4. Explainability as a Creative and Ethical Requirement
Finally, black-box style recommendations and unexplainable latent vectors will give way to **concept-level explainability**. Merchandisers and customers will inspect *why* an item was promoted or how a generated design blended specific attributes (collar shape, hemline, fabric weight)—and fairness audits will continuously verify that visual proxies (like our `0.947` visual proxy ROC-AUC) do not silently marginalize modest, plus-size, adaptive, or culturally diverse fashion. In 2030, the best fashion AI will not replace human designers; it will act as a transparent, licensed, fairness-audited co-pilot that accelerates human creativity rather than homogenizing it.
