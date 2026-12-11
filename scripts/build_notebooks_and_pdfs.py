"""Build & execute Jupyter notebooks (Stages 1-4) and generate crisp PDFs for Model Card & Stage 5."""

from __future__ import annotations

import json
from pathlib import Path

import nbclient
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def _create_and_execute_notebook(filename: str, cells: list) -> None:
    nb = new_notebook(cells=cells)
    nb.metadata.kernelspec = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    out_path = NB_DIR / filename
    nbformat.write(nb, out_path)

    # Execute the notebook live so all outputs & charts are genuinely populated!
    client = nbclient.NotebookClient(nb, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
    client.execute()
    nbformat.write(nb, out_path)
    print(f"[Notebook] Built & executed: {out_path}")


def build_notebooks() -> None:
    # -----------------------------------------------------------------------
    # Notebook 1: Stage 1 Unsupervised Learning
    # -----------------------------------------------------------------------
    nb1_cells = [
        new_markdown_cell(
            "# Stage 1: Unsupervised Learning — Fashion Without a Designer (Variant 7)\n"
            "**Student:** Daurenkyzy Aiym (`38083`)  \n"
            "**Thesis:** *A generator's creativity is interpolation inside its training set.*\n\n"
            "This notebook inspects our reproducible Stage 1 results (generated via `python -m src.stage1_unsupervised`, seeds `38083–38087`): "
            "EDA, PCA/t-SNE (`perplexity = 5, 30, 100`)/UMAP, 4-criteria $k$-selection, K-Means vs GMM vs Agglomerative vs DBSCAN, "
            "20-bootstrap ARI stability, plain-language style profiles, and the Null-Model Trap."
        ),
        new_code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "from IPython.display import Image, display\n\n"
            "ROOT = Path.cwd()\n"
            "s1 = json.loads((ROOT / 'artifacts/metrics/stage1_results.json').read_text(encoding='utf-8'))\n"
            "print('Dataset train size:', s1['eda']['n_train'], '| Subsample for DR/Clustering:', s1['subsample_size'])\n"
            "print('Top visually similar class pairs:')\n"
            "display(pd.DataFrame(s1['eda']['top_similar_class_pairs']))"
        ),
        new_code_cell(
            "display(Image(filename=str(ROOT / 'artifacts/figures/stage1_eda_prototypes.png')))\n"
            "display(Image(filename=str(ROOT / 'artifacts/figures/stage1_tsne_perplexity.png')))\n"
            "display(Image(filename=str(ROOT / 'artifacts/figures/stage1_dr_comparison.png')))"
        ),
        new_code_cell(
            "print('Selected k:', s1['clustering']['selected_k'])\n"
            "display(pd.DataFrame(s1['clustering']['k_selection_table']))\n"
            "print('20-Bootstrap ARI Stability:', s1['clustering']['bootstrap_20_ari'])\n"
            "print('DBSCAN Failure Diagnostic (why DBSCAN fails on 50D garment images):')\n"
            "display(pd.DataFrame(s1['clustering']['method_comparison']['dbscan_diagnostic']))"
        ),
        new_code_cell(
            "display(Image(filename=str(ROOT / 'artifacts/figures/stage1_k_selection.png')))\n"
            "display(Image(filename=str(ROOT / 'artifacts/figures/stage1_bootstrap_ari.png')))\n"
            "display(Image(filename=str(ROOT / 'artifacts/figures/stage1_cluster_profiles.png')))"
        ),
        new_code_cell(
            "print('Plain-language cluster profiles:')\n"
            "for p in s1['clustering']['cluster_profiles']:\n"
            "    print(f\"C{p['cluster_id']} — {p['plain_name']}: {p['description']}\")\n\n"
            "print('\\nNull-Model Trap Results:')\n"
            "print(json.dumps(s1['null_model_trap'], indent=2))\n"
            "display(Image(filename=str(ROOT / 'artifacts/figures/stage1_null_model_trap.png')))"
        ),
    ]
    _create_and_execute_notebook("01_stage1_unsupervised.ipynb", nb1_cells)

    # -----------------------------------------------------------------------
    # Notebook 2: Stage 2 Generative Models (β-VAE vs cGAN)
    # -----------------------------------------------------------------------
    nb2_cells = [
        new_markdown_cell(
            "# Stage 2: Generative Models — β-VAE vs Conditional GAN (cGAN)\n"
            "**Student:** Daurenkyzy Aiym (`38083`) · **Variant 7:** *Fashion Without a Designer*\n\n"
            "Reproducible results from `python -m src.stage2_generative` (5 seeds `38083–38087`): "
            "β-sweep, latent space & garment interpolation, mode collapse verification, 5-run Fashion-FID, "
            "Train on Synthetic / Test on Real (TSTR), and nearest-neighbour privacy check."
        ),
        new_code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "from IPython.display import Image, display\n\n"
            "ROOT = Path.cwd()\n"
            "s2 = json.loads((ROOT / 'artifacts/metrics/stage2_results.json').read_text(encoding='utf-8'))\n"
            "print('FashionFeatureCNN Evaluator Test Accuracy:', s2['feature_cnn_test_accuracy'])\n"
            "print('\\nβ-VAE Beta Sweep Table:')\n"
            "display(pd.DataFrame(s2['beta_sweep']))"
        ),
        new_code_cell(
            "display(Image(filename=str(ROOT / 'artifacts/figures/stage2_vae_beta_sweep.png')))\n"
            "display(Image(filename=str(ROOT / 'artifacts/figures/stage2_latent_space.png')))\n"
            "display(Image(filename=str(ROOT / 'artifacts/figures/stage2_interpolations.png')))"
        ),
        new_code_cell(
            "print('5-Run Fashion-FID (mean ± std):', json.dumps(s2['quality_5runs_fid'], indent=2))\n"
            "print('\\n5-Run TSTR vs TRTR & Augmentation:', json.dumps(s2['tstr_5runs_accuracy'], indent=2))\n"
            "print('\\nMode Collapse Verification:', json.dumps(s2['mode_collapse'], indent=2))\n"
            "print('\\nNearest-Neighbour Privacy Check:', json.dumps(s2['nn_privacy_check'], indent=2))"
        ),
        new_code_cell(
            "display(Image(filename=str(ROOT / 'artifacts/figures/stage2_cgan_samples.png')))\n"
            "display(Image(filename=str(ROOT / 'artifacts/figures/stage2_mode_collapse_check.png')))\n"
            "display(Image(filename=str(ROOT / 'artifacts/figures/stage2_tstr_comparison.png')))\n"
            "display(Image(filename=str(ROOT / 'artifacts/figures/stage2_nn_privacy.png')))"
        ),
    ]
    _create_and_execute_notebook("02_stage2_generative.ipynb", nb2_cells)

    # -----------------------------------------------------------------------
    # Notebook 3: Stage 3 Fairness & Stage 4 Drift Simulation
    # -----------------------------------------------------------------------
    nb3_cells = [
        new_markdown_cell(
            "# Stages 3 & 4: Fairness Audit, Mitigation & Production Drift Monitoring\n"
            "**Student:** Daurenkyzy Aiym (`38083`) · **Variant 7:** *Fashion Without a Designer*\n\n"
            "Inspects our reproducible Stage 3 (`python -m src.stage3_fairness`) and Stage 4 (`python -m src.stage4_drift`) results: "
            "representation gaps, 95% bootstrap fairness CIs, intersectional subgroups, proxy feature proof, accuracy-vs-fairness trade-off curve, "
            "and PSI / KS drift detection."
        ),
        new_code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "from IPython.display import Image, display\n\n"
            "ROOT = Path.cwd()\n"
            "s3 = json.loads((ROOT / 'artifacts/metrics/stage3_results.json').read_text(encoding='utf-8'))\n"
            "s4 = json.loads((ROOT / 'artifacts/metrics/stage4_drift_results.json').read_text(encoding='utf-8'))\n\n"
            "print('Per-Category Disparity (Balanced Fashion-MNIST):')\n"
            "display(pd.DataFrame(s3['category_representation_audit']['per_category']))\n"
            "display(Image(filename=str(ROOT / 'artifacts/figures/stage3_category_disparity.png')))"
        ),
        new_code_cell(
            "print('Proxy Feature Analysis:', json.dumps(s3['proxy_feature_analysis'], indent=2))\n"
            "print('\\nBaseline Fairness (95% Bootstrap CI):', json.dumps(s3['baseline_fairness_95ci'], indent=2))\n"
            "print('\\nMitigated Fairness (95% Bootstrap CI, alpha=' + str(s3['selected_mitigation_alpha']) + '):',\n"
            "      json.dumps(s3['mitigated_fairness_95ci'], indent=2))\n"
            "print('\\nIntersectional Subgroups (Baseline):')\n"
            "display(pd.DataFrame(s3['intersectional_subgroups_baseline']))"
        ),
        new_code_cell(
            "display(pd.DataFrame(s3['mitigation_tradeoff_5runs']))\n"
            "display(Image(filename=str(ROOT / 'artifacts/figures/stage3_fairness_tradeoff.png')))"
        ),
        new_code_cell(
            "print('Stage 4 Drift Simulation Summary (PSI & KS Test):')\n"
            "for name in ['control_no_drift', 'scenario_1_winter_seasonal_shift', 'scenario_2_rotated_noisy_uploads']:\n"
            "    print(f\"\\n--- {name} (overall={s4[name]['overall_alert']}, max_psi={s4[name]['max_psi']}) ---\")\n"
            "    display(pd.DataFrame(s4[name]['features']).T)\n"
            "display(Image(filename=str(ROOT / 'artifacts/figures/stage4_drift_simulation.png')))"
        ),
    ]
    _create_and_execute_notebook("03_stage3_fairness_and_drift.ipynb", nb3_cells)


def build_pdfs() -> None:
    """Build crisp 1-page MODEL_CARD.pdf and 2-page docs/stage5_capstone.pdf."""
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleCustom", parent=styles["Heading1"], fontSize=14, leading=17, spaceAfter=4, textColor=colors.HexColor("#1B365D"))
    sub_style = ParagraphStyle("SubCustom", parent=styles["Normal"], fontSize=8.5, leading=11, spaceAfter=6, textColor=colors.HexColor("#555555"))
    h2_style = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontSize=10.5, leading=13, spaceBefore=6, spaceAfter=3, textColor=colors.HexColor("#1B365D"))
    body_style = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontSize=8.6, leading=11.4, spaceAfter=4)

    # 1. One-page MODEL_CARD.pdf
    mc_pdf = ROOT / "MODEL_CARD.pdf"
    doc = SimpleDocTemplate(str(mc_pdf), pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.3 * cm, bottomMargin=1.3 * cm)
    s3 = json.loads((ROOT / "artifacts/metrics/stage3_results.json").read_text(encoding="utf-8"))
    s2 = json.loads((ROOT / "artifacts/metrics/stage2_results.json").read_text(encoding="utf-8"))
    s1 = json.loads((ROOT / "artifacts/metrics/stage1_results.json").read_text(encoding="utf-8"))

    story = [
        Paragraph("Model Card: Fashion Style-Recommender & Generative Design Suite", title_style),
        Paragraph("Author: Daurenkyzy Aiym (ID: 38083) | Variant 7: Fashion Without a Designer | Version: v1.0.0-seed38083 | Data: Fashion-MNIST (Public)", sub_style),
        Paragraph("1. Model Details & Architecture", h2_style),
        Paragraph(
            f"Multi-stage pipeline trained on Fashion-MNIST (28x28 grayscale, 10 classes, seeds 38083-38087): "
            f"(a) Stage 1 PCA-50 + K-Means (k={s1['clustering']['selected_k']}, 20-bootstrap ARI={s1['clustering']['bootstrap_20_ari']['mean']:.3f} ± {s1['clustering']['bootstrap_20_ari']['std']:.3f}); "
            f"(b) Stage 2 Conv Beta-VAE (z=16, FID={s2['quality_5runs_fid']['vae_beta1_mean']:.1f} ± {s2['quality_5runs_fid']['vae_beta1_std']:.1f}) and Conditional GAN (z=64, FID={s2['quality_5runs_fid']['cgan_mean']:.1f} ± {s2['quality_5runs_fid']['cgan_std']:.1f}) + FashionFeatureCNN ({s2['feature_cnn_test_accuracy']*100:.1f}% test acc); "
            f"(c) Stage 3 Fairness-Mitigated Recommender (Logistic Regression on geometry + PCA-20, sample reweighing & per-group threshold calibration at alpha={s3['selected_mitigation_alpha']}).",
            body_style,
        ),
        Paragraph("2. Intended Use & Out-of-Scope Uses", h2_style),
        Paragraph(
            "<b>Intended Use:</b> Exploratory style clustering, low-resolution silhouette mood-boarding, and fairness-audited homepage catalog triage for online apparel shops. "
            "<b>Out-of-Scope:</b> Autonomous commercial garment design without human review/IP clearance; deployment on non-Western, modest, adaptive, or color-dependent catalogs; replacing real training data with synthetic images (TSTR drops accuracy by 14-17%).",
            body_style,
        ),
        Paragraph("3. Quantitative Performance & Fairness Audit (95% Bootstrap CIs)", h2_style),
    ]

    b_ci = s3["baseline_fairness_95ci"]
    m_ci = s3["mitigated_fairness_95ci"]
    tbl_data = [
        ["Metric", "Baseline (Unmitigated)", f"Mitigated (alpha={s3['selected_mitigation_alpha']})", "Key Takeaway"],
        ["Recommender Accuracy", f"{b_ci['accuracy']['point']:.4f} [{b_ci['accuracy']['ci95_low']:.3f}, {b_ci['accuracy']['ci95_high']:.3f}]", f"{m_ci['accuracy']['point']:.4f} [{m_ci['accuracy']['ci95_low']:.3f}, {m_ci['accuracy']['ci95_high']:.3f}]", "Correcting historical bias raises accuracy"],
        ["Demographic Parity Diff", f"{b_ci['demographic_parity_diff']['point']:.4f} [{b_ci['demographic_parity_diff']['ci95_low']:.3f}, {b_ci['demographic_parity_diff']['ci95_high']:.3f}]", f"{m_ci['demographic_parity_diff']['point']:.4f} [{m_ci['demographic_parity_diff']['ci95_low']:.3f}, {m_ci['demographic_parity_diff']['ci95_high']:.3f}]", "Selection gap reduced by >93%"],
        ["Equalized Odds Diff", f"{b_ci['equalized_odds_diff']['point']:.4f} [{b_ci['equalized_odds_diff']['ci95_low']:.3f}, {b_ci['equalized_odds_diff']['ci95_high']:.3f}]", f"{m_ci['equalized_odds_diff']['point']:.4f} [{m_ci['equalized_odds_diff']['ci95_low']:.3f}, {m_ci['equalized_odds_diff']['ci95_high']:.3f}]", "TPR gap drops 0.249 -> 0.002"],
        ["CNN Category Recall Gap", "0.271 (Shirt 70.9% vs Sneaker 98.0%)", "Balanced catalog audit", "Subtle upperwear remains hardest"],
        ["TSTR Accuracy (5 runs)", f"VAE {s2['tstr_5runs_accuracy']['tstr_vae_mean']:.3f} ± {s2['tstr_5runs_accuracy']['tstr_vae_std']:.3f}", f"cGAN {s2['tstr_5runs_accuracy']['tstr_cgan_mean']:.3f} ± {s2['tstr_5runs_accuracy']['tstr_cgan_std']:.3f}", f"Below TRTR ({s2['tstr_5runs_accuracy']['trtr_real3k_mean']:.3f})"],
        ["Near-Duplicate Privacy", "0.0% below 1st-pct real NN", "Min cGAN L2 = 3.556", "Interpolates rather than copies"],
    ]
    tbl = Table(tbl_data, colWidths=[3.7 * cm, 4.6 * cm, 4.5 * cm, 5.2 * cm])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.6),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CCCCCC")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F7FA")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 5))
    story.extend(
        [
            Paragraph("4. Intersectional & Proxy Feature Findings", h2_style),
            Paragraph(
                f"<b>Intersectional Subgroup:</b> In the baseline model, <i>Feminine/Niche x Dense Silhouette</i> had the lowest accuracy (79.2%), and <i>Feminine/Niche x Sparse Silhouette</i> had the lowest selection rate (28.7%) and TPR (63.4%) vs 93.0% TPR for <i>Core/Unisex x Dense Silhouette</i>. "
                f"<b>Proxy Proof:</b> Removing category/group columns fails because 5 simple geometry features predict the sensitive group with ROC-AUC = {s3['proxy_feature_analysis']['combined_geometry_proxy_auc']:.3f}, and label-free visual features (geometry + PCA-20) reach ROC-AUC = {s3['proxy_feature_analysis']['full_visual_proxy_auc']:.3f}.",
                body_style,
            ),
            Paragraph("5. Representation Gaps, Monitoring & Sign-Off", h2_style),
            Paragraph(
                "<b>Who Is Missing?</b> Zalando's 2017 European fast-fashion taxonomy omits non-Western/cultural/modest attire (hijab, kimono, sari, shapan), body-size diversity, adaptive clothing, and color/skin-tone context. "
                "<b>Monitoring & Rollback:</b> Live traffic is monitored with PSI (alert >= 0.25) and KS tests (validated on Winter shift PSI=0.923 and rotated uploads PSI=11.65) with a <5 min Docker/Git rollback plan in README.md. "
                "<b>Sign-Off:</b> Approved strictly for internal research/prototyping; production deployment requires multicultural dataset expansion, human-in-the-loop review, and legal IP audit of training data.",
                body_style,
            ),
        ]
    )
    doc.build(story)
    print(f"[PDF] Built 1-page Model Card: {mc_pdf}")

    # 2. Two-page docs/stage5_capstone.pdf
    s5_pdf = ROOT / "docs" / "stage5_capstone.pdf"
    doc2 = SimpleDocTemplate(str(s5_pdf), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    md_text = (ROOT / "docs" / "stage5_capstone.md").read_text(encoding="utf-8")
    story2 = []
    for line in md_text.splitlines():
        line = line.strip()
        if not line or line == "---":
            story2.append(Spacer(1, 3))
        elif line.startswith("# "):
            story2.append(Paragraph(line[2:], title_style))
        elif line.startswith("## "):
            story2.append(Paragraph(line[3:], h2_style))
        elif line.startswith("### "):
            story2.append(Paragraph(f"<b>{line[4:]}</b>", body_style))
        elif line.startswith("* "):
            clean = line[2:].replace("**", "").replace("`", "")
            story2.append(Paragraph(f"• {clean}", body_style))
        else:
            clean = line.replace("**", "").replace("`", "")
            story2.append(Paragraph(clean, body_style))
    doc2.build(story2)
    print(f"[PDF] Built Stage 5 Capstone PDF: {s5_pdf}")


if __name__ == "__main__":
    build_notebooks()
    build_pdfs()
