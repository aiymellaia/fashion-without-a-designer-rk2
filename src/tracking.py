"""MLflow experiment tracking runner for Stages 1-4 (Daurenkyzy Aiym, ID: 38083)."""

from __future__ import annotations

import json
from pathlib import Path

import mlflow

from src.config import BASE_SEED, FIGURES_DIR, METRICS_DIR, ROOT_DIR


def log_all_experiments() -> None:
    db_path = (ROOT_DIR / "mlflow.db").resolve().as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    mlflow.set_experiment("Fashion_Without_A_Designer_38083")

    # Stage 1 run
    s1_path = METRICS_DIR / "stage1_results.json"
    if s1_path.exists():
        s1 = json.loads(s1_path.read_text(encoding="utf-8"))
        with mlflow.start_run(run_name="Stage1_Unsupervised_Clustering"):
            mlflow.log_params(
                {
                    "student": "Daurenkyzy Aiym",
                    "student_id": 38083,
                    "base_seed": BASE_SEED,
                    "selected_k": s1["clustering"]["selected_k"],
                    "subsample_size": s1["subsample_size"],
                }
            )
            km = s1["clustering"]["method_comparison"]["kmeans"]
            ari = s1["clustering"]["bootstrap_20_ari"]
            mlflow.log_metrics(
                {
                    "kmeans_silhouette_mean": km["silhouette_mean"],
                    "kmeans_davies_bouldin_mean": km["davies_bouldin_mean"],
                    "bootstrap_20_ari_mean": ari["mean"],
                    "bootstrap_20_ari_std": ari["std"],
                    "null_trap_unimodal_silhouette": s1["null_model_trap"]["unimodal_gaussian_k2_silhouette"],
                }
            )
            for fig in FIGURES_DIR.glob("stage1_*.png"):
                mlflow.log_artifact(str(fig), artifact_path="figures")

    # Stage 2 runs (beta sweep + VAE vs cGAN)
    s2_path = METRICS_DIR / "stage2_results.json"
    if s2_path.exists():
        s2 = json.loads(s2_path.read_text(encoding="utf-8"))
        for rec in s2["beta_sweep"]:
            with mlflow.start_run(run_name=f"Stage2_BetaVAE_beta_{rec['beta']}"):
                mlflow.log_params({"model": "ConvBetaVAE", "beta": rec["beta"], "latent_dim": 16})
                mlflow.log_metrics(
                    {
                        "recon_bce": rec["recon_bce"],
                        "kl_div": rec["kl_div"],
                        "fashion_fid": rec["fashion_fid"],
                        "latent_linear_acc": rec["latent_linear_acc"],
                    }
                )
        with mlflow.start_run(run_name="Stage2_VAE_vs_cGAN_5Runs"):
            mlflow.log_params({"seeds": "38083-38087", "models": "ConvBetaVAE_vs_cGAN"})
            mlflow.log_metrics(
                {
                    "fid_vae_mean": s2["quality_5runs_fid"]["vae_beta1_mean"],
                    "fid_cgan_mean": s2["quality_5runs_fid"]["cgan_mean"],
                    "trtr_acc_mean": s2["tstr_5runs_accuracy"]["trtr_real3k_mean"],
                    "tstr_vae_acc_mean": s2["tstr_5runs_accuracy"]["tstr_vae_mean"],
                    "tstr_cgan_acc_mean": s2["tstr_5runs_accuracy"]["tstr_cgan_mean"],
                    "cgan_diversity_ratio": s2["mode_collapse"]["cgan_to_real_diversity_ratio"],
                    "cgan_class_entropy": s2["mode_collapse"]["cgan_class_entropy"],
                }
            )
            for fig in FIGURES_DIR.glob("stage2_*.png"):
                mlflow.log_artifact(str(fig), artifact_path="figures")

    # Stage 3 run
    s3_path = METRICS_DIR / "stage3_results.json"
    if s3_path.exists():
        s3 = json.loads(s3_path.read_text(encoding="utf-8"))
        with mlflow.start_run(run_name="Stage3_Fairness_Audit_and_Mitigation"):
            mlflow.log_params({"selected_mitigation_alpha": s3["selected_mitigation_alpha"]})
            mlflow.log_metrics(
                {
                    "proxy_geometry_auc": s3["proxy_feature_analysis"]["combined_geometry_proxy_auc"],
                    "baseline_dpd": s3["baseline_fairness_95ci"]["demographic_parity_diff"]["point"],
                    "baseline_eod": s3["baseline_fairness_95ci"]["equalized_odds_diff"]["point"],
                    "mitigated_dpd": s3["mitigated_fairness_95ci"]["demographic_parity_diff"]["point"],
                    "mitigated_eod": s3["mitigated_fairness_95ci"]["equalized_odds_diff"]["point"],
                    "mitigated_accuracy": s3["mitigated_fairness_95ci"]["accuracy"]["point"],
                }
            )
            for fig in FIGURES_DIR.glob("stage3_*.png"):
                mlflow.log_artifact(str(fig), artifact_path="figures")

    # Stage 4 drift run
    s4_path = METRICS_DIR / "stage4_drift_results.json"
    if s4_path.exists():
        s4 = json.loads(s4_path.read_text(encoding="utf-8"))
        with mlflow.start_run(run_name="Stage4_Drift_Monitoring"):
            mlflow.log_metrics(
                {
                    "control_max_psi": s4["control_no_drift"]["max_psi"],
                    "winter_shift_max_psi": s4["scenario_1_winter_seasonal_shift"]["max_psi"],
                    "rotated_shift_max_psi": s4["scenario_2_rotated_noisy_uploads"]["max_psi"],
                }
            )
            for fig in FIGURES_DIR.glob("stage4_*.png"):
                mlflow.log_artifact(str(fig), artifact_path="figures")

    print(f"[MLflow] Logged all stage runs to {Path(ROOT_DIR / 'mlruns')}")


if __name__ == "__main__":
    log_all_experiments()
