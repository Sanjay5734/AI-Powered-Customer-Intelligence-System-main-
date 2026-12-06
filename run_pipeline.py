"""
End-to-End Orchestrator Pipeline:
Executes full data ingestion, preprocessing, EDA, classification benchmarking,
unsupervised clustering, PCA, regression, RL simulator, and GA optimization.
Saves all artifacts for immediate lightning-fast dashboard serving.
"""
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import logging
import time
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

from src.config import MODELS_DIR, REPORTS_DIR, RAW_DATA_PATH
from src.data_loader import load_raw_dataset
from src.preprocessing import prepare_data_splits, TelcoPreprocessor
from src.eda import (
    compute_dataset_overview, compute_univariate_stats,
    compute_bivariate_analysis, compute_correlation_matrix
)
from src.classification import ModelArena
from src.evaluation import compute_roc_pr_curves, compute_cost_benefit_analysis, compute_bias_variance_curve
from src.clustering_pca import CustomerSegmentationPCA
from src.regression import RegressionLab
from src.math_explainers import (
    compare_all_splits, compute_pca_scratch_math,
    run_curse_of_dimensionality_experiment
)
from src.explainability import extract_global_feature_importance
from src.reinforcement_learning import QLearningRetentionAgent
from src.genetic_algorithm import GeneticAlgorithmOptimizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_full_intelligence_pipeline():
    logger.info("=== STARTING FULL CUSTOMER INTELLIGENCE PIPELINE ===")
    total_start = time.time()

    # 1. Ingestion
    logger.info("[Step 1/8] Ingesting Telco Customer Churn Dataset...")
    raw_df = load_raw_dataset()
    logger.info(f"Loaded raw records: {raw_df.shape[0]} rows, {raw_df.shape[1]} columns.")

    # 2. EDA & Statistics
    logger.info("[Step 2/8] Executing Exploratory Data Analysis & Hypothesis Tests...")
    overview = compute_dataset_overview(raw_df)
    univariate = compute_univariate_stats(raw_df)
    bivariate = compute_bivariate_analysis(raw_df)
    corr_matrix = compute_correlation_matrix(raw_df)

    # 3. Preprocessing & Feature Engineering
    logger.info("[Step 3/8] Preprocessing, Feature Engineering & Stratified Splitting...")
    X_train, X_test, y_train, y_test, feature_names, preprocessor = prepare_data_splits()

    # 4. Classification Arena & Ensembles
    logger.info("[Step 4/8] Training & Benchmarking Classification Model Zoo...")
    arena = ModelArena()
    benchmark_df = arena.train_and_evaluate_all(X_train, y_train, X_test, y_test)
    arena.save_all_models()

    # Model evaluation deep-dive on top model
    best_model_name = benchmark_df.iloc[0]["Algorithm"]
    best_model = arena.trained_models[best_model_name]
    best_proba = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, "predict_proba") else best_model.predict(X_test)
    roc_pr_data = compute_roc_pr_curves(y_test, best_proba)
    cost_benefit_data = compute_cost_benefit_analysis(y_test, best_proba)
    global_importances = extract_global_feature_importance(best_model, feature_names)

    # Bias-variance curve for Random Forest max_depth
    from sklearn.ensemble import RandomForestClassifier
    bias_var_data = compute_bias_variance_curve(
        RandomForestClassifier, "max_depth", [2, 4, 6, 8, 12, 16, 20],
        X_train, y_train, X_test, y_test
    )

    # 5. Unsupervised Customer Segmentation & PCA
    logger.info("[Step 5/8] Performing Customer Segmentation (K-Means/DBSCAN) & PCA 3D...")
    seg = CustomerSegmentationPCA(n_clusters=4)
    seg_results = seg.fit_clustering(X_train, raw_df.iloc[:len(X_train)])
    elbow_data = seg.compute_elbow_and_silhouette(X_train)

    # 6. Regression Lab
    logger.info("[Step 6/8] Executing Numeric Regression Lab for Total Lifetime Revenue...")
    from sklearn.model_selection import train_test_split
    df_reg = raw_df.copy()
    df_reg["TotalCharges"] = pd.to_numeric(df_reg["TotalCharges"], errors="coerce")
    df_reg = df_reg.dropna(subset=["TotalCharges"]).reset_index(drop=True)
    y_reg_clean = df_reg["TotalCharges"].values

    reg_prep = TelcoPreprocessor()
    X_reg, _, _ = reg_prep.fit_transform(df_reg.drop(columns=["TotalCharges"]))
    # Ensure exact sample matching
    min_len = min(len(X_reg), len(y_reg_clean))
    X_reg = X_reg.iloc[:min_len]
    y_reg_clean = y_reg_clean[:min_len]

    X_reg_tr, X_reg_te, y_reg_tr, y_reg_te = train_test_split(
        X_reg, y_reg_clean, test_size=0.2, random_state=42
    )

    reg_lab = RegressionLab()
    reg_benchmark = reg_lab.run_benchmark(X_reg_tr, y_reg_tr, X_reg_te, y_reg_te)
    reg_paths = reg_lab.compute_regularization_path(X_reg_tr, y_reg_tr)

    # 7. Math Foundations & Dimensionality Experiments
    logger.info("[Step 7/8] Computing Mathematical Foundations & Dimensionality Experiments...")
    split_comparison = compare_all_splits(
        raw_df, ["Contract", "InternetService", "TechSupport", "OnlineSecurity", "PaymentMethod", "PaperlessBilling"]
    )
    pca_math = compute_pca_scratch_math(X_train.values[:500, :8], feature_names[:8])
    curse_exp = run_curse_of_dimensionality_experiment(X_train.values, y_train)

    # 8. Reinforcement Learning & Genetic Algorithm
    logger.info("[Step 8/8] Training RL Retention Simulator & GA Hyperparameter Optimizer...")
    rl_agent = QLearningRetentionAgent()
    rl_results = rl_agent.train(episodes=3500)

    ga_opt = GeneticAlgorithmOptimizer(population_size=10, generations=5)
    ga_results = ga_opt.optimize(X_train, y_train)

    # Compile unified master artifact
    master_artifacts = {
        "overview": overview,
        "univariate": univariate,
        "bivariate": bivariate,
        "corr_matrix": corr_matrix,
        "benchmark_df": benchmark_df,
        "best_model_name": best_model_name,
        "roc_pr_data": roc_pr_data,
        "cost_benefit_data": cost_benefit_data,
        "global_importances": global_importances,
        "bias_var_data": bias_var_data,
        "seg_results": seg_results,
        "elbow_data": elbow_data,
        "reg_benchmark": reg_benchmark,
        "reg_paths": reg_paths,
        "split_comparison": split_comparison,
        "pca_math": pca_math,
        "curse_exp": curse_exp,
        "rl_results": rl_results,
        "ga_results": ga_results,
        "feature_names": feature_names
    }

    artifact_path = MODELS_DIR / "pipeline_artifacts.joblib"
    joblib.dump(master_artifacts, artifact_path)
    logger.info(f"Master artifacts saved successfully to {artifact_path}")

    elapsed = time.time() - total_start
    logger.info(f"=== PIPELINE COMPLETED SUCCESSFULLY IN {elapsed:.1f} SECONDS ===")
    return master_artifacts


if __name__ == "__main__":
    run_full_intelligence_pipeline()
