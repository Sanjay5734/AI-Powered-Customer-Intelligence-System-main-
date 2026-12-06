"""
Mathematical Foundations and Theory Explanations:
1. Decision Tree Entropy & Information Gain Calculator (Shannon Entropy, Gini Impurity, Information Gain)
2. PCA Algebraic Breakdown (Covariance Matrix, Eigenvalues, Eigenvectors, Verification of Sigma * v = lambda * v)
3. Curse of Dimensionality Experiment (Distance concentration and KNN degradation across dimensions)
"""
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ==========================================
# 1. Decision Tree Entropy & Information Gain
# ==========================================

def calculate_shannon_entropy(y: np.ndarray) -> float:
    """
    Shannon Entropy: H(S) = - sum(p_i * log2(p_i))
    """
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)
    # Filter out 0 probabilities to avoid log2(0)
    probabilities = probabilities[probabilities > 0]
    return float(-np.sum(probabilities * np.log2(probabilities)))


def calculate_gini_impurity(y: np.ndarray) -> float:
    """
    Gini Impurity: Gini(S) = 1 - sum(p_i^2)
    """
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)
    return float(1.0 - np.sum(probabilities ** 2))


def calculate_information_gain(
    df: pd.DataFrame, feature_col: str, target_col: str = "Churn"
) -> Dict[str, Any]:
    """
    Computes parent entropy, child branch entropies, and Information Gain:
    IG(S, A) = H(S) - sum( (|S_v| / |S|) * H(S_v) )
    """
    y_parent = df[target_col].values
    parent_entropy = calculate_shannon_entropy(y_parent)
    parent_gini = calculate_gini_impurity(y_parent)
    total_samples = len(df)

    branches = []
    weighted_entropy_sum = 0.0

    for category, group in df.groupby(feature_col):
        y_branch = group[target_col].values
        b_samples = len(group)
        b_weight = b_samples / total_samples
        b_entropy = calculate_shannon_entropy(y_branch)
        b_gini = calculate_gini_impurity(y_branch)

        weighted_entropy_sum += b_weight * b_entropy

        # Target distribution in branch
        unique_targets, counts = np.unique(y_branch, return_counts=True)
        dist = {str(k): int(v) for k, v in zip(unique_targets, counts)}

        branches.append({
            "category": str(category),
            "sample_count": b_samples,
            "weight": round(float(b_weight), 4),
            "distribution": dist,
            "entropy": round(float(b_entropy), 4),
            "gini": round(float(b_gini), 4)
        })

    info_gain = parent_entropy - weighted_entropy_sum

    return {
        "feature": feature_col,
        "parent_samples": total_samples,
        "parent_entropy": round(float(parent_entropy), 4),
        "parent_gini": round(float(parent_gini), 4),
        "weighted_child_entropy": round(float(weighted_entropy_sum), 4),
        "information_gain": round(float(info_gain), 4),
        "branches": branches
    }


def compare_all_splits(df: pd.DataFrame, candidate_features: List[str], target_col: str = "Churn") -> pd.DataFrame:
    """
    Ranks candidate features by Information Gain for tree root splitting.
    """
    records = []
    for feat in candidate_features:
        if feat in df.columns:
            res = calculate_information_gain(df, feat, target_col)
            records.append({
                "Feature": feat,
                "Information Gain (bits)": res["information_gain"],
                "Weighted Child Entropy": res["weighted_child_entropy"],
                "Distinct Categories": len(res["branches"])
            })

    return pd.DataFrame(records).sort_values(by="Information Gain (bits)", ascending=False)


# ==========================================
# 2. PCA Algebraic Breakdown from Scratch
# ==========================================

def compute_pca_scratch_math(X: np.ndarray, feature_names: List[str] = None) -> Dict[str, Any]:
    """
    Computes PCA step-by-step using pure linear algebra:
    1. Standardization (zero-center)
    2. Covariance Matrix Sigma = 1/(n-1) * X_std^T * X_std
    3. Eigendecomposition: Sigma * v = lambda * v
    4. Sorting eigenvalues & explained variance ratios
    """
    n, p = X.shape
    # 1. Mean-center and scale
    X_mean = np.mean(X, axis=0)
    X_std = np.std(X, axis=0)
    X_std[X_std == 0] = 1.0
    X_normalized = (X - X_mean) / X_std

    # 2. Covariance Matrix
    cov_matrix = np.cov(X_normalized, rowvar=False)

    # 3. Eigenvalues and Eigenvectors
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

    # 4. Sort descending
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    total_variance = np.sum(eigenvalues)
    explained_var_ratio = eigenvalues / total_variance
    cum_var_ratio = np.cumsum(explained_var_ratio)

    # Verify algebraic identity: Sigma * v1 = lambda1 * v1
    v1 = eigenvectors[:, 0]
    lambda1 = eigenvalues[0]
    lhs = np.dot(cov_matrix, v1)
    rhs = lambda1 * v1
    verification_error = float(np.max(np.abs(lhs - rhs)))

    return {
        "n_samples": n,
        "n_features": p,
        "feature_names": feature_names or [f"Feature_{i}" for i in range(p)],
        "covariance_matrix": [[round(float(c), 4) for c in row] for row in cov_matrix],
        "top_eigenvalues": [round(float(ev), 4) for ev in eigenvalues[:5]],
        "top_explained_variance_ratio": [round(float(evr), 4) for evr in explained_var_ratio[:5]],
        "cumulative_variance_ratio": [round(float(cvr), 4) for cvr in cum_var_ratio[:5]],
        "eigenvector_pc1": [round(float(x), 4) for x in eigenvectors[:, 0]],
        "eigenvector_pc2": [round(float(x), 4) for x in eigenvectors[:, 1]],
        "verification_identity": "Sigma * v1 == lambda1 * v1",
        "verification_max_abs_error": verification_error,
        "mathematically_verified": bool(verification_error < 1e-10)
    }


# ==========================================
# 3. Curse of Dimensionality Experiment
# ==========================================

def run_curse_of_dimensionality_experiment(
    X: np.ndarray, y: np.ndarray, max_noise_dims: int = 80, step: int = 10
) -> Dict[str, Any]:
    """
    Demonstrates the Curse of Dimensionality:
    As non-informative dimensions increase:
    - Distance contrast (d_max - d_min) / d_min collapses towards 0 (points become equidistant)
    - Distance-based KNN classification performance deteriorates
    """
    np.random.seed(42)
    sample_size = min(800, len(X))
    idx = np.random.choice(len(X), sample_size, replace=False)
    X_sub = X[idx]
    y_sub = y[idx]

    split = int(0.75 * sample_size)
    X_tr_base, X_te_base = X_sub[:split], X_sub[split:]
    y_tr, y_te = y_sub[:split], y_sub[split:]

    dimensions = []
    contrast_ratios = []
    knn_accuracies = []

    noise_dim_steps = [0] + list(range(5, max_noise_dims + 1, step))

    for n_noise in noise_dim_steps:
        total_dim = X_sub.shape[1] + n_noise
        dimensions.append(total_dim)

        if n_noise == 0:
            X_tr = X_tr_base
            X_te = X_te_base
        else:
            noise_tr = np.random.normal(0, 1, size=(len(X_tr_base), n_noise))
            noise_te = np.random.normal(0, 1, size=(len(X_te_base), n_noise))
            X_tr = np.hstack([X_tr_base, noise_tr])
            X_te = np.hstack([X_te_base, noise_te])

        # Compute pairwise Euclidean distances on test samples
        from scipy.spatial.distance import pdist
        distances = pdist(X_te[:100], metric="euclidean")
        d_min = np.min(distances[distances > 0])
        d_max = np.max(distances)
        contrast = (d_max - d_min) / (d_min + 1e-8)
        contrast_ratios.append(round(float(contrast), 4))

        # Train KNN
        knn = KNeighborsClassifier(n_neighbors=7)
        knn.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, knn.predict(X_te))
        knn_accuracies.append(round(float(acc), 4))

    return {
        "dimensions": dimensions,
        "contrast_ratios": contrast_ratios,
        "knn_accuracies": knn_accuracies,
        "key_takeaway": (
            "As dimensionality explodes with noisy features, the relative difference between the nearest "
            "and farthest neighbor vanishes (d_max ≈ d_min), crippling Euclidean distance metrics."
        )
    }
