"""
Unsupervised Learning and Dimensionality Reduction:
- K-Means Clustering (Elbow Method & Silhouette Analysis)
- Agglomerative Hierarchical Clustering
- DBSCAN Density Clustering
- Principal Component Analysis (PCA 2D & 3D, Scree Plot, Loadings)
- Customer Persona Profiling
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import logging
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from src.config import MODELS_DIR, RANDOM_SEED

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class CustomerSegmentationPCA:
    """
    Performs clustering and PCA projection on customer behavior features.
    """
    def __init__(self, n_clusters: int = 4, random_state: int = RANDOM_SEED):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        self.pca_2d = PCA(n_components=2, random_state=random_state)
        self.pca_3d = PCA(n_components=3, random_state=random_state)
        self.pca_full = None
        self.cluster_labels = None
        self.persona_profiles = {}

    def compute_elbow_and_silhouette(self, X: pd.DataFrame, k_range=range(2, 8)) -> Dict[str, list]:
        """
        Computes inertia (SSE) and silhouette score for k in k_range.
        """
        inertias = []
        silhouettes = []
        sample_size = min(2000, len(X))
        sample_indices = np.random.choice(len(X), sample_size, replace=False)
        X_sample = X.iloc[sample_indices]

        for k in k_range:
            km = KMeans(n_clusters=k, random_state=self.random_state, n_init=10).fit(X_sample)
            inertias.append(float(km.inertia_))
            sil = float(silhouette_score(X_sample, km.labels_))
            silhouettes.append(round(sil, 4))

        return {
            "k_values": list(k_range),
            "inertias": [round(i, 2) for i in inertias],
            "silhouettes": silhouettes
        }

    def fit_clustering(self, X: pd.DataFrame, raw_df: pd.DataFrame = None) -> Dict[str, Any]:
        """
        Fits KMeans, Agglomerative, and DBSCAN on customer data.
        """
        # Fit K-Means
        self.kmeans.fit(X)
        self.cluster_labels = self.kmeans.labels_

        # Sample for Agglomerative & DBSCAN to run fast and reliably
        sample_n = min(2500, len(X))
        sub_X = X.iloc[:sample_n]
        
        # Agglomerative
        agg = AgglomerativeClustering(n_clusters=self.n_clusters, linkage="ward")
        agg_labels = agg.fit_predict(sub_X)

        # DBSCAN
        dbscan = DBSCAN(eps=2.5, min_samples=10)
        dbscan_labels = dbscan.fit_predict(sub_X)
        dbscan_noise_pct = round(float(np.mean(dbscan_labels == -1)) * 100, 2)

        # PCA Transformations
        pca_coords_2d = self.pca_2d.fit_transform(X)
        pca_coords_3d = self.pca_3d.fit_transform(X)

        # Full PCA for Scree Plot
        self.pca_full = PCA().fit(X)
        explained_var = [round(float(v), 4) for v in self.pca_full.explained_variance_ratio_[:10]]
        cumulative_var = [round(float(v), 4) for v in np.cumsum(self.pca_full.explained_variance_ratio_[:10])]

        # Loadings for top 2 components
        loadings = pd.DataFrame(
            self.pca_2d.components_.T,
            columns=["PC1", "PC2"],
            index=X.columns
        )
        top_pc1 = loadings["PC1"].abs().sort_values(ascending=False).head(6).to_dict()
        top_pc2 = loadings["PC2"].abs().sort_values(ascending=False).head(6).to_dict()

        # Profiling Clusters if raw_df provided
        personas = []
        if raw_df is not None:
            df_with_cluster = raw_df.iloc[:len(self.cluster_labels)].copy()
            df_with_cluster["Cluster"] = self.cluster_labels
            tc = pd.to_numeric(df_with_cluster["TotalCharges"], errors="coerce").fillna(0)
            df_with_cluster["TotalCharges_Num"] = tc

            persona_names = {
                0: "Budget Minimalists",
                1: "High-Risk Digital Streamers",
                2: "Long-Term Loyal Anchors",
                3: "Premium Enterprise Bundle"
            }

            for c_id in range(self.n_clusters):
                c_data = df_with_cluster[df_with_cluster["Cluster"] == c_id]
                c_size = len(c_data)
                churn_rate = (c_data["Churn"] == "Yes").mean() if "Churn" in c_data.columns else 0.0
                dominant_contract = c_data["Contract"].mode()[0] if "Contract" in c_data.columns else "N/A"
                dominant_internet = c_data["InternetService"].mode()[0] if "InternetService" in c_data.columns else "N/A"

                personas.append({
                    "cluster_id": c_id,
                    "persona_name": persona_names.get(c_id, f"Cluster {c_id}"),
                    "size": int(c_size),
                    "share_pct": round(float(c_size / len(raw_df)) * 100, 1),
                    "avg_tenure": round(float(c_data["tenure"].mean()), 1),
                    "avg_monthly_charges": round(float(c_data["MonthlyCharges"].mean()), 2),
                    "avg_total_charges": round(float(c_data["TotalCharges_Num"].mean()), 2),
                    "churn_rate_pct": round(float(churn_rate * 100), 2),
                    "dominant_contract": dominant_contract,
                    "dominant_internet": dominant_internet
                })

        self.persona_profiles = personas

        return {
            "cluster_labels": self.cluster_labels.tolist(),
            "pca_2d": pca_coords_2d,
            "pca_3d": pca_coords_3d,
            "explained_variance_ratio": explained_var,
            "cumulative_variance_ratio": cumulative_var,
            "top_pc1_drivers": top_pc1,
            "top_pc2_drivers": top_pc2,
            "personas": personas,
            "dbscan_noise_pct": dbscan_noise_pct
        }


if __name__ == "__main__":
    from src.data_loader import load_raw_dataset
    from src.preprocessing import TelcoPreprocessor
    raw_df = load_raw_dataset()
    prep = TelcoPreprocessor()
    X, y, _ = prep.fit_transform(raw_df)
    seg = CustomerSegmentationPCA(n_clusters=4)
    res = seg.fit_clustering(X, raw_df)
    print("PCA Explained Var (First 3):", res["explained_variance_ratio"][:3])
    print("Personas found:")
    for p in res["personas"]:
        print(f"  {p['persona_name']}: Size={p['size']} ({p['share_pct']}%), Churn={p['churn_rate_pct']}%, AvgTenure={p['avg_tenure']}m")
