"""
Regression Lab:
- Simple Linear Regression
- Multiple Linear Regression
- Polynomial Regression (Degree 2 & 3)
- Ridge Regression (L2 Regularization)
- Lasso Regression (L1 Regularization & Sparsity)
Predicts TotalCharges / Customer Lifetime Value (CLV) and explores regularization paths.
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
from typing import Dict, Any, List
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from src.config import MODELS_DIR, RANDOM_SEED

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class RegressionLab:
    """
    Trains and compares regularized and polynomial regression models.
    """
    def __init__(self, random_state: int = RANDOM_SEED):
        self.random_state = random_state
        self.trained_models = {}
        self.results = []

    def run_benchmark(
        self, X_train: pd.DataFrame, y_train: np.ndarray,
        X_test: pd.DataFrame, y_test: np.ndarray
    ) -> pd.DataFrame:
        """
        Runs all regression models against test data.
        Target: TotalCharges or CLV
        """
        n_train, p = X_train.shape

        models = {
            "Simple Linear (Tenure only)": LinearRegression(),
            "Multiple Linear Regression": LinearRegression(),
            "Polynomial Regression (Degree 2)": Pipeline([
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("linear", LinearRegression())
            ]),
            "Ridge Regression (alpha=1.0)": Ridge(alpha=1.0, random_state=self.random_state),
            "Ridge Regression (alpha=100.0)": Ridge(alpha=100.0, random_state=self.random_state),
            "Lasso Regression (alpha=0.1)": Lasso(alpha=0.1, max_iter=2000, random_state=self.random_state),
            "Lasso Regression (alpha=1.0)": Lasso(alpha=1.0, max_iter=2000, random_state=self.random_state),
        }

        records = []
        for name, model in models.items():
            if "Simple Linear" in name:
                # Use only tenure
                xt = X_train[["tenure"]] if "tenure" in X_train.columns else X_train.iloc[:, [0]]
                x_val = X_test[["tenure"]] if "tenure" in X_test.columns else X_test.iloc[:, [0]]
                num_features = 1
            elif "Polynomial" in name:
                # Use top 3 key numerical features for poly expansion to avoid exponential explosion
                num_cols = [c for c in ["tenure", "MonthlyCharges", "TotalServices"] if c in X_train.columns]
                xt = X_train[num_cols]
                x_val = X_test[num_cols]
                num_features = xt.shape[1]
            else:
                xt = X_train
                x_val = X_test
                num_features = p

            model.fit(xt, y_train)
            y_pred = model.predict(x_val)

            r2 = r2_score(y_test, y_pred)
            n_test = len(y_test)
            adj_r2 = 1 - ((1 - r2) * (n_test - 1) / (n_test - num_features - 1)) if (n_test - num_features - 1) > 0 else r2
            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)

            # Sparsity (zero coefficients count) for Lasso
            zero_coefs = 0
            if hasattr(model, "coef_"):
                zero_coefs = int(np.sum(np.abs(model.coef_) < 1e-4))
            elif hasattr(model, "named_steps") and hasattr(model.named_steps.get("linear"), "coef_"):
                zero_coefs = int(np.sum(np.abs(model.named_steps["linear"].coef_) < 1e-4))

            records.append({
                "Model": name,
                "R2_Score": round(float(r2), 4),
                "Adjusted_R2": round(float(adj_r2), 4),
                "MAE": round(float(mae), 2),
                "MSE": round(float(mse), 2),
                "RMSE": round(float(rmse), 2),
                "Zeroed_Coefficients": zero_coefs
            })
            self.trained_models[name] = model

        self.results = pd.DataFrame(records).sort_values(by="R2_Score", ascending=False)
        return self.results

    def compute_regularization_path(self, X: pd.DataFrame, y: np.ndarray, alphas: List[float] = None) -> Dict[str, Any]:
        """
        Computes coefficient trajectories across varying alpha for Ridge and Lasso
        to visually demonstrate shrinkage and feature selection.
        """
        if alphas is None:
            alphas = np.logspace(-2, 3, 20).tolist()

        feature_names = list(X.columns[:10])  # Top 10 features for clean visualization
        sub_X = X[feature_names]

        ridge_coefs = []
        lasso_coefs = []

        for alpha in alphas:
            r = Ridge(alpha=alpha, random_state=self.random_state).fit(sub_X, y)
            l = Lasso(alpha=alpha, max_iter=3000, random_state=self.random_state).fit(sub_X, y)
            ridge_coefs.append(r.coef_.tolist())
            lasso_coefs.append(l.coef_.tolist())

        return {
            "alphas": alphas,
            "feature_names": feature_names,
            "ridge_coefs": ridge_coefs,
            "lasso_coefs": lasso_coefs
        }


if __name__ == "__main__":
    from src.data_loader import load_raw_dataset
    from src.preprocessing import TelcoPreprocessor
    df = load_raw_dataset()
    df_clean = df[pd.to_numeric(df["TotalCharges"], errors="coerce").notna()].copy()
    y_target = pd.to_numeric(df_clean["TotalCharges"], errors="coerce").values
    X_raw = df_clean.drop(columns=["TotalCharges", "customerID", "Churn"])
    
    prep = TelcoPreprocessor()
    X_trans, _, _ = prep.fit_transform(X_raw)

    lab = RegressionLab()
    from sklearn.model_selection import train_test_split
    X_tr, X_te, y_tr, y_te = train_test_split(X_trans, y_target, test_size=0.2, random_state=42)
    bench = lab.run_benchmark(X_tr, y_tr, X_te, y_te)
    print("\n--- REGRESSION LAB BENCHMARK ---")
    print(bench)
