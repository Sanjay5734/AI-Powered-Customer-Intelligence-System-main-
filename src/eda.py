"""
Exploratory Data Analysis (EDA) engine.
Computes univariate, bivariate, multivariate statistics, hypothesis testing (Chi-square, T-test),
and generates clean analytical data structures for visualizations.
"""
import logging
import pandas as pd
import numpy as np
from scipy import stats
from src.data_loader import load_raw_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def compute_dataset_overview(df: pd.DataFrame) -> dict:
    """
    Computes high-level KPIs and summary statistics of the raw dataset.
    """
    total_customers = len(df)
    churn_count = (df["Churn"] == "Yes").sum() if "Churn" in df.columns else 0
    churn_rate = churn_count / total_customers if total_customers > 0 else 0.0

    # Clean TotalCharges for stat calculation
    tc = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    mc = df["MonthlyCharges"]
    tenure = df["tenure"]

    overview = {
        "total_customers": int(total_customers),
        "total_features": int(df.shape[1]),
        "churn_count": int(churn_count),
        "retained_count": int(total_customers - churn_count),
        "churn_rate_pct": round(churn_rate * 100, 2),
        "avg_monthly_charges": round(float(mc.mean()), 2),
        "median_monthly_charges": round(float(mc.median()), 2),
        "avg_tenure_months": round(float(tenure.mean()), 1),
        "median_tenure_months": round(float(tenure.median()), 1),
        "total_revenue": round(float(tc.sum()), 2),
        "avg_total_charges": round(float(tc.mean()), 2),
        "missing_values": int(df.isnull().sum().sum() + (df["TotalCharges"].str.strip() == "").sum())
    }
    return overview


def compute_univariate_stats(df: pd.DataFrame) -> dict:
    """
    Computes detailed distribution statistics for numerical and categorical variables.
    """
    tc = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    num_stats = {}
    for col, series in [("tenure", df["tenure"]), ("MonthlyCharges", df["MonthlyCharges"]), ("TotalCharges", tc)]:
        q25 = float(series.quantile(0.25))
        q75 = float(series.quantile(0.75))
        iqr = q75 - q25
        outliers_count = int(((series < (q25 - 1.5 * iqr)) | (series > (q75 + 1.5 * iqr))).sum())

        num_stats[col] = {
            "mean": round(float(series.mean()), 2),
            "std": round(float(series.std()), 2),
            "min": round(float(series.min()), 2),
            "q25": round(q25, 2),
            "median": round(float(series.median()), 2),
            "q75": round(q75, 2),
            "max": round(float(series.max()), 2),
            "skewness": round(float(series.skew()), 3),
            "outliers_count": outliers_count
        }

    cat_cols = [
        "Contract", "InternetService", "PaymentMethod", "OnlineSecurity",
        "TechSupport", "PaperlessBilling", "SeniorCitizen", "Partner"
    ]
    cat_stats = {}
    for col in cat_cols:
        if col in df.columns:
            counts = df[col].value_counts().to_dict()
            cat_stats[col] = {str(k): int(v) for k, v in counts.items()}

    return {"numerical": num_stats, "categorical": cat_stats}


def compute_bivariate_analysis(df: pd.DataFrame) -> dict:
    """
    Computes churn rate by segments and conducts statistical hypothesis tests:
    - Chi-Square Test of Independence for categorical features
    - Two-sample T-test / Mann-Whitney U for numerical features
    """
    data = df.copy()
    data["Churn_Binary"] = (data["Churn"] == "Yes").astype(int)
    tc = pd.to_numeric(data["TotalCharges"], errors="coerce").fillna(0)
    data["TotalCharges_Clean"] = tc

    # Categorical statistical significance test against Churn
    cat_cols = [
        "Contract", "InternetService", "PaymentMethod", "OnlineSecurity",
        "TechSupport", "DeviceProtection", "OnlineBackup", "PaperlessBilling",
        "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines"
    ]

    chi2_results = []
    for col in cat_cols:
        if col in data.columns:
            contingency = pd.crosstab(data[col], data["Churn"])
            chi2, p_val, dof, _ = stats.chi2_contingency(contingency)
            # Cramér's V effect size
            n = contingency.sum().sum()
            min_dim = min(contingency.shape) - 1
            cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 and n > 0 else 0.0

            # Churn rates within categories
            cat_churn_rates = data.groupby(col)["Churn_Binary"].agg(["count", "mean"]).reset_index()
            breakdown = [
                {
                    "category": str(row[col]),
                    "total": int(row["count"]),
                    "churn_rate_pct": round(float(row["mean"]) * 100, 2)
                }
                for _, row in cat_churn_rates.iterrows()
            ]

            chi2_results.append({
                "feature": col,
                "chi2_statistic": round(float(chi2), 2),
                "p_value": float(f"{p_val:.4e}"),
                "cramers_v": round(float(cramers_v), 3),
                "significant": bool(p_val < 0.05),
                "breakdown": breakdown
            })

    chi2_results.sort(key=lambda x: x["cramers_v"], reverse=True)

    # Numerical statistical significance against Churn
    num_tests = []
    for num_col in ["tenure", "MonthlyCharges", "TotalCharges_Clean"]:
        churners = data[data["Churn_Binary"] == 1][num_col]
        retained = data[data["Churn_Binary"] == 0][num_col]
        t_stat, p_val = stats.ttest_ind(churners, retained, equal_var=False)

        num_tests.append({
            "feature": num_col,
            "t_statistic": round(float(t_stat), 2),
            "p_value": float(f"{p_val:.4e}"),
            "churners_mean": round(float(churners.mean()), 2),
            "retained_mean": round(float(retained.mean()), 2),
            "significant": bool(p_val < 0.05)
        })

    return {
        "categorical_chi2": chi2_results,
        "numerical_tests": num_tests
    }


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes numerical and dummy-encoded correlation with Churn.
    """
    data = df.copy()
    data["Churn_Binary"] = (data["Churn"] == "Yes").astype(int)
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce").fillna(0)

    # Select numerical & key encoded columns
    cols_to_encode = ["Contract", "InternetService", "PaymentMethod", "PaperlessBilling", "SeniorCitizen"]
    encoded = pd.get_dummies(data[cols_to_encode], drop_first=True, dtype=float)
    
    analysis_df = pd.concat([
        data[["tenure", "MonthlyCharges", "TotalCharges", "Churn_Binary"]],
        encoded
    ], axis=1)

    corr = analysis_df.corr(method="pearson")
    return corr


if __name__ == "__main__":
    df = load_raw_dataset()
    overview = compute_dataset_overview(df)
    print("Overview:", overview)
    bivariate = compute_bivariate_analysis(df)
    print(f"Top significant categorical feature: {bivariate['categorical_chi2'][0]['feature']} (Cramers V: {bivariate['categorical_chi2'][0]['cramers_v']})")
