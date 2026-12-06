"""
Preprocessing and Feature Engineering Pipeline for Telco Customer Intelligence.
Handles imputation, feature transformations, encoding, scaling, and train-test splitting.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import logging
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from src.config import (
    PROCESSED_DATA_DIR, MODELS_DIR, RANDOM_SEED,
    TARGET_COLUMN, ID_COLUMN, NUMERICAL_COLS, CATEGORICAL_COLS
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class TelcoPreprocessor:
    """
    Production Preprocessor for Telco Customer Churn.
    Can fit on training data and transform new inference records.
    """
    def __init__(self, scaler_type: str = "standard"):
        self.scaler_type = scaler_type
        if scaler_type == "robust":
            self.scaler = RobustScaler()
        elif scaler_type == "minmax":
            self.scaler = MinMaxScaler()
        else:
            self.scaler = StandardScaler()

        self.encoded_feature_names = []
        self.fitted = False
        self.feature_names_in = []
        self.one_hot_columns = []
        self.numerical_cols = []
        self.binary_mapping = {
            "Yes": 1, "No": 0,
            "Male": 1, "Female": 0
        }

    def clean_raw_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cleans raw dataframe:
        - Drops duplicates by customerID if present
        - Converts TotalCharges whitespace/missing to float, imputed via tenure * MonthlyCharges
        - Cleans SeniorCitizen representation
        """
        data = df.copy()
        if ID_COLUMN in data.columns:
            data = data.drop_duplicates(subset=[ID_COLUMN])

        # Handle TotalCharges strings & blanks
        if "TotalCharges" in data.columns:
            data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
            # If tenure == 0 or TotalCharges is NaN, impute with MonthlyCharges or tenure * MonthlyCharges
            mask_nan = data["TotalCharges"].isna()
            data.loc[mask_nan, "TotalCharges"] = data.loc[mask_nan, "MonthlyCharges"] * np.maximum(data.loc[mask_nan, "tenure"], 1)

        return data

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Domain-specific feature engineering:
        - Total active services count
        - Streaming bundle engagement
        - Security & Support ratio
        - Monthly charge to total charge ratio
        - Tenure cohort
        - High-risk customer flags
        """
        data = df.copy()

        # Service counting
        service_cols = [
            "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
        ]
        active_services = pd.Series(0, index=data.index)
        for col in service_cols:
            if col in data.columns:
                active_services += (data[col] == "Yes").astype(int)
        data["TotalServices"] = active_services

        # Streaming engagement
        data["StreamingBundle"] = (
            (data.get("StreamingTV", "") == "Yes").astype(int) +
            (data.get("StreamingMovies", "") == "Yes").astype(int)
        )

        # Support & Security index
        data["SecurityTechSupport"] = (
            (data.get("OnlineSecurity", "") == "Yes").astype(int) +
            (data.get("TechSupport", "") == "Yes").astype(int)
        )

        # Ratio of Monthly Charges to Total Charges (rate of spend accumulation)
        if "TotalCharges" in data.columns:
            data["MonthlyToTotalRatio"] = data["MonthlyCharges"] / (data["TotalCharges"] + 1e-5)
        else:
            data["MonthlyToTotalRatio"] = 1.0 / (np.maximum(data.get("tenure", 1), 1))

        # Tenure Cohorts
        data["TenureCohort"] = pd.cut(
            data["tenure"],
            bins=[-1, 12, 24, 48, 72],
            labels=["0-1yr", "1-2yr", "2-4yr", "4-6yr"]
        ).astype(str)

        # High Risk Interaction: Month-to-Month with Fiber optic & No Tech Support
        is_m2m = (data.get("Contract", "") == "Month-to-month").astype(int)
        is_fiber = (data.get("InternetService", "") == "Fiber optic").astype(int)
        no_tech = (data.get("TechSupport", "") == "No").astype(int)
        data["HighRiskPersonaFlag"] = is_m2m * is_fiber * no_tech

        return data

    def fit_transform(self, df: pd.DataFrame, is_training: bool = True):
        """
        Clean, engineer features, encode categoricals, and scale numericals.
        Returns:
            X (np.ndarray / pd.DataFrame), y (optional np.ndarray), feature_names
        """
        cleaned = self.clean_raw_data(df)
        engineered = self.engineer_features(cleaned)

        # Separate target if present
        y = None
        if TARGET_COLUMN in engineered.columns:
            y = engineered[TARGET_COLUMN].map({"Yes": 1, "No": 0, 1: 1, 0: 0}).values

        # Drop ID and Target
        drop_cols = [col for col in [ID_COLUMN, TARGET_COLUMN] if col in engineered.columns]
        features = engineered.drop(columns=drop_cols)

        # Identify numerical vs categorical
        self.numerical_cols = [
            "tenure", "MonthlyCharges", "TotalCharges",
            "TotalServices", "StreamingBundle", "SecurityTechSupport",
            "MonthlyToTotalRatio", "HighRiskPersonaFlag"
        ]
        self.numerical_cols = [c for c in self.numerical_cols if c in features.columns]
        
        self.one_hot_columns = [
            c for c in features.columns if c not in self.numerical_cols
        ]

        # One-Hot Encoding for categoricals
        encoded_cats = pd.get_dummies(features[self.one_hot_columns], drop_first=True, dtype=float)
        self.encoded_feature_names = list(encoded_cats.columns)

        # Fit Scaler on numerical features
        num_scaled = self.scaler.fit_transform(features[self.numerical_cols])
        num_df = pd.DataFrame(num_scaled, columns=self.numerical_cols, index=features.index)

        X_transformed = pd.concat([num_df, encoded_cats], axis=1)
        self.feature_names_in = list(X_transformed.columns)
        self.fitted = True

        return X_transformed, y, self.feature_names_in

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new unseen customer records using fitted state.
        Ensures consistent feature columns alignment.
        """
        if not self.fitted:
            raise ValueError("Preprocessor has not been fitted yet! Call fit_transform first.")

        cleaned = self.clean_raw_data(df)
        engineered = self.engineer_features(cleaned)

        # Extract numerical
        num_scaled = self.scaler.transform(engineered[self.numerical_cols])
        num_df = pd.DataFrame(num_scaled, columns=self.numerical_cols, index=engineered.index)

        # Categoricals
        encoded_cats = pd.get_dummies(engineered[self.one_hot_columns], drop_first=True, dtype=float)
        
        # Align with fitted columns (reindex)
        combined = pd.concat([num_df, encoded_cats], axis=1)
        aligned = combined.reindex(columns=self.feature_names_in, fill_value=0.0)

        return aligned

    def save(self, path=None):
        path = path or (MODELS_DIR / "preprocessor.joblib")
        joblib.dump(self, path)
        logger.info(f"Saved preprocessor to {path}")

    @staticmethod
    def load(path=None):
        path = path or (MODELS_DIR / "preprocessor.joblib")
        return joblib.load(path)


def prepare_data_splits(test_size: float = 0.2, random_state: int = RANDOM_SEED):
    """
    End-to-end data preparation workflow:
    - Loads raw data
    - Preprocesses and encodes
    - Performs stratified train-test split
    - Saves clean splits to data/processed
    """
    from src.data_loader import load_raw_dataset

    raw_df = load_raw_dataset()
    preprocessor = TelcoPreprocessor()
    X, y, feature_names = preprocessor.fit_transform(raw_df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Save preprocessor
    preprocessor.save()

    # Save processed splits
    train_df = X_train.copy()
    train_df["Churn"] = y_train
    test_df = X_test.copy()
    test_df["Churn"] = y_test

    train_df.to_csv(PROCESSED_DATA_DIR / "train.csv", index=False)
    test_df.to_csv(PROCESSED_DATA_DIR / "test.csv", index=False)
    logger.info(f"Prepared and saved train ({X_train.shape}) and test ({X_test.shape}) datasets.")

    return X_train, X_test, y_train, y_test, feature_names, preprocessor


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, feats, prep = prepare_data_splits()
    print("Preprocessed successfully!")
    print(f"Features ({len(feats)}): {feats[:10]}...")
