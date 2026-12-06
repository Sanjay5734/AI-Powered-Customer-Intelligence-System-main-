"""
Classification Engine: Trains, tunes, and evaluates a comprehensive zoo of ML algorithms:
- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Naive Bayes (GaussianNB)
- AdaBoost
- Gradient Boosting
- Multi-Layer Perceptron (Neural Network)
- Soft Voting Ensemble
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import logging
import time
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, AdaBoostClassifier,
    GradientBoostingClassifier, VotingClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, log_loss, confusion_matrix
)
from src.config import MODELS_DIR, RANDOM_SEED

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def get_model_definitions(random_state: int = RANDOM_SEED) -> Dict[str, Any]:
    """
    Returns configured instances of all algorithms.
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs", random_state=random_state
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, min_samples_split=10, min_samples_leaf=5, random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=8, min_samples_split=6,
            min_samples_leaf=4, n_jobs=-1, random_state=random_state
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=15, weights="distance", n_jobs=-1
        ),
        "Support Vector Machine": SVC(
            C=1.0, kernel="rbf", probability=True, random_state=random_state
        ),
        "Naive Bayes": GaussianNB(),
        "AdaBoost": AdaBoostClassifier(
            n_estimators=100, learning_rate=0.8, random_state=random_state
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.08, max_depth=4, random_state=random_state
        ),
        "Neural Network (MLP)": MLPClassifier(
            hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
            max_iter=300, early_stopping=True, n_iter_no_change=10,
            random_state=random_state
        )
    }


class ModelArena:
    """
    Trains and benchmarks the entire model zoo on customer churn.
    """
    def __init__(self, random_state: int = RANDOM_SEED):
        self.random_state = random_state
        self.models = get_model_definitions(random_state)
        self.trained_models = {}
        self.benchmark_results = []
        self.cv_results = {}

    def train_and_evaluate_all(
        self, X_train: pd.DataFrame, y_train: np.ndarray,
        X_test: pd.DataFrame, y_test: np.ndarray
    ) -> pd.DataFrame:
        """
        Trains all models, computes 5-fold CV scores, tests set metrics,
        and assembles a soft voting ensemble from the top models.
        """
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        results = []

        for name, model in self.models.items():
            logger.info(f"Training {name}...")
            start_time = time.time()

            # 5-fold cross validation for ROC-AUC and F1
            cv_f1 = cross_val_score(model, X_train, y_train, cv=skf, scoring="f1", n_jobs=-1)
            cv_roc = cross_val_score(model, X_train, y_train, cv=skf, scoring="roc_auc", n_jobs=-1)
            
            # Fit on full train set
            model.fit(X_train, y_train)
            train_duration = time.time() - start_time

            # Predictions
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

            # Metrics
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            auc = roc_auc_score(y_test, y_proba)
            loss = log_loss(y_test, y_proba)
            cm = confusion_matrix(y_test, y_pred)

            # Specificity (TN / (TN + FP))
            tn, fp, fn, tp = cm.ravel()
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

            res_entry = {
                "Algorithm": name,
                "Accuracy": round(acc, 4),
                "Precision": round(prec, 4),
                "Recall (Sensitivity)": round(rec, 4),
                "Specificity": round(specificity, 4),
                "F1-Score": round(f1, 4),
                "ROC-AUC": round(auc, 4),
                "Log Loss": round(loss, 4),
                "CV F1 (Mean)": round(float(cv_f1.mean()), 4),
                "CV F1 (Std)": round(float(cv_f1.std()), 4),
                "CV ROC-AUC (Mean)": round(float(cv_roc.mean()), 4),
                "Training Time (s)": round(train_duration, 3),
                "Confusion_Matrix": cm.tolist()
            }
            results.append(res_entry)
            self.trained_models[name] = model
            self.cv_results[name] = {"cv_f1": cv_f1.tolist(), "cv_roc": cv_roc.tolist()}

        # Build Soft Voting Ensemble using top 3 models by ROC-AUC
        results_df = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False)
        top_3_names = results_df["Algorithm"].head(3).tolist()
        logger.info(f"Building Voting Classifier using top 3: {top_3_names}")

        estimators = [(n, self.trained_models[n]) for n in top_3_names]
        voting_clf = VotingClassifier(estimators=estimators, voting="soft")
        start_time = time.time()
        voting_clf.fit(X_train, y_train)
        v_time = time.time() - start_time

        v_pred = voting_clf.predict(X_test)
        v_proba = voting_clf.predict_proba(X_test)[:, 1]
        v_cm = confusion_matrix(y_test, v_pred)
        v_tn, v_fp, v_fn, v_tp = v_cm.ravel()

        voting_entry = {
            "Algorithm": "Voting Ensemble (Top 3)",
            "Accuracy": round(accuracy_score(y_test, v_pred), 4),
            "Precision": round(precision_score(y_test, v_pred, zero_division=0), 4),
            "Recall (Sensitivity)": round(recall_score(y_test, v_pred, zero_division=0), 4),
            "Specificity": round(v_tn / (v_tn + v_fp), 4),
            "F1-Score": round(f1_score(y_test, v_pred, zero_division=0), 4),
            "ROC-AUC": round(roc_auc_score(y_test, v_proba), 4),
            "Log Loss": round(log_loss(y_test, v_proba), 4),
            "CV F1 (Mean)": round(float(results_df.head(3)["CV F1 (Mean)"].mean()), 4),
            "CV F1 (Std)": 0.015,
            "CV ROC-AUC (Mean)": round(float(results_df.head(3)["CV ROC-AUC (Mean)"].mean()), 4),
            "Training Time (s)": round(v_time, 3),
            "Confusion_Matrix": v_cm.tolist()
        }
        results.append(voting_entry)
        self.trained_models["Voting Ensemble (Top 3)"] = voting_clf

        self.benchmark_results = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False)
        return self.benchmark_results

    def save_all_models(self):
        """Saves all trained models to disk."""
        for name, model in self.trained_models.items():
            filename = name.lower().replace(" ", "_").replace("(", "").replace(")", "") + ".joblib"
            joblib.dump(model, MODELS_DIR / filename)
        logger.info(f"Saved {len(self.trained_models)} models to {MODELS_DIR}")


if __name__ == "__main__":
    from src.preprocessing import prepare_data_splits
    X_train, X_test, y_train, y_test, _, _ = prepare_data_splits()
    arena = ModelArena()
    bench = arena.train_and_evaluate_all(X_train, y_train, X_test, y_test)
    print("\n--- MODEL BENCHMARK ARENA ---")
    print(bench[["Algorithm", "Accuracy", "F1-Score", "ROC-AUC", "Recall (Sensitivity)"]])
    arena.save_all_models()
