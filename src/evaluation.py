"""
Model Evaluation and Optimization:
- Confusion Matrix Analysis
- Precision, Recall, Specificity, F1-Score, ROC-AUC, PR Curves
- Cost-Benefit Optimization & Decision Threshold Tuning
- Bias-Variance Tradeoff Analysis
"""
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List
from sklearn.metrics import (
    roc_curve, precision_recall_curve, roc_auc_score,
    average_precision_score, confusion_matrix
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def compute_roc_pr_curves(y_true: np.ndarray, y_proba: np.ndarray) -> Dict[str, Any]:
    """
    Computes ROC curve (FPR vs TPR) and Precision-Recall curve coordinates.
    """
    fpr, tpr, roc_thresh = roc_curve(y_true, y_proba)
    precision, recall, pr_thresh = precision_recall_curve(y_true, y_proba)
    roc_auc = roc_auc_score(y_true, y_proba)
    pr_auc = average_precision_score(y_true, y_proba)

    # Downsample points for lightweight plotting
    stride_roc = max(1, len(fpr) // 60)
    stride_pr = max(1, len(precision) // 60)

    return {
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr[::stride_roc]],
            "tpr": [round(float(y), 4) for y in tpr[::stride_roc]],
            "thresholds": [round(float(t), 4) for t in roc_thresh[::stride_roc]],
            "auc": round(float(roc_auc), 4)
        },
        "pr_curve": {
            "recall": [round(float(r), 4) for r in recall[::stride_pr]],
            "precision": [round(float(p), 4) for p in precision[::stride_pr]],
            "auc": round(float(pr_auc), 4)
        }
    }


def compute_cost_benefit_analysis(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    cost_fp: float = 20.0,       # Cost of giving unneeded retention perk
    cost_fn: float = 140.0,      # Lost Customer Lifetime Value if churn is missed
    benefit_tp: float = 100.0    # Value of saving a churned customer minus perk
) -> Dict[str, Any]:
    """
    Evaluates business financial impact across decision thresholds (0.05 to 0.95).
    Identifies the optimal threshold maximizing net business savings.
    """
    thresholds = np.linspace(0.05, 0.95, 37)
    profits = []
    f1s = []
    tps, fps, fns, tns = [], [], [], []

    for t in thresholds:
        preds = (y_proba >= t).astype(int)
        cm = confusion_matrix(y_true, preds)
        tn, fp, fn, tp = cm.ravel()

        # Net Business Profit / Savings = (TP * benefit_tp) - (FP * cost_fp) - (FN * cost_fn)
        net_value = (tp * benefit_tp) - (fp * cost_fp) - (fn * cost_fn)
        profits.append(round(float(net_value), 2))
        tps.append(int(tp))
        fps.append(int(fp))
        fns.append(int(fn))
        tns.append(int(tn))

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        f1s.append(round(float(f1), 4))

    best_idx = int(np.argmax(profits))
    optimal_threshold = round(float(thresholds[best_idx]), 2)
    max_net_value = profits[best_idx]

    default_idx = int(np.argmin(np.abs(thresholds - 0.5)))
    default_net_value = profits[default_idx]

    return {
        "thresholds": [round(float(t), 2) for t in thresholds],
        "net_profits": profits,
        "f1_scores": f1s,
        "optimal_threshold": optimal_threshold,
        "max_net_value": max_net_value,
        "default_net_value": default_net_value,
        "added_value_from_tuning": round(max_net_value - default_net_value, 2),
        "tp_at_optimal": tps[best_idx],
        "fp_at_optimal": fps[best_idx],
        "fn_at_optimal": fns[best_idx]
    }


def compute_bias_variance_curve(
    model_class,
    param_name: str,
    param_values: list,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray
) -> Dict[str, Any]:
    """
    Computes train vs test errors across model complexity to demonstrate
    underfitting, optimal fit, and overfitting.
    """
    train_errors = []
    test_errors = []

    for val in param_values:
        kwargs = {param_name: val, "random_state": 42}
        try:
            clf = model_class(**kwargs)
        except TypeError:
            # For models like KNN without random_state
            del kwargs["random_state"]
            clf = model_class(**kwargs)

        clf.fit(X_train, y_train)

        train_acc = clf.score(X_train, y_train)
        test_acc = clf.score(X_test, y_test)

        train_errors.append(round(1.0 - float(train_acc), 4))
        test_errors.append(round(1.0 - float(test_acc), 4))

    return {
        "param_name": param_name,
        "param_values": param_values,
        "train_error": train_errors,
        "test_error": test_errors
    }
