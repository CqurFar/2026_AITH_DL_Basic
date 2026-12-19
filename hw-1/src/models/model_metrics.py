import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@torch.no_grad()
def predict(model: torch.nn.Module, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        out = torch.sigmoid(model(x)).squeeze(1)
        preds.append(out.cpu().numpy())
        labels.append(y.cpu().numpy().ravel().astype(int))
    return np.concatenate(labels), np.concatenate(preds)


def select_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = "f1",
    beta: float = 2.0,
    recall_target: float = 0.85,
) -> tuple[float, float]:
    y_true = np.asarray(y_true, dtype=int)
    thresholds = np.linspace(0.05, 0.95, 91)
    best_t = 0.5
    best_score = -1.0

    if metric == "recall":
        for t in thresholds:
            y_pred = (y_prob >= t).astype(int)
            rec = recall_score(y_true, y_pred, zero_division=0)
            if rec >= recall_target:
                prec = precision_score(y_true, y_pred, zero_division=0)
                if prec > best_score:
                    best_score = float(prec)
                    best_t = float(t)
        return best_t, best_score

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        if metric == "f1":
            score = f1_score(y_true, y_pred, zero_division=0)
        elif metric == "fbeta":
            score = fbeta_score(y_true, y_pred, beta=beta, zero_division=0)
        else:
            raise ValueError(f"unknown threshold metric: {metric}")
        if score > best_score:
            best_score = float(score)
            best_t = float(t)
    return best_t, best_score


def compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5, beta: float = 2.0
) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fbeta": float(fbeta_score(y_true, y_pred, beta=beta, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
    }


def report(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    return classification_report(y_true, y_pred)
