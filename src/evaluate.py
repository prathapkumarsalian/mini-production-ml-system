"""Metric calculations, threshold tuning, confusion matrix and PR curves."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score, precision_score,
                             recall_score, confusion_matrix, precision_recall_curve, brier_score_loss)


def recall_at_precision(y, p, min_precision=0.5):
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= min_precision
    return float(rec[ok].max()) if ok.any() else 0.0


def tune_threshold(y, p):
    """Pick the threshold maximising churn-class F1 on the VALIDATION set only."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[int(np.nanargmax(f1))])


def evaluate(y, p, threshold, top_frac=0.10):
    pred = (p >= threshold).astype(int)
    k = max(1, int(len(p) * top_frac))
    top = np.argsort(-p)[:k]
    return {
        "pr_auc": float(average_precision_score(y, p)) if p.std() > 0 else float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)) if p.std() > 0 else 0.5,
        "f1_churn": float(f1_score(y, pred, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "recall_at_p50": recall_at_precision(y, p, 0.5),
        "precision_top10pct": float(y[top].mean()),
        "lift_top10pct": float(y[top].mean() / y.mean()),
        "brier": float(brier_score_loss(y, np.clip(p, 0, 1))),
        "threshold": float(threshold),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }


def plot_pr_curves(curves: dict, base_rate: float, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    for name, (y, p) in curves.items():
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, label=f"{name} (PR-AUC {average_precision_score(y, p):.3f})", lw=1.8)
    ax.axhline(base_rate, ls="--", c="grey", lw=1, label=f"No-skill (base rate {base_rate:.3f})")
    ax.set_xlabel("Recall (churners caught)"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves on held-out test set (15%, n=36,569)")
    ax.legend(fontsize=8); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_confusion(cm, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(3.6, 3.2), dpi=150)
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
    ax.set_xticks([0, 1], ["Pred stay", "Pred churn"]); ax.set_yticks([0, 1], ["Actual stay", "Actual churn"])
    ax.set_title(title, fontsize=9); fig.tight_layout(); fig.savefig(path, bbox_inches="tight", pad_inches=0.1); plt.close(fig)
