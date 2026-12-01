"""Shared validation protocol for the classification questions (Q2, Q4, Q5).

* 5-fold StratifiedGroupKFold on the TRAINING rows only (group = patient, seed 42) – the same
  folds for every model.
* Out-of-fold (OOF) probabilities: each training row is scored by a model that did not see it;
  the whole pipeline (preprocessing + model) is refitted in every fold.
* Decision threshold = part of the model. It is chosen on the OOF probabilities (training data
  only) to maximise Macro-F1, then applied unchanged to validation (and, in Q5e, test) data.
* Selection metric for hyperparameters: OOF Macro-F1 at the tuned threshold.
"""
import itertools
import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

from prep import SEED

THRESHOLDS = np.round(np.arange(0.02, 0.981, 0.01), 2)


def get_folds(y, groups, n_splits=5, seed=SEED):
    """Fixed group-aware stratified folds (indices relative to the arrays passed in)."""
    return list(StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(y, y, groups))


def oof_proba(model, X, y, folds):
    """Out-of-fold positive-class probabilities and per-fold fit times."""
    p = np.full(len(y), np.nan)
    fit_s = []
    for a, b in folds:
        t = time.perf_counter()
        m = clone(model).fit(X.iloc[a], y[a])
        fit_s.append(time.perf_counter() - t)
        p[b] = m.predict_proba(X.iloc[b])[:, 1]
    return p, fit_s


def best_threshold(y, p, thresholds=THRESHOLDS):
    """Threshold maximising Macro-F1 (ties -> the one closest to 0.5)."""
    f = np.array([f1_score(y, (p >= t).astype(int), average="macro") for t in thresholds])
    best = np.flatnonzero(f == f.max())
    t = thresholds[best[np.argmin(np.abs(thresholds[best] - 0.5))]]
    return float(t), float(f.max())


def scores(y, p, threshold):
    """Threshold-free and threshold-dependent metrics for binary data."""
    yhat = (p >= threshold).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, yhat, labels=[0, 1], zero_division=0)
    has_both = len(np.unique(y)) == 2 and len(np.unique(p)) > 1
    return {"accuracy": accuracy_score(y, yhat), "macro_f1": f1_score(y, yhat, average="macro"),
            "precision_0": pr[0], "recall_0": rc[0], "f1_0": f1[0],
            "precision_1": pr[1], "recall_1": rc[1], "f1_1": f1[1],
            "roc_auc": roc_auc_score(y, p) if has_both else 0.5,
            "pr_auc": average_precision_score(y, p) if has_both else y.mean(),
            "threshold": threshold}


def fold_scores(y, p, folds, threshold):
    """Per-fold metrics computed from OOF probabilities (for mean ± sd across folds)."""
    return pd.DataFrame([scores(y[b], p[b], threshold) for _, b in folds])


def grid(**params):
    """Cartesian product of parameter lists as a list of dicts."""
    keys = list(params)
    return [dict(zip(keys, v)) for v in itertools.product(*params.values())]


def tune(name, build, param_grid, X, y, folds, verbose=True):
    """Evaluate every configuration with the same folds. Returns a results table.

    build(**params) -> unfitted sklearn estimator (normally a Pipeline incl. preprocessing).
    """
    rows = []
    for params in param_grid:
        t = time.perf_counter()
        p, fit_s = oof_proba(build(**params), X, y, folds)
        thr, f1_best = best_threshold(y, p)
        fs = fold_scores(y, p, folds, thr)
        row = {"model": name, **{f"param_{k}": v for k, v in params.items()},
               "oof_macro_f1": f1_best, "threshold": thr,
               "cv_macro_f1_mean": fs["macro_f1"].mean(), "cv_macro_f1_sd": fs["macro_f1"].std(),
               "cv_roc_auc_mean": fs["roc_auc"].mean(), "cv_roc_auc_sd": fs["roc_auc"].std(),
               "cv_pr_auc_mean": fs["pr_auc"].mean(),
               "macro_f1_at_0.5": f1_score(y, (p >= 0.5).astype(int), average="macro"),
               "fit_s_per_fold": float(np.mean(fit_s)), "total_s": time.perf_counter() - t}
        rows.append(row)
        if verbose:
            print(f"{name:10s} {params}  OOF Macro-F1 {f1_best:.4f} @ t={thr:.2f}"
                  f"  ROC-AUC {row['cv_roc_auc_mean']:.4f}  ({row['total_s']:.0f}s)")
    return pd.DataFrame(rows)


def confusion(y, p, threshold):
    return confusion_matrix(y, (p >= threshold).astype(int), labels=[0, 1])


class UnderSampledClassifier(ClassifierMixin, BaseEstimator):
    """Training-only random undersampling of the majority class, then fit ``estimator``.

    Resampling happens inside ``fit`` only, so inside CV it touches the training fold only;
    prediction uses all rows unchanged. ``ratio`` = kept majority rows / minority rows.
    """

    def __init__(self, estimator, ratio=1.0, random_state=SEED):
        self.estimator = estimator
        self.ratio = ratio
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        n_neg = min(len(neg), int(round(self.ratio * len(pos))))
        keep = np.sort(np.concatenate([pos, rng.choice(neg, n_neg, replace=False)]))
        Xs = X.iloc[keep] if hasattr(X, "iloc") else X[keep]
        self.estimator_ = clone(self.estimator).fit(Xs, y[keep])
        self.classes_ = self.estimator_.classes_
        self.n_train_rows_ = len(keep)
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)
