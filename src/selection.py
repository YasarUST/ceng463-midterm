"""Helpers for Question 5: corruption for the robustness study and the patient-level paired bootstrap."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from prep import SEED


# ---- robustness: missing-completely-at-random corruption ---------------------------------------
def mcar_mask(n_rows, columns, rate, seed):
    """Boolean DataFrame: True = cell is deleted. Same (rate, seed) -> same mask for every model."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.random((n_rows, len(columns))) < rate, columns=columns)


def corrupt_missing(X, rate, seed):
    """Copy of X in which a share ``rate`` of all cells (every column, MCAR) is set to missing."""
    if rate == 0:
        return X.copy()
    m = mcar_mask(len(X), X.columns, rate, seed)
    m.index = X.index
    return X.mask(m)


# ---- paired bootstrap ------------------------------------------------------------------------------
def _confusion_by_group(y, yhat, codes, n_groups):
    """Per-group counts of TP, FP, FN, TN (columns) for one model's hard predictions."""
    y, yhat = np.asarray(y).astype(bool), np.asarray(yhat).astype(bool)
    cells = [y & yhat, ~y & yhat, y & ~yhat, ~y & ~yhat]
    return np.column_stack([np.bincount(codes, weights=c.astype(float), minlength=n_groups) for c in cells])


def _macro_f1(tot):
    """tot[..., 4] = TP, FP, FN, TN -> Macro-F1 (class 1 and class 0 F1 averaged)."""
    tp, fp, fn, tn = (tot[..., i] for i in range(4))
    with np.errstate(invalid="ignore", divide="ignore"):
        f1_pos = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        f1_neg = np.where(2 * tn + fn + fp > 0, 2 * tn / (2 * tn + fn + fp), 0.0)
    return (f1_pos + f1_neg) / 2


def cluster_bootstrap(y, groups, models, n_boot=2000, seed=SEED, with_auc=True, chunk=250):
    """Patient-level (cluster) bootstrap of Macro-F1 and ROC-AUC for one or more models.

    models: {name: (proba, threshold)} – predictions and thresholds are fixed (not re-tuned per resample).
    Each resample draws patients with replacement; all encounters of a drawn patient enter together.
    Returns a DataFrame with one row per resample and columns ``<name>_macro_f1`` / ``<name>_roc_auc``.
    """
    y = np.asarray(y)
    codes, uniq = pd.factorize(pd.Series(groups))
    n_groups = len(uniq)
    rng = np.random.default_rng(seed)
    per_group = {n: _confusion_by_group(y, p >= t, codes, n_groups) for n, (p, t) in models.items()}
    out = {f"{n}_macro_f1": [] for n in models}
    if with_auc:
        out.update({f"{n}_roc_auc": [] for n in models})
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        draws = rng.integers(0, n_groups, size=(b, n_groups))
        counts = np.vstack([np.bincount(d, minlength=n_groups) for d in draws]).astype(float)   # b x groups
        for n, M in per_group.items():
            out[f"{n}_macro_f1"].extend(_macro_f1(counts @ M))
        if with_auc:
            for k in range(b):
                w = counts[k][codes]
                for n, (p, _) in models.items():
                    out[f"{n}_roc_auc"].append(roc_auc_score(y, p, sample_weight=w))
        done += b
    return pd.DataFrame(out)


def point_metrics(y, models):
    """Macro-F1 and ROC-AUC on the full (non-resampled) data, same formulas as the bootstrap."""
    y = np.asarray(y)
    codes = np.zeros(len(y), dtype=int)
    res = {}
    for n, (p, t) in models.items():
        res[f"{n}_macro_f1"] = float(_macro_f1(_confusion_by_group(y, p >= t, codes, 1)[0]))
        res[f"{n}_roc_auc"] = float(roc_auc_score(y, p))
    return res


def summarise_diff(boot, point, a, b, metric, level=0.95):
    """Paired difference a − b: point estimate, bootstrap mean / sd, percentile CI, share of resamples > 0."""
    d = boot[f"{a}_{metric}"] - boot[f"{b}_{metric}"]
    lo, hi = np.quantile(d, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"comparison": f"{a} − {b}", "metric": metric,
            "point_diff": point[f"{a}_{metric}"] - point[f"{b}_{metric}"],
            "boot_mean": d.mean(), "boot_sd": d.std(), "ci_low": lo, "ci_high": hi,
            "share_diff_gt_0": (d > 0).mean(), "n_boot": len(d)}
